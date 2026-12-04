"""用现有 PyTorch 算子表达 ProvFusion 的双 GMAE、因果评分和七路投票。

依据 Yang 等人的公开模型公式及发布源码；来源和适配边界见 THIRD_PARTY_NOTICES.md。
不依赖 DGL；平方欧氏 KNN、目标归一化及投票边界沿用发布源码。
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ProvFusionAttention(nn.Module):
    """实现源／目标／关系联合的 GATv2 注意力和作者单头 GAT 解码器。"""

    def __init__(self, input_dim, edge_dim, output_dim, heads, config, activation=None):
        """建立独立端点投影或解码共享投影，保留作者初始化和丢弃率。"""
        super().__init__()
        self.heads, self.output_dim, self.edge_dim = heads, output_dim, edge_dim
        self.feature_dropout = nn.Dropout(config["feature_dropout"])
        self.attention_dropout = nn.Dropout(config["attention_dropout"])
        self.slope = config["negative_slope"]
        if edge_dim:
            self.source = nn.Linear(input_dim, heads * output_dim, bias=False)
            self.target = nn.Linear(input_dim, heads * output_dim, bias=False)
            self.edge = nn.Linear(edge_dim, heads * output_dim, bias=False)
            self.attention = nn.Parameter(torch.empty(1, heads, output_dim))
        else:
            self.project = nn.Linear(input_dim, heads * output_dim, bias=False)
            self.attention_source = nn.Parameter(torch.empty(1, heads, output_dim))
            self.attention_target = nn.Parameter(torch.empty(1, heads, output_dim))
        self.bias = nn.Parameter(torch.zeros(heads * output_dim))
        gain = nn.init.calculate_gain("relu")
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight, gain=gain)
        for name, value in self.named_parameters():
            if name.startswith("attention"):
                nn.init.xavier_normal_(value, gain=gain)
        self.activation = activation

    def forward(self, graph, features):
        """按目标节点执行稳定入边 softmax，再批量聚合源投影消息。"""
        src, dst = graph.edge_index
        dropped = self.feature_dropout(features)
        if self.edge_dim:
            source = self.source(dropped).view(-1, self.heads, self.output_dim)
            target = self.target(dropped).view(-1, self.heads, self.output_dim)
            edge = self.edge(graph.edge_attr).view(-1, self.heads, self.output_dim)
            logits = (F.leaky_relu(source[src] + target[dst] + edge, self.slope) * self.attention).sum(-1)
        else:
            source = self.project(dropped).view(-1, self.heads, self.output_dim)
            logits = F.leaky_relu(
                (source[src] * self.attention_source).sum(-1) + (source[dst] * self.attention_target).sum(-1), self.slope
            )
        expanded = dst[:, None].expand(-1, self.heads)
        maximum = logits.new_full((len(features), self.heads), -torch.inf)
        maximum.scatter_reduce_(0, expanded, logits.detach(), reduce="amax", include_self=True)
        weights = (logits - maximum[dst]).exp()
        denominator = weights.new_zeros((len(features), self.heads))
        denominator.scatter_add_(0, expanded, weights)
        weights = self.attention_dropout(weights / denominator[dst])
        output = source.new_zeros(source.shape)
        output.index_add_(0, dst, source[src] * weights.unsqueeze(-1))
        output = output.flatten(1) + self.bias
        return self.activation(output) if self.activation is not None else output


class ProvFusionMAE(nn.Module):
    """以边感知编码器和单层 GAT 解码器执行作者掩码特征重构。"""

    def __init__(self, input_dim, edge_dim, config):
        """两套视图各建独立网络，编码器中间层采用 LayerNorm。"""
        super().__init__()
        self.config = config
        hidden, heads = config["hidden_dim"], config["heads"]
        activation = nn.PReLU()
        self.encoder = nn.ModuleList(
            ProvFusionAttention(input_dim if layer == 0 else hidden, edge_dim, hidden // heads, heads, config, activation)
            for layer in range(config["layers"])
        )
        self.norm = nn.LayerNorm(hidden)
        self.decoder = ProvFusionAttention(hidden, 0, input_dim, 1, config)
        self.mask_token = nn.Parameter(torch.zeros(1, input_dim))
        self.to_decoder = nn.Linear(hidden, hidden, bias=False)

    def forward(self, graph, features):
        """掩码节点输入与解码前表示，用缩放余弦损失重构；短图至少掩码一个节点。"""
        count = max(1, int(self.config["mask_rate"] * len(features)))
        masked = torch.randperm(len(features), device=features.device)[:count]
        corrupted = features.clone()
        corrupted[masked] = self.mask_token
        embedding = self.embed(graph, corrupted)
        decoded_input = self.to_decoder(embedding)
        decoded_input[masked] = 0
        reconstructed = self.decoder(graph, decoded_input)
        cosine = (F.normalize(reconstructed[masked], p=2, dim=-1) * F.normalize(features[masked], p=2, dim=-1)).sum(-1)
        return (1 - cosine).pow(self.config["sce_alpha"]).mean()

    def embed(self, graph, features):
        """按原顺序传播，归一化只施加于非末编码层。"""
        for index, layer in enumerate(self.encoder):
            features = layer(graph, features)
            if index < len(self.encoder) - 1:
                features = self.norm(features)
        return features


class ProvFusionModel(nn.Module):
    """持有结构／属性两套 GMAE 和独立的两层因果 MLP。"""

    def __init__(self, config):
        """按完整属性、类型结构和边类型预测的顺序建立网络。"""
        super().__init__()
        model = config["model"]
        node_dim = 3 + config["edge_featurization"]["embed_nodes"]["emb_dim"]
        edge_dim = len(config["relation_vocabulary"]) + 1
        self.attribute = ProvFusionMAE(node_dim, edge_dim, model)
        self.structure = ProvFusionMAE(3, edge_dim, model)
        hidden = model["hidden_dim"]
        self.causal = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.Dropout(config["causal"]["dropout"]), nn.ReLU(), nn.Linear(hidden, edge_dim)
        )

    def edge_scores(self, graph, embedding):
        """去掉自环，对真实边计算不加权 BCE，并分别向两端聚合最大损失。"""
        src, dst = graph.edge_index
        nonself = src != dst
        src, dst = src[nonself], dst[nonself]
        logits = self.causal(torch.cat((embedding[src], embedding[dst]), dim=1))
        losses = F.binary_cross_entropy_with_logits(logits, graph.edge_attr[nonself], reduction="none").mean(-1)
        scores = embedding.new_full((len(embedding),), -torch.inf)
        scores.scatter_reduce_(0, src, losses, reduce="amax", include_self=True)
        scores.scatter_reduce_(0, dst, losses, reduce="amax", include_self=True)
        return torch.where(torch.isinf(scores), 0, scores)


class ProvFusionKNN:
    """以完整正常训练参照分块计算最近邻平方距离均值，不做 MAGIC 标准化。"""

    def __init__(self, reference, config, device):
        """一次性装载参照并中心化，沿用作者减均值以改善距离运算的数值精度。"""
        self.config = config
        self.reference = torch.as_tensor(reference, dtype=torch.float32, device=device)
        self.mean = self.reference.mean(0, keepdim=True)
        self.reference = self.reference - self.mean
        self.squared = self.reference.square().sum(1)
        self.k = min(config["neighbors"], len(self.reference))

    def score(self, embeddings):
        """分块维护精确 top-k，不构建完整查询与参照的距离矩阵。"""
        output = []
        for query in torch.as_tensor(embeddings, device=self.reference.device).split(self.config["query_batch_size"]):
            query = query - self.mean
            squared = query.square().sum(1, keepdim=True)
            nearest = query.new_full((len(query), self.k), torch.inf)
            for start in range(0, len(self.reference), self.config["reference_batch_size"]):
                stop = start + self.config["reference_batch_size"]
                distance = squared + self.squared[start:stop] - 2 * query @ self.reference[start:stop].T
                nearest = torch.topk(torch.cat((nearest, distance), dim=1), self.k, dim=1, largest=False).values
            output.append(nearest.clamp_min(0).mean(1).cpu().numpy())
        return np.concatenate(output)


class ProvFusionVoting:
    """冻结三路经验分布及七路门槛，保留发布代码的因果分数延拓和比较边界。"""

    def __init__(self, distributions, config, thresholds=None):
        """在校准或装载时一次性排序分布；推理不更新这些正常参照。"""
        self.distributions = [np.sort(values) for values in distributions]
        self.config = config
        self.thresholds = np.asarray(thresholds) if thresholds is not None else None
        self.causal_max = self.distributions[2][-1]

    def calibrate(self, scores):
        """对完整且逐节点窗口对齐的正常验证分数组合确定七路阈值。"""
        normalized = self.normalize(scores)
        dimensions = self.dimensions(normalized)
        self.thresholds = np.concatenate((np.full(3, self.config["single_view_threshold"]), dimensions[:, 3:].max(0)))
        return self

    def predict(self, scores):
        """计算三路分位、七路判定及原生票数，延拓仅用于多视图融合。"""
        normalized = self.normalize(scores)
        extended = normalized.copy()
        extended[:, 2] = np.where(normalized[:, 2] == 1, scores[:, 2] / self.causal_max, normalized[:, 2])
        dimensions = self.dimensions(extended)
        dimensions[:, :3] = normalized
        flags = dimensions >= self.thresholds
        flags[:, 5:] = dimensions[:, 5:] > self.thresholds[5:]
        votes = flags.sum(1)
        return votes, flags, normalized

    def normalize(self, scores):
        """使用右侧经验秩将三路原始分数映射到正常验证分位。"""
        return np.column_stack(
            [np.searchsorted(values, scores[:, index], side="right") / len(values) for index, values in enumerate(self.distributions)]
        )

    def dimensions(self, scores):
        """组合单视图及多视图分数；加权前按作者代码除以当前最大分数。"""
        top = np.sort(scores, axis=1)[:, -2:]
        fused = []
        for values in (top, scores):
            weights = np.exp(self.config["alpha"] * values / (values.max(1, keepdims=True) + 1e-8))
            fused.append((weights * values).sum(1) / weights.sum(1))
        return np.column_stack((scores, top.sum(1), fused[0], scores.sum(1), fused[1]))


def provfusion_scores(model, graph, structure_knn, attribute_knn):
    """训练校准和冻结推理共用三路原始评分，顺序为结构、属性、因果。"""
    structure = model.structure.embed(graph, graph.x[:, :3])
    attribute = model.attribute.embed(graph, graph.x)
    return np.column_stack(
        (structure_knn.score(structure), attribute_knn.score(graph.x), model.edge_scores(graph, attribute).cpu().numpy())
    )
