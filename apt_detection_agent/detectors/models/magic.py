"""MAGIC 原生边类型注意力、掩码自编码器与正常训练参照 kNN。

适配自 FDUDSDE/MAGIC，Copyright (c) 2023 Jimmyokok；MIT，见 licenses/MAGIC-MIT.txt。
用 PyTorch 张量表达官方 DGL 消息传递，参数顺序与实体模型公式保持一致。
"""

import random

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import negative_sampling


class MagicAttention(nn.Module):
    """将源、目标与边类型共同用于入边 softmax 和多头消息聚合。"""

    def __init__(
        self,
        input_dim,
        edge_dim,
        output_dim,
        heads,
        dropout,
        slope,
        residual,
        activation,
    ):
        """保留官方投影、注意力、残差及初始化顺序；实际未启用归一化层。"""
        super().__init__()
        self.heads, self.output_dim = heads, output_dim
        # 官方注册该投影但未在前向中使用，保留以对齐网络参数及初始化顺序。
        self.fc_node_embedding = nn.Linear(input_dim, output_dim * heads, bias=False)
        self.fc = nn.Linear(input_dim, output_dim * heads, bias=False)
        self.edge_fc = nn.Linear(edge_dim, output_dim * heads, bias=False)
        self.attn_h = nn.Parameter(torch.empty(1, heads, output_dim))
        self.attn_e = nn.Parameter(torch.empty(1, heads, output_dim))
        self.attn_t = nn.Parameter(torch.empty(1, heads, output_dim))
        self.feat_drop = nn.Dropout(dropout)
        self.attn_drop = nn.Dropout(0.0)
        self.leaky_relu = nn.LeakyReLU(slope)
        self.bias = nn.Parameter(torch.empty(1, heads, output_dim))
        self.res_fc = (
            nn.Linear(input_dim, heads * output_dim, bias=False)
            if residual and input_dim != heads * output_dim
            else nn.Identity()
            if residual
            else None
        )
        self.reset_parameters()
        self.activation = activation

    def forward(self, graph, features):
        """按目标节点对含边类型的注意力归一化，聚合源消息并应用残差和激活。"""
        source, target = graph.edge_index
        dropped = self.feat_drop(features)
        projected = self.fc(dropped).view(-1, self.heads, self.output_dim)
        edge = self.edge_fc(graph.edge_attr).view(-1, self.heads, self.output_dim)
        attention = self.leaky_relu(
            (projected[source] * self.attn_h).sum(-1)
            + (edge * self.attn_e).sum(-1)
            + (projected[target] * self.attn_t).sum(-1)
        )
        expanded = target[:, None].expand(-1, self.heads)
        maximum = attention.new_full((features.shape[0], self.heads), -torch.inf)
        maximum.scatter_reduce_(
            0, expanded, attention.detach(), reduce="amax", include_self=True
        )
        weights = (attention - maximum[target]).exp()
        denominator = weights.new_zeros((features.shape[0], self.heads))
        denominator.scatter_add_(0, expanded, weights)
        weights = self.attn_drop(weights / denominator[target])
        output = projected.new_zeros(projected.shape)
        output.index_add_(0, target, projected[source] * weights.unsqueeze(-1))
        output = output + self.bias
        if self.res_fc is not None:
            output = output + self.res_fc(dropped).view(-1, self.heads, self.output_dim)
        output = output.flatten(1)
        return self.activation(output) if self.activation is not None else output

    def reset_parameters(self):
        """按官方顺序使用 ReLU 增益的 Xavier 正态初始化。"""
        gain = nn.init.calculate_gain("relu")
        nn.init.xavier_normal_(self.edge_fc.weight, gain=gain)
        nn.init.xavier_normal_(self.fc.weight, gain=gain)
        for parameter in (self.attn_h, self.attn_e, self.attn_t):
            nn.init.xavier_normal_(parameter, gain=gain)
        nn.init.zeros_(self.bias)
        if isinstance(self.res_fc, nn.Linear):
            nn.init.xavier_normal_(self.res_fc.weight, gain=gain)


class MagicGAT(nn.Module):
    """堆叠官方编码器或单层重构解码器，并可返回各层表示。"""

    def __init__(self, node_dim, edge_dim, config, encoding):
        """建立三层多头编码器或单头线性输出解码器。"""
        super().__init__()
        self.gats = nn.ModuleList()
        hidden, heads = config["hidden_dim"], config["heads"]
        for layer in range(config["layers"] if encoding else 1):
            self.gats.append(
                MagicAttention(
                    (node_dim if encoding else hidden) if layer == 0 else hidden,
                    edge_dim,
                    hidden // heads if encoding else node_dim,
                    heads if encoding else 1,
                    config["feature_dropout"],
                    config["negative_slope"],
                    encoding,
                    nn.PReLU() if encoding else None,
                )
            )
        self.head = nn.Identity()

    def forward(self, graph, features, return_hidden=False):
        """顺序传播当前图，按需要返回末层或全部隐藏表示。"""
        hidden = []
        for layer in self.gats:
            features = layer(graph, features)
            hidden.append(features)
        return (self.head(features), hidden) if return_hidden else self.head(features)


class MagicModel(nn.Module):
    """联合重构掩码节点特征与采样边，推理只使用末层编码。"""

    def __init__(self, config):
        """按官方顺序建立边重构器、编码器、解码器和掩码参数。"""
        super().__init__()
        self.config = config["model"]
        hidden, layers = self.config["hidden_dim"], self.config["layers"]
        node_dim, edge_dim = (
            len(config["node_types"]),
            len(config["relation_vocabulary"]),
        )
        self.recon_loss = nn.BCELoss(reduction="mean")
        self.edge_recon_fc = nn.Sequential(
            nn.Linear(hidden * layers * 2, hidden),
            nn.LeakyReLU(self.config["negative_slope"]),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )
        self.edge_recon_fc.apply(_initialize_edge_decoder)
        self.encoder = MagicGAT(node_dim, edge_dim, self.config, encoding=True)
        self.decoder = MagicGAT(node_dim, edge_dim, self.config, encoding=False)
        self.enc_mask_token = nn.Parameter(torch.zeros(1, node_dim))
        self.encoder_to_decoder = nn.Linear(hidden * layers, hidden, bias=False)

    def forward(self, graph):
        """对当前窗口执行节点掩码、特征重构和正负边重构。"""
        mask_count = max(1, int(self.config["mask_rate"] * graph.num_nodes))
        masked = torch.randperm(graph.num_nodes, device=graph.x.device)[:mask_count]
        features = graph.x.clone()
        features[masked] = self.enc_mask_token
        _, hidden = self.encoder(graph, features, return_hidden=True)
        embedding = torch.cat(hidden, dim=1)
        decoded = self.decoder(graph, self.encoder_to_decoder(embedding))
        predicted = F.normalize(decoded[masked], p=2, dim=-1)
        original = F.normalize(graph.x[masked], p=2, dim=-1)
        loss = (
            (1 - (predicted * original).sum(dim=-1))
            .pow(self.config["sce_alpha"])
            .mean()
        )
        count = min(self.config["structural_samples"], graph.num_nodes, graph.num_edges)
        negatives = negative_sampling(
            graph.edge_index, num_nodes=graph.num_nodes, num_neg_samples=count
        )
        positives = random.sample(range(graph.num_edges), count)
        source = torch.cat((graph.edge_index[0, positives], negatives[0]))
        target = torch.cat((graph.edge_index[1, positives], negatives[1]))
        probability = self.edge_recon_fc(
            torch.cat((embedding[source], embedding[target]), dim=-1)
        ).squeeze(-1)
        labels = torch.cat(
            (
                probability.new_ones(len(positives)),
                probability.new_zeros(negatives.shape[1]),
            )
        )
        return loss + self.recon_loss(probability, labels)

    def embed(self, graph):
        """不掩码地编码当前窗口，返回官方实体检测使用的末层表示。"""
        return self.encoder(graph, graph.x)


class MagicKNN:
    """以正常训练嵌入标准化并拟合官方欧氏 kNN 分数。"""

    def __init__(self, config, threads):
        """绑定邻居数、正常均距采样上限与公共 CPU 线程配置。"""
        self.config, self.threads = config, threads

    def fit(self, embeddings):
        """只拟合正常训练统计，保留全部参照及包含自身的正常 kNN 均距。"""
        self.mean = embeddings.mean(axis=0)
        self.scale = embeddings.std(axis=0).clip(min=1e-6)
        self.reference = (embeddings - self.mean) / self.scale
        self._build_index()
        indices = list(range(len(self.reference)))
        random.shuffle(indices)
        count = min(self.config["mean_distance_samples"], len(indices))
        distances, _ = self.index.kneighbors(self.reference[indices[:count]])
        self.mean_distance = max(float(distances.mean()), 1e-9)
        return self

    def score(self, embeddings):
        """以冻结训练统计标准化查询，返回邻居均距相对正常均距的倍数。"""
        distances, _ = self.index.kneighbors((embeddings - self.mean) / self.scale)
        return distances.mean(axis=1) / self.mean_distance

    def save(self, path):
        """保存唯一训练参照和归一化统计，不保存测试分数缓存或不可读摘要。"""
        np.savez(
            path,
            reference=self.reference,
            mean=self.mean,
            scale=self.scale,
            mean_distance=self.mean_distance,
        )

    def load(self, path):
        """装载冻结训练参照并一次性重建搜索索引。"""
        with np.load(path) as arrays:
            self.reference = arrays["reference"]
            self.mean, self.scale = arrays["mean"], arrays["scale"]
            self.mean_distance = float(arrays["mean_distance"])
        self._build_index()
        return self

    def _build_index(self):
        """一次性建立完整训练参照索引，不截断或去重训练嵌入。"""
        self.index = NearestNeighbors(
            n_neighbors=min(self.config["neighbors"], len(self.reference)),
            n_jobs=self.threads,
        ).fit(self.reference)


def _initialize_edge_decoder(module):
    """按官方边重构器初始化线性层权重与零偏置。"""
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)
