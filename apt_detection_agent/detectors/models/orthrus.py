"""ORTHRUS 网络与时序邻居状态。

来源：ubc-provenance/orthrus e7f25dfee1ddd182a955b88f8a90a8cbd4a8e543，Apache-2.0。
保留网络、损失和邻居更新公式；显式导入，检查点只存权重和邻居张量。
"""

from pathlib import Path
from typing import Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.nn import TransformerConv

from apt_detection_agent.detectors.features.orthrus import custom_temporal_data_loader


class LastNeighborLoader:
    """保存每个节点最近的双向邻居和全局事件编号。"""

    def __init__(self, num_nodes: int, size: int, device=None):
        """分配邻居槽位和临时编号映射，并清空事件计数。"""
        self.size = size

        self.neighbors = torch.empty((num_nodes, size), dtype=torch.long, device=device)
        self.e_id = torch.empty((num_nodes, size), dtype=torch.long, device=device)
        self._assoc = torch.empty(num_nodes, dtype=torch.long, device=device)

        self.reset_state()

    def __call__(self, n_id: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """读取有效邻居并将返回子图重编号为连续节点索引。"""
        neighbors = self.neighbors[n_id]
        nodes = n_id.view(-1, 1).repeat(1, self.size)
        e_id = self.e_id[n_id]

        mask = e_id >= 0
        neighbors, nodes, e_id = neighbors[mask], nodes[mask], e_id[mask]

        n_id = torch.cat([n_id, neighbors]).unique()
        self._assoc[n_id] = torch.arange(n_id.size(0), device=n_id.device)
        neighbors, nodes = self._assoc[neighbors], self._assoc[nodes]

        return n_id, torch.stack([neighbors, nodes]), e_id

    def insert(self, src: Tensor, dst: Tensor):
        """合并新旧双向交互，按事件编号保留各节点最近的邻居。"""
        neighbors = torch.cat([src, dst], dim=0)
        nodes = torch.cat([dst, src], dim=0)
        e_id = torch.arange(
            self.cur_e_id, self.cur_e_id + src.size(0), device=src.device
        ).repeat(2)
        self.cur_e_id += src.numel()

        nodes, perm = nodes.sort()
        neighbors, e_id = neighbors[perm], e_id[perm]

        n_id = nodes.unique()
        self._assoc[n_id] = torch.arange(n_id.numel(), device=n_id.device)

        edge_counts = torch.bincount(self._assoc[nodes], minlength=n_id.numel())
        temp_size = edge_counts.max().item() if edge_counts.numel() > 0 else 1

        cum_edge_counts = torch.cat(
            [torch.tensor([0], device=nodes.device), edge_counts.cumsum(0)]
        )
        local_slots = (
            torch.arange(nodes.size(0), device=nodes.device)
            - cum_edge_counts[self._assoc[nodes]]
        )
        dense_id = local_slots + (self._assoc[nodes] * temp_size)

        dense_e_id = e_id.new_full((n_id.numel() * temp_size,), -1)
        dense_e_id[dense_id] = e_id
        dense_e_id = dense_e_id.view(-1, temp_size)

        dense_neighbors = e_id.new_full((n_id.numel() * temp_size,), -1)
        dense_neighbors[dense_id] = neighbors
        dense_neighbors = dense_neighbors.view(-1, temp_size)

        e_id = torch.cat([self.e_id[n_id, : self.size], dense_e_id], dim=-1)
        neighbors = torch.cat(
            [self.neighbors[n_id, : self.size], dense_neighbors], dim=-1
        )

        e_id, perm = e_id.topk(self.size, dim=-1)
        self.e_id[n_id] = e_id
        self.neighbors[n_id] = torch.gather(neighbors, 1, perm)

    def reset_state(self):
        """清空有效事件标记，重新开始邻居事件计数。"""
        self.cur_e_id = 0
        self.e_id.fill_(-1)


class GraphReindexer:
    """缓存已观察端点特征，并为当前计算图建立连续节点编号。"""

    def __init__(self, num_nodes, device):
        """记录节点容量和设备，延迟分配特征缓存。"""
        self.num_nodes = num_nodes
        self.device = device

        self.assoc = None
        self.x_src_cache = None
        self.x_dst_cache = None

    def node_features_reshape(self, edge_index, x_src, x_dst, max_num_node=None):
        """更新可见端点特征；写入前断开旧计算图，保留当前批次梯度。"""
        if self.x_src_cache is None:
            self.x_src_cache = torch.zeros(
                (self.num_nodes, x_src.shape[1]), device=self.device
            )
            self.x_dst_cache = torch.zeros(
                (self.num_nodes, x_src.shape[1]), device=self.device
            )

        max_num_node = max_num_node + 1 if max_num_node else edge_index.max() + 1

        self.x_src_cache = self.x_src_cache.detach()
        self.x_dst_cache = self.x_dst_cache.detach()

        self.x_src_cache[edge_index[0, :]] = x_src
        self.x_dst_cache[edge_index[1, :]] = x_dst
        x = (self.x_src_cache[:max_num_node, :], self.x_dst_cache[:max_num_node, :])

        return x

    def reindex_graph(self, data):
        """复制当前批次、保留原始边索引，并转换端点特征。"""
        data = data.clone()
        data.original_edge_index = data.edge_index
        (data.x_src, data.x_dst), data.edge_index = self._reindex_graph(
            data.edge_index, data.x_src, data.x_dst
        )
        return data

    def _reindex_graph(self, edge_index, x_src, x_dst):
        """构造连续节点编号及对应的源端和目标端特征矩阵。"""
        if self.assoc is None:
            self.assoc = torch.empty(
                (self.num_nodes,), dtype=torch.long, device=self.device
            )

        n_id = edge_index.unique()
        self.assoc[n_id] = torch.arange(n_id.size(0), device=edge_index.device)
        edge_index = self.assoc[edge_index]

        x = self.node_features_reshape(edge_index, x_src, x_dst)

        return x, edge_index


class GraphTransformer(nn.Module):
    """使用两层图注意力聚合当前可见邻居的端点特征。"""

    def __init__(
        self, in_dim, hid_dim, out_dim, edge_dim, dropout, activation, num_heads
    ):
        """按原方法层顺序建立注意力网络、激活和随机失活层。"""
        super(GraphTransformer, self).__init__()

        self.conv = TransformerConv(
            in_dim, hid_dim, heads=num_heads, dropout=dropout, edge_dim=edge_dim
        )
        self.conv2 = TransformerConv(
            hid_dim * num_heads,
            out_dim,
            heads=1,
            concat=False,
            dropout=dropout,
            edge_dim=edge_dim,
        )
        self.dropout = nn.Dropout(dropout)
        self.activation = activation

    def forward(self, x, edge_index, edge_feats=None, **kwargs):
        """执行两层邻居消息传递并返回节点表示。"""
        x = self.activation(self.conv(x, edge_index, edge_feats))
        x = self.dropout(x)
        x = self.conv2(x, edge_index, edge_feats)
        return x


class OrthrusEncoder(nn.Module):
    """组合时序邻居采样、端点投影和图注意力编码。"""

    def __init__(
        self,
        encoder,
        neighbor_loader,
        in_dim,
        temporal_dim,
        use_node_feats_in_gnn,
        graph_reindexer,
        edge_features,
        device,
        num_nodes,
        edge_dim,
    ):
        """绑定邻居状态与特征缓存，建立端点投影层。"""
        super(OrthrusEncoder, self).__init__()
        self.encoder = encoder
        self.neighbor_loader = neighbor_loader
        self.device = device
        self.assoc = torch.empty(num_nodes, dtype=torch.long, device=device)

        self.edge_features = edge_features

        self.use_node_feats_in_gnn = use_node_feats_in_gnn
        if self.use_node_feats_in_gnn:
            self.src_linear = nn.Linear(in_dim, temporal_dim)
            self.dst_linear = nn.Linear(in_dim, temporal_dim)

        self.graph_reindexer = graph_reindexer

    def forward(self, edge_index, t, msg, x, full_data, inference=False, **kwargs):
        """按可见事件更新邻居，读取历史特征并编码当前边端点。"""
        src, dst = edge_index
        x_src, x_dst = x
        batch_edge_index = edge_index.clone()

        n_id = torch.cat([src, dst]).unique()
        n_id, edge_index, e_id = self.neighbor_loader(n_id)
        self.assoc[n_id] = torch.arange(n_id.size(0), device=self.device)

        x_proj = None
        x_src, x_dst = self.graph_reindexer.node_features_reshape(
            batch_edge_index, x_src, x_dst, max_num_node=n_id.max()
        )
        x_proj = self.src_linear(x_src[n_id]) + self.dst_linear(x_dst[n_id])

        h = x_proj

        edge_feats = []
        if "edge_type" in self.edge_features:
            curr_msg = full_data.edge_type[e_id.cpu()].to(self.device)
            edge_feats.append(curr_msg)
        if "msg" in self.edge_features:
            curr_msg = full_data.msg[e_id.cpu()].to(self.device)
            edge_feats.append(curr_msg)
        edge_feats = torch.cat(edge_feats, dim=-1) if len(edge_feats) > 0 else None

        h = self.encoder(h, edge_index, edge_feats=edge_feats)

        h_src = h[self.assoc[src]]
        h_dst = h[self.assoc[dst]]

        self.neighbor_loader.insert(src, dst)

        return h_src, h_dst

    def reset_state(self):
        """重置邻居事件编号，供下一轮训练重新播放数据。"""
        self.neighbor_loader.reset_state()


class EdgeTypeDecoder(nn.Module):
    """根据边两端表示预测关系类型并计算交叉熵。"""

    def __init__(
        self, in_dim, num_edge_types, loss_fn, dropout, num_layers, activation
    ):
        """建立原方法的源端、目标端投影及关系分类网络。"""
        super(EdgeTypeDecoder, self).__init__()
        self.lin_src = nn.Linear(in_dim, in_dim * 2)
        self.lin_dst = nn.Linear(in_dim, in_dim * 2)

        if num_layers == 2:
            self.lin_seq = nn.Sequential(
                nn.Linear(in_dim * 4, in_dim * 2),
                nn.Dropout(dropout),
                activation,
                nn.Linear(in_dim * 2, num_edge_types),
            )
        elif num_layers == 3:
            self.lin_seq = nn.Sequential(
                nn.Linear(in_dim * 4, in_dim * 4),
                nn.Dropout(dropout),
                activation,
                nn.Linear(in_dim * 4, in_dim * 2),
                nn.Dropout(dropout),
                activation,
                nn.Linear(in_dim * 2, num_edge_types),
            )
        else:
            raise ValueError(f"Invalid number of layers, found {num_layers}")

        self.loss_fn = loss_fn

    def forward(self, h_src, h_dst, edge_type, inference, **kwargs):
        """计算训练平均损失或推理逐边损失。"""
        h = torch.cat([self.lin_src(h_src), self.lin_dst(h_dst)], dim=-1)
        h = self.lin_seq(h)

        edge_type_classes = edge_type.argmax(dim=1)
        loss = self.loss_fn(h, edge_type_classes, inference=inference)
        return loss


class Orthrus(nn.Module):
    """组织 ORTHRUS 编码、关系预测和原方法的邻居状态更新。"""

    def __init__(
        self,
        encoder: nn.Module,
        decoders: list[nn.Module],
        num_nodes: int,
        in_dim: int,
        out_dim: int,
        use_contrastive_learning: bool,
        device,
        graph_reindexer,
    ):
        """绑定编码器、关系解码器及节点索引缓存。"""
        super(Orthrus, self).__init__()

        self.encoder = encoder
        self.decoders = nn.ModuleList(decoders)
        self.use_contrastive_learning = use_contrastive_learning
        self.graph_reindexer = graph_reindexer

        self.last_h_storage, self.last_h_non_empty_nodes = None, None
        if self.use_contrastive_learning:
            self.last_h_storage = torch.empty((num_nodes, out_dim), device=device)
            self.last_h_non_empty_nodes = torch.tensor(
                [], dtype=torch.long, device=device
            )

    def forward(self, batch, full_data, inference=False):
        """读取当前批次的可见邻居并返回关系预测损失。"""
        train_mode = not inference
        x = (batch.x_src, batch.x_dst)
        edge_index = batch.edge_index

        with torch.set_grad_enabled(train_mode):
            h = self.encoder(
                edge_index=edge_index,
                t=batch.t,
                x=x,
                msg=batch.msg,
                edge_feats=batch.edge_feats if hasattr(batch, "edge_feats") else None,
                full_data=full_data,
                inference=inference,
                edge_types=batch.edge_type,
            )

            h_src, h_dst = (
                (h[edge_index[0]], h[edge_index[1]])
                if isinstance(h, torch.Tensor)
                else h
            )

            if x[0].shape[0] != edge_index.shape[1]:
                x = (batch.x_src[edge_index[0]], batch.x_dst[edge_index[1]])

            if self.use_contrastive_learning:
                involved_nodes = edge_index.flatten()
                self.last_h_storage[involved_nodes] = torch.cat([h_src, h_dst]).detach()
                self.last_h_non_empty_nodes = torch.cat(
                    [involved_nodes, self.last_h_non_empty_nodes]
                ).unique()

            loss_or_scores = (
                torch.zeros(1)
                if train_mode
                else torch.zeros(edge_index.shape[1], dtype=torch.float)
            ).to(h_src.device)

            for decoder in self.decoders:
                loss = decoder(
                    h_src=h_src,
                    h_dst=h_dst,
                    x=x,
                    edge_index=edge_index,
                    edge_type=batch.edge_type,
                    inference=inference,
                    last_h_storage=self.last_h_storage,
                    last_h_non_empty_nodes=self.last_h_non_empty_nodes,
                )
                if loss.numel() != loss_or_scores.numel():
                    raise TypeError(
                        f"Shapes of loss/score do not match ({loss.numel()} vs {loss_or_scores.numel()})"
                    )
                loss_or_scores = loss_or_scores + loss

            return loss_or_scores


def build_model(data_sample, device, cfg, max_node_num):
    """从样例特征推导维度，依次装配索引缓存、编码器和解码器。"""
    msg_dim, edge_dim, in_dim = get_dimensions_from_data_sample(data_sample)

    graph_reindexer = GraphReindexer(
        num_nodes=max_node_num,
        device=device,
    )

    encoder = encoder_factory(
        cfg,
        msg_dim=msg_dim,
        in_dim=in_dim,
        edge_dim=edge_dim,
        graph_reindexer=graph_reindexer,
        device=device,
        max_node_num=max_node_num,
    )
    decoder = decoder_factory(
        cfg, in_dim=in_dim, device=device, max_node_num=max_node_num
    )
    model = model_factory(
        encoder,
        decoder,
        cfg,
        in_dim=in_dim,
        graph_reindexer=graph_reindexer,
        device=device,
        max_node_num=max_node_num,
    )

    return model


def model_factory(
    encoder, decoders, cfg, in_dim, graph_reindexer, device, max_node_num
):
    """将已构造组件装配为 ORTHRUS 并迁移到目标设备。"""
    return Orthrus(
        encoder=encoder,
        decoders=decoders,
        num_nodes=max_node_num,
        device=device,
        in_dim=in_dim,
        out_dim=cfg.detection.gnn_training.node_out_dim,
        use_contrastive_learning="predict_edge_contrastive"
        in cfg.detection.gnn_training.decoder.used_methods,
        graph_reindexer=graph_reindexer,
    ).to(device)


def encoder_factory(
    cfg, msg_dim, in_dim, edge_dim, graph_reindexer, device, max_node_num
):
    """按原参数建立图注意力、邻居缓存和时序编码器。"""
    node_hid_dim = cfg.detection.gnn_training.node_hid_dim
    node_out_dim = cfg.detection.gnn_training.node_out_dim
    temporal_dim = cfg.detection.gnn_training.encoder.temporal_dim

    edge_dim = 0
    edge_features = list(
        map(
            lambda x: x.strip(),
            cfg.detection.gnn_training.encoder.edge_features.split(","),
        )
    )
    for edge_feat in edge_features:
        if edge_feat == "edge_type":
            edge_dim += cfg.dataset.num_edge_types
        elif edge_feat == "msg":
            edge_dim += msg_dim
        elif edge_feat == "none":
            pass
        else:
            raise ValueError(f"Invalid edge feature {edge_feat}")

    original_in_dim = in_dim
    in_dim = temporal_dim

    encoder = GraphTransformer(
        in_dim=in_dim,
        hid_dim=node_hid_dim,
        out_dim=node_out_dim,
        edge_dim=edge_dim or None,
        activation=activation_fn_factory(
            cfg.detection.gnn_training.encoder.graph_attention.activation
        ),
        dropout=cfg.detection.gnn_training.encoder.graph_attention.dropout,
        num_heads=cfg.detection.gnn_training.encoder.graph_attention.num_heads,
    )
    neighbor_size = cfg.detection.gnn_training.encoder.neighbor_size
    use_node_feats_in_gnn = cfg.detection.gnn_training.encoder.use_node_feats_in_gnn

    neighbor_loader = LastNeighborLoader(
        max_node_num, size=neighbor_size, device=device
    )

    encoder = OrthrusEncoder(
        encoder=encoder,
        neighbor_loader=neighbor_loader,
        in_dim=original_in_dim,
        temporal_dim=temporal_dim,
        use_node_feats_in_gnn=use_node_feats_in_gnn,
        graph_reindexer=graph_reindexer,
        edge_features=edge_features,
        device=device,
        num_nodes=max_node_num,
        edge_dim=edge_dim,
    )

    return encoder


def decoder_factory(cfg, in_dim, device, max_node_num):
    """按配置建立关系预测解码器及交叉熵目标。"""
    node_out_dim = cfg.detection.gnn_training.node_out_dim

    decoders = []
    for method in map(
        lambda x: x.strip(), cfg.detection.gnn_training.decoder.used_methods.split(",")
    ):
        if method == "predict_edge_type":

            def cross_entropy(x, y, inference=False, **kwargs):
                """训练时对边损失取均值，推理时保留每条边的损失。"""
                reduction = "none" if inference else "mean"
                return F.cross_entropy(x, y, reduction=reduction)

            loss_fn = cross_entropy
            activation = activation_fn_factory(
                cfg.detection.gnn_training.decoder.predict_edge_type.custom.activation
            )

            decoder = EdgeTypeDecoder(
                in_dim=node_out_dim,
                num_edge_types=cfg.dataset.num_edge_types,
                loss_fn=loss_fn,
                dropout=cfg.detection.gnn_training.decoder.predict_edge_type.custom.dropout,
                num_layers=cfg.detection.gnn_training.decoder.predict_edge_type.custom.num_layers,
                activation=activation,
            )
            decoders.append(decoder)

        else:
            raise ValueError(f"Invalid decoder {method}")

    return decoders


def batch_loader_factory(cfg, data, graph_reindexer):
    """按方法配置的批大小顺序切分当前窗口。"""
    return custom_temporal_data_loader(
        data, batch_size=cfg.detection.gnn_training.encoder.batch_size
    )


def activation_fn_factory(activation: str):
    """将明确配置的激活名称解析为 PyTorch 层。"""
    if activation == "sigmoid":
        return nn.Sigmoid()
    if activation == "relu":
        return nn.ReLU()
    if activation == "tanh":
        return nn.Tanh()
    if activation == "none":
        return nn.Identity()
    raise ValueError(f"Invalid activation function {activation}")


def optimizer_factory(cfg, parameters):
    """按方法配置创建 Adam 优化器。"""
    lr = cfg.detection.gnn_training.lr
    weight_decay = cfg.detection.gnn_training.weight_decay

    return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)


def get_dimensions_from_data_sample(data):
    """从样例张量获取消息、边和节点特征维度。"""
    msg_dim = data.msg.shape[1]
    edge_dim = data.edge_feats.shape[1] if hasattr(data, "edge_feats") else None
    in_dim = data.x_src.shape[1]

    return msg_dim, edge_dim, in_dim


def save_model(model, path):
    """保存冻结权重和训练末尾的邻居状态。"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "state_dict.pkl")
    loader = model.encoder.neighbor_loader
    torch.save(
        {name: getattr(loader, name) for name in ("neighbors", "e_id", "cur_e_id")},
        path / "neighbors.pt",
    )


def load_model(model, path):
    """恢复权重与邻居事件槽位，供正常验证预热和在线推理。"""
    path = Path(path)
    model.load_state_dict(
        torch.load(
            path / "state_dict.pkl",
            weights_only=True,
            map_location=model.encoder.device,
        )
    )
    state = torch.load(
        path / "neighbors.pt", weights_only=True, map_location=model.encoder.device
    )
    for name, value in state.items():
        setattr(model.encoder.neighbor_loader, name, value)
    return model
