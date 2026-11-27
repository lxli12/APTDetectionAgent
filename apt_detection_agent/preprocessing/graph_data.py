"""定义时序图张量、节点重索引和增量邻居状态，供检测器特征与窗口评分共用。"""

from __future__ import annotations

import copy
from functools import cached_property

from torch import Tensor
import torch
import torch.nn.functional as F
from torch_geometric.data import TemporalData
from torch_geometric.data.data import size_repr
from torch_geometric.data.temporal import prepare_idx
from torch_scatter import scatter

from apt_detection_agent.preprocessing import events
from apt_detection_agent.utils.runtime import log, log_tqdm


class CollatableTemporalData(TemporalData):
    """扩展时序图的索引与拼接规则，同时保留原始节点和边标识。"""

    def __init__(
        self,
        src=None,
        dst=None,
        t=None,
        msg=None,
        **kwargs,
    ):
        """创建时序图属性，初始关闭邻居扩展模式。"""
        super().__init__(src=src, dst=dst, t=t, msg=msg, **kwargs)
        self.tgn_mode = False

    def __inc__(self, key: str, value, *args, **kwargs):
        """指定拼接时各索引的偏移，原始边标识保持不变。"""
        if key == "original_edge_index":
            return 0
        if "edge_index" in key or key in ["src", "dst", "reindexed_original_n_id_tgn"]:
            if self.tgn_mode:
                return torch.unique(self.n_id_tgn).numel()
            return self.num_nodes
        return 0

    def __cat_dim__(self, key: str, value, *args, **kwargs):
        """边索引沿列拼接，其余属性沿行拼接。"""
        return 1 if "edge_index" in key else 0

    def __repr__(self) -> str:
        """显示已存储属性与边索引的张量形状。"""
        cls = self.__class__.__name__
        info = ", ".join([size_repr(k, v) for k, v in self._store.items()])
        info += ", " + size_repr("edge_index", self.edge_index)
        return f"{cls}({info})"

    def index_select(self, idx):
        """同时裁剪事件行和二维边索引列。"""
        idx = prepare_idx(idx)
        data = copy.copy(self)
        for key, value in data._store.items():
            if not isinstance(value, torch.Tensor):
                continue
            if value.ndim == 2 and value.size(1) == self.num_events and "index" in key:
                # 两条边时索引矩阵也是两行，必须先按列裁剪，不能误判为事件属性。
                data[key] = value[:, idx]
            elif value.ndim > 0 and value.size(0) == self.num_events:
                data[key] = value[idx]
        return data

    @property
    def num_nodes(self):
        """按原始节点标识或当前边索引统计节点数。"""
        if "original_n_id" in self:
            return self.original_n_id.numel()
        return self.edge_index.unique().numel()

    @cached_property
    def node_type_argmax(self):
        """缓存节点独热类型对应的类别索引。"""
        return self.node_type.max(dim=1).indices

    @cached_property
    def node_type_src_argmax(self):
        """缓存源节点独热类型对应的类别索引。"""
        return self.node_type_src.max(dim=1).indices

    @cached_property
    def edge_type_argmax(self):
        """缓存边独热类型对应的类别索引。"""
        return self.edge_type.max(dim=1).indices

    @cached_property
    def node_type_dst_argmax(self):
        """缓存目标节点独热类型对应的类别索引。"""
        return self.node_type_dst.max(dim=1).indices


class _Cache:
    """保存可复用的节点特征聚合张量。"""

    def __init__(self, shape, device):
        """按形状和设备分配零值缓存。"""
        self._cache = torch.zeros(shape, device=device)

    @property
    def cache(self):
        """返回当前聚合张量。"""
        return self._cache

    def detach(self):
        """切断上一批次计算图，避免跨批次保留梯度历史。"""
        self._cache = self._cache.detach()

    def to(self, device):
        """将缓存迁移至目标设备。"""
        self._cache = self._cache.to(device)
        return self


class GraphReindexer:
    """将原始节点编号映射为批内连续编号，并聚合端点特征。"""

    def __init__(self, device, num_nodes=None, fix_buggy_graph_reindexer=True):
        """记录节点容量、设备及原方法的特征聚合口径。"""
        self.num_nodes = num_nodes
        self.device = device
        self.fix_buggy_graph_reindexer = fix_buggy_graph_reindexer

        self.assoc = None
        self.cache = {}
        self.is_warning = False

    def reindex_graph(self, data, x_is_tuple=False, use_tgn=False):
        """重编号当前图并生成节点特征，同时保留原始节点和边索引。"""
        data.original_edge_index = data.edge_index
        x, edge_index, n_id = self._reindex_graph(
            data.edge_index, data.x_src, data.x_dst, x_is_tuple=x_is_tuple
        )
        data.original_n_id = n_id
        data.x = x

        if not use_tgn:
            data.src, data.dst = edge_index[0], edge_index[1]

        data.node_type, *_ = self._reindex_graph(
            data.edge_index, data.node_type_src, data.node_type_dst, x_is_tuple=False
        )

        return data

    def to(self, device):
        """迁移编号映射和特征缓存到目标设备。"""
        self.device = device
        if self.assoc is not None:
            self.assoc = self.assoc.to(device)

        for k, v in self.cache.items():
            self.cache[k] = v.to(device)
        return self

    def _reindex_graph(
        self, edge_index, x_src=None, x_dst=None, x_is_tuple=False, max_num_node=None
    ):
        """建立原始编号到连续编号的映射，再按需聚合端点特征。"""
        if self.num_nodes is None:
            raise ValueError("Graph reindexing requires `num_nodes`.")

        if self.assoc is None:
            self.assoc = torch.empty(
                (self.num_nodes,), dtype=torch.long, device=self.device
            )

        n_id = edge_index.unique()
        self.assoc[n_id] = torch.arange(n_id.size(0), device=self.assoc.device)
        edge_index = self.assoc[edge_index]

        if None not in [x_src, x_dst]:
            x = self.node_features_reshape(
                edge_index,
                x_src,
                x_dst,
                x_is_tuple=x_is_tuple,
                max_num_node=max_num_node,
            )
        else:
            x = None

        return x, edge_index, n_id

    def node_features_reshape(
        self, edge_index, x_src, x_dst, max_num_node=None, x_is_tuple=False
    ):
        """将边端点特征聚合为节点矩阵，保留配置指定的聚合顺序。"""
        if edge_index.min() != 0 and not self.is_warning:
            print(
                "Warning: reshaping features with non-reindexed edge index leads to large cache stored in GPU memory."
            )
            self.is_warning = True

        max_num_node = max_num_node + 1 if max_num_node else edge_index.max() + 1
        feature_dim = x_src.size(1)

        if (
            feature_dim not in self.cache
            or self.cache[feature_dim].cache.shape[0] <= max_num_node
        ):
            self.cache[feature_dim] = _Cache((max_num_node, feature_dim), self.device)
        # 写入新特征前断开旧计算图，保留当前批次的梯度。
        self.cache[feature_dim].detach()

        output = self.cache[feature_dim].cache
        output.detach()
        output.zero_()

        if x_is_tuple:
            scatter(x_src, edge_index[0], out=output, dim=0, reduce="mean")
            x_src_result = output.clone()
            output.zero_()

            scatter(x_dst, edge_index[1], out=output, dim=0, reduce="mean")
            x_dst_result = output.clone()
            return (x_src_result[:max_num_node], x_dst_result[:max_num_node])
        else:
            if self.fix_buggy_graph_reindexer:
                output = output.clone()
                scatter(
                    torch.cat([x_src, x_dst]),
                    torch.cat([edge_index[0], edge_index[1]]),
                    out=output,
                    dim=0,
                    reduce="mean",
                )
            else:
                scatter(x_src, edge_index[0], out=output, dim=0, reduce="mean")
                scatter(x_dst, edge_index[1], out=output, dim=0, reduce="mean")

            return output[:max_num_node]


class LastNeighborLoader:
    """为每个节点保存最近发生的固定数量邻居事件。"""

    def __init__(self, num_nodes: int, size: int, directed=False, device=None):
        """分配邻居、事件编号和局部索引映射。"""
        self.size = size
        self.directed = directed

        self.neighbors = torch.empty((num_nodes, size), dtype=torch.long, device=device)
        self.e_id = torch.empty((num_nodes, size), dtype=torch.long, device=device)
        self._assoc = torch.empty(num_nodes, dtype=torch.long, device=device)

        self.reset_state()

    def to(self, device):
        """迁移邻居状态和索引缓存到目标设备。"""
        self.neighbors = self.neighbors.to(device)
        self.e_id = self.e_id.to(device)
        self._assoc = self._assoc.to(device)
        return self

    def __call__(self, n_id: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """过滤无效邻居并返回局部节点、边索引和原始事件编号。"""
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
        """合并新旧邻居，按事件编号保留每个节点最近的记录。"""
        if self.directed:
            nodes = dst
            neighbors = src
            e_id = torch.arange(
                self.cur_e_id, self.cur_e_id + src.size(0), device=src.device
            )
        else:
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
        """清空邻居有效标记并重置事件编号。"""
        self.cur_e_id = 0
        self.e_id.fill_(-1)


def extract_msg_from_data(
    data_set: list[CollatableTemporalData], cfg
) -> list[CollatableTemporalData]:
    """拆分边消息中的节点类型、词向量和关系，构造模型所选特征。"""
    emb_dim = cfg.featurization.emb_dim
    only_type = cfg.featurization.used_method.strip() == "only_type"
    only_ones = cfg.featurization.used_method.strip() == "only_ones"
    if only_type or only_ones or emb_dim is None:
        emb_dim = 0
    node_type_dim = cfg.dataset.num_node_types
    edge_type_dim = cfg.dataset.num_edge_types
    selected_node_feats = cfg.batching.node_features

    msg_len = data_set[0].msg.shape[1]
    expected_msg_len = (emb_dim * 2) + (node_type_dim * 2) + edge_type_dim
    if msg_len != expected_msg_len:
        raise ValueError(
            f"The msg has an invalid shape, found {msg_len} instead of {expected_msg_len} (Is your num_edge_types correct?)"
        )

    field_to_size = {
        "src_type": node_type_dim,
        "src_emb": emb_dim,
        "edge_type": edge_type_dim,
        "dst_type": node_type_dim,
        "dst_emb": emb_dim,
    }

    if "edges_distribution" in selected_node_feats:
        max_num_nodes = (
            max([torch.cat([g.src, g.dst]).max().item() for g in data_set]) + 1
        )
        x_distrib = torch.zeros(max_num_nodes, edge_type_dim * 2, dtype=torch.float)

    if only_type:
        selected_node_feats = ["node_type"]
    elif only_ones:
        selected_node_feats = ["only_ones"]
    else:
        selected_node_feats = list(
            map(lambda x: x.strip(), selected_node_feats.replace("-", ",").split(","))
        )

    edge_features = list(
        map(lambda x: x.strip(), cfg.batching.edge_features.split(","))
    )
    possible_triplets = (
        get_possible_triplets(cfg) if "edge_type_triplet" in edge_features else None
    )

    for g in data_set:
        fields = {}
        idx = 0
        for field, size in field_to_size.items():
            fields[field] = g.msg[:, idx : idx + size]
            idx += size

        x_src, x_dst = [], []
        for feat in selected_node_feats:
            if feat == "node_emb":
                x_src.append(fields["src_emb"])
                x_dst.append(fields["dst_emb"])

            elif feat == "node_type":
                x_src.append(fields["src_type"])
                x_dst.append(fields["dst_type"])

            elif feat == "edges_distribution":
                x_distrib.scatter_add_(
                    0, g.src.unsqueeze(1).expand(-1, edge_type_dim), fields["edge_type"]
                )
                x_distrib[:, edge_type_dim:].scatter_add_(
                    0, g.dst.unsqueeze(1).expand(-1, edge_type_dim), fields["edge_type"]
                )

                x_distrib = x_distrib / (x_distrib.max() + 1e-12)

                x_src.append(x_distrib[g.src])
                x_dst.append(x_distrib[g.dst])

                x_distrib.fill_(0)

            elif feat == "only_ones":
                x_src.append(fields["src_type"].clone().fill_(1))
                x_dst.append(fields["dst_type"].clone().fill_(1))

            else:
                raise ValueError(f"Node feature {feat} is invalid.")

        x_src = torch.cat(x_src, dim=-1)
        x_dst = torch.cat(x_dst, dim=-1)

        if "predict_edge_type" in cfg.training.decoder.used_methods:
            msg = torch.cat([x_src, x_dst], dim=-1)
        else:
            msg = torch.cat([x_src, x_dst, fields["edge_type"]], dim=-1)

        num_edge_types = get_num_edge_type(cfg)
        edge_feats = build_edge_feats(
            fields, msg, edge_features, possible_triplets, num_edge_types
        )

        edge_type = (
            get_triplet_edge_types(
                fields["src_type"],
                fields["dst_type"],
                fields["edge_type"],
                possible_triplets,
                num_edge_types,
            )
            if "edge_type_triplet" in edge_features
            else fields["edge_type"]
        )

        g.x_src = x_src
        g.x_dst = x_dst
        g.edge_feats = edge_feats
        g.edge_type = edge_type
        g.node_type_src = fields["src_type"]
        g.node_type_dst = fields["dst_type"]

        if (
            "tgn" in cfg.training.encoder.used_methods
            and cfg.training.encoder.tgn.use_memory
        ):
            g.msg = msg

    return data_set


def run_reindexing_preprocessing(datasets, graph_reindexer, device, cfg):
    """按方法配置将各批次的边级端点特征转换为节点级特征。"""
    use_unique_edge_types = (
        "unique_edge_types" in cfg.batching.global_batching.used_method
    )
    if not use_unique_edge_types:
        log_dataset_stats(datasets)

        use_tgn = "tgn" in cfg.training.encoder.used_methods
        reindex_graphs(
            datasets,
            graph_reindexer,
            device,
            use_tgn,
            x_is_tuple=cfg.training.encoder.x_is_tuple,
        )

    return datasets


def compute_tgn_graphs(
    datasets,
    full_data,
    graph_reindexer,
    device,
    max_node,
    tgn_loader_cfg,
    node_feat_dim,
    node_type_dim,
    state=None,
):
    """顺序更新邻居与特征缓存，构造当前批次可用的时序邻居图。"""
    tgn_neighbor_n_hop = tgn_loader_cfg.tgn_neighbor_n_hop
    fix_tgn_neighbor_loader = tgn_loader_cfg.fix_tgn_neighbor_loader
    fix_buggy_orthrus_TGN = tgn_loader_cfg.fix_buggy_orthrus_TGN
    insert_neighbors_before = tgn_loader_cfg.insert_neighbors_before
    neighbor_size = tgn_loader_cfg.tgn_neighbor_size
    directed = tgn_loader_cfg.directed

    if state is None:
        state = {}
    if not state:
        state.update(
            neighbor_loader=LastNeighborLoader(
                max_node, size=neighbor_size, directed=directed, device=device
            ),
            node_feat_cache=torch.zeros((max_node, node_feat_dim), device=device),
            node_type_cache=torch.zeros((max_node, node_type_dim), device=device),
            assoc=torch.empty(max_node, dtype=torch.long, device=device),
        )
    neighbor_loader = state["neighbor_loader"]
    node_feat_cache = state["node_feat_cache"]
    node_type_cache = state["node_type_cache"]
    assoc = state["assoc"]

    for dataset in datasets:
        for data_list in dataset:
            for batch in log_tqdm(data_list, desc="Computing TGN last neighbor graphs"):
                batch = batch.to(device)
                batch_edge_index = batch.edge_index.clone()
                src, dst = batch_edge_index

                if insert_neighbors_before:
                    neighbor_loader.insert(src, dst)

                n_id = batch_edge_index.unique()
                for _ in range(tgn_neighbor_n_hop):
                    n_id, edge_index, e_id = neighbor_loader(n_id)

                if fix_tgn_neighbor_loader:
                    real_src = full_data.src[e_id.cpu()].to(device)
                    real_dst = full_data.dst[e_id.cpu()].to(device)

                    loader_src = n_id[edge_index[0]]
                    loader_dst = n_id[edge_index[1]]

                    match_dir1 = real_src.eq(loader_src) & real_dst.eq(loader_dst)
                    match_dir2 = real_src.eq(loader_dst) & real_dst.eq(loader_src)

                    valid_edges = match_dir1 | match_dir2
                    edge_index = edge_index[:, valid_edges]
                    e_id = e_id[valid_edges]

                num_nodes = n_id.size(0)
                assoc[n_id] = torch.arange(num_nodes, device=device)
                node_feat_cache[torch.cat([src, dst])] = torch.cat(
                    [batch.x_src, batch.x_dst]
                )
                node_type_cache[torch.cat([src, dst])] = torch.cat(
                    [batch.node_type_src, batch.node_type_dst]
                )

                if fix_buggy_orthrus_TGN:
                    x_src = torch.zeros((num_nodes, node_feat_dim), device=device)
                    x_dst = x_src.clone()
                    src_id, dst_id = edge_index[0].unique(), edge_index[1].unique()
                    x_src[src_id] = node_feat_cache[n_id[src_id]]
                    x_dst[dst_id] = node_feat_cache[n_id[dst_id]]
                    new_x = node_feat_cache[n_id]
                    batch.x_from_tgn = x_src
                    batch.x_to_tgn = x_dst
                    batch.x_tgn = new_x

                else:
                    (x_src, x_dst), *_ = graph_reindexer._reindex_graph(
                        batch_edge_index,
                        batch.x_src,
                        batch.x_dst,
                        max_num_node=num_nodes,
                        x_is_tuple=True,
                    )
                    batch.x_from_tgn = x_src
                    batch.x_to_tgn = x_dst
                    batch.x_tgn = x_src

                batch.tgn_mode = True
                batch.original_edge_index = batch_edge_index
                batch.original_n_id = batch_edge_index.unique()
                batch.reindexed_original_n_id_tgn = assoc[batch.original_n_id]
                batch.n_id_tgn = n_id
                batch.edge_index_tgn = edge_index
                batch.reindexed_edge_index_tgn = assoc[batch.edge_index]
                batch.msg_tgn = full_data.msg[e_id.cpu()]
                batch.t_tgn = full_data.t[e_id.cpu()]
                batch.node_type_tgn = node_type_cache[n_id]
                batch.edge_type_tgn = full_data.edge_type[e_id.cpu()]

                batch = batch.to("cpu")

                if not insert_neighbors_before:
                    neighbor_loader.insert(src, dst)

    return datasets


def get_node_map(from_zero=False):
    """返回原方法的双向节点类型编号。"""
    if from_zero:
        return decrement_dict(events.ntype2id)
    return events.ntype2id


def get_rel2id(cfg, from_zero=False):
    """按分区类别选择原方法关系编号，可转换为从零开始的类别索引。"""
    dataset_name = cfg.dataset.name.lower()

    if dataset_name.startswith("optc_"):
        return decrement_dict(events.rel2id_optc) if from_zero else events.rel2id_optc
    else:
        return (
            decrement_dict(events.rel2id_darpa_tc)
            if from_zero
            else events.rel2id_darpa_tc
        )


def get_num_edge_type(cfg):
    """返回普通关系或节点类型三元组对应的类别总数。"""
    if "edge_type_triplet" in cfg.batching.edge_features:
        return sum(len(events) for events in get_possible_events(cfg).values())
    return cfg.dataset.num_edge_types


def get_possible_events(cfg):
    """按数据集类别取得节点类型对允许的关系编码。"""
    if cfg.dataset.name.lower().startswith("optc_"):
        return events.possible_events_optc
    return events.possible_events_darpa_tc


def decrement_dict(d):
    """将双向类型字典中的整数编号统一改为从零开始。"""
    return {
        k - 1 if isinstance(k, int) else k: v - 1 if isinstance(v, int) else v
        for k, v in d.items()
    }


def get_possible_triplets(cfg):
    """按固定词表枚举源类型、目标类型和关系的合法三元组。"""
    entity_map = get_node_map(from_zero=True)
    event_map = get_rel2id(cfg, from_zero=True)

    possible_triplets = [
        [entity_map[src_type], entity_map[dst_type], event_map[event]]
        for (src_type, dst_type), events in get_possible_events(cfg).items()
        for event in events
    ]
    return torch.tensor(possible_triplets, dtype=torch.long)


def get_triplet_edge_types(
    src_type, dst_type, edge_type, possible_triplets, num_edge_types
):
    """将节点类型与关系组合映射为三元组独热编码。"""
    triplets = torch.stack(
        (
            src_type.max(dim=1).indices,
            dst_type.max(dim=1).indices,
            edge_type.max(dim=1).indices,
        ),
        dim=1,
    )
    matches = (triplets.unsqueeze(1) == possible_triplets.unsqueeze(0)).all(dim=2)
    return F.one_hot(matches.long().argmax(dim=1), num_classes=num_edge_types).to(
        torch.float
    )


def build_edge_feats(fields, msg, edge_features, possible_triplets, num_edge_types):
    """按方法配置组合关系、三元组或完整消息作为边特征。"""
    edge_feats = []
    if "edge_type" in edge_features:
        edge_feats.append(fields["edge_type"])
    if "edge_type_triplet" in edge_features:
        triplets = get_triplet_edge_types(
            fields["src_type"],
            fields["dst_type"],
            fields["edge_type"],
            possible_triplets,
            num_edge_types,
        )
        edge_feats.append(triplets)
    if "msg" in edge_features:
        edge_feats.append(msg)
    edge_feats = torch.cat(edge_feats, dim=-1) if len(edge_feats) > 0 else None
    return edge_feats


def reindex_graphs(datasets, graph_reindexer, device, use_tgn, x_is_tuple=False):
    """逐批重编号并在处理后将图移回 CPU。"""
    for dataset in datasets:
        for data_list in dataset:
            for batch in log_tqdm(data_list, desc="Reindexing graphs"):
                batch.to(device)
                graph_reindexer.reindex_graph(
                    batch, use_tgn=use_tgn, x_is_tuple=x_is_tuple
                )
                batch.to("cpu")


def log_dataset_stats(datasets):
    """分别汇总各划分图的节点数和边数。"""

    def log_helper(label, dataset):
        """输出一组图的规模分布。"""
        edges = torch.tensor([d.src.shape[0] for d in dataset])
        nodes = torch.tensor([torch.unique(d.edge_index).shape[0] for d in dataset])

        log(f"{label} num graphs: {len(dataset)}")
        log(
            f"{label} edges | mean: {int(torch.mean(edges, dtype=torch.float))} | min: {int(torch.min(edges))} | max: {int(torch.max(edges))}"
        )
        log(
            f"{label} nodes | mean: {int(torch.mean(nodes, dtype=torch.float))} | min: {int(torch.min(nodes))} | max: {int(torch.max(nodes))}"
        )
        log("")

    train_data, val_data, test_data = datasets
    log("")
    log("Dataset statistics")
    for train_graphs, val_graphs in zip(train_data, val_data):
        for label, dataset in [("Train", train_graphs), ("Val", val_graphs)]:
            log_helper(label, dataset)

    for test_graphs in test_data:
        for label, dataset in [("Test", test_graphs)]:
            log_helper(label, dataset)
