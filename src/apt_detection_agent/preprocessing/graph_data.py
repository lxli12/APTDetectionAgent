"""定义 VELOX 时序图张量、节点重索引及检测器关系编号。"""

from __future__ import annotations

import copy
from functools import cached_property

import torch
from torch_geometric.data import TemporalData
from torch_geometric.data.data import size_repr
from torch_geometric.data.temporal import prepare_idx
from torch_scatter import scatter

from apt_detection_agent.preprocessing import events
from apt_detection_agent.utils.runtime import log


class CollatableTemporalData(TemporalData):
    """扩展时序图的索引与拼接规则，同时保留原始节点和边标识。"""

    def __init__(self, src=None, dst=None, t=None, msg=None, **kwargs):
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
        x, edge_index, n_id = self._reindex_graph(data.edge_index, data.x_src, data.x_dst, x_is_tuple=x_is_tuple)
        data.original_n_id = n_id
        data.x = x

        if not use_tgn:
            data.src, data.dst = edge_index[0], edge_index[1]

        data.node_type, *_ = self._reindex_graph(data.edge_index, data.node_type_src, data.node_type_dst, x_is_tuple=False)

        return data

    def to(self, device):
        """迁移编号映射和特征缓存到目标设备。"""
        self.device = device
        if self.assoc is not None:
            self.assoc = self.assoc.to(device)

        for k, v in self.cache.items():
            self.cache[k] = v.to(device)
        return self

    def node_features_reshape(self, edge_index, x_src, x_dst, max_num_node=None, x_is_tuple=False):
        """将边端点特征聚合为节点矩阵，保留配置指定的聚合顺序。"""
        if edge_index.min() != 0 and not self.is_warning:
            log("Warning: reshaping features with non-reindexed edge index leads to large cache stored in GPU memory.")
            self.is_warning = True

        max_num_node = max_num_node + 1 if max_num_node else edge_index.max() + 1
        feature_dim = x_src.size(1)

        if feature_dim not in self.cache or self.cache[feature_dim].cache.shape[0] <= max_num_node:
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
                scatter(torch.cat([x_src, x_dst]), torch.cat([edge_index[0], edge_index[1]]), out=output, dim=0, reduce="mean")
            else:
                scatter(x_src, edge_index[0], out=output, dim=0, reduce="mean")
                scatter(x_dst, edge_index[1], out=output, dim=0, reduce="mean")

            return output[:max_num_node]

    def _reindex_graph(self, edge_index, x_src=None, x_dst=None, x_is_tuple=False, max_num_node=None):
        """建立原始编号到连续编号的映射，再按需聚合端点特征。"""
        if self.num_nodes is None:
            raise ValueError("Graph reindexing requires `num_nodes`.")

        if self.assoc is None:
            self.assoc = torch.empty((self.num_nodes,), dtype=torch.long, device=self.device)

        n_id = edge_index.unique()
        self.assoc[n_id] = torch.arange(n_id.size(0), device=self.assoc.device)
        edge_index = self.assoc[edge_index]

        if None not in [x_src, x_dst]:
            x = self.node_features_reshape(edge_index, x_src, x_dst, x_is_tuple=x_is_tuple, max_num_node=max_num_node)
        else:
            x = None

        return x, edge_index, n_id


def get_rel2id(cfg, from_zero=False):
    """按分区类别和原始关系顺序生成双向类别编号。"""
    vocabulary = events.OPTC_RELATIONS if cfg.dataset.name.lower().startswith("optc_") else events.DARPA_RELATIONS
    return type_indices(vocabulary, from_zero)


def type_indices(vocabulary, from_zero=False):
    """从唯一有序词表派生名称与整数的双向映射。"""
    return {
        key: value for index, name in enumerate(vocabulary, start=0 if from_zero else 1) for key, value in ((index, name), (name, index))
    }
