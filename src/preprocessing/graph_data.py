"""运行时图数据、批处理、重索引和增量邻居。"""

# 模块关系：时序数据对象 → 加载及字段拆分 → 图内／图间批处理 → 局部节点重编号与 TGN 邻居缓存；内部节点号必须保留到原 UUID 的映射。

from __future__ import annotations

from collections import defaultdict
from functools import cached_property
from typing import Tuple
import copy
import math
import os

from torch import Tensor
from torch_geometric.data import Data, TemporalData
from torch_geometric.data.collate import collate
from torch_geometric.data.data import size_repr
from torch_geometric.data.temporal import prepare_idx
from torch_geometric.loader import TemporalDataLoader
from torch_scatter import scatter
import torch
import torch.nn.functional as F

from config import update_cfg_for_multi_dataset
from preprocessing.datasets import (
    get_multi_datasets,
    get_node_map,
    get_num_edge_type,
    get_rel2id,
    possible_events_darpa_tc,
)
from preprocessing.runtime import get_device, set_seed
from runtime_metrics import log, log_start, log_tqdm
from storage import load_tensor_artifact

# 上游来源、固定版本与实现范围见 THIRD_PARTY_NOTICES.md。
# 授权及修改说明见 THIRD_PARTY_NOTICES.md 与 licenses/。


# 类型职责：支持图批拼接的时序数据对象，显式规定 edge_index 的切片维度及索引偏移。
class CollatableTemporalData(TemporalData):
    """
    We use this class instead of TemporalData in order to easily concatenate data
    objects together without any batching behavior.
    Normal TemporalData doesn't support edge_index so we define it here.
    """

    # 用途：初始化 CollatableTemporalData 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：src：源端与目标端节点内部索引；默认 None。
    #       dst：源端与目标端节点内部索引；默认 None。
    #       t：时序模型的事件时间张量；默认 None。
    #       msg：边特征或时序消息张量；默认 None。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(
        self,
        src=None,
        dst=None,
        t=None,
        msg=None,
        **kwargs,
    ):
        super().__init__(src=src, dst=dst, t=t, msg=msg, **kwargs)
        self.tgn_mode = False

    # 用途：指定拼接时需要递增的索引字段。
    # 输入：key：映射键或内容寻址身份。
    #       value：待转换、校验或计算的输入值；本实现不读取此参数，保留统一回调／协议签名。
    #       args：当前函数或工具操作的入参集合。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：0；或 torch.unique(self.n_id_tgn).numel()；或 self.num_nodes。
    def __inc__(self, key: str, value, *args, **kwargs):
        if (
            key == "original_edge_index"
        ):  # used to retrieve original node IDs during evaluation
            return 0
        if "edge_index" in key or key in ["src", "dst", "reindexed_original_n_id_tgn"]:
            if self.tgn_mode:
                return torch.unique(self.n_id_tgn).numel()
            return self.num_nodes
        return 0

    # 用途：指定图字段的拼接维度。
    # 输入：key：映射键或内容寻址身份。
    #       value：待转换、校验或计算的输入值；本实现不读取此参数，保留统一回调／协议签名。
    #       args：当前函数或工具操作的入参集合。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：1 if 'edge_index' in key else 0。
    def __cat_dim__(self, key: str, value, *args, **kwargs):
        return 1 if "edge_index" in key else 0

    # 用途：返回可读对象说明。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回类型：str：f'{cls}({info})'。
    def __repr__(self) -> str:
        cls = self.__class__.__name__
        info = ", ".join([size_repr(k, v) for k, v in self._store.items()])
        info += ", " + size_repr("edge_index", self.edge_index)
        return f"{cls}({info})"

    # 用途：按索引选取对应事件字段。
    # 输入：idx：当前对象中的位置或索引集合。
    # 返回：data。
    def index_select(self, idx):
        """ "Indexing to handle (2, E) index attributes"""
        idx = prepare_idx(idx)
        data = copy.copy(self)
        for key, value in data._store.items():
            if not isinstance(value, torch.Tensor):
                continue
            if value.size(0) == self.num_events:
                data[key] = value[idx]
            elif (
                value.ndim == 2 and value.size(1) == self.num_events and "index" in key
            ):
                data[key] = value[:, idx]
        return data

    # 用途：统计当前数据中的节点数量。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self.original_n_id.numel()；或 self.edge_index.unique().numel()。
    @property
    def num_nodes(self):
        if "original_n_id" in self:
            return self.original_n_id.numel()
        return self.edge_index.unique().numel()

    # 用途：读取独热节点类型的类别索引。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self.node_type.max(dim=1).indices。
    @cached_property
    def node_type_argmax(self):
        return self.node_type.max(dim=1).indices

    # 用途：取得源节点类型索引。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self.node_type_src.max(dim=1).indices。
    @cached_property
    def node_type_src_argmax(self):
        return self.node_type_src.max(dim=1).indices

    # 用途：取得边关系类型索引。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self.edge_type.max(dim=1).indices。
    @cached_property
    def edge_type_argmax(self):
        return self.edge_type.max(dim=1).indices

    # 用途：取得目标节点类型索引。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self.node_type_dst.max(dim=1).indices。
    @cached_property
    def node_type_dst_argmax(self):
        return self.node_type_dst.max(dim=1).indices


# 用途：加载训练、验证和测试图，并返回全局节点编号容量。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       device：计算设备或是否强制使用 CPU。
#       only_keep：仅加载指定的数据划分；默认 None。
# 返回：(train_data, val_data, test_data, max_node)。
def load_all_datasets(cfg, device, only_keep=None):
    multi_dataset = cfg.batching.multi_dataset_training
    train_data = load_data_set(cfg, split="train", multi_dataset=multi_dataset)
    val_data = load_data_set(cfg, split="val", multi_dataset=multi_dataset)
    test_data = load_data_set(cfg, split="test", multi_dataset=False)

    if only_keep is not None:
        train_data = train_data[:only_keep]
        val_data = val_data[:only_keep]
        test_data = test_data[:only_keep]

    full_data = get_full_data([train_data, val_data, test_data])

    max_node = torch.cat([full_data.src, full_data.dst]).max().item() + 1
    print(f"Max node in {cfg.dataset.name}: {max_node}")

    graph_reindexer = GraphReindexer(
        device=device,
        num_nodes=max_node,
        fix_buggy_graph_reindexer=cfg.batching.fix_buggy_graph_reindexer,
    )

    # Global batching (unique edge type batches, fixed-size edge length)
    datasets = run_global_batching(train_data, val_data, test_data, cfg, device)

    # Intra graph batching (TGN 1024 batches, last neighbor loader)
    datasets = run_intra_graph_batching(
        datasets, full_data, device, max_node, cfg, graph_reindexer
    )

    # Reindexing stuff (create node-level attributes)
    datasets = run_reindexing_preprocessing(datasets, graph_reindexer, device, cfg)

    # Inter graph batching (actual mini-batching of very small graphs)
    datasets = run_inter_graph_batching(datasets, cfg)

    train_data, val_data, test_data = datasets
    return train_data, val_data, test_data, max_node


# 用途：加载单个图文件并按所需划分和配置整理属性。
# 输入：path：待读取、写入或核验的路径。
#       split：数据划分或当前处理角色；与模型聊天消息 role 无关。
#       cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：data_list。
def load_data_list(path, split, cfg):
    data_list = []
    for f in sorted(os.listdir(os.path.join(path, split))):
        filepath = os.path.join(path, split, f)
        data = load_tensor_artifact(filepath, weights_only=False).to("cpu")
        data_list.append(data)

    data_list = extract_msg_from_data(data_list, cfg)
    return data_list


# 用途：按划分和日期加载图序列，保留配置中的多图组织方式。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       split：数据划分或当前处理角色；与模型聊天消息 role 无关。
#       multi_dataset：原生多数据集选项；本项目跨分区拟合入口会拒绝；默认 False。
# 返回类型：list[CollatableTemporalData]：all_data_lists；或 [load_data_list(path, split,
# cfg)]。
def load_data_set(cfg, split: str, multi_dataset=False) -> list[CollatableTemporalData]:
    """
    Returns a list of time window graphs for a given `split` (train/val/test set).
    """
    if multi_dataset:
        multi_datasets = get_multi_datasets(cfg)
        all_data_lists = []
        for dataset in multi_datasets:
            updated_cfg, _ = update_cfg_for_multi_dataset(cfg, dataset)
            path = updated_cfg.feat_inference._edge_embeds_dir
            all_data_lists.append(load_data_list(path, split, cfg))
        return all_data_lists

    else:
        path = cfg.feat_inference._edge_embeds_dir
        return [load_data_list(path, split, cfg)]


# 用途：按 msg 字段布局拆出实体类型、关系与特征，写回图对象。
# 输入：data_set：当前图序列、分图列表或合并后的完整时序数据。
#       cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回类型：list[CollatableTemporalData]：data_set。
def extract_msg_from_data(
    data_set: list[CollatableTemporalData], cfg
) -> list[CollatableTemporalData]:
    """
    Initializes the attributes of a `Data` object based on the `msg`
    computed in previous tasks.
    """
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

        # Selects only the node features we want
        x_src, x_dst = [], []
        for feat in selected_node_feats:
            if feat == "node_emb":
                x_src.append(fields["src_emb"])
                x_dst.append(fields["dst_emb"])

            elif feat == "node_type":
                x_src.append(fields["src_type"])
                x_dst.append(fields["dst_type"])

            elif feat == "edges_distribution":  # as in ThreaTrace
                x_distrib.scatter_add_(
                    0, g.src.unsqueeze(1).expand(-1, edge_type_dim), fields["edge_type"]
                )
                x_distrib[:, edge_type_dim:].scatter_add_(
                    0, g.dst.unsqueeze(1).expand(-1, edge_type_dim), fields["edge_type"]
                )

                # In ThreaTrace they don't standardize, here we do standardize by max value in TW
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

        # If we want to predict the edge type, we remove the edge type from the message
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

        # NOTE: do not add edge_index as it is already within `CollatableTemporalData`
        # g.edge_index = ...

    return data_set


# 用途：构造公开允许的源类型—关系—目标类型组合。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：torch.tensor(possible_triplets, dtype=torch.long)。
def get_possible_triplets(cfg):
    entity_map = get_node_map(from_zero=True)
    event_map = get_rel2id(cfg, from_zero=True)

    possible_triplets = [
        [entity_map[src_type], entity_map[dst_type], event_map[event]]
        for (src_type, dst_type), events in possible_events_darpa_tc.items()
        for event in events
    ]
    return torch.tensor(possible_triplets, dtype=torch.long)


# 用途：把边的类型三元组映射为固定词表的 one-hot 表示。
# 输入：src_type：边源端和目标端的实体类型编码。
#       dst_type：边源端和目标端的实体类型编码。
#       edge_type：边关系类型索引或 one-hot 编码。
#       possible_triplets：允许的实体类型—关系—实体类型组合张量。
#       num_edge_types：目标类别数或事件关系类型数。
# 返回：F.one_hot(matches.long().argmax(dim=1),
# num_classes=num_edge_types).to(torch.float)。
def get_triplet_edge_types(
    src_type, dst_type, edge_type, possible_triplets, num_edge_types
):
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


# 用途：按配置选择边特征列并组合类型编码。
# 输入：fields：要读写或选择的字段集合。
#       msg：边特征或时序消息张量。
#       edge_features：边特征或时序消息张量。
#       possible_triplets：允许的实体类型—关系—实体类型组合张量。
#       num_edge_types：目标类别数或事件关系类型数。
# 返回：edge_feats。
def build_edge_feats(fields, msg, edge_features, possible_triplets, num_edge_types):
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


# 用途：把分图数据连接成批处理所需的完整时序数据对象。
# 输入：datasets：分别属于训练、验证、测试的图数据集合。
# 返回：full_data。
def get_full_data(datasets):
    all_data = {
        k: []
        for k in [
            "msg",
            "t",
            "edge_type",
            "node_type_src",
            "node_type_dst",
            "src",
            "dst",
        ]
    }
    for dataset_group in datasets:
        for dataset in dataset_group:
            for data in dataset:
                for k in all_data:
                    all_data[k].append(getattr(data, k))

    full_data = Data(**{k: torch.cat(v) for k, v in all_data.items()})
    return full_data


# 用途：按事件数切出时序小批，并同步切片二维 edge_index。
# 输入：data：当前模型或预处理阶段使用的图／特征对象。
#       batch_size：原生训练／图计算小批大小，不是工具展示数量。
#       args：当前函数或工具操作的入参集合。
#       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
# 返回：迭代产出：batch。
def custom_temporal_data_loader(
    data: CollatableTemporalData, batch_size: int, *args, **kwargs
):
    """
    A simple `TemporalDataLoader` which also update the edge_index with the
    sampled edges of size `batch_size`. By default, only attributes of shape (E, d)
    are updated, `edge_index` is thus not updated automatically.
    """
    loader = TemporalDataLoader(data, batch_size=batch_size, *args, **kwargs)
    for batch in loader:
        yield batch


# 用途：拼接多个时序数据对象的对应字段，保留图索引约定。
# 输入：data_list：当前图序列、分图列表或合并后的完整时序数据。
# 返回类型：CollatableTemporalData：data。
def collate_temporal_data(
    data_list: list[CollatableTemporalData],
) -> CollatableTemporalData:
    """
    Concatenates attributes from data ojects into a single data object.
    Do not use with `Data` directly because it will use batching when collating.
    """
    assert all(
        [not isinstance(data, Data) for data in data_list]
    ), "Concatenating Data objects result in batching."

    data = collate(CollatableTemporalData, data_list, increment=False)[0]
    del data.ptr
    del data.batch

    return data


# 用途：按指定原生批处理模式把一个时序图划分为模型输入序列。
# 输入：data：当前模型或预处理阶段使用的图／特征对象。
#       batch_size：原生训练／图计算小批大小，不是工具展示数量。
#       batch_mode：原生图计算的批处理方式。
#       cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       device：计算设备或是否强制使用 CPU。
# 返回类型：list[CollatableTemporalData]：data_list；或 windows；或 partitions。
def batch_temporal_data(
    data: CollatableTemporalData, batch_size: int, batch_mode: str, cfg, device
) -> list[CollatableTemporalData]:
    if batch_mode == "edges":
        num_batches = math.ceil(
            len(data.src) / batch_size
        )  # NOTE: the last batch won't have the same number of edges as the batch

        data_list = [
            data[int(i * batch_size) : int((i + 1) * batch_size)]
            for i in range(num_batches)
        ]
        return data_list

    elif batch_mode == "minutes":
        window_length_ns = int(cfg.construction.time_window_size * 60_000_000_000)
        sliding_ns = int(batch_size * 60_000_000_000)  # min to ns

        t = data.t
        t0 = t.min()
        t0_aligned = (t0 // sliding_ns) * sliding_ns

        # Compute window indices for all data points
        relative_t = t - t0_aligned
        window_indices = relative_t // sliding_ns

        # Since data.t is sorted, find boundaries of unique window indices
        unique_windows, counts = torch.unique(window_indices, return_counts=True)
        cum_counts = torch.cumsum(counts, dim=0)
        start_indices = torch.cat(
            [torch.tensor([0], device=cum_counts.device), cum_counts[:-1]]
        )
        end_indices = cum_counts

        # Create windows by slicing data
        windows = []
        for start, end, window_idx in zip(start_indices, end_indices, unique_windows):
            if end <= start:  # Skip empty windows
                continue

            # Get indices for the current window
            indices = torch.arange(start, end, device=t.device)

            # Filter points within exact window time range
            window_start = t0_aligned + window_idx * sliding_ns
            window_end = window_start + window_length_ns
            mask = (t[indices] >= window_start) & (t[indices] < window_end)
            window_indices_final = indices[mask]

            if len(window_indices_final) == 0:
                continue

            # Slice the original data using the filtered indices
            window_data = data[window_indices_final]
            windows.append(window_data)

        return windows

    elif batch_mode == "unique_edge_types":
        partitions = []
        seen_edges = defaultdict(set)
        data.to(device)

        partitions = []
        src_list = data.src.tolist()
        dst_list = data.dst.tolist()
        type_list = data.edge_type.max(dim=1).indices.tolist()
        start, end = 0, 0

        for i, (src, dst, edge_type) in log_tqdm(
            enumerate(zip(src_list, dst_list, type_list)),
            desc="Generating unique edge type batches",
        ):
            if (src, dst) in seen_edges:
                # Conflict: (src, dst) already exists with a different edge_type
                partitions.append(data[start:end])
                start = end
                end += 1
                seen_edges = defaultdict(set)
            else:
                end += 1

            seen_edges[(src, dst)].add(edge_type)

        # Add the last partition if not empty
        if end > start:
            partitions.append(data[start:end])

        data.to("cpu")
        return partitions

    raise ValueError(f"Invalid or missing batch mode {batch_mode}")


# 用途：分别对训练、验证、测试数据应用相同的全局批处理设置。
# 输入：train_data：分别属于训练、验证、测试的图数据集合。
#       val_data：分别属于训练、验证、测试的图数据集合。
#       test_data：分别属于训练、验证、测试的图数据集合。
#       cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       device：计算设备或是否强制使用 CPU。
# 返回：(train_data, val_data, test_data)。
def run_global_batching(train_data, val_data, test_data, cfg, device):
    # Concatenates all data into a single data so that iterating over batches
    # of edges is more consistent with TGN
    global_batching_cfg = cfg.batching.global_batching
    batch_mode = global_batching_cfg.used_method
    bs = global_batching_cfg.global_batching_batch_size
    bs_inference = global_batching_cfg.global_batching_batch_size_inference
    if batch_mode != "none":
        if (bs not in [None, 0]) or batch_mode == "unique_edge_types":
            train_data = [
                batch_temporal_data(
                    collate_temporal_data(graphs), bs, batch_mode, cfg, device
                )
                for graphs in train_data
            ]
            val_data = [
                batch_temporal_data(
                    collate_temporal_data(graphs), bs, batch_mode, cfg, device
                )
                for graphs in val_data
            ]
            test_data = [
                batch_temporal_data(
                    collate_temporal_data(graphs), bs, batch_mode, cfg, device
                )
                for graphs in test_data
            ]

        elif bs_inference not in [None, 0]:
            test_data = [
                batch_temporal_data(
                    collate_temporal_data(graphs), bs_inference, batch_mode, cfg, device
                )
                for graphs in test_data
            ]

    return train_data, val_data, test_data


# 用途：为各图重建连续局部节点编号并移动到指定设备。
# 输入：datasets：分别属于训练、验证、测试的图数据集合。
#       graph_reindexer：局部节点重编号器。
#       device：计算设备或是否强制使用 CPU。
#       cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：datasets。
def run_reindexing_preprocessing(datasets, graph_reindexer, device, cfg):
    use_unique_edge_types = (
        "unique_edge_types" in cfg.batching.global_batching.used_method
    )
    if not use_unique_edge_types:
        log_dataset_stats(datasets)
        # By default we only have x_src and x_dst of shape (E, d), here we create x of shape (N, d)
        use_tgn = "tgn" in cfg.training.encoder.used_methods
        reindex_graphs(
            datasets,
            graph_reindexer,
            device,
            use_tgn,
            x_is_tuple=cfg.training.encoder.x_is_tuple,
        )

    return datasets


# 用途：在单图内切分模型计算批次，复用编号及邻居缓存。
# 输入：datasets：分别属于训练、验证、测试的图数据集合。
#       full_data：当前图序列、分图列表或合并后的完整时序数据。
#       device：计算设备或是否强制使用 CPU。
#       max_node：max 节点索引容量或图中节点数，由当前函数合同决定。
#       cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       graph_reindexer：局部节点重编号器。
# 返回：datasets。
def run_intra_graph_batching(
    datasets, full_data, device, max_node, cfg, graph_reindexer
):
    # 用途：按标准图内规则切分批次。
    # 输入：dataset：数据分区标识；不能与其他分区的资源混用。
    #       method：当前检测器或算法实现标识。
    # 返回：result。
    def standard_intra_batching(dataset, method):
        result = []
        for data_list in dataset:
            result.append([])
            for batch in log_tqdm(data_list, desc="Creating TGN batches"):
                # Use temporal batch loader used in TGN
                if method == "edges":
                    batch_size = (
                        cfg.batching.intra_graph_batching.edges.intra_graph_batch_size
                    )
                    batch_loader = custom_temporal_data_loader(
                        batch, batch_size=batch_size
                    )
                elif method == "neighbor_sampling":
                    raise ValueError(
                        "neighbor_sampling is outside the frozen core profiles"
                    )
                else:
                    raise ValueError(f"Invalid sampling method {method}")

                for small_batch in batch_loader:
                    result[-1].append(small_batch)
        return result

    methods = map(
        lambda x: x.strip(),
        cfg.batching.intra_graph_batching.used_methods.split(","),
    )
    for method in methods:
        if method == "none":
            continue

        elif method in ["edges", "neighbor_sampling"]:
            datasets = [
                standard_intra_batching(dataset, method) for dataset in datasets
            ]

        elif method == "tgn_last_neighbor":
            tgn_loader_cfg = cfg.batching.intra_graph_batching.tgn_last_neighbor
            sample = datasets[0][0][0]
            datasets = compute_tgn_graphs(
                datasets=datasets,
                full_data=full_data,
                graph_reindexer=graph_reindexer,
                device=device,
                max_node=max_node,
                tgn_loader_cfg=tgn_loader_cfg,
                node_feat_dim=sample.x_src.shape[1],
                node_type_dim=sample.node_type_src.shape[1],
            )

        else:
            raise ValueError(f"Invalid sampling method {method}")

    return datasets


# 用途：构造 TGN 邻居采样输入，并按原生顺序更新邻居与特征缓存。
# 输入：datasets：分别属于训练、验证、测试的图数据集合。
#       full_data：当前图序列、分图列表或合并后的完整时序数据。
#       graph_reindexer：局部节点重编号器。
#       device：计算设备或是否强制使用 CPU。
#       max_node：max 节点索引容量或图中节点数，由当前函数合同决定。
#       tgn_loader_cfg：时序采样与图批处理配置。
#       node_feat_dim：节点属性向量和类型编码维度。
#       node_type_dim：节点属性向量和类型编码维度。
#       state：已捕获的运行状态或待恢复快照；默认 None。
# 返回：datasets。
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
    # Online adapter may retain the same native loader/cache across completed
    # batches. Offline callers keep the original fresh, whole-dataset behavior.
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
                    # NOTE: TGN's loader wrongly index edges (less than 1% in the returned e_id and edge_index)
                    # https://github.com/pyg-team/pytorch_geometric/issues/10100
                    # Should be replaced by an actual fix when available
                    real_src = full_data.src[e_id.cpu()].to(device)
                    real_dst = full_data.dst[e_id.cpu()].to(device)

                    loader_src = n_id[edge_index[0]]
                    loader_dst = n_id[edge_index[1]]

                    match_dir1 = real_src.eq(loader_src) & real_dst.eq(loader_dst)
                    match_dir2 = real_src.eq(loader_dst) & real_dst.eq(loader_src)

                    valid_edges = match_dir1 | match_dir2
                    edge_index = edge_index[:, valid_edges]
                    e_id = e_id[valid_edges]

                num_nodes = n_id.size(
                    0
                )  # Important, this one is used as __inc__ when batching graphs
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
                    batch.x_from_tgn = x_src  # (N, d)
                    batch.x_to_tgn = x_dst  # (N, d)
                    batch.x_tgn = new_x  # (N, d)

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


# 用途：按配置合并或保持相邻图的批处理组织。
# 输入：datasets：分别属于训练、验证、测试的图数据集合。
#       cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：datasets。
def run_inter_graph_batching(datasets, cfg):
    # 用途：依次输出跨图组合后的批次。
    # 输入：dataset：数据分区标识；不能与其他分区的资源混用。
    #       method：当前检测器或算法实现标识。
    # 返回：dataset；或 result。
    def inter_batching(dataset, method):
        if method == "none":
            return dataset

        elif method == "graph_batching":
            bs = cfg.batching.inter_graph_batching.inter_graph_batch_size
            result = []
            for data_list in dataset:
                result.append([])
                for i in log_tqdm(
                    range(0, len(data_list), bs),
                    total=math.ceil(len(data_list) / bs),
                    desc="Mini-batching",
                ):
                    batch = data_list[i : i + bs]
                    data = collate(CollatableTemporalData, data_list=batch)[0]

                    result[-1].append(data)
            return result

        raise ValueError(f"Invalid inter-graph batching method {method}")

    method = cfg.batching.inter_graph_batching.used_method
    datasets = [inter_batching(dataset, method) for dataset in datasets]
    return datasets


# 类型职责：预分配张量缓存及有效长度管理，供图重编号复用内存。
class _Cache:
    # 用途：初始化 _Cache 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：shape：待分配张量的形状。
    #       device：计算设备或是否强制使用 CPU。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, shape, device):
        self._cache = torch.zeros(shape, device=device)

    # 用途：保存当前临时特征。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self._cache。
    @property
    def cache(self):
        return self._cache

    # 用途：分离历史状态的自动求导图。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 _cache。
    def detach(self):
        self._cache = self._cache.detach()

    # 用途：把内部张量迁移到目标设备。
    # 输入：device：计算设备或是否强制使用 CPU。
    # 返回：self。
    # 状态：更新实例字段 _cache。
    def to(self, device):
        self._cache = self._cache.to(device)
        return self


# 类型职责：将稀疏原节点索引映射为图内连续编号，同时重排节点特征并保留原编号。
class GraphReindexer:
    """
    Simply transforms an edge_index and its src/dst node features of shape (E, d)
    to a reindexed edge_index with node IDs starting from 0 and src/dst node features of shape
    (max_num_node + 1, d).
    This reindexing is essential for the graph to be computed by a standard GNN model with PyG.
    """

    # 用途：初始化 GraphReindexer 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：device：计算设备或是否强制使用 CPU。
    #       num_nodes：max 节点索引容量或图中节点数，由当前函数合同决定；默认 None。
    #       fix_buggy_graph_reindexer：是否使用原生修正后的图重编号路径；默认 True。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, device, num_nodes=None, fix_buggy_graph_reindexer=True):
        self.num_nodes = num_nodes
        self.device = device
        self.fix_buggy_graph_reindexer = fix_buggy_graph_reindexer

        self.assoc = None
        self.cache = {}
        self.is_warning = False

    # 用途：调整节点特征的排列和维度。
    # 输入：edge_index：形状为 2×E 的边端点索引。
    #       x_src：源端与目标端节点特征张量。
    #       x_dst：源端与目标端节点特征张量。
    #       max_num_node：本次图重编号后需要的最大节点容量；默认 None。
    #       x_is_tuple：节点特征是否分别保存源端与目标端两个张量；默认 False。
    # 返回：(x_src_result[:max_num_node], x_dst_result[:max_num_node])；或
    # output[:max_num_node]。
    # 状态：更新实例字段 is_warning。
    def node_features_reshape(
        self, edge_index, x_src, x_dst, max_num_node=None, x_is_tuple=False
    ):
        """
        Converts node features in shape (E, d) to a shape (N, d).
        Returns x as a tuple (x_src, x_dst).
        """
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
        self.cache[feature_dim].detach()

        # To avoid storing gradients from all nodes, we detach() BEFORE caching. If we detach()
        # after storing, we loose the gradient for all operations happening before the reindexing.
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
                # NOTE: this one, used in orthrus and velox is buggy because it does the mean twice, which can double
                # the value of features if duplicates exist
                scatter(x_src, edge_index[0], out=output, dim=0, reduce="mean")
                scatter(x_dst, edge_index[1], out=output, dim=0, reduce="mean")

            return output[:max_num_node]

    # 用途：为单图分配连续节点编号。
    # 输入：data：当前模型或预处理阶段使用的图／特征对象。
    #       x_is_tuple：节点特征是否分别保存源端与目标端两个张量；默认 False。
    #       use_tgn：是否按 TGN 需要维护邻居和时序状态；默认 False。
    # 返回：data。
    def reindex_graph(self, data, x_is_tuple=False, use_tgn=False):
        """
        Reindexes edge_index from 0 + reshapes node features.
        The original edge_index and node IDs are also kept.
        """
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

    # 用途：应用原编号到局部编号的映射。
    # 输入：edge_index：形状为 2×E 的边端点索引。
    #       x_src：源端与目标端节点特征张量；默认 None。
    #       x_dst：源端与目标端节点特征张量；默认 None。
    #       x_is_tuple：节点特征是否分别保存源端与目标端两个张量；默认 False。
    #       max_num_node：本次图重编号后需要的最大节点容量；默认 None。
    # 返回：(x, edge_index, n_id)。
    # 状态：更新实例字段 assoc。
    def _reindex_graph(
        self, edge_index, x_src=None, x_dst=None, x_is_tuple=False, max_num_node=None
    ):
        """
        Reindexes edge_index with indices starting from 0.
        Also reshapes the node features.
        """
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
            # Associates each feature vector to each reindexed node ID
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

    # 用途：把内部张量迁移到目标设备。
    # 输入：device：计算设备或是否强制使用 CPU。
    # 返回：self。
    # 状态：更新实例字段 device, assoc。
    def to(self, device):
        self.device = device
        if self.assoc is not None:
            self.assoc = self.assoc.to(device)

        for k, v in self.cache.items():
            self.cache[k] = v.to(device)
        return self


# 用途：将各图节点重编号，保持边、节点特征和原编号映射一致。
# 输入：datasets：分别属于训练、验证、测试的图数据集合。
#       graph_reindexer：局部节点重编号器。
#       device：计算设备或是否强制使用 CPU。
#       use_tgn：是否按 TGN 需要维护邻居和时序状态。
#       x_is_tuple：节点特征是否分别保存源端与目标端两个张量；默认 False。
# 返回：None；具体状态／文件更新见下方执行步骤。
def reindex_graphs(datasets, graph_reindexer, device, use_tgn, x_is_tuple=False):
    for dataset in datasets:
        for data_list in dataset:
            for batch in log_tqdm(data_list, desc="Reindexing graphs"):
                batch.to(device)
                graph_reindexer.reindex_graph(
                    batch, use_tgn=use_tgn, x_is_tuple=x_is_tuple
                )
                batch.to("cpu")


# 类型职责：为每个节点保留最近固定数量邻居及事件编号，供 TGN 采样读取。
class LastNeighborLoader:
    # 用途：初始化 LastNeighborLoader 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：num_nodes：max 节点索引容量或图中节点数，由当前函数合同决定。
    #       size：本次读取／处理的数量限制；其具体单位由当前函数定义。
    #       directed：邻居缓存是否按有向边更新；默认 False。
    #       device：计算设备或是否强制使用 CPU；默认 None。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, num_nodes: int, size: int, directed=False, device=None):
        self.size = size
        self.directed = directed

        self.neighbors = torch.empty((num_nodes, size), dtype=torch.long, device=device)
        self.e_id = torch.empty((num_nodes, size), dtype=torch.long, device=device)
        self._assoc = torch.empty(num_nodes, dtype=torch.long, device=device)

        self.reset_state()

    # 用途：把内部张量迁移到目标设备。
    # 输入：device：计算设备或是否强制使用 CPU。
    # 返回：self。
    # 状态：更新实例字段 neighbors, e_id, _assoc。
    def to(self, device):
        self.neighbors = self.neighbors.to(device)
        self.e_id = self.e_id.to(device)
        self._assoc = self._assoc.to(device)
        return self

    # 用途：执行当前对象的对外调用接口。
    # 输入：n_id：当前计算涉及的节点内部索引。
    # 返回类型：Tuple[Tensor, Tensor, Tensor]：(n_id, torch.stack([neighbors, nodes]),
    # e_id)。
    def __call__(self, n_id: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        neighbors = self.neighbors[n_id]
        nodes = n_id.view(-1, 1).repeat(1, self.size)
        e_id = self.e_id[n_id]

        # Filter invalid neighbors (identified by `e_id < 0`).
        mask = e_id >= 0
        neighbors, nodes, e_id = neighbors[mask], nodes[mask], e_id[mask]

        # Relabel node indices.
        n_id = torch.cat([n_id, neighbors]).unique()
        self._assoc[n_id] = torch.arange(n_id.size(0), device=n_id.device)
        neighbors, nodes = self._assoc[neighbors], self._assoc[nodes]

        return n_id, torch.stack([neighbors, nodes]), e_id

    # 用途：把新事件插入最近邻居缓存。
    # 输入：src：源端与目标端节点内部索引。
    #       dst：源端与目标端节点内部索引。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 cur_e_id。
    def insert(self, src: Tensor, dst: Tensor):
        # Inserts newly encountered interactions into an ever-growing temporal graph.

        # Collect central nodes, their neighbors and the current event ids.
        if self.directed:
            # New version: the graph is directed
            nodes = dst
            neighbors = src
            e_id = torch.arange(
                self.cur_e_id, self.cur_e_id + src.size(0), device=src.device
            )
        else:
            # Default version: the graph is undirected
            neighbors = torch.cat([src, dst], dim=0)
            nodes = torch.cat([dst, src], dim=0)
            e_id = torch.arange(
                self.cur_e_id, self.cur_e_id + src.size(0), device=src.device
            ).repeat(2)

        self.cur_e_id += src.numel()

        # Convert newly encountered interaction ids so that they point to
        # locations of a "dense" format of shape [num_nodes, size].
        nodes, perm = nodes.sort()
        neighbors, e_id = neighbors[perm], e_id[perm]

        n_id = nodes.unique()
        self._assoc[n_id] = torch.arange(n_id.numel(), device=n_id.device)

        edge_counts = torch.bincount(self._assoc[nodes], minlength=n_id.numel())
        temp_size = edge_counts.max().item() if edge_counts.numel() > 0 else 1

        # Compute cumulative start indices
        cum_edge_counts = torch.cat(
            [torch.tensor([0], device=nodes.device), edge_counts.cumsum(0)]
        )
        local_slots = (
            torch.arange(nodes.size(0), device=nodes.device)
            - cum_edge_counts[self._assoc[nodes]]
        )
        dense_id = local_slots + (self._assoc[nodes] * temp_size)

        # Initialize dense tensors with temporary size
        dense_e_id = e_id.new_full((n_id.numel() * temp_size,), -1)
        dense_e_id[dense_id] = e_id
        dense_e_id = dense_e_id.view(-1, temp_size)

        dense_neighbors = e_id.new_full((n_id.numel() * temp_size,), -1)
        dense_neighbors[dense_id] = neighbors
        dense_neighbors = dense_neighbors.view(-1, temp_size)

        # Collect new and old interactions...
        e_id = torch.cat([self.e_id[n_id, : self.size], dense_e_id], dim=-1)
        neighbors = torch.cat(
            [self.neighbors[n_id, : self.size], dense_neighbors], dim=-1
        )

        # And sort them based on `e_id`.
        e_id, perm = e_id.topk(self.size, dim=-1)
        self.e_id[n_id] = e_id
        self.neighbors[n_id] = torch.gather(neighbors, 1, perm)

    # 用途：清除当前模型运行状态。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 cur_e_id。
    def reset_state(self):
        self.cur_e_id = 0
        self.e_id.fill_(-1)


# 用途：输出当前图数据数量和形状统计，不改变模型数据。
# 输入：datasets：分别属于训练、验证、测试的图数据集合。
# 返回：None；具体状态／文件更新见下方执行步骤。
def log_dataset_stats(datasets):

    # 用途：格式化单个划分的统计信息。
    # 输入：label：训练或评价的目标标签；调查运行时不能引入真实攻击标签。
    #       dataset：数据分区标识；不能与其他分区的资源混用。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def log_helper(label, dataset):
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


# 用途：加载并完成图重编号及批处理，返回训练／验证／测试输入。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：(train_data, val_data, test_data, max_node_num)。
def get_preprocessed_graphs(cfg):

    if cfg.batching.save_on_disk:
        log("Loading preprocessed graphs...")
        out_dir = cfg.batching._preprocessed_graphs_dir
        out_file = os.path.join(out_dir, "torch_graphs.pkl")
        train_data, val_data, test_data, max_node_num = load_tensor_artifact(
            out_file, weights_only=False
        )

    else:
        log("Computing graphs...")
        device = get_device(cfg)
        train_data, val_data, test_data, max_node_num = load_all_datasets(cfg, device)

    return train_data, val_data, test_data, max_node_num


# 用途：将预处理后的图批写入配置工作目录。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：None；具体状态／文件更新见下方执行步骤。
def batch_graphs(cfg):

    set_seed(cfg)
    log_start(__file__)

    if cfg.batching.save_on_disk:
        device = get_device(cfg)
        train_data, val_data, test_data, max_node_num = load_all_datasets(cfg, device)

        out_dir = cfg.batching._preprocessed_graphs_dir
        out_file = os.path.join(out_dir, "torch_graphs.pkl")
        os.makedirs(out_dir, exist_ok=True)
        log(f"Saving preprocessed graphs to {out_file}...")
        torch.save((train_data, val_data, test_data, max_node_num), out_file)

    else:
        log("Not saving to disk, skipping this task.")
