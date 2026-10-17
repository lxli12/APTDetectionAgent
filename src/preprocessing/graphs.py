"""构建图、图索引与时序批次；维护增量邻居状态。"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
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
import networkx as nx
import torch
import torch.nn.functional as F

from config import (
    get_darpa_tc_node_feats_from_cfg,
    get_dates_from_cfg,
    update_cfg_for_multi_dataset,
)
from preprocessing.datasets import (
    datetime_to_ns_time_US,
    get_multi_datasets,
    get_node_map,
    get_num_edge_type,
    get_possible_events,
    get_rel2id,
    get_split_to_files,
    init_database_connection,
    ns_time_to_datetime_US,
    stringtomd5,
)
from runtime_metrics import log, log_start, log_tqdm
from storage import load_tensor_artifact

# 来源：pidsmaker/utils/utils.py
# 来源：pidsmaker/tgn.py

# Derived from https://github.com/ubc-provenance/PIDSMaker
# Commit: 32602734bc9f896be5fc0f03f0a185c967cd6624
# Original path: pidsmaker/preprocessing/build_graph_methods/build_default_graphs.py
# License: Apache-2.0; see LICENSE in this component directory.
# Project modifications: Remove all mimicry/GT-time branches; guard empty whitelisted days; preserve official graph fusion and time-window math. Trusted graph cache loads explicitly allow object deserialization.


# 构造节点编号到原始属性描述的映射。
def compute_indexid2msg(cfg):
    """Compute mapping from node index IDs to node types and feature labels.

    Queries PostgreSQL database for all nodes (netflow, subject/process, file) and
    extracts their attributes to create feature labels based on configuration.

    Args:
        cfg: Configuration with database connection and feature settings

    Returns:
        dict: Mapping {index_id: [node_type, label_string]} where:
            - index_id: Database node identifier
            - node_type: One of 'netflow', 'subject', 'file'
            - label_string: Feature label (hashed or plaintext depending on config)
    """
    cur, connect = init_database_connection(cfg)
    try:

        use_hashed_label = cfg.construction.use_hashed_label
        node_label_features = get_darpa_tc_node_feats_from_cfg(cfg)
        indexid2msg = {}

        # 由已配置属性生成节点文本。
        def get_label_str_from_features(attrs, node_type):
            """Extract feature label from node attributes based on configured features.

            Args:
                attrs: Dictionary of node attributes
                node_type: Type of node ('netflow', 'subject', 'file')

            Returns:
                str: Space-separated feature string, optionally hashed
            """
            label_str = " ".join(
                [attrs[label_used] for label_used in node_label_features[node_type]]
            )
            if use_hashed_label:
                label_str = stringtomd5(label_str)
            return label_str

        # netflow
        sql = """
            select * from netflow_node_table;
            """
        cur.execute(sql)
        records = cur.fetchall()

        log(f"Number of netflow nodes: {len(records)}")

        for i in records:
            attrs = {
                "type": "netflow",
                "local_ip": str(i[2]),
                "local_port": str(i[3]),
                "remote_ip": str(i[4]),
                "remote_port": str(i[5]),
            }
            index_id = str(i[-1])
            node_type = attrs["type"]
            label_str = get_label_str_from_features(attrs, node_type)

            indexid2msg[index_id] = [node_type, label_str]

        # subject
        sql = """
        select * from subject_node_table;
        """
        cur.execute(sql)
        records = cur.fetchall()

        log(f"Number of process nodes: {len(records)}")

        for i in records:
            attrs = {"type": "subject", "path": str(i[2]), "cmd_line": str(i[3])}
            index_id = str(i[-1])
            node_type = attrs["type"]
            label_str = get_label_str_from_features(attrs, node_type)

            indexid2msg[index_id] = [node_type, label_str]

        # file
        sql = """
        select * from file_node_table;
        """
        cur.execute(sql)
        records = cur.fetchall()

        log(f"Number of file nodes: {len(records)}")

        for i in records:
            attrs = {"type": "file", "path": str(i[2])}
            index_id = str(i[-1])
            node_type = attrs["type"]
            label_str = get_label_str_from_features(attrs, node_type)

            indexid2msg[index_id] = [node_type, label_str]

        return indexid2msg  # {index_id: [node_type, msg]}
    finally:
        connect.close()


# 保存节点描述映射。
def save_indexid2msg(indexid2msg, split2nodes, cfg):
    """Save filtered node index-to-feature mapping to disk.

    Filters out nodes not used in any train/val/test graphs (due to excluded edge types)
    before saving to avoid downstream errors during featurization.

    Note: Must be called after graph construction to ensure only used nodes are saved.

    Args:
        indexid2msg: Full node mapping from compute_indexid2msg()
        split2nodes: Mapping of splits to their node sets
        cfg: Configuration with output directory path
    """
    all_nodes = set().union(*(split2nodes[split] for split in ["train", "val", "test"]))
    indexid2msg = {k: v for k, v in indexid2msg.items() if k in all_nodes}

    out_dir = cfg.construction._dicts_dir
    os.makedirs(out_dir, exist_ok=True)
    log("Saving indexid2msg to disk...")
    torch.save(indexid2msg, os.path.join(out_dir, "indexid2msg.pkl"))


# 统计并保存各划分的节点集合。
def compute_and_save_split2nodes(cfg):
    """Compute and save mapping of dataset splits to their node sets.

    Loads all graphs from train/val/test splits and collects unique node IDs
    appearing in each split. Used to filter node features and track split membership.

    Args:
        cfg: Configuration with graph directory and split file paths

    Returns:
        dict: Mapping of split names to node sets:
            {'train': {node_ids}, 'val': {node_ids}, 'test': {node_ids}}
    """
    split_to_files = get_split_to_files(cfg, cfg.construction._graphs_dir)
    split2nodes = defaultdict(set)

    for split, files in split_to_files.items():
        graph_list = [load_tensor_artifact(path, weights_only=False) for path in files]
        for G in log_tqdm(graph_list, desc=f"Check nodes in {split} set"):
            for node in G.nodes():
                split2nodes[split].add(node)
    split2nodes = dict(split2nodes)

    out_dir = cfg.construction._dicts_dir
    os.makedirs(out_dir, exist_ok=True)
    log("Saving split2nodes to disk...")
    torch.save(split2nodes, os.path.join(out_dir, "split2nodes.pkl"))

    return split2nodes


# 按原生边融合与窗口规则构造图。
def gen_edge_fused_tw(indexid2msg, cfg):
    """Generate time-windowed provenance graphs from database events.

    Main graph construction function that:
    1. Queries database for events in time windows
    2. Optionally fuses consecutive edges of same type between node pairs
    4. Builds NetworkX MultiDiGraphs with node attributes and edge metadata
    5. Saves graphs to disk organized by day and time window

    Args:
        indexid2msg: Node index to [type, label] mapping from compute_indexid2msg()
        cfg: Configuration with:
            - Database connection settings
            - Time window parameters (size, dates)
            - Edge type filtering (rel2id)
            - Output directory paths
    """
    cur, connect = init_database_connection(cfg)
    try:
        rel2id = get_rel2id(cfg)
        include_edge_type = rel2id

        if cfg.construction.mimicry_edge_num:
            raise ValueError("Mimicry is excluded from the frozen core pipeline")

        # 按配置边界生成事件批次。
        def get_batches(arr, batch_size):
            """Yield consecutive batches of specified size from array.

            Args:
                arr: Input array to batch
                batch_size: Number of elements per batch

            Yields:
                list: Batches of size batch_size (last batch may be smaller)
            """
            for i in range(0, len(arr), batch_size):
                yield arr[i : i + batch_size]

        # In test mode, we ensure to get 1 TW in each set
        dates = get_dates_from_cfg(cfg)

        log("Building graphs...")
        for date in dates:
            date_start = f"{date} 00:00:00"
            date_stop = f"{(datetime.strptime(date, '%Y-%m-%d') + timedelta(days=1)).strftime('%Y-%m-%d')} 00:00:00"

            timestamps = [date_start, date_stop]

            for i in range(0, len(timestamps) - 1):
                start = timestamps[i]
                stop = timestamps[i + 1]
                start_ns_timestamp = datetime_to_ns_time_US(start)
                end_ns_timestamp = datetime_to_ns_time_US(stop)

                sql = """
                select * from event_table
                where
                      timestamp_rec>'%s' and timestamp_rec<'%s'
                       ORDER BY timestamp_rec, event_uuid;
                """ % (start_ns_timestamp, end_ns_timestamp)
                cur.execute(sql)
                events = cur.fetchall()

                if len(events) == 0:
                    continue

                events_list = []
                for (
                    src_node,
                    src_index_id,
                    operation,
                    dst_node,
                    dst_index_id,
                    event_uuid,
                    timestamp_rec,
                    _id,
                ) in events:
                    if operation in include_edge_type:
                        event_tuple = (
                            src_node,
                            src_index_id,
                            operation,
                            dst_node,
                            dst_index_id,
                            event_uuid,
                            timestamp_rec,
                            _id,
                        )
                        events_list.append(event_tuple)

                if not events_list:
                    continue
                start_time = events_list[0][-2]
                temp_list = []
                BATCH = 1024
                window_size_in_ns = cfg.construction.time_window_size * 60_000_000_000

                last_batch = False
                for batch_edges in get_batches(events_list, BATCH):
                    for j in batch_edges:
                        temp_list.append(j)

                    if (len(batch_edges) < BATCH) or (temp_list[-1] == events_list[-1]):
                        last_batch = True

                    if (
                        batch_edges[-1][-2] > start_time + window_size_in_ns
                    ) or last_batch:
                        time_interval = (
                            ns_time_to_datetime_US(start_time)
                            + "~"
                            + ns_time_to_datetime_US(batch_edges[-1][-2])
                        )

                        # log(f"Start create edge fused time window graph for {time_interval}")

                        node_info = {}
                        edge_list = []
                        if cfg.construction.fuse_edge:
                            edge_info = {}
                            for (
                                src_node,
                                src_index_id,
                                operation,
                                dst_node,
                                dst_index_id,
                                event_uuid,
                                timestamp_rec,
                                _id,
                            ) in temp_list:
                                if src_index_id not in node_info:
                                    node_type, label = indexid2msg[src_index_id]
                                    node_info[src_index_id] = {
                                        "label": label,
                                        "node_type": node_type,
                                    }
                                if dst_index_id not in node_info:
                                    node_type, label = indexid2msg[dst_index_id]
                                    node_info[dst_index_id] = {
                                        "label": label,
                                        "node_type": node_type,
                                    }

                                if (src_index_id, dst_index_id) not in edge_info:
                                    edge_info[(src_index_id, dst_index_id)] = []

                                edge_info[(src_index_id, dst_index_id)].append(
                                    (timestamp_rec, operation, event_uuid)
                                )

                            for (src, dst), data in edge_info.items():
                                sorted_data = sorted(data, key=lambda x: x[0])
                                operation_list = [entry[1] for entry in sorted_data]

                                indices = []
                                current_type = None
                                current_start_index = None

                                for idx, item in enumerate(operation_list):
                                    if item == current_type:
                                        continue
                                    else:
                                        if (
                                            current_type is not None
                                            and current_start_index is not None
                                        ):
                                            indices.append(current_start_index)
                                        current_type = item
                                        current_start_index = idx

                                if (
                                    current_type is not None
                                    and current_start_index is not None
                                ):
                                    indices.append(current_start_index)

                                for k in indices:
                                    edge_list.append(
                                        {
                                            "src": src,
                                            "dst": dst,
                                            "time": sorted_data[k][0],
                                            "label": sorted_data[k][1],
                                            "event_uuid": sorted_data[k][2],
                                        }
                                    )
                        else:
                            for (
                                src_node,
                                src_index_id,
                                operation,
                                dst_node,
                                dst_index_id,
                                event_uuid,
                                timestamp_rec,
                                _id,
                            ) in temp_list:
                                if src_index_id not in node_info:
                                    node_type, label = indexid2msg[src_index_id]
                                    node_info[src_index_id] = {
                                        "label": label,
                                        "node_type": node_type,
                                    }
                                if dst_index_id not in node_info:
                                    node_type, label = indexid2msg[dst_index_id]
                                    node_info[dst_index_id] = {
                                        "label": label,
                                        "node_type": node_type,
                                    }

                                edge_list.append(
                                    {
                                        "src": src_index_id,
                                        "dst": dst_index_id,
                                        "time": timestamp_rec,
                                        "label": operation,
                                        "event_uuid": event_uuid,
                                    }
                                )

                        # log(f"Start creating graph for {time_interval}")
                        graph = nx.MultiDiGraph()

                        for node, info in node_info.items():
                            graph.add_node(
                                node, node_type=info["node_type"], label=info["label"]
                            )

                        for i, edge in enumerate(edge_list):
                            graph.add_edge(
                                edge["src"],
                                edge["dst"],
                                event_uuid=edge["event_uuid"],
                                time=edge["time"],
                                label=edge["label"],
                                y=0,
                            )

                            # For unit tests, we only want few edges
                            NUM_TEST_EDGES = 2000
                            if cfg._test_mode and i >= NUM_TEST_EDGES:
                                break

                        date_dir = f"{cfg.construction._graphs_dir}/graph_{date}/"
                        os.makedirs(date_dir, exist_ok=True)
                        graph_name = f"{date_dir}/{time_interval}"

                        # log(f"Saving graph for {time_interval}")
                        # Causal release metadata: last-batch knowledge is usable
                        # at day end only, unless the normal full-batch time rule
                        # already closes this graph. Graph contents are unchanged.
                        timed_close = (
                            len(batch_edges) == BATCH
                            and batch_edges[-1][-2] > start_time + window_size_in_ns
                        )
                        available = (
                            batch_edges[-1][-2] + 1 if timed_close else end_ns_timestamp
                        )
                        window_ns = 900_000_000_000
                        source_ids = {
                            (
                                str(row[1]),
                                str(row[4]),
                                row[6],
                                row[2],
                                str(row[5]),
                            ): "edge:"
                            + str(row[5])
                            + ":"
                            + str(row[7]).zfill(20)
                            for row in temp_list
                        }
                        graph.graph["native"] = {
                            "available_ns": ((available + window_ns - 1) // window_ns)
                            * window_ns,
                            "event_time_max": temp_list[-1][-2],
                            "required_edge_ids": sorted(
                                "edge:" + str(row[5]) + ":" + str(row[7]).zfill(20)
                                for row in temp_list
                            ),
                            "retained_edges": [
                                {
                                    "src": str(u),
                                    "dst": str(v),
                                    "event_ns": attr["time"],
                                    "relation": attr["label"],
                                    "edge_id": source_ids[
                                        (
                                            str(u),
                                            str(v),
                                            attr["time"],
                                            attr["label"],
                                            str(attr["event_uuid"]),
                                        )
                                    ],
                                }
                                for u, v, attr in graph.edges(data=True)
                            ],
                        }
                        torch.save(graph, graph_name)

                        # log(f"[{time_interval}] Num of edges: {len(edge_list)}")
                        # log(f"[{time_interval}] Num of events: {len(temp_list)}")
                        # log(f"[{time_interval}] Num of nodes: {len(node_info.keys())}")
                        start_time = batch_edges[-1][-2]
                        temp_list.clear()

                        # For unit tests, we only edges from the first graph
                        if cfg._test_mode:
                            break
    finally:
        connect.close()


# 根据当前模块参数执行公开处理入口。
def main(cfg):
    """Main construction pipeline: build graphs from database and save metadata.

    Execution flow:
    1. Extract node features from database (compute_indexid2msg)
    2. Build time-windowed graphs from events (gen_edge_fused_tw)
    3. Compute dataset split node memberships (compute_and_save_split2nodes)
    4. Save filtered node features (save_indexid2msg)

    Args:
        cfg: Configuration object with all construction parameters
    """
    log_start(__file__)

    indexid2msg = compute_indexid2msg(cfg=cfg)

    gen_edge_fused_tw(indexid2msg=indexid2msg, cfg=cfg)

    split2nodes = compute_and_save_split2nodes(cfg)
    save_indexid2msg(indexid2msg, split2nodes, cfg)


# Derived from https://github.com/ubc-provenance/PIDSMaker
# Commit: 32602734bc9f896be5fc0f03f0a185c967cd6624
# Original path: pidsmaker/utils/data_utils.py
# License: Apache-2.0; see LICENSE in this component directory.
# Project modifications: Local namespace; retain original algorithms. Remove upstream debug test dependency; defer torch_scatter import to feature reshaping (math unchanged). Trusted graph cache loads explicitly allow object deserialization.


# 表示支持拼接的时序事件数据。
class CollatableTemporalData(TemporalData):
    """
    We use this class instead of TemporalData in order to easily concatenate data
    objects together without any batching behavior.
    Normal TemporalData doesn't support edge_index so we define it here.
    """

    # 初始化实例的参数、依赖和状态。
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

    # 指定拼接时需要递增的索引字段。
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

    # 指定图字段的拼接维度。
    def __cat_dim__(self, key: str, value, *args, **kwargs):
        return 1 if "edge_index" in key else 0

    # 返回可读对象说明。
    def __repr__(self) -> str:
        cls = self.__class__.__name__
        info = ", ".join([size_repr(k, v) for k, v in self._store.items()])
        info += ", " + size_repr("edge_index", self.edge_index)
        return f"{cls}({info})"

    # 按索引选取对应事件字段。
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

    # 统计当前数据中的节点数量。
    @property
    def num_nodes(self):
        if "original_n_id" in self:
            return self.original_n_id.numel()
        return self.edge_index.unique().numel()

    # 读取独热节点类型的类别索引。
    @cached_property
    def node_type_argmax(self):
        return self.node_type.max(dim=1).indices

    # 取得源节点类型索引。
    @cached_property
    def node_type_src_argmax(self):
        return self.node_type_src.max(dim=1).indices

    # 取得边关系类型索引。
    @cached_property
    def edge_type_argmax(self):
        return self.edge_type.max(dim=1).indices

    # 取得目标节点类型索引。
    @cached_property
    def node_type_dst_argmax(self):
        return self.node_type_dst.max(dim=1).indices


# 加载配置中选定的数据集。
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


# 加载指定文件的图数据列表。
def load_data_list(path, split, cfg):
    data_list = []
    for f in sorted(os.listdir(os.path.join(path, split))):
        filepath = os.path.join(path, split, f)
        data = load_tensor_artifact(filepath, weights_only=False).to("cpu")
        data_list.append(data)

    data_list = extract_msg_from_data(data_list, cfg)
    return data_list


# 加载指定划分的图集合。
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


# 从图字段提取模型消息特征。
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


# 取得合法的节点类型与关系三元组。
def get_possible_triplets(cfg):
    entity_map = get_node_map(from_zero=True)
    event_map = get_rel2id(cfg, from_zero=True)
    possible_events = get_possible_events(cfg)

    possible_triplets = [
        [entity_map[src_type], entity_map[dst_type], event_map[event]]
        for (src_type, dst_type), events in possible_events.items()
        for event in events
    ]
    return torch.tensor(possible_triplets, dtype=torch.long)


# 根据三元组确定边类型。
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


# 构造事件边的输入特征。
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


# 合并给定划分的事件数据。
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


# 按方法边界迭代时序事件批次。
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


# 拼接时序数据并保持索引语义。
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


# 按配置批量组合时序事件。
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


# 应用全局事件批次规则。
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


# 重编号图节点并保存特征映射。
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


# 在单图内部切分模型批次。
def run_intra_graph_batching(
    datasets, full_data, device, max_node, cfg, graph_reindexer
):
    # 按标准图内规则切分批次。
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


# 构造时序图模型使用的数据。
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


# 按跨图边界组合模型批次。
def run_inter_graph_batching(datasets, cfg):
    # 依次输出跨图组合后的批次。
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


# 保存重编号过程的临时特征状态。
class _Cache:
    # 初始化实例的参数、依赖和状态。
    def __init__(self, shape, device):
        self._cache = torch.zeros(shape, device=device)

    # 保存当前临时特征。
    @property
    def cache(self):
        return self._cache

    # 分离历史状态的自动求导图。
    def detach(self):
        self._cache = self._cache.detach()

    # 把内部张量迁移到目标设备。
    def to(self, device):
        self._cache = self._cache.to(device)
        return self


# 维护原节点编号与批内编号的映射。
class GraphReindexer:
    """
    Simply transforms an edge_index and its src/dst node features of shape (E, d)
    to a reindexed edge_index with node IDs starting from 0 and src/dst node features of shape
    (max_num_node + 1, d).
    This reindexing is essential for the graph to be computed by a standard GNN model with PyG.
    """

    # 初始化实例的参数、依赖和状态。
    def __init__(self, device, num_nodes=None, fix_buggy_graph_reindexer=True):
        self.num_nodes = num_nodes
        self.device = device
        self.fix_buggy_graph_reindexer = fix_buggy_graph_reindexer

        self.assoc = None
        self.cache = {}
        self.is_warning = False

    # 调整节点特征的排列和维度。
    def node_features_reshape(
        self, edge_index, x_src, x_dst, max_num_node=None, x_is_tuple=False
    ):
        from torch_scatter import scatter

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

    # 为单图分配连续节点编号。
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

    # 应用原编号到局部编号的映射。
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

    # 把内部张量迁移到目标设备。
    def to(self, device):
        self.device = device
        if self.assoc is not None:
            self.assoc = self.assoc.to(device)

        for k, v in self.cache.items():
            self.cache[k] = v.to(device)
        return self


# 为图集合重建连续编号。
def reindex_graphs(datasets, graph_reindexer, device, use_tgn, x_is_tuple=False):
    for dataset in datasets:
        for data_list in dataset:
            for batch in log_tqdm(data_list, desc="Reindexing graphs"):
                batch.to(device)
                graph_reindexer.reindex_graph(
                    batch, use_tgn=use_tgn, x_is_tuple=x_is_tuple
                )
                batch.to("cpu")


# 维护每个节点最近的事件邻居。
class LastNeighborLoader:
    # 初始化实例的参数、依赖和状态。
    def __init__(self, num_nodes: int, size: int, directed=False, device=None):
        self.size = size
        self.directed = directed

        self.neighbors = torch.empty((num_nodes, size), dtype=torch.long, device=device)
        self.e_id = torch.empty((num_nodes, size), dtype=torch.long, device=device)
        self._assoc = torch.empty(num_nodes, dtype=torch.long, device=device)

        self.reset_state()

    # 把内部张量迁移到目标设备。
    def to(self, device):
        self.neighbors = self.neighbors.to(device)
        self.e_id = self.e_id.to(device)
        self._assoc = self._assoc.to(device)
        return self

    # 执行当前对象的对外调用接口。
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

    # 把新事件插入最近邻居缓存。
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

    # 清除当前模型运行状态。
    def reset_state(self):
        self.cur_e_id = 0
        self.e_id.fill_(-1)


# 记录各数据划分的基本统计。
def log_dataset_stats(datasets):

    # 格式化单个划分的统计信息。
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
