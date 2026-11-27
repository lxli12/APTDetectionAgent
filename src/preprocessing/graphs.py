"""从审计事件构建图与节点元数据。"""

# 模块关系：从审计事件构建图与节点元数据。

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import groupby
import os

import networkx as nx
import torch

from config import get_darpa_tc_node_feats_from_cfg, get_dates_from_cfg
from env.schemas import AGENT_WINDOW_NS
from preprocessing.datasets import (
    datetime_to_ns_time_US,
    fuse_window,
    get_rel2id,
    get_split_to_files,
    init_database_connection,
    ns_time_to_datetime_US,
    stringtomd5,
)
from runtime_metrics import log, log_start, log_tqdm
from storage import load_tensor_artifact


# 类型职责：仅用于原生训练图；端点是原始 index_id，不是公开节点 UUID。
@dataclass(frozen=True)
class IndexedEvent:
    """仅用于原生训练图；端点是原始 index_id，不是公开节点 UUID。"""

    # 字段：edge_id — 目标事件记录或 edge: 前缀的事件标识。
    edge_id: str
    # 字段：src_index_id — 源实体在原数据库中的整数索引，不替代 node_uuid。
    src_index_id: str
    # 字段：dst_index_id — 目标实体在原数据库中的整数索引，不替代 node_uuid。
    dst_index_id: str
    # 字段：relation — 当前事件的操作／关系类型。
    relation: str
    # 字段：event_ns — 事件时间或版本记录关联的数据时间，UTC 整数纳秒。
    event_ns: int
    # 字段：source_row_key — 源数据库事件行的稳定主键。
    source_row_key: str


# 用途：从源数据库建立内部节点索引到类型与属性标签的映射。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：indexid2msg。
def compute_indexid2msg(cfg):
    """Compute mapping from node index IDs to node types and feature labels.

    Queries the Parquet dataset for all nodes (netflow, subject/process, file) and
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

        # 用途：由已配置属性生成节点文本。
        # 输入：attrs：已观察实体的具体属性映射。
        #       node_type：实体类型标识。
        # 返回：label_str。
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


# 用途：保存过滤后的节点属性映射和划分节点集合。
# 输入：indexid2msg：内部节点编号到属性／标签的映射。
#       split2nodes：数据划分到节点集合的映射。
#       cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：None；具体状态／文件更新见下方执行步骤。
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


# 用途：计算并保存各数据划分中实际出现的节点索引。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：split2nodes。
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


# 用途：从数据库事件构造窗口溯源图，按配置融合重复关系边。
# 输入：indexid2msg：内部节点编号到属性／标签的映射。
#       cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：None；具体状态／文件更新见下方执行步骤。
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
                       ORDER BY timestamp_rec, event_uuid, _id;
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

                for bucket, records in groupby(
                    events_list, key=lambda row: row[-2] // AGENT_WINDOW_NS
                ):
                    raw = list(records)
                    start_time = bucket * AGENT_WINDOW_NS
                    stop_time = start_time + AGENT_WINDOW_NS
                    indexed = [
                        IndexedEvent(
                            edge_id="edge:" + str(row[5]) + ":" + str(row[7]).zfill(20),
                            src_index_id=str(row[1]),
                            dst_index_id=str(row[4]),
                            relation=row[2],
                            event_ns=row[6],
                            source_row_key=str(row[5]),
                        )
                        for row in raw
                    ]
                    selected = fuse_window(
                        indexed,
                        cfg.construction.fuse_edge,
                        endpoints=lambda edge: (edge.src_index_id, edge.dst_index_id),
                    )
                    graph = nx.MultiDiGraph()
                    for edge in indexed:
                        for node in (edge.src_index_id, edge.dst_index_id):
                            kind, label = indexid2msg[node]
                            graph.add_node(node, node_type=kind, label=label)
                    for edge in selected:
                        graph.add_edge(
                            edge.src_index_id,
                            edge.dst_index_id,
                            event_uuid=edge.source_row_key,
                            time=edge.event_ns,
                            label=edge.relation,
                            y=0,
                        )
                    graph.graph["native"] = {
                        "start_ns": start_time,
                        "end_ns": stop_time,
                        "available_ns": stop_time,
                        "event_time_max": raw[-1][6],
                        "required_edge_ids": [e.edge_id for e in indexed],
                        "retained_edges": [
                            dict(
                                edge_id=e.edge_id,
                                src=e.src_index_id,
                                dst=e.dst_index_id,
                                relation=e.relation,
                                event_ns=e.event_ns,
                            )
                            for e in selected
                        ],
                    }
                    date_dir = f"{cfg.construction._graphs_dir}/graph_{date}"
                    os.makedirs(date_dir, exist_ok=True)
                    interval = (
                        ns_time_to_datetime_US(start_time)
                        + "~"
                        + ns_time_to_datetime_US(stop_time)
                    )
                    torch.save(graph, f"{date_dir}/{interval}")
    finally:
        connect.close()


# 用途：解析本模块命令行入口，按参数执行对应数据处理／训练／评价流程。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：None；具体状态／文件更新见下方执行步骤。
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
