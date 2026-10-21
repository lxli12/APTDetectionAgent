"""从审计事件构建图与节点元数据。"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
import os

import networkx as nx
import torch

from config import get_darpa_tc_node_feats_from_cfg, get_dates_from_cfg
from preprocessing.datasets import (
    datetime_to_ns_time_US,
    get_rel2id,
    get_split_to_files,
    init_database_connection,
    ns_time_to_datetime_US,
    stringtomd5,
)
from runtime_metrics import log, log_start, log_tqdm
from storage import load_tensor_artifact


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

                        graph = nx.MultiDiGraph()

                        for node, info in node_info.items():
                            graph.add_node(
                                node, node_type=info["node_type"], label=info["label"]
                            )

                        for edge in edge_list:
                            graph.add_edge(
                                edge["src"],
                                edge["dst"],
                                event_uuid=edge["event_uuid"],
                                time=edge["time"],
                                label=edge["label"],
                                y=0,
                            )

                        date_dir = f"{cfg.construction._graphs_dir}/graph_{date}/"
                        os.makedirs(date_dir, exist_ok=True)
                        graph_name = f"{date_dir}/{time_interval}"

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

                        start_time = batch_edges[-1][-2]
                        temp_list.clear()

    finally:
        connect.close()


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
