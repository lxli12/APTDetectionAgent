"""OCR-APT 特征包装及 Agent/baseline 共享统计计算。

来源：CoDS-GCS/OCR-APT d927daf6 src/encode_to_PyG.py（Apache-2.0）。
调用方显式提供特征列顺序；保留上游去零列、L2 与 MinMax 计算顺序。
"""

# 模块关系：特征链路：公开窗口图与正常训练资源 → 当前特征视角的转换／拟合 → 图张量和来源清单；成员顺序必须可还原到实体与事件。

from __future__ import annotations

from datetime import datetime
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from sklearn.preprocessing import MinMaxScaler, normalize
from torch_geometric.data import Data
import pandas as pd
import torch

from preprocessing.features.views import validate_view, view_manifest
from storage import digest, file_hash

TIME_COLUMNS = ("avg_idle_time", "max_idle_time", "min_idle_time")
NODE_TYPES = ("file", "netflow", "subject")


# 输入：relations：允许的事件关系类型集合。
# 返回：list(product(NODE_TYPES, sorted(relations), NODE_TYPES))。
def typed_relation_vocabulary(relations):
    """固定公开类型/操作空间，避免用未来边决定 RGCN 维度。"""
    return list(product(NODE_TYPES, sorted(relations), NODE_TYPES))


# 用途：将类型关系入／出度及时间特征转换成 OCR 图张量和对应实体清单。
# 输入：view：已投影的数据视图，不能从中推断未展示成员。
#       time_bounds：仅由正常训练窗口拟合的时间列边界；默认 None。
# 返回：(data, manifest)。
def ocr_features(view, time_bounds=None):
    """Original incoming/outgoing relation-degree features with fixed columns.

    Upstream removes zero columns separately per graph. Reindex to the frozen
    source vocabulary so unseen validation relations cannot change dimensions.
    Per-row L2 normalization has no mixed-stream fitting statistics.
    """

    nodes, edges = validate_view(view)
    args = SimpleNamespace(
        host=view["partition"],
        dataset="tc3",
        get_timestamps_features=True,
        timestamps_in_minutes=False,
        get_idle_time=True,
        get_cumulative_active_time=False,
        get_lifespan=False,
        fill_with_mean=False,
        normalize_features=True,
        time_bounds=time_bounds,
    )
    feature_path = Path(__file__)
    frame = pd.DataFrame(
        [
            {
                "source-id": e.src_uuid,
                "destination-id": e.dst_uuid,
                "edge-type": e.relation,
                "timestamp": e.event_ns,
            }
            for e in edges
        ]
    )
    columns = order_x_features(view["partition"], view["relation_vocabulary"])
    columns = [*columns, *TIME_COLUMNS]
    features = ocr_feature_engineering(args, frame, columns[:-3]).set_index("node_uuid")
    node_ids = sorted(node.node_uuid for node in nodes)
    matrix = features.reindex(index=node_ids, columns=columns, fill_value=0).to_numpy(
        dtype="float32"
    )
    indexes = {node: i for i, node in enumerate(node_ids)}
    types = {node.node_uuid: node.node_type for node in nodes}
    type_ids = {name: i for i, name in enumerate(("subject", "file", "netflow"))}
    relations = {
        relation: i
        for i, relation in enumerate(
            typed_relation_vocabulary(view["relation_vocabulary"])
        )
    }
    forward_types = [
        relations[(types[e.src_uuid], e.relation, types[e.dst_uuid])] for e in edges
    ]
    src = [indexes[e.src_uuid] for e in edges]
    dst = [indexes[e.dst_uuid] for e in edges]
    data = Data(
        x=torch.tensor(matrix),
        edge_index=torch.tensor(
            [
                src + dst,
                dst + src,
            ],
            dtype=torch.long,
        ),
        edge_attr=torch.tensor(
            forward_types + [kind + len(relations) for kind in forward_types],
            dtype=torch.long,
        ),
        active_mask=torch.ones(len(nodes), dtype=torch.bool),
        node_type=torch.tensor([type_ids[types[node]] for node in node_ids]),
    )
    manifest = view_manifest(
        view,
        node_ids,
        digest(
            {
                "extractor": file_hash(feature_path),
                "ordering": file_hash(__file__),
                "columns": columns,
                "normalization": "original_l2_and_idle_time",
                "time_bounds": time_bounds,
            }
        ),
    )
    return data, manifest


# 输入：views：按窗口组织的节点和事件视图。
# 返回：bounds。
def fit_time_bounds(views):
    """只在正常训练窗口拟合时间列，之后验证和测试复用。"""
    bounds = {column: [float("inf"), float("-inf")] for column in TIME_COLUMNS}
    for view in views:
        _, edges = validate_view(view)
        frame = pd.DataFrame(
            [
                {
                    "source-id": e.src_uuid,
                    "destination-id": e.dst_uuid,
                    "edge-type": e.relation,
                    "timestamp": e.event_ns,
                }
                for e in edges
            ]
        )
        args = SimpleNamespace(
            host=view["partition"],
            dataset="tc3",
            get_timestamps_features=True,
            timestamps_in_minutes=False,
            get_idle_time=True,
            get_cumulative_active_time=False,
            get_lifespan=False,
            fill_with_mean=False,
            normalize_features=False,
        )
        columns = order_x_features(view["partition"], view["relation_vocabulary"])
        values = ocr_feature_engineering(args, frame, columns)
        for column in TIME_COLUMNS:
            series = values[column] if column in values else pd.Series([0.0])
            bounds[column][0] = min(bounds[column][0], float(series.min()))
            bounds[column][1] = max(bounds[column][1], float(series.max()))
    return bounds


# 用途：按实体类型聚合关系和时间统计，生成 OCR 需要的节点特征列。
# 输入：args：当前函数或工具操作的入参集合。
#       graph_df：原生构图结果的数据表。
#       sorted_edge_types：固定顺序的关系类型词表。
# 返回：x_list_df。
def ocr_feature_engineering(args, graph_df, sorted_edge_types):

    all_nodes_uuid = set(
        graph_df["source-id"].unique().tolist()
        + graph_df["destination-id"].unique().tolist()
    )
    edge_types_dic = {edge: 0 for edge in sorted_edge_types}
    x_list = {node: edge_types_dic.copy() for node in all_nodes_uuid}
    if args.dataset == "optc":
        date_format = "%Y-%m-%d %H:%M:%S.%f"
    dict_columns = {elem: idx for idx, elem in enumerate(graph_df.columns.tolist())}
    for row in graph_df.itertuples(index=False):
        src_uuid = str(row[dict_columns["source-id"]])
        dst_uuid = str(row[dict_columns["destination-id"]])
        edge_type = str(row[dict_columns["edge-type"]]).replace("EVENT_", "").lower()
        if args.dataset == "optc":
            edge_time = datetime.strptime(row[dict_columns["timestamp"]], date_format)
        else:
            edge_time = row[dict_columns["timestamp"]]
        x_list[src_uuid]["out_" + edge_type] += 1
        x_list[dst_uuid]["in_" + edge_type] += 1
        if args.get_timestamps_features:
            for uuid in (src_uuid, dst_uuid):
                x_list[uuid].setdefault("event_timestamp_lst", []).append(edge_time)
    if args.get_timestamps_features:
        second_threshold = 1.00
        for node_uuid in x_list:
            if len(x_list[node_uuid]["event_timestamp_lst"]) > 1:
                x_list[node_uuid]["event_timestamp_lst"].sort()
                event_timestamps = pd.Series(x_list[node_uuid]["event_timestamp_lst"])
                gaps_durations = event_timestamps.diff().dropna()
                if args.dataset == "optc":
                    gaps_durations_sec = gaps_durations.dt.total_seconds()
                elif args.host in ["SimulatedW10", "SimulatedWS12"]:
                    gaps_durations_sec = gaps_durations / 1000
                else:
                    gaps_durations_sec = gaps_durations / 1000000000
                if args.get_cumulative_active_time:
                    active_durations = gaps_durations_sec[
                        gaps_durations_sec < second_threshold
                    ]
                    idle_durations = gaps_durations_sec[
                        gaps_durations_sec >= second_threshold
                    ]
                else:
                    idle_durations = gaps_durations_sec
                if args.get_idle_time:
                    if len(idle_durations) > 0:
                        x_list[node_uuid]["avg_idle_time"] = int(
                            round(idle_durations.mean())
                        )
                        x_list[node_uuid]["max_idle_time"] = int(
                            round(idle_durations.max())
                        )
                        x_list[node_uuid]["min_idle_time"] = int(
                            round(idle_durations.min())
                        )
                    else:
                        x_list[node_uuid]["avg_idle_time"] = 0
                        x_list[node_uuid]["max_idle_time"] = 0
                        x_list[node_uuid]["min_idle_time"] = 0
                if args.get_cumulative_active_time:
                    if len(active_durations) > 0:
                        x_list[node_uuid]["cumulative_active_time"] = int(
                            round(active_durations.sum())
                        )
                    else:
                        x_list[node_uuid]["cumulative_active_time"] = 0
                if args.get_lifespan:
                    x_list[node_uuid]["lifespan"] = int(round(gaps_durations_sec.sum()))
            else:
                if args.get_idle_time:
                    x_list[node_uuid]["avg_idle_time"] = 0
                    x_list[node_uuid]["max_idle_time"] = 0
                    x_list[node_uuid]["min_idle_time"] = 0
                if args.get_cumulative_active_time:
                    x_list[node_uuid]["cumulative_active_time"] = 0
                if args.get_lifespan:
                    x_list[node_uuid]["lifespan"] = 0
            del x_list[node_uuid]["event_timestamp_lst"]
    x_list_df = pd.DataFrame.from_dict(x_list, orient="index")
    # # removes all columns in x_list_df that are entirely zeros. Not necessary to keep
    x_list_df = x_list_df.loc[:, (x_list_df != 0).any(axis=0)]
    del x_list

    if args.timestamps_in_minutes:
        time_features = []
        if args.get_idle_time:
            time_features.extend(["max_idle_time", "min_idle_time", "avg_idle_time"])
        if args.get_cumulative_active_time:
            time_features.append("cumulative_active_time")
        if args.get_lifespan:
            time_features.append("lifespan")
        time_features = [name for name in time_features if name in x_list_df.columns]
        if time_features:
            x_list_df[time_features] = x_list_df[time_features] / 60
    x_list_df = x_list_df.reset_index()
    x_list_df.rename(columns={"index": "node_uuid"}, inplace=True)
    if args.fill_with_mean:
        # 缺失值处理沿用原始特征算法。
        mean_features = x_list_df.loc[:, x_list_df.columns != "node_uuid"].mean()
        x_list_df = x_list_df.fillna(mean_features)
    else:
        # 缺失关系度为零。
        x_list_df = x_list_df.fillna(0)
    if args.normalize_features:
        sorted_edge_types = [
            action for action in sorted_edge_types if action in x_list_df.columns
        ]
        timestamp_features = [
            column
            for column in x_list_df.columns
            if (column not in sorted_edge_types) and (column != "node_uuid")
        ]

        normalized_x_list_df = x_list_df[["node_uuid"]].copy()

        # Normalize L2 Unit vector normalization (L2) for actions , and MinMax
        normalized_data = normalize(x_list_df[sorted_edge_types], norm="l2", axis=1)
        normalized_x_list_df[sorted_edge_types] = pd.DataFrame(
            normalized_data, columns=sorted_edge_types
        )
        if timestamp_features and (
            args.get_idle_time or args.get_cumulative_active_time or args.get_lifespan
        ):

            bounds = getattr(args, "time_bounds", None)
            if bounds is None:
                scaled = MinMaxScaler().fit_transform(x_list_df[timestamp_features])
            else:
                scaled = x_list_df[timestamp_features].copy()
                for column in timestamp_features:
                    low, high = bounds[column]
                    scaled[column] = (scaled[column] - low) / max(high - low, 1)
            normalized_x_list_df[timestamp_features] = pd.DataFrame(
                scaled,
                columns=timestamp_features,
            )
        del x_list_df
        x_list_df = normalized_x_list_df

    return x_list_df


# 用途：稳定排列 OCR 特征列，保证训练、验证、推理使用同一列顺序。
# 输入：host：被调查的数据源主机标识。
#       edge_types：固定顺序的关系类型词表。
# 返回：sorted_edge_types。
def order_x_features(host, edge_types):
    if host == "cadets":
        edge_types = [
            "execute",
            "unlink",
            "change_principal",
            "modify_file_attributes",
            "rename",
            "link",
            "write",
            "read",
            "sendto",
            "recvfrom",
            "sendmsg",
            "recvmsg",
            "modify_process",
            "connect",
            "mmap",
            "fcntl",
            "fork",
            "truncate",
            "lseek",
            "flows_to",
            "accept",
            "create_object",
            "close",
            "exit",
            "open",
            "bind",
            "signal",
            "other",
        ]
    elif host == "theia":
        edge_types = [
            "execute",
            "unlink",
            "modify_file_attributes",
            "write",
            "read",
            "sendto",
            "recvfrom",
            "sendmsg",
            "recvmsg",
            "connect",
            "write_socket_params",
            "read_socket_params",
            "clone",
            "mmap",
            "shm",
            "mprotect",
            "open",
            "boot",
        ]
    elif host == "trace":
        edge_types = [
            "execute",
            "unlink",
            "change_principal",
            "modify_file_attributes",
            "update",
            "rename",
            "link",
            "write",
            "read",
            "connect",
            "sendmsg",
            "recvmsg",
            "clone",
            "fork",
            "loadlibrary",
            "mmap",
            "mprotect",
            "truncate",
            "accept",
            "create_object",
            "close",
            "exit",
            "open",
            "unit",
        ]
    elif host == "SysClient0051":
        edge_types = [
            "DELETE",
            "MODIFY",
            "RENAME",
            "WRITE",
            "READ",
            "CREATE",
            "MESSAGE_OUTBOUND",
            "MESSAGE_INBOUND",
            "LOAD",
            "REMOTE_CREATE",
            "OPEN_INBOUND",
            "OPEN",
            "REMOVE",
            "EDIT",
            "ADD",
            "START",
            "TERMINATE",
            "START_INBOUND",
            "START_OUTBOUND",
        ]
    elif host in {"SysClient0501", "SysClient0201"}:
        edge_types = [
            "COMMAND",
            "DELETE",
            "MODIFY",
            "RENAME",
            "WRITE",
            "READ",
            "CREATE",
            "MESSAGE_OUTBOUND",
            "MESSAGE_INBOUND",
            "LOAD",
            "REMOTE_CREATE",
            "OPEN_INBOUND",
            "OPEN",
            "REMOVE",
            "EDIT",
            "ADD",
            "START",
            "TERMINATE",
            "START_INBOUND",
            "START_OUTBOUND",
        ]
    elif host == "SimulatedUbuntu":
        edge_types = [
            "execve",
            "rmdir",
            "chmod",
            "rename",
            "write",
            "writev",
            "read",
            "readv",
            "sendto",
            "send",
            "recvfrom",
            "sendmsg",
            "recvmsg",
            "clone",
            "fork",
            "pipe",
            "fcntl",
        ]
    elif host in {"SimulatedW10", "SimulatedWS12"}:
        edge_types = ["Write", "Read", "Send", "Recv", "Start", "Load"]
    sorted_edge_types = [
        direction + edge.replace("EVENT_", "").lower()
        for edge in edge_types
        for direction in ("out_", "in_")
    ]
    return sorted_edge_types
