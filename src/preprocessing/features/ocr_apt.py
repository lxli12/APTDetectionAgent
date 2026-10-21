"""OCR-APT 特征包装及上游统计特征计算。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from preprocessing.features.views import validate_view, view_manifest
from storage import digest, file_hash


def ocr_features(root, view):
    """Original incoming/outgoing relation-degree features with fixed columns.

    Upstream removes zero columns separately per graph. Reindex to the frozen
    source vocabulary so unseen validation relations cannot change dimensions.
    Per-row L2 normalization has no mixed-stream fitting statistics.
    """
    import torch
    import pandas as pd
    from torch_geometric.data import Data

    nodes, edges = validate_view(view)
    args = SimpleNamespace(
        host=view["partition"],
        dataset="tc3",
        get_timestamps_features=False,
        timestamps_in_minutes=False,
        get_idle_time=False,
        get_cumulative_active_time=False,
        get_lifespan=False,
        fill_with_mean=False,
        normalize_features=True,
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
    features = ocr_feature_engineering(
        args, frame, view["relation_vocabulary"]
    ).set_index("node_uuid")
    columns = order_x_features(view["partition"], view["relation_vocabulary"])
    node_ids = sorted(node.node_uuid for node in nodes)
    matrix = features.reindex(index=node_ids, columns=columns, fill_value=0).to_numpy(
        dtype="float32"
    )
    indexes = {node: i for i, node in enumerate(node_ids)}
    relations = {relation: i for i, relation in enumerate(view["relation_vocabulary"])}
    data = Data(
        x=torch.tensor(matrix),
        edge_index=torch.tensor(
            [
                [indexes[e.src_uuid] for e in edges],
                [indexes[e.dst_uuid] for e in edges],
            ],
            dtype=torch.long,
        ),
        edge_attr=torch.tensor(
            [relations[e.relation] for e in edges], dtype=torch.long
        ),
        active_mask=torch.ones(len(nodes), dtype=torch.bool),
    )
    manifest = view_manifest(
        view,
        node_ids,
        digest(
            {
                "extractor": file_hash(feature_path),
                "ordering": file_hash(__file__),
                "columns": columns,
                "normalization": "original_l2_per_row",
                "timestamps": False,
            }
        ),
    )
    return data, manifest


def ocr_feature_engineering(args, graph_df, edge_types):
    import pandas as pd
    from sklearn.preprocessing import normalize

    all_nodes_uuid = set(
        graph_df["source-id"].unique().tolist()
        + graph_df["destination-id"].unique().tolist()
    )
    sorted_edge_types = order_x_features(args.host, edge_types)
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
        x_list[src_uuid][str("out_" + edge_type)] += 1
        x_list[dst_uuid][str("in_" + edge_type)] += 1
        if args.get_timestamps_features:
            if "event_timestamp_lst" in x_list[src_uuid].keys():
                x_list[src_uuid]["event_timestamp_lst"].append(edge_time)
            else:
                x_list[src_uuid]["event_timestamp_lst"] = [edge_time]
            if "event_timestamp_lst" in x_list[dst_uuid].keys():
                x_list[dst_uuid]["event_timestamp_lst"].append(edge_time)
            else:
                x_list[dst_uuid]["event_timestamp_lst"] = [edge_time]
    if args.get_timestamps_features:
        second_threshold = 1.00
        for node_uuid in x_list.keys():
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
        timeFeatures_to_scale = []
        if args.get_idle_time:
            timeFeatures_to_scale.extend(
                ["max_idle_time", "min_idle_time", "avg_idle_time"]
            )
        if args.get_cumulative_active_time:
            timeFeatures_to_scale.append("cumulative_active_time")
        if args.get_lifespan:
            timeFeatures_to_scale.append("lifespan")
        if len(timeFeatures_to_scale) > 0:
            x_list_df[timeFeatures_to_scale] = x_list_df[timeFeatures_to_scale] / 60
    x_list_df = x_list_df.reset_index()
    x_list_df.rename(columns={"index": "node_uuid"}, inplace=True)
    if args.fill_with_mean:
        print("Fill nan with mean")
        mean_features = x_list_df.loc[:, x_list_df.columns != "node_uuid"].mean()
        x_list_df = x_list_df.fillna(mean_features)
    else:
        print("Fill nan with 0")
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

        normalized_x_list_df = x_list_df[["node_uuid"]]

        # Normalize L2 Unit vector normalization (L2) for actions , and MinMax
        normalized_data = normalize(x_list_df[sorted_edge_types], norm="l2", axis=1)
        normalized_x_list_df[sorted_edge_types] = pd.DataFrame(
            normalized_data, columns=sorted_edge_types
        )
        if args.get_idle_time or args.get_cumulative_active_time or args.get_lifespan:
            from sklearn.preprocessing import MinMaxScaler

            scaler = MinMaxScaler()
            normalized_x_list_df[timestamp_features] = pd.DataFrame(
                scaler.fit_transform(x_list_df[timestamp_features]),
                columns=timestamp_features,
            )
        del x_list_df
        x_list_df = normalized_x_list_df

    print("Total Number of features:", len(x_list_df.columns) - 1)
    print("Extracted features:", x_list_df.columns)

    return x_list_df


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
    elif host == "SysClient0501":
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
    elif host == "SysClient0201":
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
    elif host == "SimulatedW10":
        edge_types = ["Write", "Read", "Send", "Recv", "Start", "Load"]
    elif host == "SimulatedWS12":
        edge_types = ["Write", "Read", "Send", "Recv", "Start", "Load"]
    else:
        print("Undefined dataset", host)
    sorted_edge_types = []
    for edge in edge_types:
        sorted_edge_types.append("out_" + edge.replace("EVENT_", "").lower())
        sorted_edge_types.append("in_" + edge.replace("EVENT_", "").lower())
    print("Available edges for this host", sorted_edge_types)
    return sorted_edge_types
