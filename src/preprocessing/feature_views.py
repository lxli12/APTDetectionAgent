"""公开特征视图的来源校验、构建与发布。"""

# 上游来源、固定版本与符号映射见 docs/detector-source-manifest.json。
# 授权及修改说明见 THIRD_PARTY_NOTICES.md 与 licenses/。


from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import json
import os

from artifacts import ResultStore
from preprocessing.datasets import (
    SourceExport,
    date_bounds,
    make_source_identity,
    source_TEST as TEST,
    source_TRAIN as TRAIN,
)
from storage import atomic_json, digest, file_hash


def validate_view(view):
    from env.schemas import Node, Edge

    if (
        view["partition"] not in TRAIN
        and not (view["partition"] in TEST and view.get("frozen_config_hash"))
        or view["split"] not in {"train", "validation", "test"}
    ):
        raise ValueError(
            "candidate view requires Agent-Train or a sealed test identity"
        )
    if (
        not view["source_snapshot_hash"].startswith("sha256:")
        or not view["relation_vocabulary"]
    ):
        raise ValueError("source snapshot and frozen relation vocabulary required")
    nodes = [Node.model_validate(row) for row in view["nodes"]]
    edges = [Edge.model_validate(row) for row in view["edges"]]
    ids = {node.node_uuid for node in nodes}
    if len(ids) != len(nodes) or len({edge.edge_id for edge in edges}) != len(edges):
        raise ValueError("FeatureView contains duplicate source identity")
    if not edges or any(
        not view["start_ns"] <= e.event_ns < view["end_ns"]
        or e.src_uuid not in ids
        or e.dst_uuid not in ids
        or e.relation not in view["relation_vocabulary"]
        for e in edges
    ):
        raise ValueError("FeatureView time, relation or endpoint mismatch")
    return nodes, edges


def export_views(config):
    """Export exact public source dates; large artifacts stay under output."""
    from preprocessing.datasets import DatasetAdapter, Visibility

    from preprocessing.datasets import (
        validate_public_manifest,
        make_source_identity,
    )
    from config import PartitionSource

    public = validate_public_manifest(
        config["public_source_manifest"], config["public_source_manifest_hash"]
    )
    matches = [p for p in public["partitions"] if p["partition"] == config["partition"]]
    if len(matches) != 1:
        raise ValueError("candidate export requires a registered source partition")
    freeze_hash = None
    if matches[0]["split_role"] == "agent_test":
        from storage import require_test_inputs

        if not config.get("frozen_inventory"):
            raise ValueError(
                "test FeatureViews require verified test inputs before any source read"
            )
        freeze_hash = require_test_inputs(
            config["frozen_inventory"], config.get("frozen_config_hash")
        )
    if any("campaigns" in item for item in public["partitions"]):
        raise ValueError("candidate exporter must receive the public source manifest")
    split = matches[0]
    intervals = {
        name: [date_bounds(date) for date in split[key]]
        for name, key in [
            ("train", "train_dates"),
            ("validation", "validation_dates"),
            ("test", "test_dates"),
        ]
    }
    window = config["window_ns"]
    if not isinstance(window, int) or window <= 0:
        raise ValueError("positive preregistered feature window required")
    database = config["database"]
    root = Path(config["output"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    source_identity = make_source_identity(
        PartitionSource(
            snapshot_id=database["snapshot_id"],
            dump_hash=database["dump_hash"],
            source_config_hash=config["source_config_hash"],
        ),
        config["public_source_manifest"],
        config["public_source_manifest_hash"],
    )
    source_hash = digest(source_identity)
    index = {
        "partition": config["partition"],
        "source_snapshot_hash": source_hash,
        "source_identity": source_identity,
        "frozen_config_hash": freeze_hash,
        "window_ns": window,
        "graph_mode": config.get("graph_mode", "fixed"),
        "test_dates": split["test_dates"],
        "views": {key: [] for key in intervals},
        "idle_windows": [],
    }
    adapter = DatasetAdapter(
        os.environ[database["dsn_env"]],
        config["partition"],
        [pair for group in intervals.values() for pair in group],
        database["relations"],
        database["snapshot_id"],
        database["dump_hash"],
    )
    try:
        # 按公开训练、验证与混合日期分别导出来源视图。
        for role, dates in intervals.items():
            for begin, end in dates:
                # NODLINK 使用 PIDSMaker 原生闭图与融合；OCR 保留其特征窗口。
                native = config.get("graph_mode", "fixed") == "pidsmaker"
                if native:
                    from preprocessing.datasets import NativeGraphBuffer

                    buffer = NativeGraphBuffer(
                        SimpleNamespace(
                            time_window_size=window / 60_000_000_000, fuse_edge=True
                        ),
                        [
                            date
                            for date in split[
                                {
                                    "train": "train_dates",
                                    "validation": "validation_dates",
                                    "test": "test_dates",
                                }[role]
                            ]
                        ],
                    )
                step = 900_000_000_000 if native else window
                for start in range(begin, end, step):
                    stop = min(start + step, end)
                    rows, after = [], None
                    while True:
                        batch = adapter.scan(start, stop, after, 10000)
                        if not batch:
                            break
                        rows.extend(batch)
                        after = batch[-1].event_ns, batch[-1].edge_id
                    batches = (
                        list(buffer.advance(start, stop, rows))
                        if native
                        else [(rows, rows)]
                    )
                    if not batches or not rows:
                        index["idle_windows"].append(
                            {"split": role, "start_ns": start, "end_ns": stop}
                        )
                    for selected, raw in batches:
                        if not selected:
                            continue
                        nodes = [
                            adapter.node(uuid, Visibility(stop)).model_dump()
                            for uuid in sorted(
                                {n for e in selected for n in (e.src_uuid, e.dst_uuid)}
                            )
                        ]
                        view = {
                            "partition": config["partition"],
                            "split": role,
                            "start_ns": (
                                min(e.event_ns for e in raw) if native else start
                            ),
                            "end_ns": (
                                max(e.event_ns for e in raw) + 1 if native else stop
                            ),
                            "available_ns": stop,
                            "input_edge_ids": [e.edge_id for e in raw],
                            "frozen_config_hash": freeze_hash,
                            "source_snapshot_hash": source_hash,
                            "relation_vocabulary": sorted(database["relations"]),
                            "nodes": nodes,
                            "edges": [row.model_dump() for row in selected],
                        }
                        validate_view(view)
                        path = root / role / f"{view['start_ns']}-{view['end_ns']}.json"
                        atomic_json(path, view)
                        index["views"][role].append(
                            {"path": str(path), "hash": file_hash(path)}
                        )
    finally:
        adapter.close()
    if any(not values for values in index["views"].values()):
        raise ValueError("a source split contains no usable graph windows")
    atomic_json(root / "feature_views.json", index)
    return index


def view_manifest(view, node_ids, extractor_hash):
    _, edges = validate_view(view)
    by_node = {node: [] for node in node_ids}
    for edge in edges:
        for node in {edge.src_uuid, edge.dst_uuid} & by_node.keys():
            by_node[node].append(edge.edge_id)
    return {
        "partition": view["partition"],
        "split": view["split"],
        "frozen_config_hash": view.get("frozen_config_hash"),
        "contained_splits": [view["split"]],
        "node_uuids": node_ids,
        "feature_extractor_hash": extractor_hash,
        "feature_view_hash": digest(view),
        "source_snapshot_hash": view["source_snapshot_hash"],
        "edge_ids_by_node": by_node,
        "input_edge_ids": view.get("input_edge_ids", [edge.edge_id for edge in edges]),
        "available_ns": view.get("available_ns", view["end_ns"]),
        "event_time_min": min(edge.event_ns for edge in edges),
        "event_time_max": max(edge.event_ns for edge in edges),
    }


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


def validate_index(path, partition, expected_hash=None, source=None):

    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("source index requires a regular file")
    if expected_hash is not None and file_hash(path) != expected_hash:
        raise ValueError("source index hash differs from pinned input")
    index = json.loads(path.read_text())
    if index["partition"] != partition or set(index["views"]) != {
        "train",
        "validation",
        "test",
    }:
        raise ValueError("source index partition/splits differ")
    identity = index.get("source_identity")
    if (
        source is None
        or not isinstance(identity, dict)
        or set(identity)
        != {
            "snapshot_id",
            "dump_hash",
            "source_config_hash",
            "public_source_manifest",
            "public_source_manifest_hash",
        }
    ):
        raise ValueError(
            "source index lacks explicit verifiable source_identity; regenerate legacy indexes"
        )
    expected_identity = make_source_identity(
        source,
        identity["public_source_manifest"],
        identity["public_source_manifest_hash"],
    )
    if identity != expected_identity or index["source_snapshot_hash"] != digest(
        identity
    ):
        raise ValueError(
            "source index snapshot/dump/config identity differs from current PartitionSource"
        )
    inputs = {
        "index": file_hash(path),
        "public_manifest": identity["public_source_manifest_hash"],
    }
    for role, entries in index["views"].items():
        if not entries:
            raise ValueError("source index requires all nonempty splits")
        for item in entries:
            view_path = Path(item["path"])
            if not view_path.is_absolute():
                view_path = path.parent / view_path
            if view_path.is_symlink() or file_hash(view_path) != item["hash"]:
                raise ValueError("source FeatureView hash differs")
            view = json.loads(view_path.read_text())
            validate_view(view)
            if (
                view["partition"] != partition
                or view["split"] != role
                or view["source_snapshot_hash"] != index["source_snapshot_hash"]
                or view.get("frozen_config_hash") != index.get("frozen_config_hash")
            ):
                raise ValueError("source FeatureView identity differs")
            inputs[str(view_path.resolve())] = item["hash"]
    return index, inputs


def input_identity(params, partition, source):
    if ("source_index" in params) == ("source_export" in params):
        raise ValueError("choose exactly one pinned source_index or source_export")
    if "source_index" in params:
        if not params.get("source_index_hash"):
            raise ValueError("immutable source_index_hash required")
        _, inputs = validate_index(
            params["source_index"],
            partition,
            params["source_index_hash"],
            source=source,
        )
        return inputs
    cfg = SourceExport.model_validate(params["source_export"])
    make_source_identity(
        source, cfg.public_source_manifest, cfg.public_source_manifest_hash
    )
    return {
        "public_manifest": cfg.public_source_manifest_hash,
        "export_config": digest(
            {
                **cfg.model_dump(mode="json"),
                "graph_mode": params.get("graph_mode", "fixed"),
            }
        ),
        "source": digest(source.model_dump(mode="json")),
    }


def prepare_source(params, partition, source, config, work, implementation_version):
    identity = input_identity(params, partition, source)
    if "source_index" in params:
        index, _ = validate_index(
            params["source_index"],
            partition,
            params["source_index_hash"],
            source=source,
        )
        origin = Path(params["source_index"]).parent
    else:

        cfg = SourceExport.model_validate(params["source_export"])
        store = ResultStore(config.artifact_store, work.parent, partition)
        stage_config = {
            "inputs": identity,
            "partition": partition,
            "implementation": implementation_version,
            "freeze_hash": config.frozen_config_hash,
        }

        # 执行公开事件导出并生成视图索引。
        def build_views(temporary):
            index = export_views(
                {
                    "partition": partition,
                    "public_source_manifest": str(cfg.public_source_manifest),
                    "window_ns": cfg.window_ns,
                    "graph_mode": params.get("graph_mode", "fixed"),
                    "source_config_hash": source.source_config_hash,
                    "public_source_manifest_hash": cfg.public_source_manifest_hash,
                    "database": {
                        **cfg.database.model_dump(),
                        "snapshot_id": source.snapshot_id,
                        "dump_hash": source.dump_hash,
                    },
                    "output": str(temporary),
                    "frozen_inventory": config.frozen_inventory,
                    "frozen_config_hash": config.frozen_config_hash,
                }
            )
            # Store relocatable references before the DAG atomically publishes its directory.
            for entries in index["views"].values():
                for item in entries:
                    item["path"] = str(Path(item["path"]).relative_to(temporary))
            atomic_json(temporary / "feature_views.json", index)

        _, origin = store.materialize(
            "feature_source_views", stage_config, {}, build_views
        )
        index, _ = validate_index(
            origin / "feature_views.json", partition, source=source
        )
    if index.get("frozen_config_hash") != config.frozen_config_hash:
        raise ValueError("candidate source index freeze differs from preparation")
    for entries in index["views"].values():
        for item in entries:
            if not Path(item["path"]).is_absolute():
                item["path"] = str((origin / item["path"]).resolve())
    work.mkdir(parents=True, exist_ok=True)
    result = work / "source-index.json"
    atomic_json(result, index)
    return result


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
