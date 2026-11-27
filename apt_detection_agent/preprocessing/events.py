"""定义公共事件词表和记录，按源日期生成固定窗口视图并发布来源索引。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from pydantic import Field

from apt_detection_agent.detectors.configuration import PartitionSource
from apt_detection_agent.environment import windows
from apt_detection_agent.preprocessing import dataset, graphs
from apt_detection_agent.utils.artifacts import ResultStore
from apt_detection_agent.utils.configuration import Contract, Strict
from apt_detection_agent.utils.runtime import Progress, log_tqdm
from apt_detection_agent.utils.storage import (
    atomic_json,
    digest,
    file_hash,
    require_test_inputs,
)

# 类型编号沿用原方法；来源与许可证见 THIRD_PARTY_NOTICES.md 和 licenses/。
rel2id_darpa_tc = {
    1: "EVENT_CONNECT",
    "EVENT_CONNECT": 1,
    2: "EVENT_EXECUTE",
    "EVENT_EXECUTE": 2,
    3: "EVENT_OPEN",
    "EVENT_OPEN": 3,
    4: "EVENT_READ",
    "EVENT_READ": 4,
    5: "EVENT_RECVFROM",
    "EVENT_RECVFROM": 5,
    6: "EVENT_RECVMSG",
    "EVENT_RECVMSG": 6,
    7: "EVENT_SENDMSG",
    "EVENT_SENDMSG": 7,
    8: "EVENT_SENDTO",
    "EVENT_SENDTO": 8,
    9: "EVENT_WRITE",
    "EVENT_WRITE": 9,
    10: "EVENT_CLONE",
    "EVENT_CLONE": 10,
}
rel2id_optc = {
    1: "OPEN",
    "OPEN": 1,
    2: "READ",
    "READ": 2,
    3: "CREATE",
    "CREATE": 3,
    4: "MESSAGE",
    "MESSAGE": 4,
    5: "MODIFY",
    "MODIFY": 5,
    6: "START",
    "START": 6,
    7: "RENAME",
    "RENAME": 7,
    8: "DELETE",
    "DELETE": 8,
    9: "TERMINATE",
    "TERMINATE": 9,
    10: "WRITE",
    "WRITE": 10,
}
ntype2id = {
    1: "subject",
    "subject": 1,
    2: "file",
    "file": 2,
    3: "netflow",
    "netflow": 3,
}
possible_events_darpa_tc = {
    ("subject", "subject"): [
        "EVENT_READ",
        "EVENT_WRITE",
        "EVENT_OPEN",
        "EVENT_CONNECT",
        "EVENT_RECVFROM",
        "EVENT_SENDTO",
        "EVENT_CLONE",
        "EVENT_SENDMSG",
        "EVENT_RECVMSG",
    ],
    ("subject", "file"): [
        "EVENT_WRITE",
        "EVENT_CONNECT",
        "EVENT_SENDMSG",
        "EVENT_SENDTO",
        "EVENT_CLONE",
    ],
    ("subject", "netflow"): [
        "EVENT_WRITE",
        "EVENT_SENDTO",
        "EVENT_CONNECT",
        "EVENT_SENDMSG",
    ],
    ("file", "subject"): [
        "EVENT_READ",
        "EVENT_OPEN",
        "EVENT_RECVFROM",
        "EVENT_EXECUTE",
        "EVENT_RECVMSG",
    ],
    ("netflow", "subject"): [
        "EVENT_OPEN",
        "EVENT_READ",
        "EVENT_RECVFROM",
        "EVENT_RECVMSG",
    ],
}


# OpTC 词表保留全部节点类型对与关系组合，不凭空添加端点限制。
possible_events_optc = {
    (src_type, dst_type): [event for event in rel2id_optc if isinstance(event, str)]
    for src_type in ntype2id
    if isinstance(src_type, str)
    for dst_type in ntype2id
    if isinstance(dst_type, str)
}


class Node(Contract):
    """保存公开节点 UUID、类型与源属性。"""

    node_uuid: str = Field(pattern=r"^node:.+")
    node_type: str
    attributes: dict = Field(default_factory=dict)


class Edge(Contract):
    """保存公开事件标识、端点、关系及原始时间。"""

    edge_id: str = Field(pattern=r"^edge:.+")
    src_uuid: str = Field(pattern=r"^node:.+")
    dst_uuid: str = Field(pattern=r"^node:.+")
    relation: str
    event_ns: int
    source_row_key: str


class SourceExport(Strict):
    """声明公开来源清单和固定事件窗口长度。"""

    public_source_manifest: Path
    window_ns: int = Field(gt=0)


def event_view(edge):
    """图边进入取证接口时形成事件记录；内部图对象不改名、不递归改写属性。"""
    return {
        "event_id": edge.edge_id,
        "src_uuid": edge.src_uuid,
        "dst_uuid": edge.dst_uuid,
        "relation": edge.relation,
        "event_ns": edge.event_ns,
    }


def prepare_source(params, partition, source, config, work):
    """构建或复用当前分区的完整固定窗口来源。"""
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
            "implementation": file_hash(__file__),
            "freeze_hash": config.frozen_config_hash,
        }

        def build_views(temporary):
            """在临时目录构建窗口视图及来源索引，成功后统一发布。"""
            index = export_views(
                {
                    "partition": partition,
                    "public_source_manifest": str(cfg.public_source_manifest),
                    "window_ns": cfg.window_ns,
                    "graph_mode": params.get("graph_mode", "fixed"),
                    "snapshot_id": source.snapshot_id,
                    "relations": source_relations(partition),
                    "output": str(temporary),
                    "frozen_inventory": config.frozen_inventory,
                    "frozen_config_hash": config.frozen_config_hash,
                }
            )
            # 原子发布目录前写入相对路径，保证整体迁移后仍能定位窗口文件。
            for entries in index["views"].values():
                for item in entries:
                    item["path"] = str(Path(item["path"]).relative_to(temporary))
            atomic_json(temporary / "feature_views.json", index)

        with Progress(
            total=1, desc="Preparing: source views", unit="stage"
        ) as progress:
            _, origin = store.materialize(
                "feature_source_views", stage_config, {}, build_views
            )
            progress.update(1)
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


def export_views(config):
    """按公开训练、验证和测试日期导出固定窗口视图。"""

    public = validate_public_manifest(config["public_source_manifest"])
    matches = [p for p in public["partitions"] if p["partition"] == config["partition"]]
    if len(matches) != 1:
        raise ValueError("candidate export requires a registered source partition")
    freeze_hash = None
    if matches[0]["split_role"] == "agent_test":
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
        name: [dataset.date_bounds(date) for date in split[key]]
        for name, key in [
            ("train", "train_dates"),
            ("validation", "validation_dates"),
            ("test", "test_dates"),
        ]
    }
    window = config["window_ns"]
    if not isinstance(window, int) or window <= 0:
        raise ValueError("positive preregistered feature window required")
    snapshot_id = config["snapshot_id"]
    root = Path(config["output"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    source_identity = make_source_identity(
        PartitionSource(snapshot_id=snapshot_id),
        config["public_source_manifest"],
    )
    if window != 900_000_000_000:
        raise ValueError("source views require fixed UTC 900s windows")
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
    with Progress(total=1, desc="Loading source metadata", unit="stage") as progress:
        adapter = dataset.DatasetAdapter(
            config["partition"],
            [pair for group in intervals.values() for pair in group],
            config["relations"],
            snapshot_id,
        )
        progress.update(1)
    try:
        # 按公开训练、验证与混合日期分别导出来源视图。
        for role, dates in intervals.items():
            for begin, end in dates:
                # 四个检测器使用相同时间边界，NODLINK 仍沿用其特征与融合方式。
                native = config.get("graph_mode", "fixed") == "pidsmaker"
                if native:
                    buffer = graphs.NativeGraphBuffer(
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
                for start in log_tqdm(
                    range(begin, end, step),
                    f"Exporting {role} audit windows",
                    unit="window",
                ):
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
                            adapter.node(uuid, windows.Visibility(stop)).model_dump()
                            for uuid in sorted(
                                {n for e in selected for n in (e.src_uuid, e.dst_uuid)}
                            )
                        ]
                        view = {
                            "partition": config["partition"],
                            "split": role,
                            "start_ns": start,
                            "end_ns": stop,
                            "available_ns": stop,
                            "input_edge_ids": [e.edge_id for e in raw],
                            "frozen_config_hash": freeze_hash,
                            "source_snapshot_hash": source_hash,
                            "relation_vocabulary": sorted(config["relations"]),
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


def input_identity(params, partition, source):
    """解析当前分区的输入描述和来源依赖。"""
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
    source_identity = make_source_identity(source, cfg.public_source_manifest)
    return {
        "public_manifest": validate_public_manifest(cfg.public_source_manifest),
        "export_config": digest(
            {
                **cfg.model_dump(mode="json"),
                "graph_mode": params.get("graph_mode", "fixed"),
            }
        ),
        "source": digest(source_identity),
    }


def source_relations(partition):
    """使用固定关系白名单，不读取另一份Python源码。"""
    dataset.public_dataset(partition)
    relations = rel2id_optc if partition.startswith("optc_") else rel2id_darpa_tc
    return sorted(k for k in relations if isinstance(k, str))


def validate_public_manifest(path):
    """核对来源清单的分区及日期与已有公开元数据一致。"""
    TRAIN = dataset.source_TRAIN
    TEST = dataset.source_TEST

    path = Path(path)
    manifest = json.loads(path.read_text())
    expected = []
    for partition in [*TRAIN, *TEST]:
        metadata = dataset.public_dataset(partition)
        expected.append(
            {
                "partition": partition,
                "split_role": "agent_train" if partition in TRAIN else "agent_test",
                "train_dates": metadata["train_dates"],
                "validation_dates": metadata["val_dates"],
                "test_dates": metadata["test_dates"],
            }
        )
    if (
        not isinstance(manifest, dict)
        or not isinstance(manifest.get("partitions"), list)
        or sorted(manifest["partitions"], key=lambda p: p["partition"])
        != sorted(expected, key=lambda p: p["partition"])
    ):
        raise ValueError(
            "public source manifest differs from official metadata/date contract"
        )
    return manifest


def make_source_identity(source, manifest_path):
    """核对清单后生成来源快照与清单路径描述。"""
    validate_public_manifest(manifest_path)
    return {
        "snapshot_id": source.snapshot_id,
        "public_source_manifest": str(Path(manifest_path).resolve()),
    }


def validate_view(view):
    """检查窗口身份、端点完整性及事件时间，返回规范节点和边。"""
    if (
        view["partition"] not in dataset.source_TRAIN
        and not (
            view["partition"] in dataset.source_TEST and view.get("frozen_config_hash")
        )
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


def view_manifest(view, node_ids, extractor_hash):
    """记录特征视图覆盖的节点、事件、来源及可用时间。"""
    edges = view["edges"]
    types = {node["node_uuid"]: node["node_type"] for node in view["nodes"]}
    by_node = {node: [] for node in node_ids}
    for edge in edges:
        for node in {edge["src_uuid"], edge["dst_uuid"]} & by_node.keys():
            by_node[node].append(edge["edge_id"])
    return {
        "partition": view["partition"],
        "split": view["split"],
        "frozen_config_hash": view.get("frozen_config_hash"),
        "contained_splits": [view["split"]],
        "node_uuids": node_ids,
        "node_types": [types[node] for node in node_ids],
        "feature_extractor_hash": extractor_hash,
        "feature_view_hash": digest(view),
        "source_snapshot_hash": view["source_snapshot_hash"],
        "edge_ids_by_node": by_node,
        "input_edge_ids": view.get(
            "input_edge_ids", [edge["edge_id"] for edge in edges]
        ),
        "start_ns": view["start_ns"],
        "end_ns": view["end_ns"],
        "available_ns": view.get("available_ns", view["end_ns"]),
        "event_time_min": min(edge["event_ns"] for edge in edges),
        "event_time_max": max(edge["event_ns"] for edge in edges),
    }


def validate_index(path, partition, expected_hash=None, source=None):
    """核对窗口索引的来源身份、划分与文件引用。"""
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
            "public_source_manifest",
        }
    ):
        raise ValueError("source index is missing source_identity")
    expected_identity = make_source_identity(
        source,
        identity["public_source_manifest"],
    )
    if identity != expected_identity or index["source_snapshot_hash"] != digest(
        identity
    ):
        raise ValueError(
            "source index snapshot/dump/config identity differs from current PartitionSource"
        )
    inputs = {
        "index": file_hash(path),
        "public_manifest": validate_public_manifest(identity["public_source_manifest"]),
    }
    for role, entries in index["views"].items():
        if not entries:
            raise ValueError("source index requires all nonempty splits")
        for item in log_tqdm(entries, f"Reading {role} source windows", unit="window"):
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
