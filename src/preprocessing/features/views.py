"""公开特征视图的来源校验、构建与发布。"""

# 模块关系：特征链路：公开窗口图与正常训练资源 → 当前特征视角的转换／拟合 → 图张量和来源清单；成员顺序必须可还原到实体与事件。

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import json
import os

from artifacts import ResultStore
from config import PartitionSource
from env.schemas import Edge, Node
from preprocessing.datasets import (
    DatasetAdapter,
    NativeGraphBuffer,
    SourceExport,
    Visibility,
    date_bounds,
    make_source_identity,
    source_TEST as TEST,
    source_TRAIN as TRAIN,
    validate_public_manifest,
)
from runtime_metrics import Progress, log_tqdm
from storage import atomic_json, digest, file_hash, require_test_inputs

# 上游来源、固定版本与实现范围见 THIRD_PARTY_NOTICES.md。
# 授权及修改说明见 THIRD_PARTY_NOTICES.md 与 licenses/。


# 用途：校验窗口图的实体与事件成员及引用关系。
# 输入：view：已投影的数据视图，不能从中推断未展示成员。
# 返回：(nodes, edges)。
def validate_view(view):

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


# 用途：按公开日期导出窗口图与索引，大产物保留在配置输出目录。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：index。
def export_views(config):
    """Export exact public source dates; large artifacts stay under output."""

    public = validate_public_manifest(
        config["public_source_manifest"], config["public_source_manifest_hash"]
    )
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
        adapter = DatasetAdapter(
            os.environ[database["dsn_env"]],
            config["partition"],
            [pair for group in intervals.values() for pair in group],
            database["relations"],
            database["snapshot_id"],
            database["dump_hash"],
        )
        progress.update(1)
    try:
        # 按公开训练、验证与混合日期分别导出来源视图。
        for role, dates in intervals.items():
            for begin, end in dates:
                # 四个检测器使用相同时间边界，NODLINK 仍沿用其特征与融合方式。
                native = config.get("graph_mode", "fixed") == "pidsmaker"
                if native:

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
                            adapter.node(uuid, Visibility(stop)).model_dump()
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


# 用途：记录节点顺序、实体类型、事件依赖和特征身份，供评分还原来源。
# 输入：view：已投影的数据视图，不能从中推断未展示成员。
#       node_ids：按输入顺序排列的实体标识。
#       extractor_hash：特征提取器身份摘要。
# 返回：字典（partition, split, frozen_config_hash, contained_splits, node_uuids,
# node_types, feature_extractor_hash, feature_view_hash, source_snapshot_hash,…。
def view_manifest(view, node_ids, extractor_hash):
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


# 用途：校验窗口图索引与分区、来源及预期哈希一致。
# 输入：path：待读取、写入或核验的路径。
#       partition：数据分区标识；不能与其他分区的资源混用。
#       expected_hash：调用方声明的预期内容身份；默认 None。
#       source：来源对象／源实体与目标实体，具体结构由调用点决定；默认 None。
# 返回：(index, inputs)。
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
        raise ValueError("source index is missing source_identity")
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


# 用途：确定本次特征或检测准备依赖的数据与配置身份，防止误用旧产物。
# 输入：params：当前组件的参数映射。
#       partition：数据分区标识；不能与其他分区的资源混用。
#       source：来源对象／源实体与目标实体，具体结构由调用点决定。
# 返回：inputs；或 字典（public_manifest, export_config, source）。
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


# 用途：准备指定图视图输入，优先复用身份一致的源产物。
# 输入：params：当前组件的参数映射。
#       partition：数据分区标识；不能与其他分区的资源混用。
#       source：来源对象／源实体与目标实体，具体结构由调用点决定。
#       config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       work：当前阶段的工作目录。
# 返回：result。
def prepare_source(params, partition, source, config, work):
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

        # 用途：执行公开事件导出并生成视图索引。
        # 输入：temporary：产物发布前的临时构建目录；成功后由外层原子发布。
        # 返回：None；具体状态／文件更新见下方执行步骤。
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
