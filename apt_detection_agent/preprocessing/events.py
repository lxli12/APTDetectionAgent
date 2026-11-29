"""定义公共事件词表和记录，按源日期生成固定窗口视图并发布来源索引。"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

from pydantic import Field

from apt_detection_agent.detectors.configuration import PartitionSource
from apt_detection_agent.preprocessing import dataset, graphs
from apt_detection_agent.utils.artifacts import ResultStore
from apt_detection_agent.utils.configuration import Contract, Strict
from apt_detection_agent.utils.runtime import Progress, log, log_tqdm
from apt_detection_agent.utils.storage import atomic_json

# 类型编号沿用原方法；来源与许可证见 THIRD_PARTY_NOTICES.md 和 licenses/。
DARPA_RELATIONS = (
    "EVENT_CONNECT",
    "EVENT_EXECUTE",
    "EVENT_OPEN",
    "EVENT_READ",
    "EVENT_RECVFROM",
    "EVENT_RECVMSG",
    "EVENT_SENDMSG",
    "EVENT_SENDTO",
    "EVENT_WRITE",
    "EVENT_CLONE",
)
OPTC_RELATIONS = (
    "OPEN",
    "READ",
    "CREATE",
    "MESSAGE",
    "MODIFY",
    "START",
    "RENAME",
    "DELETE",
    "TERMINATE",
    "WRITE",
)
NODE_TYPES = ("subject", "file", "netflow")
DARPA_EVENTS = {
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
OPTC_EVENTS = {
    (source, target): OPTC_RELATIONS for source in NODE_TYPES for target in NODE_TYPES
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
    """声明共享图准备使用的固定事件窗口长度。"""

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


def prepare_source(params, partition, source, config, work, *, build=False):
    """复用正常窗口来源；独立共享准备阶段显式允许首次构建。"""
    identity = input_identity(params, partition, source)
    if "source_index" in params:
        index, _ = read_index(
            params["source_index"],
            partition,
            source=source,
        )
        origin = Path(params["source_index"]).parent
    else:
        cfg = SourceExport.model_validate(params["source_export"])
        store = ResultStore(config.paths(partition, "shared").artifacts, work.parent)
        stage_config = {
            "inputs": identity,
            "partition": partition,
            "format_version": 3,
        }

        def build_views(temporary):
            """在临时目录构建窗口视图及来源索引，成功后统一发布。"""
            if not build:
                raise FileNotFoundError(
                    "shared windows are missing; run scripts/prepare_shared.sh first"
                )
            index = export_views(
                {
                    "partition": partition,
                    "window_ns": cfg.window_ns,
                    "graph_mode": params.get("graph_mode", "fixed"),
                    "snapshot_id": source.snapshot_id,
                    "relations": source_relations(partition),
                    "output": str(temporary),
                }
            )
            # 原子发布目录前写入相对路径，保证整体迁移后仍能定位窗口文件。
            for entries in index["views"].values():
                for item in entries:
                    item["path"] = str(Path(item["path"]).relative_to(temporary))
            atomic_json(temporary / "feature_views.json", index)

        log(f"Preparing {partition}: shared source windows")
        _, origin = store.materialize(
            "feature_source_views", stage_config, {}, build_views
        )
        log(f"Ready {partition}: shared source windows")
        index, _ = read_index(origin / "feature_views.json", partition, source=source)
    for entries in index["views"].values():
        for item in entries:
            if not Path(item["path"]).is_absolute():
                item["path"] = str((origin / item["path"]).resolve())
    work.mkdir(parents=True, exist_ok=True)
    result = work / "source-index.json"
    atomic_json(result, index)
    return result


def export_views(config):
    """仅按公开正常训练和验证日期导出固定窗口视图。"""

    split = dataset.public_dataset(config["partition"])
    intervals = {
        name: [dataset.date_bounds(date) for date in split[key]]
        for name, key in [
            ("train", "train_dates"),
            ("validation", "val_dates"),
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
        config["partition"],
    )
    if window != 900_000_000_000:
        raise ValueError("source views require fixed UTC 900s windows")
    source_id = f"{config['partition']}/normal-windows"
    index = {
        "partition": config["partition"],
        "source_id": source_id,
        "source_identity": source_identity,
        "window_ns": window,
        "graph_mode": config.get("graph_mode", "fixed"),
        "test_dates": split["test_dates"],
        "views": {key: [] for key in intervals},
        "idle_windows": [],
    }
    with Progress(
        total=1, desc=f"Load {config['partition']} source metadata", unit="stage"
    ) as progress:
        adapter = dataset.DatasetAdapter(
            config["partition"],
            [pair for group in intervals.values() for pair in group],
            config["relations"],
            snapshot_id,
        )
        progress.update(1)
    try:
        # 按公开正常训练和验证日期分别导出来源视图。
        for role, dates in intervals.items():
            for begin, end in dates:
                source_day = datetime.fromtimestamp(begin / 1e9, timezone.utc).strftime(
                    "%Y-%m-%d"
                )
                written, idle, event_count = 0, 0, 0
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
                                    "validation": "val_dates",
                                    "test": "test_dates",
                                }[role]
                            ]
                        ],
                    )
                step = 900_000_000_000 if native else window
                with closing(adapter.iter_scan(begin, end)) as stream:
                    pending = next(stream, None)
                    for start in log_tqdm(
                        range(begin, end, step),
                        f"Export {config['partition']} {role} {source_day}",
                        unit="window",
                    ):
                        stop = min(start + step, end)
                        rows = []
                        while pending is not None and pending.event_ns < stop:
                            rows.append(pending)
                            pending = next(stream, None)
                        event_count += len(rows)
                        batches = (
                            list(buffer.advance(start, stop, rows))
                            if native
                            else [(rows, rows)]
                        )
                        if not batches or not rows:
                            idle += 1
                            index["idle_windows"].append(
                                {"split": role, "start_ns": start, "end_ns": stop}
                            )
                        for selected, raw in batches:
                            if not selected:
                                continue
                            nodes = [
                                adapter.node_attributes(uuid).model_dump()
                                for uuid in sorted(
                                    {
                                        n
                                        for e in selected
                                        for n in (e.src_uuid, e.dst_uuid)
                                    }
                                )
                            ]
                            view = {
                                "partition": config["partition"],
                                "split": role,
                                "start_ns": start,
                                "end_ns": stop,
                                "available_ns": stop,
                                "input_edge_ids": [e.edge_id for e in raw],
                                "source_id": source_id,
                                "relation_vocabulary": sorted(config["relations"]),
                                "nodes": nodes,
                                "edges": [row.model_dump() for row in selected],
                            }
                            path = (
                                root
                                / role
                                / window_filename(view["start_ns"], view["end_ns"])
                            )
                            atomic_json(path, view)
                            written += 1
                            index["views"][role].append(
                                {"path": str(path), "start_ns": start, "end_ns": stop}
                            )
                log(
                    f"Exported {config['partition']} {role} {source_day}: "
                    f"{event_count} events, {written} graph windows, {idle} idle windows"
                )
    finally:
        adapter.close()
    if any(not values for values in index["views"].values()):
        raise ValueError("a source split contains no usable graph windows")
    atomic_json(root / "feature_views.json", index)
    return index


def window_filename(start_ns, end_ns):
    """用 UTC 日期和时刻命名窗口，精确纳秒边界仍保存在正文与索引。"""
    start = datetime.fromtimestamp(start_ns / 1e9, timezone.utc)
    end = datetime.fromtimestamp(end_ns / 1e9, timezone.utc)
    return Path(start.strftime("%Y-%m-%d")) / f"{start:%H-%M-%S}--{end:%H-%M-%S}.json"


def input_identity(params, partition, source):
    """解析当前分区的输入描述和来源依赖。"""
    if ("source_index" in params) == ("source_export" in params):
        raise ValueError("choose exactly one pinned source_index or source_export")
    if "source_index" in params:
        _, inputs = read_index(
            params["source_index"],
            partition,
            source=source,
        )
        return inputs
    cfg = SourceExport.model_validate(params["source_export"])
    source_identity = make_source_identity(source, partition)
    return {
        "export_config": {
            **cfg.model_dump(mode="json"),
            "graph_mode": params.get("graph_mode", "fixed"),
        },
        "source": source_identity,
    }


def source_relations(partition):
    """使用固定关系白名单，不读取另一份Python源码。"""
    dataset.public_dataset(partition)
    relations = OPTC_RELATIONS if partition.startswith("optc_") else DARPA_RELATIONS
    return sorted(relations)


def make_source_identity(source, partition):
    """直接绑定已有公开数据集元数据和快照，不生成第二份日期清单。"""
    return {
        "snapshot_id": source.snapshot_id,
        "dataset_metadata": dataset.public_dataset(partition),
    }


def view_records(view):
    """将内部已生成的窗口记录转成模型，不重复执行逐项校验。"""
    return (
        [Node.model_construct(**row) for row in view["nodes"]],
        [Edge.model_construct(**row) for row in view["edges"]],
    )


def view_manifest(view, node_ids):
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
        "contained_splits": [view["split"]],
        "node_uuids": node_ids,
        "node_types": [types[node] for node in node_ids],
        "source_id": view["source_id"],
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


def read_index(path, partition, source):
    """读取正常来源索引，在入口确认数据集与划分。"""
    path = Path(path)
    index = json.loads(path.read_text())
    if index["partition"] != partition or set(index["views"]) != {
        "train",
        "validation",
    }:
        raise ValueError("source index partition/splits differ")
    if index["source_identity"] != make_source_identity(source, partition):
        raise ValueError("source snapshot differs from current dataset")
    return index, {"source": index["source_id"], "index": str(path.resolve())}
