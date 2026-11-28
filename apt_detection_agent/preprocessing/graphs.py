"""按固定窗口融合事件并建立共享图存储，保留原始属性、身份与事件顺序。"""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3

import networkx as nx

from apt_detection_agent.environment import windows
from apt_detection_agent.preprocessing import events
from apt_detection_agent.utils.configuration import WINDOW_NS
from apt_detection_agent.utils.runtime import Progress, log_tqdm
from apt_detection_agent.utils.storage import atomic_json, file_hash

TYPE_NAMES = {
    "process": "SUBJECT_PROCESS",
    "subject": "SUBJECT_PROCESS",
    "file": "FILE_OBJECT_FILE",
    "netflow": "NetFlowObject",
    "network": "NetFlowObject",
}
NATIVE_TYPES = {
    "SUBJECT_PROCESS": "subject",
    "FILE_OBJECT_FILE": "file",
    "NetFlowObject": "netflow",
}
SPLITS = {"train": 1, "validation": 2, "test": 4}


class NativeGraphBuffer:
    """固定事件时间窗口；计算批大小不参与闭图，不跨窗缓存事件。"""

    def __init__(self, construction, dates):
        """绑定固定窗口长度、边融合规则和公开源日期。"""
        self.span = int(construction.time_window_size * 60_000_000_000)
        if self.span != WINDOW_NS:
            raise ValueError("detector graph requires fixed 900s windows")
        self.fuse = construction.fuse_edge
        self.days = windows.SourceCalendar.from_dates(dates)
        self.reset()

    def reset(self):
        """清零已完成图窗口计数。"""
        self.completed = 0

    def advance(self, start, end, edges):
        """验证完整窗口后产生融合边及原始边，不跨窗缓存事件。"""
        if end - start != self.span or start % self.span:
            raise ValueError("unaligned detector window")
        if self.days.source_day(start, end) is None:
            raise ValueError("detector window outside selected source dates")
        self.completed += 1
        if edges:
            raw = list(edges)
            yield fuse_window(raw, self.fuse), raw

    def status(self):
        """报告已完成窗口数及不存在待处理跨窗事件的状态。"""
        return {
            "state": "complete",
            "pending_events": 0,
            "completed_graphs": self.completed,
        }


def build_graph_store(index_path, destination):
    """保留 UUID、事件 ID、顺序、原始属性和窗口；不载入标签。"""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    index = json.loads(Path(index_path).read_text())
    with sqlite3.connect(destination) as db:
        db.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TABLE nodes(uuid TEXT PRIMARY KEY, type TEXT NOT NULL,
                           attrs TEXT NOT NULL, roles INTEGER NOT NULL);
        CREATE TABLE windows(id INTEGER PRIMARY KEY, split TEXT NOT NULL,
                             start_ns INTEGER NOT NULL, end_ns INTEGER NOT NULL,
                             source_path TEXT NOT NULL, source_hash TEXT NOT NULL,
                             edge_count INTEGER NOT NULL);
        CREATE TABLE edges(id TEXT PRIMARY KEY, src TEXT NOT NULL, dst TEXT NOT NULL,
                           relation TEXT NOT NULL, ns INTEGER NOT NULL,
                           role INTEGER NOT NULL, window_id INTEGER NOT NULL,
                           source_order INTEGER NOT NULL, source_row_key TEXT NOT NULL,
                           FOREIGN KEY(src) REFERENCES nodes(uuid),
                           FOREIGN KEY(dst) REFERENCES nodes(uuid));
        """)
        for number, (split, path, hash_, view) in enumerate(
            log_tqdm(
                iter_source_views(index_path),
                "Building shared graph store",
                total=sum(len(entries) for entries in index["views"].values()),
                unit="window",
            ),
            1,
        ):
            bit = SPLITS[split]
            ids = {n["node_uuid"] for n in view["nodes"]}
            if len(ids) != len(view["nodes"]) or any(
                not n.startswith("node:") for n in ids
            ):
                raise ValueError("Duplicate or unnamespaced public node identity")
            db.executemany(
                """INSERT INTO nodes VALUES(?,?,?,?) ON CONFLICT(uuid)
                   DO UPDATE SET roles=nodes.roles | excluded.roles""",
                [
                    (
                        n["node_uuid"],
                        TYPE_NAMES.get(n["node_type"].lower(), n["node_type"]),
                        json.dumps(n.get("attributes", {})),
                        bit,
                    )
                    for n in view["nodes"]
                ],
            )
            db.execute(
                "INSERT INTO windows VALUES(?,?,?,?,?,?,?)",
                (
                    number,
                    split,
                    view["start_ns"],
                    view["end_ns"],
                    str(path),
                    hash_,
                    len(view["edges"]),
                ),
            )
            rows = []
            for order, edge in enumerate(view["edges"]):
                if not (
                    view["start_ns"] <= edge["event_ns"] < view["end_ns"]
                    and edge["src_uuid"] in ids
                    and edge["dst_uuid"] in ids
                ):
                    raise ValueError(
                        "Public event is outside its source window or graph"
                    )
                rows.append(
                    (
                        edge["edge_id"],
                        edge["src_uuid"],
                        edge["dst_uuid"],
                        edge["relation"],
                        edge["event_ns"],
                        bit,
                        number,
                        order,
                        edge["source_row_key"],
                    )
                )
            db.executemany("INSERT INTO edges VALUES(?,?,?,?,?,?,?,?,?)", rows)
            db.commit()
        with Progress(
            total=1, desc="Indexing shared graph store", unit="stage"
        ) as progress:
            db.executescript("""
            CREATE INDEX edges_src ON edges(src);
            CREATE INDEX edges_dst ON edges(dst);
            CREATE INDEX edges_role ON edges(role);
            CREATE INDEX edges_window ON edges(window_id,ns,source_order);
            CREATE TABLE native_ids(id INTEGER PRIMARY KEY, uuid TEXT UNIQUE NOT NULL);
            INSERT INTO native_ids SELECT ROW_NUMBER() OVER (ORDER BY uuid)-1,uuid FROM nodes;
            CREATE VIEW subject_node_table AS
              SELECT SUBSTR(n.uuid,6) AS node_uuid,SUBSTR(n.uuid,6) AS hash_id,
                     JSON_EXTRACT(n.attrs,'$.path') AS path,
                     JSON_EXTRACT(n.attrs,'$.cmd') AS cmd,i.id AS index_id
              FROM nodes n JOIN native_ids i ON i.uuid=n.uuid WHERE n.type='SUBJECT_PROCESS';
            CREATE VIEW file_node_table AS
              SELECT SUBSTR(n.uuid,6) AS node_uuid,SUBSTR(n.uuid,6) AS hash_id,
                     JSON_EXTRACT(n.attrs,'$.path') AS path,i.id AS index_id
              FROM nodes n JOIN native_ids i ON i.uuid=n.uuid WHERE n.type='FILE_OBJECT_FILE';
            CREATE VIEW netflow_node_table AS
              SELECT SUBSTR(n.uuid,6) AS node_uuid,SUBSTR(n.uuid,6) AS hash_id,
                     JSON_EXTRACT(n.attrs,'$.src_addr') AS src_addr,
                     JSON_EXTRACT(n.attrs,'$.src_port') AS src_port,
                     JSON_EXTRACT(n.attrs,'$.dst_addr') AS dst_addr,
                     JSON_EXTRACT(n.attrs,'$.dst_port') AS dst_port,i.id AS index_id
              FROM nodes n JOIN native_ids i ON i.uuid=n.uuid WHERE n.type='NetFlowObject';
            CREATE VIEW event_table AS
              SELECT SUBSTR(e.src,6) AS src_node,s.id AS src_index_id,e.relation AS operation,
                     SUBSTR(e.dst,6) AS dst_node,d.id AS dst_index_id,e.id AS event_uuid,
                     e.ns AS timestamp_rec,
                     ROW_NUMBER() OVER (ORDER BY e.ns,e.window_id,e.source_order)-1 AS _id
              FROM edges e JOIN native_ids s ON s.uuid=e.src JOIN native_ids d ON d.uuid=e.dst;
            """)
            progress.update(1)
    atomic_json(
        destination.parent / "source.json",
        {
            "source_index": str(Path(index_path).resolve()),
            "source_index_hash": file_hash(index_path),
            "partition": index["partition"],
            "store_hash": file_hash(destination),
            "source_snapshot_hash": index["source_snapshot_hash"],
            "idle_windows": index.get("idle_windows", []),
            "native_identity": {
                "index_id": "zero-based sorted public UUID bijection in native_ids",
                "hash_id": "public UUID without node: prefix; not the upstream DB hash",
                "event_table._id": "native event ordinal, not the original database row ID",
            },
        },
        indent=2,
    )


def fuse_window(edges, fuse=True, *, endpoints=None):
    """窗口内按节点对融合连续同关系边，保留稳定的图遍历顺序。

    默认使用公开 UUID；原生训练可显式提供索引键，不将索引冒充公开 UUID。
    """

    graph = nx.MultiDiGraph()
    if endpoints is None:
        endpoints = lambda edge: (edge.src_uuid, edge.dst_uuid)
    for edge in edges:
        source, target = endpoints(edge)
        graph.add_node(source)
        graph.add_node(target)
    last = {}
    for edge in edges:
        pair = endpoints(edge)
        if not fuse or last.get(pair) != edge.relation:
            graph.add_edge(*pair, source=edge)
        last[pair] = edge.relation
    return [data["source"] for _, _, data in graph.edges(data=True)]


def source_index(run_path, partition):
    """只接收同一分区、正常训练和验证划分齐全的公开固定窗来源。"""
    run = json.loads(Path(run_path).read_text())
    candidates = []
    for item in run["artifacts"].values():
        path = Path(item["path"]) / "feature_views.json"
        if item["kind"] != "feature_source_views" or not path.is_file():
            continue
        index = json.loads(path.read_text())
        if index["partition"] != partition:
            raise ValueError("Source graph partition differs from requested dataset")
        if index["graph_mode"] == "fixed" and all(
            index["views"].get(s) for s in ("train", "validation")
        ):
            candidates.append(path)
    # 相同不可变输入可被多个方法引用；不同内容不能任意挑选。
    unique = {file_hash(p): p for p in candidates}
    if len(unique) != 1:
        raise ValueError(f"Expected one complete public source, got {len(unique)}")
    return next(iter(unique.values()))


def iter_source_views(index_path):
    """依次读取固定窗口视图，并核对文件内容与时间顺序。"""
    index_path = Path(index_path)
    index = json.loads(index_path.read_text())
    if index["window_ns"] != WINDOW_NS or index["graph_mode"] != "fixed":
        raise ValueError("Baseline input requires fixed UTC 900s public windows")
    for split in index["views"]:
        previous_end = None
        for ref in index["views"][split]:
            path = Path(ref["path"])
            if not path.is_absolute():
                path = index_path.parent / path
            if file_hash(path) != ref["hash"]:
                raise ValueError(f"Changed source graph: {path}")
            view = json.loads(path.read_text())
            events.validate_view(view)
            begin, end = view["start_ns"], view["end_ns"]
            if (
                view["partition"] != index["partition"]
                or view["split"] != split
                or view["source_snapshot_hash"] != index["source_snapshot_hash"]
                or view.get("frozen_config_hash") != index.get("frozen_config_hash")
                or end - begin != WINDOW_NS
                or begin % WINDOW_NS
                or (previous_end is not None and begin < previous_end)
            ):
                raise ValueError("Source partition, split or fixed window differs")
            previous_end = end
            yield split, path, ref["hash"], view


@contextmanager
def readonly_store(path):
    """以只读模式打开共享 SQLite 图存储并自动关闭连接。"""
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        yield db
    finally:
        db.close()
