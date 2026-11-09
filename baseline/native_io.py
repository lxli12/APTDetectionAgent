"""原始系统的只读数据库桥和固定窗 NetworkX 输入适配。"""

import hashlib
import json
from pathlib import Path
import re
import sqlite3

from baseline.common import NATIVE_TYPES, SPLITS, readonly_store
from storage import atomic_json, file_hash
from runtime_metrics import log_tqdm


def verify_upstream(root, expected_revision):
    root = Path(root).resolve()
    manifest = json.loads((root / "SOURCE.json").read_text())
    if manifest["revision"] != expected_revision:
        raise ValueError("Baseline source revision differs from configured identity")
    for name, expected in manifest["files_sha256"].items():
        path = root / name
        if not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing baseline source: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Changed upstream baseline source: {name}")
    return {
        "repository": manifest["repository"],
        "revision": manifest["revision"],
        "manifest_hash": file_hash(root / "SOURCE.json"),
        "verified_files": len(manifest["files_sha256"]),
    }


class SnapshotCursor:
    """仅桥接上游读取形式；底层 SQLite 连接本身只读。"""

    def __init__(self, cursor, dictionaries=False):
        self.cursor = cursor
        self.dictionaries = dictionaries

    def execute(self, sql, parameters=None):
        sql = re.sub(r"::text\b", "", sql, flags=re.IGNORECASE)
        if parameters is not None:
            sql = sql.replace("%s", "?")
        self.cursor.execute(sql, () if parameters is None else parameters)
        return self

    @property
    def description(self):
        return self.cursor.description

    def _rows(self, rows):
        if self.dictionaries:
            names = [d[0] for d in self.description]
            return [dict(zip(names, row)) for row in rows]
        return rows

    def fetchone(self):
        row = self.cursor.fetchone()
        return self._rows([row])[0] if row is not None else None

    def fetchall(self):
        return self._rows(self.cursor.fetchall())

    def fetchmany(self, size=50000):
        return self._rows(self.cursor.fetchmany(size))

    def close(self):
        self.cursor.close()

    def __iter__(self):
        while (row := self.fetchone()) is not None:
            yield row

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class SnapshotConnection:
    def __init__(self, path):
        self.connection = sqlite3.connect(
            Path(path).resolve().as_uri() + "?mode=ro", uri=True
        )

    def cursor(self, name=None, cursor_factory=None):
        return SnapshotCursor(self.connection.cursor(), cursor_factory is not None)

    def close(self):
        self.connection.close()

    def commit(self):
        self.connection.commit()

    def rollback(self):
        self.connection.rollback()


def install_database_bridge(path):
    """只在独立原生子进程内替换数据库传输；不连接上游默认 PostgreSQL。"""
    import psycopg2

    psycopg2.connect = lambda *args, **kwargs: SnapshotConnection(path)


def native_nodes(path):
    with readonly_store(path) as db:
        return {
            str(i): {
                "uuid": uuid,
                "type": NATIVE_TYPES[type_],
                "attributes": json.loads(attrs),
            }
            for i, uuid, type_, attrs in db.execute(
                "SELECT i.id,n.uuid,n.type,n.attrs FROM nodes n JOIN native_ids i ON i.uuid=n.uuid ORDER BY i.id"
            )
        }


def materialize_graphs(
    store, destination, node_messages, formatter, *, full_dates, fuse
):
    """固定窗取自公共输入；标签格式与事件融合沿用原方法。"""
    import networkx as nx
    import torch

    from env.schemas import Edge
    from preprocessing.datasets import fuse_window

    destination = Path(destination)
    nodes = native_nodes(store)
    ids = {v["uuid"]: i for i, v in nodes.items()}
    manifest, dates = [], {split: set() for split in SPLITS}
    with readonly_store(store) as db:
        total = db.execute("SELECT COUNT(*) FROM windows").fetchone()[0]
        for wid, split, start, end, source_path, source_hash, count in log_tqdm(
            db.execute("SELECT * FROM windows ORDER BY start_ns,id"),
            "Building native graphs",
            total=total,
        ):
            rows = [
                Edge(
                    edge_id=eid,
                    src_uuid=src,
                    dst_uuid=dst,
                    relation=rel,
                    event_ns=ns,
                    source_row_key=source_row,
                )
                for eid, src, dst, rel, ns, source_row in db.execute(
                    "SELECT id,src,dst,relation,ns,source_row_key FROM edges WHERE window_id=? ORDER BY ns,source_order",
                    (wid,),
                )
            ]
            selected = fuse_window(rows, fuse)
            if not selected:
                continue
            first, last = min(e.event_ns for e in selected), max(
                e.event_ns for e in selected
            )
            begin, finish = formatter(first), formatter(last)
            date = begin[:10]
            dates[split].add(date)
            folder = f"graph_{date}" if full_dates else f"graph_{int(date[-2:])}"
            path = destination / folder / (begin + "~" + finish)
            path.parent.mkdir(parents=True, exist_ok=True)
            graph = nx.MultiDiGraph()
            for edge in selected:
                src, dst = ids[edge.src_uuid], ids[edge.dst_uuid]
                for node in (src, dst):
                    if node not in graph:
                        kind, label = node_messages[node]
                        graph.add_node(node, node_type=kind, label=label)
                graph.add_edge(
                    src,
                    dst,
                    event_uuid=edge.edge_id,
                    time=edge.event_ns,
                    label=edge.relation,
                    y=0,
                )
            torch.save(graph, path)
            # 上游 triage 使用 graph_DAY，而新 PIDSMaker 使用 graph_DATE。
            if full_dates:
                alias = destination / f"graph_{int(date[-2:])}"
                if alias.exists() and alias.resolve() != path.parent.resolve():
                    raise ValueError(
                        "Native triage day alias is ambiguous across months"
                    )
                if not alias.exists():
                    alias.symlink_to(path.parent.name, target_is_directory=True)
            manifest.append(
                {
                    "split": split,
                    "start_ns": start,
                    "end_ns": end,
                    "source_path": source_path,
                    "source_hash": source_hash,
                    "input_edges": count,
                    "native_edges": len(selected),
                    "native_path": str(path),
                    "native_hash": file_hash(path),
                }
            )
    groups = list(dates.values())
    if any(
        groups[i] & groups[j]
        for i in range(len(groups))
        for j in range(i + 1, len(groups))
    ):
        raise ValueError("Native date-based splits overlap in the public input")
    atomic_json(
        destination.parent / "public-native-graphs.json",
        {
            "source_store": str(Path(store).resolve()),
            "source_index_hash": json.loads(
                (Path(store).parent / "source.json").read_text()
            )["source_index_hash"],
            "native_identity_table": "native_ids",
            "fuse_edges": fuse,
            "ground_truth_supplied": False,
            "graphs": manifest,
        },
        indent=2,
    )
    return {key: sorted(value) for key, value in dates.items()}
