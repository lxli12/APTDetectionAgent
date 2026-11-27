"""公开数据范围、只读数据库查询、日期与图文件定位。"""

# 模块关系：公开划分与日期边界 → 受可见性约束的数据库适配器 → 固定窗口图缓冲 → 节点元数据与原生格式辅助；攻击标签不进入调查数据流。

from __future__ import annotations

import yaml

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from time import mktime
from zoneinfo import ZoneInfo
import ast
import csv
import hashlib
import json
import os
import time

from pydantic import Field

from artifacts import ArtifactStore
from env.schemas import AGENT_WINDOW_NS, Edge, Node, Strict
from runtime_metrics import log
from storage import atomic_json, digest, file_hash, load_tensor_artifact, project_paths


def eastern_ns(value):
    """按上游美东本地时间解释日期，保留夏令时边界。"""
    dt = datetime.fromisoformat(value).replace(tzinfo=ZoneInfo("US/Eastern"))
    return int(dt.timestamp()) * 1_000_000_000


def date_bounds(date):
    dt = datetime.fromisoformat(date)
    return eastern_ns(dt.isoformat()), eastern_ns((dt + timedelta(days=1)).isoformat())


# 类型职责：仅枚举完整落在选定源日期内的窗口；日期空档不代表无活动。
class SourceCalendar:
    """仅枚举完整落在选定源日期内的窗口；日期空档不代表无活动。"""

    def __init__(self, intervals):
        self.intervals = tuple(sorted(tuple(pair) for pair in intervals))
        previous = None
        for start, end in self.intervals:
            if (
                type(start) is not int
                or type(end) is not int
                or start >= end
                or start % AGENT_WINDOW_NS
                or end % AGENT_WINDOW_NS
                or previous is not None
                and start < previous
            ):
                raise ValueError(
                    "source calendar requires ordered nonoverlapping full windows"
                )
            previous = end
        if not self.intervals:
            raise ValueError("source calendar is empty")
        self.identity = digest(
            {"intervals": self.intervals, "window_ns": AGENT_WINDOW_NS}
        )

    @classmethod
    def from_dates(cls, dates):
        return cls(date_bounds(day) for day in dates)

    @classmethod
    def for_partition(cls, partition):
        """调查回放使用上游测试日期，与 Agent 的训练或测试角色分开。"""
        return cls.from_dates(public_dataset(partition)["test_dates"])

    # range(max(lo, start), min(hi, end), AGENT_WINDOW_NS) if s + AGENT_WINDOW_NS…。
    def windows(self, start, end):
        if (
            type(start) is not int
            or type(end) is not int
            or start >= end
            or start % AGENT_WINDOW_NS
            or end % AGENT_WINDOW_NS
        ):
            raise ValueError("episode bounds must be aligned full windows")
        return tuple(
            (s, s + AGENT_WINDOW_NS)
            for lo, hi in self.intervals
            for s in range(max(lo, start), min(hi, end), AGENT_WINDOW_NS)
            if s + AGENT_WINDOW_NS <= min(hi, end)
        )

    # None)。
    def source_day(self, start, end):
        """检测器闭图必须使用源日边界，不能跨日拼接尾部。"""
        return next(
            (day for day in self.intervals if day[0] <= start < end <= day[1]), None
        )

    def gaps(self, start, end):
        cursor, gaps = start, []
        for lo, hi in self.intervals:
            if hi <= cursor or lo >= end:
                continue
            if cursor < lo:
                gaps.append([cursor, lo])
            cursor = max(cursor, min(hi, end))
        if cursor < end:
            gaps.append([cursor, end])
        return gaps


# 来源：pidsmaker/utils/utils.py


# 对 Parquet 事件表提供只读查询、时间门控与稳定分页。


# ── 可见范围与数据访问 ──
# 封装完整已释放窗口的右开事件时间边界。
# 类型职责：严格右端不含的事件可见性判断。
@dataclass(frozen=True)
class Visibility:
    event_ns: int
    # Strict, exclusive event-time boundary of a complete released window.

    def allows(self, edge):
        return edge.event_ns < self.event_ns


def dataset_dir(partition):
    """Directory of a dataset in the Parquet layout: <data>/datasets/<partition>."""
    return Path(project_paths()["data"]["datasets"]) / partition


def dataset_schema_text(partition):
    """Manifest schema in the receipt format: table|column|type per line."""
    manifest = json.loads((dataset_dir(partition) / "manifest.json").read_text())
    return "\n".join(
        f"{table}|{name}|{kind}"
        for table in sorted(manifest["tables"])
        for name, kind in manifest["tables"][table]["columns"]
    )


def _duckdb_sql(sql):
    """Convert psycopg-style placeholders to DuckDB's positional placeholders."""
    return sql.replace("%s", "?").replace("%%", "%")


class ParquetCursor:
    def __init__(self, cursor):
        self._cursor = cursor
        self.itersize = 10000

    def execute(self, sql, params=None):
        if params is None:
            self._cursor.execute(_duckdb_sql(sql))
        else:
            self._cursor.execute(_duckdb_sql(sql), list(params))
        return self

    def fetchone(self):
        return self._cursor.fetchone()

    def fetchmany(self, size=None):
        return self._cursor.fetchmany(size or self.itersize)

    def fetchall(self):
        return self._cursor.fetchall()

    def __iter__(self):
        while True:
            rows = self._cursor.fetchmany(self.itersize)
            if not rows:
                return
            yield from rows

    def close(self):
        self._cursor.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class ParquetConnection:
    """Read-only DuckDB views over one dataset's Parquet tables."""

    def __init__(self, directory):
        import duckdb
        import tempfile

        directory = Path(directory)
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"missing dataset manifest: {manifest_path}")
        self.directory = directory
        self.manifest = json.loads(manifest_path.read_text())
        self._db = duckdb.connect(
            config={
                "threads": int(os.environ.get("APT_DUCKDB_THREADS", 8)),
                "temp_directory": os.path.join(tempfile.gettempdir(), "apt_duckdb"),
            }
        )
        for table, info in self.manifest["tables"].items():
            files = [str(directory / table / name) for name in info["files"]]
            file_list = ", ".join("'" + path.replace("'", "''") + "'" for path in files)
            self._db.execute(
                f'CREATE VIEW "{table}" AS SELECT * FROM read_parquet([{file_list}])'
            )

    def execute(self, sql, params=None):
        return ParquetCursor(self._db.cursor()).execute(sql, params)

    def cursor(self, name=None):
        return ParquetCursor(self._db.cursor())

    def close(self):
        if self._db is not None:
            self._db.close()
            self._db = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# 将原始数据库记录映射为公共节点和事件合同。
# 类型职责：受公开日期、关系白名单与可见时间约束的 Parquet 数据读取器。
class DatasetAdapter:
    # Official PIDSMaker day graphs exclude both day boundaries. Replay/query
    # windows remain half-open within that fixed event population.
    SOURCE_DAY_SQL = "(e.timestamp_rec > %s AND e.timestamp_rec < %s)"
    production = True
    NODE_SQL = """SELECT node_uuid, hash_id, index_id, 'file' AS kind, to_json(struct_pack(path := path))::VARCHAR AS attrs FROM file_node_table
    UNION ALL SELECT node_uuid, hash_id, index_id, 'subject', to_json(struct_pack(path := path, cmd := cmd))::VARCHAR FROM subject_node_table
    UNION ALL SELECT node_uuid, hash_id, index_id, 'netflow', to_json(struct_pack(src_addr := src_addr, src_port := src_port, dst_addr := dst_addr, dst_port := dst_port))::VARCHAR FROM netflow_node_table"""

    def __init__(self, partition, date_intervals, relations, snapshot_id):
        if not date_intervals or not relations or not snapshot_id:
            raise ValueError(
                "pinned snapshot, graph dates and relation whitelist required"
            )
        self.partition, self.date_intervals, self.relations = (
            partition,
            date_intervals,
            tuple(relations),
        )
        self.snapshot_id = snapshot_id
        self.connection = ParquetConnection(dataset_dir(partition))
        required = {
            "event_table",
            "file_node_table",
            "subject_node_table",
            "netflow_node_table",
        }
        missing = required - set(self.connection.manifest["tables"])
        if missing:
            self.close()
            raise ValueError(f"dataset {partition} is missing tables: {sorted(missing)}")

    def _read(
        self,
        visible,
        start,
        end,
        seeds=None,
        direction="both",
        relations=(),
        after=None,
        limit=100,
        source_pk=None,
        node_types=(),
        dst_addr=None,
        exclude_dst_ports=(),
        count_only=False,
    ):
        # event_uuid is stable upstream; repeated UUID rows are disambiguated by the
        # immutable source PK. ID preserves original UUID and is stable across pages.
        where = [
            "e.timestamp_rec >= %s",
            "e.timestamp_rec < %s",
            "list_contains(%s, e.operation)",
        ]
        if direction not in ("both", "forward", "backward"):
            raise ValueError("invalid edge direction")
        if relations and not set(relations) <= set(self.relations):
            raise ValueError("relation outside upstream graph whitelist")
        params = [start, min(end, visible.event_ns), list(relations or self.relations)]
        if source_pk is not None:
            where.append("e._id = %s")
            params.append(source_pk)
        where.append(
            "(" + " OR ".join(self.SOURCE_DAY_SQL for _ in self.date_intervals) + ")"
        )
        params += [x for pair in self.date_intervals for x in pair]
        key = "('edge:' || e.event_uuid || ':' || lpad(e._id::text,20,'0'))"
        if after:
            where.append(
                f"(e.timestamp_rec > %s OR (e.timestamp_rec = %s AND {key} > %s))"
            )
            params += [after[0], after[0], after[1]]
        if seeds is not None:
            raw = [s.removeprefix("node:") for s in seeds]
            clauses = []
            if direction in ("both", "forward"):
                clauses.append("list_contains(%s, s.node_uuid)")
                params.append(raw)
            if direction in ("both", "backward"):
                clauses.append("list_contains(%s, d.node_uuid)")
                params.append(raw)
            where.append("(" + " OR ".join(clauses) + ")")
        if node_types:
            where.append(
                "(list_contains(%s, s.kind) OR list_contains(%s, d.kind))"
            )
            params.extend([list(node_types), list(node_types)])
        if dst_addr is not None or exclude_dst_ports:
            endpoints = []
            for side in ("s", "d"):
                filters = [f"{side}.kind = 'netflow'"]
                if dst_addr is not None:
                    filters.append(
                        f"json_extract_string({side}.attrs::JSON, '$.dst_addr') = %s"
                    )
                    params.append(dst_addr)
                if exclude_dst_ports:
                    port = f"json_extract_string({side}.attrs::JSON, '$.dst_port')"
                    filters.append(
                        f"CASE WHEN regexp_matches({port}, '^[0-9]{{1,5}}$') "
                        f"THEN CAST({port} AS INTEGER) BETWEEN 0 AND 65535 "
                        f"AND NOT list_contains(%s, CAST({port} AS INTEGER)) "
                        "ELSE FALSE END"
                    )
                    params.append(list(exclude_dst_ports))
                endpoints.append("(" + " AND ".join(filters) + ")")
            where.append("(" + " OR ".join(endpoints) + ")")
        # 精确计数与读取共用同一 WHERE，避免总数与分页的可见范围不同。
        if count_only:
            sql = f"WITH nodes AS ({self.NODE_SQL}) SELECT COUNT(*) FROM event_table e JOIN nodes s ON s.index_id::text=e.src_index_id JOIN nodes d ON d.index_id::text=e.dst_index_id WHERE {' AND '.join(where)}"
            return self.connection.execute(sql, params).fetchone()[0]
        sql = f"WITH nodes AS ({self.NODE_SQL}) SELECT {key},s.node_uuid,d.node_uuid,e.operation,e.timestamp_rec,e._id FROM event_table e JOIN nodes s ON s.index_id::text=e.src_index_id JOIN nodes d ON d.index_id::text=e.dst_index_id WHERE {' AND '.join(where)} ORDER BY e.timestamp_rec,{key} LIMIT %s"
        rows = self.connection.execute(sql, params + [limit]).fetchall()
        return [
            Edge(
                edge_id=r[0],
                src_uuid="node:" + r[1],
                dst_uuid="node:" + r[2],
                relation=r[3],
                event_ns=r[4],
                source_row_key=str(r[5]),
            )
            for r in rows
        ]

    def scan(self, start, end, after=None, limit=100):
        return self._read(Visibility(end), start, end, after=after, limit=limit)

    def query(
        self,
        visible,
        start,
        end,
        seeds=None,
        direction="both",
        relations=(),
        after=None,
        limit=100,
        node_types=(),
        dst_addr=None,
        exclude_dst_ports=(),
    ):
        return self._read(
            visible,
            start,
            end,
            seeds,
            direction,
            relations,
            after,
            limit,
            node_types=node_types,
            dst_addr=dst_addr,
            exclude_dst_ports=exclude_dst_ports,
        )

    # 输入与 query 相同的范围和过滤条件；输出匹配事件总数，不加载事件正文。
    def count_events(
        self,
        visible,
        start,
        end,
        seeds=None,
        direction="both",
        relations=(),
        node_types=(),
        dst_addr=None,
        exclude_dst_ports=(),
    ):
        return self._read(
            visible,
            start,
            end,
            seeds,
            direction,
            relations,
            node_types=node_types,
            dst_addr=dst_addr,
            exclude_dst_ports=exclude_dst_ports,
            count_only=True,
        )

    def node_record(self, uuid, visible):
        """Resolve the original index only through already-visible graph events.

        A raw UUID can occur in different upstream node tables. An unrelated or
        future table row must not make the currently visible entity ambiguous.
        Multiple visible indices remain an error; never choose an arbitrary row.
        """
        intervals = " OR ".join(self.SOURCE_DAY_SQL for _ in self.date_intervals)
        branches = [
            f"(SELECT 1 FROM event_table e WHERE e.{endpoint}=n.index_id::text "
            f"AND e.timestamp_rec < %s AND list_contains(%s, e.operation) AND ({intervals}) "
            "ORDER BY e.timestamp_rec LIMIT 1)"
            for endpoint in ("src_index_id", "dst_index_id")
        ]
        parameters = [
            visible.event_ns,
            list(self.relations),
            *[x for pair in self.date_intervals for x in pair],
        ]
        rows = self.connection.execute(
            f"WITH nodes AS ({self.NODE_SQL}) "
            "SELECT n.index_id,n.kind,n.attrs FROM nodes n WHERE n.node_uuid=%s "
            f"AND EXISTS ({' UNION ALL '.join(branches)})",
            [uuid.removeprefix("node:"), *parameters, *parameters],
        ).fetchall()
        if not rows:
            raise ValueError("entity is not visible")
        if len(rows) != 1:
            raise ValueError("ambiguous visible source UUID")
        index_id, kind, attrs = rows[0]
        return index_id, kind, json.loads(attrs)

    def node(self, uuid, visible):
        _, kind, attrs = self.node_record(uuid, visible)
        return Node(node_uuid=uuid, node_type=kind, attributes=attrs)

    # source_pk=pk) if e.edge_id == edge_id), None)。
    def edge(self, edge_id, visible):
        # Exact index lookup first; subsequent query enforces whitelist/dates/prefix.
        try:
            pk = int(edge_id.rsplit(":", 1)[1])
        except (ValueError, IndexError):
            return None
        row = self.connection.execute(
            "SELECT timestamp_rec FROM event_table WHERE _id=%s", (pk,)
        ).fetchone()
        if row is None:
            return None
        return next(
            (
                e
                for e in self._read(visible, row[0], row[0] + 1, limit=1, source_pk=pk)
                if e.edge_id == edge_id
            ),
            None,
        )

    def close(self):
        self.connection.close()


# 管理固定数据分区、公开元数据与评估专用划分清单。


# Agent 数据划分只定义数据集成员，不重复维护攻击数量。
_split_config = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/experiment.yaml").read_text())
source_TRAIN = tuple(_split_config["train_partitions"])
source_TEST = tuple(_split_config["test_partitions"])


# ── 固定公开元数据与日期划分 ──
def upstream_config(root):
    root = Path(root)
    source = root / "pidsmaker/config/config.py"
    # This is inert data extraction, never an import or execution. A private
    # metadata archive suffices; no external Python package/git checkout is used.
    module = ast.parse(source.read_text())
    for node in module.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "DATASET_DEFAULT_CONFIG"
            for t in node.targets
        ):
            config = ast.literal_eval(node.value)
            # Index by physical database name: that is the HF directory name and
            # the dataset identifier used by this repository. The upstream config
            # keys are not always identical (e.g. optc_h201 -> optc_201).
            return {str(item["database"]).lower(): item for item in config.values()}
    raise ValueError("upstream dataset configuration unavailable")


def public_dataset(partition):
    """Return a fresh public dataset dictionary without any GT fields."""
    if partition not in source_TRAIN and partition not in source_TEST:
        raise ValueError("partition is outside the frozen v3 split")
    path = Path(__file__).parent / "metadata/dataset_public.json"
    metadata = json.loads(path.read_text())
    return metadata["datasets"][partition]


def public_platform(partition):
    """Public host OS stated in the official PIDSMaker dataset README.

    Source: https://github.com/ubc-provenance/PIDSMaker at PIN above,
    README dataset descriptions: CADETS FreeBSD; THEIA/TRACE Linux;
    CLEARSCOPE Android; FIVEDIRECTIONS and OpTC Windows. No GT fields.
    """
    if partition not in source_TRAIN and partition not in source_TEST:
        raise ValueError("partition is outside the frozen v3 split")
    systems = {
        "cadets": "FreeBSD",
        "theia": "Linux",
        "trace": "Linux",
        "clearscope": "Android",
        "fivedirections": "Windows",
        "optc": "Windows",
    }
    return systems[partition.split("_", 1)[0]]


def build_split_manifest(root):
    root = Path(root)
    cfg = upstream_config(root)
    partitions = []
    all_ids, all_hashes = set(), set()
    # 分别构建训练与保留测试划分，核对官方活动数量。
    for role, expected in [("agent_train", source_TRAIN), ("agent_test", source_TEST)]:
        for name in expected:
            item = cfg[name]
            paths = item["ground_truth_relative_path"]
            dates = [item[k] for k in ["train_dates", "val_dates", "test_dates"]]
            if any(
                set(a) & set(b) for i, a in enumerate(dates) for b in dates[i + 1 :]
            ):
                raise ValueError("upstream split overlap")
            campaigns = []
            times = {r[0]: r[1:] for r in item["attack_to_time_window"]}
            for rel in paths:
                path = root / "Ground_Truth/orthrus" / rel
                checksum = file_hash(path)
                with path.open() as handle:
                    uuids = {row[0] for row in csv.reader(handle) if row}
                if (
                    not uuids
                    or rel in all_ids
                    or checksum in all_hashes
                    or rel not in times
                ):
                    raise ValueError("invalid or overlapping campaign")
                all_ids.add(rel)
                all_hashes.add(checksum)
                campaigns.append(
                    {
                        "campaign_id": rel,
                        "file_hash": checksum,
                        "uuid_count": len(uuids),
                        "attack_start_ns": eastern_ns(times[rel][0]),
                        "attack_end_ns": eastern_ns(times[rel][1]),
                    }
                )
            partitions.append(
                {
                    "partition": name,
                    "split_role": role,
                    "train_dates": dates[0],
                    "validation_dates": dates[1],
                    "test_dates": dates[2],
                    "campaigns": campaigns,
                    "unselected_attack_windows": sorted(set(times) - set(paths)),
                }
            )
    return {
        "ground_truth_version": "orthrus",
        "train_campaigns": sum(len(p["campaigns"]) for p in partitions if p["split_role"] == "agent_train"),
        "test_campaigns": sum(len(p["campaigns"]) for p in partitions if p["split_role"] == "agent_test"),
        "partitions": partitions,
    }


def public_partition(hidden_partition):
    return {
        k: v
        for k, v in hidden_partition.items()
        if k not in {"campaigns", "unselected_attack_windows"}
    }


def source_relations(partition):
    """使用固定关系白名单，不读取另一份Python源码。"""
    public_dataset(partition)
    relations = rel2id_optc if partition.startswith("optc_") else rel2id_darpa_tc
    return sorted(k for k in relations if isinstance(k, str))


# 管理候选特征导出的公开来源身份与缓存产物。


# 声明候选来源导出使用的数据库参数。
# 类型职责：以声明字段保存 ExportDatabase 配置／状态；字段含义见下方逐项说明。
# 声明候选特征视图的导出配置。
# 类型职责：以声明字段保存 SourceExport 配置／状态；字段含义见下方逐项说明。
class SourceExport(Strict):
    public_source_manifest: Path
    window_ns: int = Field(gt=0)


def validate_public_manifest(path):
    TRAIN = source_TRAIN
    TEST = source_TEST

    path = Path(path)
    manifest = json.loads(path.read_text())
    expected = []
    for partition in [*TRAIN, *TEST]:
        metadata = public_dataset(partition)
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
    validate_public_manifest(manifest_path)
    return {
        "snapshot_id": source.snapshot_id,
        "public_source_manifest": str(Path(manifest_path).resolve()),
    }


# 校验导出索引与各视图文件的一致性。


# 计算候选特征输入的依赖身份。


# 构建或复用经过校验的候选来源导出。


# Derived from https://github.com/ubc-provenance/PIDSMaker
# Commit: 32602734bc9f896be5fc0f03f0a185c967cd6624
# Original path: pidsmaker/utils/dataset_utils.py
# License: Apache-2.0; see LICENSE in this component directory.
# Project modifications: Local namespace; retain original algorithms. Trusted graph cache loads explicitly allow object deserialization.

# The directions of the following edge types need to be reversed

# The following edges are not considered to construct the
# temporal graph for experiments.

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


# TODO: add possible events for other datasets (i.e., with different edges)

ntype2id = {
    1: "subject",
    "subject": 1,
    2: "file",
    "file": 2,
    3: "netflow",
    "netflow": 3,
}

optc_datasets = {"optc_201", "optc_501", "optc_051"}


def decrement_dict(d):
    return {
        k - 1 if isinstance(k, int) else k: v - 1 if isinstance(v, int) else v
        for k, v in d.items()
    }


# ── 关系和节点类型映射 ──
# decrement_dict(rel2id_darpa_tc) if from_zero else rel2id_darpa_tc。
def get_rel2id(cfg, from_zero=False):
    dataset_name = cfg.dataset.name.lower()

    if dataset_name in optc_datasets:
        return decrement_dict(rel2id_optc) if from_zero else rel2id_optc
    else:
        return decrement_dict(rel2id_darpa_tc) if from_zero else rel2id_darpa_tc


def get_node_map(from_zero=False):
    if from_zero:
        return decrement_dict(ntype2id)
    return ntype2id


# cfg.dataset.num_edge_types。
def get_num_edge_type(cfg):
    dataset_name = cfg.dataset.name.lower()

    if (
        dataset_name not in optc_datasets
        and "edge_type_triplet" in cfg.batching.edge_features
    ):
        return sum(len(events) for events in possible_events_darpa_tc.values())
    return cfg.dataset.num_edge_types


# 从原始图事件冻结完整节点总体，供独立评估使用。


def collect_day(connection, start, end, relations, nodes):
    sql = f"""WITH endpoints AS (
        SELECT DISTINCT src_index_id AS index_id FROM event_table e
        WHERE {DatasetAdapter.SOURCE_DAY_SQL}
          AND list_contains(%s, e.operation)
        UNION
        SELECT DISTINCT dst_index_id FROM event_table e
        WHERE {DatasetAdapter.SOURCE_DAY_SQL}
          AND list_contains(%s, e.operation)
    ), nodes AS ({DatasetAdapter.NODE_SQL})
    SELECT e.index_id,n.node_uuid FROM endpoints e
    LEFT JOIN nodes n ON n.index_id::text=e.index_id"""
    indices = set()
    with connection.cursor(name="graph_universe_day") as cursor:
        cursor.itersize = 10000
        cursor.execute(sql, [start, end, list(relations)] * 2)
        for index_id, uuid in cursor:
            if uuid is None or not isinstance(uuid, str) or not uuid:
                raise ValueError("source event endpoint has no original UUID")
            if index_id in indices:
                raise ValueError("ambiguous endpoint index across original node tables")
            indices.add(index_id)
            nodes.add("node:" + uuid)
    return len(indices)


def export(source_path, store_root, data_root):
    root = Path(data_root).resolve()
    store_root = Path(store_root).resolve()
    if root not in store_root.parents:
        raise ValueError("data-disk artifact root required")
    source = json.loads(Path(source_path).read_text())
    partition = source["partition"]
    if partition not in source_TRAIN or source.get("status") not in {
        "RESTORED_VERIFIED",
        "PARQUET_READY",
    }:
        raise ValueError("ready Agent-Train source receipt required")
    dates = [date_bounds(d) for d in public_dataset(partition)["test_dates"]]
    relations = source_relations(partition)
    identity = {
        "snapshot_id": source["snapshot_id"],
        "partition": partition,
        "dates": dates,
        "relations": relations,
        "implementation_hash": file_hash(__file__),
        "adapter_hash": file_hash(Path(__file__)),
    }
    store = ArtifactStore(store_root)
    key = store.key("mixed_graph_universe", identity, {})
    if store.state(key) == "COMPLETE":
        path, _ = store.read(key)
        return {
            "key": key,
            "path": str(path / "nodes.json"),
            "hash": file_hash(path / "nodes.json"),
        }
    adapter = DatasetAdapter(partition, dates, relations, source["snapshot_id"])
    try:
        # 在原子产物构建上下文内汇总完整图节点集合。
        with store.build("mixed_graph_universe", identity, {}) as (_, work):
            if dataset_schema_text(partition) != source["schema"]:
                raise ValueError("dataset schema changed")
            nodes, days = set(), []
            for start, end in dates:
                count = collect_day(adapter.connection, start, end, relations, nodes)
                days.append(
                    {"start_ns": start, "end_ns": end, "endpoint_indices": count}
                )
                print(
                    json.dumps(
                        {
                            "partition": partition,
                            "day_completed": start,
                            "unique_nodes_so_far": len(nodes),
                        }
                    ),
                    flush=True,
                )
            if not nodes:
                raise ValueError("complete mixed graph has no nodes")
            atomic_json(work / "nodes.json", sorted(nodes))
            atomic_json(
                work / "scope.json",
                {
                    **identity,
                    "node_count": len(nodes),
                    "days": days,
                    "uses_ground_truth": False,
                    "uses_predictions": False,
                    "source_day_boundary": "open",
                    "replay_window_boundary": "half_open",
                },
            )
    finally:
        adapter.close()
    path, _ = store.read(key)
    return {
        "key": key,
        "path": str(path / "nodes.json"),
        "hash": file_hash(path / "nodes.json"),
    }


# ── 原方法标识、时间和文件映射 ──
def stringtomd5(originstr):
    """生成 UTF-8 字符串的 SHA-256 十六进制摘要。

    函数名沿用原生检测器接口；实际算法不是 MD5，不能更换摘要算法。

    Args:
        originstr: String to hash

    Returns:
        str: Hexadecimal hash digest
    """
    originstr = originstr.encode("utf-8")
    signaturemd5 = hashlib.sha256()
    signaturemd5.update(originstr)
    return signaturemd5.hexdigest()


def ns_time_to_datetime_US(ns):
    """
    :param ns: int nano timestamp
    :return: datetime   format: 2013-10-10 23:40:00.000000000
    """
    import pytz

    tz = pytz.timezone("US/Eastern")
    dt = pytz.datetime.datetime.fromtimestamp(int(ns) // 1000000000, tz)
    s = dt.strftime("%Y-%m-%d %H:%M:%S")
    s += "." + str(int(int(ns) % 1000000000)).zfill(9)
    return s


def datetime_to_ns_time_US(date):
    """
    :param date: str   format: %Y-%m-%d %H:%M:%S   e.g. 2013-10-10 23:40:00
    :return: nano timestamp
    """
    import pytz

    tz = pytz.timezone("US/Eastern")
    timeArray = time.strptime(date, "%Y-%m-%d %H:%M:%S")
    dt = datetime.fromtimestamp(mktime(timeArray))
    timestamp = tz.localize(dt)
    timestamp = timestamp.timestamp()
    timeStamp = timestamp * 1000000000
    return int(timeStamp)


def init_database_connection(cfg):
    connection = ParquetConnection(dataset_dir(cfg.dataset.name))
    return connection.cursor(), connection


def get_all_files_from_folders(base_dir: str, folders: list[str]):
    paths = [
        os.path.abspath(os.path.join(base_dir, sub, f))
        for sub in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, sub)) and sub in folders
        for f in os.listdir(os.path.join(base_dir, sub))
    ]
    paths.sort(key=lambda f: int("".join(filter(str.isdigit, f))))
    return paths


def get_all_graphs_for_dates(base_dir: str, dates: list[str]):
    return get_all_files_from_folders(base_dir, [f"graph_{date}" for date in dates])


def get_split_to_files(cfg, base_dir):
    return {
        "train": get_all_graphs_for_dates(base_dir, cfg.dataset.train_dates),
        "val": get_all_graphs_for_dates(base_dir, cfg.dataset.val_dates),
        "test": get_all_graphs_for_dates(base_dir, cfg.dataset.test_dates),
    }


def get_multi_datasets(cfg):
    # The main dataset should be always the first one
    multi_dataset = cfg.construction.multi_dataset
    multi_datasets = list(
        map(
            lambda x: x.strip(),
            multi_dataset.split("," if "," in multi_dataset else "-"),
        )
    )
    return [cfg.dataset.name] + [d for d in multi_datasets if d != cfg.dataset.name]


# 类型职责：以声明字段保存 _DatasetNodeSpace 配置／状态；字段含义见下方逐项说明。
@dataclass(frozen=True)
class _DatasetNodeSpace:
    config: dict
    messages: dict
    offset: int


# 'indexid2msg.pkl'), weights_only=False)。
def _load_node_messages(cfg):
    return load_tensor_artifact(
        os.path.join(cfg.construction._dicts_dir, "indexid2msg.pkl"), weights_only=False
    )


def _dataset_node_spaces(cfg):
    """按既有数据集顺序和最大索引累计偏移，保留原编号语义。"""
    from config import update_cfg_for_multi_dataset

    offset = 0
    for dataset in get_multi_datasets(cfg):
        cfg, _ = update_cfg_for_multi_dataset(cfg, dataset)
        messages = _load_node_messages(cfg)
        yield _DatasetNodeSpace(config=cfg, messages=messages, offset=offset)
        offset += max(map(int, messages))


# int(item[0])))。
def get_indexid2msg(cfg, gather_multi_dataset=False):
    """读取节点属性；偏移仅应用于内部数值索引，保留属性中的原始 UUID。"""
    if gather_multi_dataset:
        log(f"Multi-dataset order: {get_multi_datasets(cfg)}")
        messages = {}
        for space in _dataset_node_spaces(cfg):
            messages.update(
                {
                    str(int(key) + space.offset): value
                    for key, value in space.messages.items()
                }
            )
        return messages
    return dict(sorted(_load_node_messages(cfg).items(), key=lambda item: int(item[0])))


def get_split2nodes(cfg, gather_multi_dataset=False):
    """读取各划分节点索引，和属性映射共享同一数据集偏移。"""

    # 'split2nodes.pkl'), weights_only=False)。
    def load_split(config):
        return load_tensor_artifact(
            os.path.join(config.construction._dicts_dir, "split2nodes.pkl"),
            weights_only=False,
        )

    if gather_multi_dataset and "none" not in cfg.construction.multi_dataset:
        splits = defaultdict(set)
        for space in _dataset_node_spaces(cfg):
            for split, nodes in load_split(space.config).items():
                splits[split].update(str(int(node) + space.offset) for node in nodes)
        return splits
    return load_split(cfg)


# ── 训练与在线推理共用的固定窗口构图 ──


def fuse_window(edges, fuse=True, *, endpoints=None):
    """窗口内按节点对融合连续同关系边，保留稳定的图遍历顺序。

    默认使用公开 UUID；原生训练可显式提供索引键，不将索引冒充公开 UUID。
    """
    import networkx as nx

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


# 类型职责：按当前固定窗口构图并保留完成计数，不额外合并多个 Agent 窗口。
class NativeGraphBuffer:
    """固定事件时间窗口；计算批大小不参与闭图，不跨窗缓存事件。"""

    def __init__(self, construction, dates):
        self.span = int(construction.time_window_size * 60_000_000_000)
        if self.span != AGENT_WINDOW_NS:
            raise ValueError("detector graph requires fixed 900s windows")
        self.fuse = construction.fuse_edge
        self.days = SourceCalendar.from_dates(dates)
        self.reset()

    def reset(self):
        self.completed = 0

    def advance(self, start, end, edges):
        if end - start != self.span or start % self.span:
            raise ValueError("unaligned detector window")
        if self.days.source_day(start, end) is None:
            raise ValueError("detector window outside selected source dates")
        self.completed += 1
        if edges:
            raw = list(edges)
            yield fuse_window(raw, self.fuse), raw

    def status(self):
        return {
            "state": "complete",
            "pending_events": 0,
            "completed_graphs": self.completed,
        }
