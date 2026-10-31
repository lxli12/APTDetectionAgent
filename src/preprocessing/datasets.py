"""公开数据范围、只读数据库查询、日期与图文件定位。"""

from __future__ import annotations

from zoneinfo import ZoneInfo

from datetime import datetime, timedelta
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from time import mktime
import ast
import csv
import hashlib
import json
import os
import shutil
import tempfile
import time
import urllib.request

from psycopg.conninfo import make_conninfo
from pydantic import Field

from artifacts import ArtifactStore
from env.schemas import AGENT_WINDOW_NS, Edge, Node, Strict
from runtime_metrics import log
from storage import atomic_json, digest, file_hash, load_tensor_artifact


def eastern_ns(value):
    """按上游美东本地时间解释日期，保留夏令时边界。"""
    dt = datetime.fromisoformat(value).replace(tzinfo=ZoneInfo("US/Eastern"))
    return int(dt.timestamp()) * 1_000_000_000


def date_bounds(date):
    dt = datetime.fromisoformat(date)
    return eastern_ns(dt.isoformat()), eastern_ns((dt + timedelta(days=1)).isoformat())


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


# 对原始 PostgreSQL 图表提供只读查询、时间门控与稳定分页。


# ── 可见范围与数据访问 ──
# 封装完整已释放窗口的右开事件时间边界。
@dataclass(frozen=True)
class Visibility:
    event_ns: int
    # Strict, exclusive event-time boundary of a complete released window.

    # 判断事件是否满足当前可见性约束。
    def allows(self, edge):
        return edge.event_ns < self.event_ns


# 将原始数据库记录映射为公共节点和事件合同。
class DatasetAdapter:
    # Official PIDSMaker day graphs exclude both day boundaries. Replay/query
    # windows remain half-open within that fixed event population.
    SOURCE_DAY_SQL = "(e.timestamp_rec > %s AND e.timestamp_rec < %s)"
    production = True
    NODE_SQL = """SELECT node_uuid, hash_id, index_id, 'file' AS kind, jsonb_build_object('path',path) AS attrs FROM file_node_table
    UNION ALL SELECT node_uuid, hash_id, index_id, 'subject', jsonb_build_object('path',path,'cmd',cmd) FROM subject_node_table
    UNION ALL SELECT node_uuid, hash_id, index_id, 'netflow', jsonb_build_object('src_addr',src_addr,'src_port',src_port,'dst_addr',dst_addr,'dst_port',dst_port) FROM netflow_node_table"""

    def __init__(
        self, dsn, partition, date_intervals, relations, snapshot_id, dump_hash
    ):
        import psycopg

        if (
            not date_intervals
            or not relations
            or not snapshot_id
            or not dump_hash.startswith("sha256:")
        ):
            raise ValueError(
                "pinned snapshot, graph dates and relation whitelist required"
            )
        self.partition, self.date_intervals, self.relations = (
            partition,
            date_intervals,
            tuple(relations),
        )
        self.snapshot_id, self.dump_hash = snapshot_id, dump_hash
        self.connection = psycopg.connect(dsn)
        # 初始化时核验数据库约束，失败则关闭已建立的连接。
        try:
            self.connection.execute(
                "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
            )
            # The DB role must independently have SELECT only; READ ONLY is defense in depth.
            dangerous = self.connection.execute(
                "SELECT rolsuper, rolcreaterole, rolcreatedb FROM pg_roles WHERE rolname=current_user"
            ).fetchone()
            if any(dangerous):
                raise ValueError("tool database role must be unprivileged")
            for table in [
                "event_table",
                "file_node_table",
                "subject_node_table",
                "netflow_node_table",
            ]:
                for privilege in ["INSERT", "UPDATE", "DELETE", "TRUNCATE"]:
                    if self.connection.execute(
                        "SELECT has_table_privilege(current_user,%s,%s)",
                        (table, privilege),
                    ).fetchone()[0]:
                        raise ValueError("tool role has write privileges")
        except BaseException:
            self.close()
            raise

    # 在只读数据库连接上执行参数化查询。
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
    ):
        # event_uuid is stable upstream; repeated UUID rows are disambiguated by the
        # immutable source PK. ID preserves original UUID and is stable across pages.
        where = [
            "e.timestamp_rec >= %s",
            "e.timestamp_rec < %s",
            "e.operation = ANY(%s)",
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
            where.append(f"(e.timestamp_rec,{key}) > (%s,%s)")
            params += list(after)
        if seeds is not None:
            raw = [s.removeprefix("node:") for s in seeds]
            clauses = []
            if direction in ("both", "forward"):
                clauses.append("s.node_uuid = ANY(%s)")
                params.append(raw)
            if direction in ("both", "backward"):
                clauses.append("d.node_uuid = ANY(%s)")
                params.append(raw)
            where.append("(" + " OR ".join(clauses) + ")")
        # PostgreSQL 17 otherwise materializes this twice-referenced union,
        # preventing indexed endpoint lookup even for a tiny time-gated page.
        sql = f"WITH nodes AS NOT MATERIALIZED ({self.NODE_SQL}) SELECT {key},s.node_uuid,d.node_uuid,e.operation,e.timestamp_rec,e._id FROM event_table e JOIN nodes s ON s.index_id::text=e.src_index_id JOIN nodes d ON d.index_id::text=e.dst_index_id WHERE {' AND '.join(where)} ORDER BY e.timestamp_rec,{key} LIMIT %s"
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

    # 按稳定顺序分页扫描指定时间范围的原始事件。
    def scan(self, start, end, after=None, limit=100):
        return self._read(Visibility(end), start, end, after=after, limit=limit)

    # 按节点、方向和关系筛选已可见事件。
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
    ):
        return self._read(
            visible, start, end, seeds, direction, relations, after, limit
        )

    # 仅通过已可见事件解析 UUID 对应的原始节点记录。
    def node_record(self, uuid, visible):
        """Resolve the original index only through already-visible graph events.

        A raw UUID can occur in different upstream node tables. An unrelated or
        future table row must not make the currently visible entity ambiguous.
        Multiple visible indices remain an error; never choose an arbitrary row.
        """
        intervals = " OR ".join(self.SOURCE_DAY_SQL for _ in self.date_intervals)
        branches = [
            f"(SELECT 1 FROM event_table e WHERE e.{endpoint}=n.index_id::text "
            f"AND e.timestamp_rec < %s AND e.operation=ANY(%s) AND ({intervals}) "
            "ORDER BY e.timestamp_rec LIMIT 1)"
            for endpoint in ("src_index_id", "dst_index_id")
        ]
        parameters = [
            visible.event_ns,
            list(self.relations),
            *[x for pair in self.date_intervals for x in pair],
        ]
        rows = self.connection.execute(
            f"WITH nodes AS NOT MATERIALIZED ({self.NODE_SQL}) "
            "SELECT n.index_id,n.kind,n.attrs FROM nodes n WHERE n.node_uuid=%s "
            f"AND EXISTS ({' UNION ALL '.join(branches)})",
            [uuid.removeprefix("node:"), *parameters, *parameters],
        ).fetchall()
        if not rows:
            raise ValueError("entity is not visible")
        if len(rows) != 1:
            raise ValueError("ambiguous visible source UUID")
        return rows[0]

    # 将原始节点属性转换为公共节点对象。
    def node(self, uuid, visible):
        _, kind, attrs = self.node_record(uuid, visible)
        return Node(node_uuid=uuid, node_type=kind, attributes=attrs)

    # 按事件标识查询可见的原始边记录。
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

    # 关闭适配器持有的数据库连接。
    def close(self):
        self.connection.close()


# 管理固定数据分区、公开元数据与评估专用划分清单。


source_PIN = "32602734bc9f896be5fc0f03f0a185c967cd6624"
source_SOURCE_CONFIG_HASH = (
    "sha256:ac110ed9157ea094d6fd1e17a1375a0bee503b80198555953f69158d89033df8"
)
EFFECTIVE_LABELS_HASH = (
    "sha256:b0c189d5a50cbe495b9ed3b85945182de15a209a53255aa875a6cf335b044bea"
)
PUBLIC_METADATA_HASH = (
    "sha256:47fcc3a876746b67319e4f3942c9f3b0f872648ada9aab5aef2e6178535fb7de"
)
# 固定训练分区及其有效攻击活动数量，供划分校验使用。
source_TRAIN = {
    "CADETS_E3": 3,
    "THEIA_E3": 2,
    "CLEARSCOPE_E3": 1,
    "FIVEDIRECTIONS_E3": 2,
    "TRACE_E3": 3,
    "FIVEDIRECTIONS_E5": 4,
    "optc_h201": 1,
    "optc_h501": 1,
}
source_TEST = {"CADETS_E5": 2, "THEIA_E5": 1, "CLEARSCOPE_E5": 2, "optc_h051": 1}


# ── 固定公开元数据与日期划分 ──
# 读取固定来源配置，并以字面量方式提取数据声明。
def upstream_config(root):
    root = Path(root)
    source = root / "pidsmaker/config/config.py"
    if source.is_symlink() or file_hash(source) != source_SOURCE_CONFIG_HASH:
        raise ValueError(
            "private dataset metadata differs from verified official source"
        )
    # This is inert data extraction, never an import or execution. A private
    # metadata archive suffices; no external Python package/git checkout is used.
    module = ast.parse(source.read_text())
    for node in module.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "DATASET_DEFAULT_CONFIG"
            for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError("upstream dataset configuration unavailable")


# 返回不含真实标签字段的独立公开数据配置。
def public_dataset(partition):
    """Return a fresh public dataset dictionary without any GT fields."""
    if partition not in source_TRAIN and partition not in source_TEST:
        raise ValueError("partition is outside the frozen v3 split")
    path = Path(__file__).parent / "metadata/dataset_public.json"
    if file_hash(path) != PUBLIC_METADATA_HASH:
        raise ValueError("public source metadata changed from official values")
    metadata = json.loads(path.read_text())
    if metadata["source_commit"] != source_PIN:
        raise ValueError("public dataset metadata provenance mismatch")
    return metadata["datasets"][partition]


# 查询分区对应的公开操作系统类型。
def public_platform(partition):
    """Public host OS stated in the official PIDSMaker dataset README.

    Source: https://github.com/ubc-provenance/PIDSMaker at PIN above,
    README dataset descriptions: CADETS FreeBSD; THEIA/TRACE Linux;
    CLEARSCOPE Android; FIVEDIRECTIONS and OpTC Windows. No GT fields.
    """
    if partition not in source_TRAIN and partition not in source_TEST:
        raise ValueError("partition is outside the frozen v3 split")
    systems = {
        "CADETS": "FreeBSD",
        "THEIA": "Linux",
        "TRACE": "Linux",
        "CLEARSCOPE": "Android",
        "FIVEDIRECTIONS": "Windows",
        "optc": "Windows",
    }
    return systems[partition.split("_", 1)[0]]


# 依据固定数据声明构建训练与测试划分清单。
def build_split_manifest(root):
    root = Path(root)
    cfg = upstream_config(root)
    partitions = []
    all_ids, all_hashes = set(), set()
    # 分别构建训练与保留测试划分，核对官方活动数量。
    for role, expected in [("agent_train", source_TRAIN), ("agent_test", source_TEST)]:
        for name, count in expected.items():
            item = cfg[name]
            paths = item["ground_truth_relative_path"]
            if len(paths) != count:
                raise ValueError(f"campaign count mismatch: {name}")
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
                    "database": item["database"],
                    "train_dates": dates[0],
                    "validation_dates": dates[1],
                    "test_dates": dates[2],
                    "campaigns": campaigns,
                    "unselected_attack_windows": sorted(set(times) - set(paths)),
                }
            )
    labels = {
        c["campaign_id"]: c["file_hash"] for p in partitions for c in p["campaigns"]
    }
    if digest(labels) != EFFECTIVE_LABELS_HASH:
        raise ValueError("effective ground truth differs from verified official files")
    return {
        "upstream_commit": source_PIN,
        "source_config_hash": source_SOURCE_CONFIG_HASH,
        "ground_truth_version": "orthrus",
        "train_campaigns": 17,
        "test_campaigns": 6,
        "partitions": partitions,
    }


# 提取可供运行环境使用的公开分区信息。
def public_partition(hidden_partition):
    return {
        k: v
        for k, v in hidden_partition.items()
        if k not in {"campaigns", "unselected_attack_windows"}
    }


# 以数据方式读取固定版本的关系类型白名单。
def source_relations(partition):
    """使用固定关系白名单，不读取另一份Python源码。"""
    public_dataset(partition)
    relations = rel2id_optc if partition.startswith("optc_") else rel2id_darpa_tc
    return sorted(k for k in relations if isinstance(k, str))


# 管理候选特征导出的公开来源身份与缓存产物。


# 声明候选来源导出使用的数据库参数。
class ExportDatabase(Strict):
    dsn_env: str = Field(min_length=1)
    relations: list[str] = Field(min_length=1)


# 声明候选特征视图的导出配置。
class SourceExport(Strict):
    public_source_manifest: Path
    public_source_manifest_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    database: ExportDatabase
    window_ns: int = Field(gt=0)


# 检查来源清单只包含允许的公开数据字段。
def validate_public_manifest(path, expected_hash):
    PIN = source_PIN
    SOURCE_CONFIG_HASH = source_SOURCE_CONFIG_HASH
    TRAIN = source_TRAIN
    TEST = source_TEST

    path = Path(path)
    if not path.is_absolute() or path.is_symlink() or file_hash(path) != expected_hash:
        raise ValueError("public source manifest differs from pinned input")
    manifest = json.loads(path.read_text())
    expected = []
    for partition in [*TRAIN, *TEST]:
        metadata = public_dataset(partition)
        expected.append(
            {
                "partition": partition,
                "split_role": "agent_train" if partition in TRAIN else "agent_test",
                "database": metadata["database"],
                "train_dates": metadata["train_dates"],
                "validation_dates": metadata["val_dates"],
                "test_dates": metadata["test_dates"],
            }
        )
    if (
        set(manifest) != {"upstream_commit", "source_config_hash", "partitions"}
        or manifest["upstream_commit"] != PIN
        or manifest["source_config_hash"] != SOURCE_CONFIG_HASH
        or not isinstance(manifest["partitions"], list)
        or sorted(manifest["partitions"], key=lambda p: p["partition"])
        != sorted(expected, key=lambda p: p["partition"])
    ):
        raise ValueError(
            "public source manifest differs from official metadata/date contract"
        )
    return manifest


# 汇总分区、配置和来源指纹以确定导出身份。
def make_source_identity(source, manifest_path, manifest_hash):
    SOURCE_CONFIG_HASH = source_SOURCE_CONFIG_HASH

    validate_public_manifest(manifest_path, manifest_hash)
    if source.source_config_hash != SOURCE_CONFIG_HASH:
        raise ValueError("source configuration differs from official metadata")
    return {
        "snapshot_id": source.snapshot_id,
        "dump_hash": source.dump_hash,
        "source_config_hash": source.source_config_hash,
        "public_source_manifest": str(Path(manifest_path).resolve()),
        "public_source_manifest_hash": manifest_hash,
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

optc_datasets = {"optc_h201", "optc_h501", "optc_h051"}


# 按规则更新计数字典。
def decrement_dict(d):
    return {
        k - 1 if isinstance(k, int) else k: v - 1 if isinstance(v, int) else v
        for k, v in d.items()
    }


# ── 关系和节点类型映射 ──
# 读取数据集关系到类型编号的映射。
def get_rel2id(cfg, from_zero=False):
    dataset_name = cfg.dataset.name.lower()

    if dataset_name in optc_datasets:
        return decrement_dict(rel2id_optc) if from_zero else rel2id_optc
    else:
        return decrement_dict(rel2id_darpa_tc) if from_zero else rel2id_darpa_tc


# 读取节点类型编号映射。
def get_node_map(from_zero=False):
    if from_zero:
        return decrement_dict(ntype2id)
    return ntype2id


# 返回关系类型数量。
def get_num_edge_type(cfg):
    dataset_name = cfg.dataset.name.lower()

    if (
        dataset_name not in optc_datasets
        and "edge_type_triplet" in cfg.batching.edge_features
    ):
        return sum(len(events) for events in possible_events_darpa_tc.values())
    return cfg.dataset.num_edge_types


# 下载并校验固定版本的私有评估元数据。


# ── 原始来源准备与导出 ──
# 在新的私有目录发布通过指纹校验的官方配置和标签文件。
def prepare(output, fetch=None):
    output = Path(output).absolute()
    if output.exists():
        raise FileExistsError("private metadata destination must be new")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".private-source-", dir=output.parent))
    base = f"https://raw.githubusercontent.com/ubc-provenance/PIDSMaker/{source_PIN}/"

    # 下载单个固定来源文件并保存到目标目录。
    def download(relative):
        path = temporary / relative
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        if fetch is None:
            request = urllib.request.Request(
                base + relative,
                headers={"User-Agent": "APTDetectionAgent-source-preparation"},
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                content = response.read()
        else:
            content = fetch(relative)
        path.write_bytes(content)
        path.chmod(0o600)

    try:
        download("pidsmaker/config/config.py")
        config = upstream_config(temporary)
        for partition in [
            *source_TRAIN,
            *source_TEST,
        ]:
            for relative in config[partition]["ground_truth_relative_path"]:
                if Path(relative).is_absolute() or ".." in Path(relative).parts:
                    raise ValueError("invalid official metadata path")
                download("Ground_Truth/orthrus/" + relative)
        manifest = build_split_manifest(temporary)
        atomic_json(temporary / "source_manifest.json", manifest)
        (temporary / "source_manifest.json").chmod(0o600)
        for path in temporary.rglob("*"):
            if path.is_file():
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())
        os.rename(temporary, output)
        return manifest
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


# 从原始图事件冻结完整节点总体，供独立评估使用。


# 收集单日白名单事件两端的原始节点 UUID。
def collect_day(connection, start, end, relations, nodes):
    sql = f"""WITH endpoints AS (
        SELECT DISTINCT v.index_id FROM event_table e
        CROSS JOIN LATERAL (VALUES (e.src_index_id),(e.dst_index_id)) v(index_id)
        WHERE {DatasetAdapter.SOURCE_DAY_SQL}
          AND e.operation=ANY(%s)
    ), nodes AS NOT MATERIALIZED ({DatasetAdapter.NODE_SQL})
    SELECT e.index_id,n.node_uuid FROM endpoints e
    LEFT JOIN nodes n ON n.index_id::text=e.index_id"""
    indices = set()
    with connection.cursor(name="graph_universe_day") as cursor:
        cursor.itersize = 10000
        cursor.execute(sql, (start, end, relations))
        for index_id, uuid in cursor:
            if uuid is None or not isinstance(uuid, str) or not uuid:
                raise ValueError("source event endpoint has no original UUID")
            if index_id in indices:
                raise ValueError("ambiguous endpoint index across original node tables")
            indices.add(index_id)
            nodes.add("node:" + uuid)
    return len(indices)


# 导出指定分区的完整图节点集合及来源清单。
def export(source_path, credentials, store_root, data_root, timeout_ms=3600000):
    root = Path(data_root).resolve()
    store_root = Path(store_root).resolve()
    if root not in store_root.parents or timeout_ms <= 0:
        raise ValueError("positive timeout and data-disk artifact root required")
    source = json.loads(Path(source_path).read_text())
    partition = source["partition"]
    if (
        partition not in source_TRAIN
        or source.get("status") != "RESTORED_VERIFIED"
        or source.get("upstream_commit") != source_PIN
        or source.get("source_config_hash") != source_SOURCE_CONFIG_HASH
    ):
        raise ValueError("pinned verified Agent-Train snapshot required")
    dump = Path(source["dump_path"]).resolve()
    if root not in dump.parents or file_hash(dump) != source["dump_hash"]:
        raise ValueError("source dump integrity or storage mismatch")
    dates = [date_bounds(d) for d in public_dataset(partition)["test_dates"]]
    relations = source_relations(partition)
    identity = {
        "source_receipt_hash": file_hash(source_path),
        "snapshot_id": source["snapshot_id"],
        "dump_hash": source["dump_hash"],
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
    auth_path = Path(credentials)
    if auth_path.stat().st_mode & 0o077:
        raise PermissionError("protected database credentials required")
    auth = json.loads(auth_path.read_text())
    dsn = make_conninfo(
        host="127.0.0.1",
        port=5432,
        dbname=source["database"],
        user=auth["user"],
        password=auth["password"],
        options=f"-c statement_timeout={timeout_ms}",
    )
    adapter = DatasetAdapter(
        dsn, partition, dates, relations, source["snapshot_id"], source["dump_hash"]
    )
    try:
        # 在原子产物构建上下文内汇总完整图节点集合。
        with store.build("mixed_graph_universe", identity, {}) as (_, work):
            schema = adapter.connection.execute(
                "SELECT table_name,column_name,data_type FROM information_schema.columns "
                "WHERE table_schema='public' ORDER BY table_name,ordinal_position"
            ).fetchall()
            if "\n".join("|".join(row) for row in schema) != source["schema"]:
                raise ValueError("snapshot schema changed")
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
# 生成源字符串的稳定索引摘要。
def stringtomd5(originstr):
    """Convert string to MD5 hash (using SHA256).

    Args:
        originstr: String to hash

    Returns:
        str: Hexadecimal hash digest
    """
    originstr = originstr.encode("utf-8")
    signaturemd5 = hashlib.sha256()
    signaturemd5.update(originstr)
    return signaturemd5.hexdigest()


# 将纳秒事件时间转换为数据集时区时间。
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


# 将数据集时区时间转换为纳秒。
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


# 从配置创建数据库连接。
def init_database_connection(cfg):
    import psycopg

    if cfg.construction.use_all_files:
        database_name = cfg.dataset.database_all_file
    else:
        database_name = cfg.dataset.database

    if cfg.database.host is not None:
        connect = psycopg.connect(
            dbname=database_name,
            host=cfg.database.host,
            user=cfg.database.user,
            password=cfg.database.password,
            port=cfg.database.port,
        )
    else:
        connect = psycopg.connect(
            dbname=database_name,
            user=cfg.database.user,
            password=cfg.database.password,
            port=cfg.database.port,
        )
    connect.read_only = True
    connect.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
    cur = connect.cursor()
    return cur, connect


# 枚举输入目录中的文件。
def get_all_files_from_folders(base_dir: str, folders: list[str]):
    paths = [
        os.path.abspath(os.path.join(base_dir, sub, f))
        for sub in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, sub)) and sub in folders
        for f in os.listdir(os.path.join(base_dir, sub))
    ]
    paths.sort(key=lambda f: int("".join(filter(str.isdigit, f))))
    return paths


# 选择指定日期对应的图文件。
def get_all_graphs_for_dates(base_dir: str, dates: list[str]):
    return get_all_files_from_folders(base_dir, [f"graph_{date}" for date in dates])


# 按训练、验证和测试划分图文件。
def get_split_to_files(cfg, base_dir):
    return {
        "train": get_all_graphs_for_dates(base_dir, cfg.dataset.train_dates),
        "val": get_all_graphs_for_dates(base_dir, cfg.dataset.val_dates),
        "test": get_all_graphs_for_dates(base_dir, cfg.dataset.test_dates),
    }


# 展开配置中的数据集选择。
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


@dataclass(frozen=True)
class _DatasetNodeSpace:
    config: dict
    messages: dict
    offset: int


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


# ── 原生流式闭图边界 ──
# 与批量图构造相同的边融合/原生边界，可供离线导出和在线窗口共用。
class NativeGraphBuffer:
    """Causal form of pinned PIDSMaker's 1024-row graph closure and fusion.

    Derived from build_default_graphs.py at commit
    32602734bc9f896be5fc0f03f0a185c967cd6624 (Apache-2.0).
    The final daily batch is released only at the public day boundary.
    """

    def __init__(self, construction, dates):
        self.span = int(construction.time_window_size * 60_000_000_000)
        self.fuse = construction.fuse_edge
        self.days = list(SourceCalendar.from_dates(dates).intervals)
        self.reset()

    # 清空图缓冲、批处理边界与已完成状态。
    def reset(self):
        self.pending = []
        self.origin = None
        self.day = None
        self.completed = 0

    # 完成当前原生图批次并生成可推理输入。
    def _finish(self):
        import networkx as nx

        raw = self.pending
        graph = nx.MultiDiGraph()
        # The official builder inserts every node before edges, then iterates
        # MultiDiGraph.edges, which is not global chronological edge order.
        for edge in raw:
            graph.add_node(edge.src_uuid)
            graph.add_node(edge.dst_uuid)
        last = {}
        for edge in raw:
            pair = (edge.src_uuid, edge.dst_uuid)
            if not self.fuse or last.get(pair) != edge.relation:
                graph.add_edge(*pair, source=edge)
            last[pair] = edge.relation
        self.origin = raw[-1].event_ns
        self.pending = []
        self.completed += 1
        return [data["source"] for _, _, data in graph.edges(data=True)], raw

    # 推进事件前缀并在批次或日期边界释放完整图。
    def advance(self, start, end, edges):
        bounds = SourceCalendar(self.days).source_day(start, end)
        if bounds is None:
            raise ValueError("native input window is outside an official source day")
        if self.day != bounds:
            if self.pending:
                raise ValueError("native day tail was not flushed before changing day")
            self.day = bounds
            self.origin = None
        for edge in edges:
            if self.origin is None:
                self.origin = edge.event_ns
            self.pending.append(edge)
            if (
                len(self.pending) % 1024 == 0
                and edge.event_ns > self.origin + self.span
            ):
                yield self._finish()
        if end == bounds[1] and self.pending:
            yield self._finish()

    # 报告原生图缓冲的处理进度。
    def status(self):
        return {
            "state": "waiting_input" if self.pending else "complete",
            "pending_events": len(self.pending),
            "completed_graphs": self.completed,
        }
