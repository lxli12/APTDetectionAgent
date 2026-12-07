"""读取公开分区元数据与源日期，通过 DuckDB 提供 Parquet 节点和事件查询。"""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

import duckdb

from apt_detection_agent.environment import windows
from apt_detection_agent.preprocessing import events
from apt_detection_agent.utils.configuration import TEST_PARTITIONS, TRAIN_PARTITIONS, execution_settings, project_paths


def public_dataset(partition):
    """读取既定实验分区的公开日期与数据属性，不读取标签。"""
    if partition not in TRAIN_PARTITIONS and partition not in TEST_PARTITIONS:
        raise ValueError("partition is outside the frozen v3 split")
    path = Path(project_paths()["data"]["metadata"]) / "dataset_public.json"
    metadata = json.loads(path.read_text())
    return metadata["datasets"][partition]


def public_platform(partition):
    """根据 PIDSMaker 数据集类别返回公开的宿主操作系统。"""
    if partition not in TRAIN_PARTITIONS and partition not in TEST_PARTITIONS:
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


def eastern_ns(value):
    """按上游美东本地时间解释日期，保留夏令时边界。"""
    dt = datetime.fromisoformat(value).replace(tzinfo=ZoneInfo("US/Eastern"))
    return int(dt.timestamp()) * 1_000_000_000


def date_bounds(date):
    """将源日期转换为美东时区的一整天纳秒边界。"""
    dt = datetime.fromisoformat(date)
    return eastern_ns(dt.isoformat()), eastern_ns((dt + timedelta(days=1)).isoformat())


def dataset_dir(partition):
    """从统一路径配置定位分区的 Parquet 目录。"""
    return Path(project_paths()["data"]["datasets"]) / partition


def dataset_schema_text(partition):
    """按表名输出清单中的字段和类型，供数据来源核对。"""
    manifest = json.loads((dataset_dir(partition) / "manifest.json").read_text())
    return "\n".join(
        f"{table}|{name}|{kind}" for table in sorted(manifest["tables"]) for name, kind in manifest["tables"][table]["columns"]
    )


class ParquetCursor:
    """管理独立 DuckDB 查询游标，支持分批遍历和上下文释放。"""

    def __init__(self, cursor):
        """绑定查询游标并设置流式读取批大小。"""
        self._cursor = cursor
        self.itersize = 10000

    def execute(self, sql, params=None):
        """使用 DuckDB 原生参数占位符执行只读数据查询。"""
        if params is None:
            self._cursor.execute(sql)
        else:
            self._cursor.execute(sql, list(params))
        return self

    def fetchone(self):
        """读取一行查询结果。"""
        return self._cursor.fetchone()

    def fetchmany(self, size=None):
        """读取至多指定批大小的查询结果。"""
        return self._cursor.fetchmany(size or self.itersize)

    def fetchall(self):
        """读取查询的剩余结果。"""
        return self._cursor.fetchall()

    def __iter__(self):
        """分批产生记录，避免一次加载完整事件表。"""
        while True:
            rows = self._cursor.fetchmany(self.itersize)
            if not rows:
                return
            yield from rows

    def close(self):
        """释放当前查询游标。"""
        self._cursor.close()

    def __enter__(self):
        """进入自动释放游标的上下文。"""
        return self

    def __exit__(self, *exc):
        """退出上下文并关闭游标，保留原异常。"""
        self.close()
        return False


class ParquetConnection:
    """通过内存 DuckDB 视图读取一个分区的 Parquet 表，不修改源文件。"""

    def __init__(self, directory):
        """按分区清单注册 Parquet 视图和查询临时目录。"""
        directory = Path(directory)
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"missing dataset manifest: {manifest_path}")
        self.directory = directory
        self.manifest = json.loads(manifest_path.read_text())
        self._db = duckdb.connect(
            config={
                "threads": int(os.environ.get("APT_DUCKDB_THREADS", execution_settings()["data_reading"]["duckdb_threads"])),
                "temp_directory": os.path.join(tempfile.gettempdir(), "apt_duckdb"),
            }
        )
        for table, info in self.manifest["tables"].items():
            files = [str(directory / table / name) for name in info["files"]]
            file_list = ", ".join("'" + path.replace("'", "''") + "'" for path in files)
            self._db.execute(f'CREATE VIEW "{table}" AS SELECT * FROM read_parquet([{file_list}])')

    def execute(self, sql, params=None):
        """为一次查询创建独立游标并执行参数化 SQL。"""
        return ParquetCursor(self._db.cursor()).execute(sql, params)

    def cursor(self):
        """创建可分批读取的独立游标。"""
        return ParquetCursor(self._db.cursor())

    def close(self):
        """关闭 DuckDB 连接并释放视图资源。"""
        if self._db is not None:
            self._db.close()
            self._db = None

    def __enter__(self):
        """进入自动释放连接的上下文。"""
        return self

    def __exit__(self, *exc):
        """退出上下文并关闭连接，保留原异常。"""
        self.close()
        return False


class DatasetAdapter:
    """将公开 Parquet 记录转换为节点与事件，统一日期、关系和可见时间约束。"""

    # 原方法源日排除两端时刻；已选事件总体内的回放窗口仍采用左闭右开区间。
    SOURCE_DAY_SQL = "(e.timestamp_rec > ? AND e.timestamp_rec < ?)"

    EDGE_ID_SQL = "('edge:' || e.event_uuid || ':' || lpad(e._id::text,20,'0'))"
    EVENT_FROM_SQL = "event_table e JOIN nodes s ON s.index_id::text=e.src_index_id JOIN nodes d ON d.index_id::text=e.dst_index_id"
    ARG_MIN_N_LIMIT = 1000000

    production = True

    NODE_SQL = """SELECT node_uuid, hash_id, index_id, 'file' AS kind, to_json(struct_pack(path := path))::VARCHAR AS attrs FROM file_node_table
    UNION ALL SELECT node_uuid, hash_id, index_id, 'subject', to_json(struct_pack(path := path, cmd := cmd))::VARCHAR FROM subject_node_table
    UNION ALL SELECT node_uuid, hash_id, index_id, 'netflow', to_json(struct_pack(src_addr := src_addr, src_port := src_port, dst_addr := dst_addr, dst_port := dst_port))::VARCHAR FROM netflow_node_table"""

    def __init__(self, partition, date_intervals, relations, snapshot_id):
        """打开指定分区的数据源并检查必需的节点与事件表。"""
        if not date_intervals or not relations or not snapshot_id:
            raise ValueError("pinned snapshot, graph dates and relation whitelist required")
        self.partition, self.date_intervals, self.relations = (partition, date_intervals, tuple(relations))
        self.snapshot_id = snapshot_id
        self.connection = ParquetConnection(dataset_dir(partition))
        required = {"event_table", "file_node_table", "subject_node_table", "netflow_node_table"}
        missing = required - set(self.connection.manifest["tables"])
        if missing:
            self.close()
            raise ValueError(f"dataset {partition} is missing tables: {sorted(missing)}")
        self.connection._db.execute(f"CREATE TABLE nodes AS {self.NODE_SQL}")
        self._nodes = {}
        with self.connection.execute("SELECT node_uuid, index_id, kind, attrs FROM nodes") as cursor:
            for uuid, index_id, kind, attrs in cursor:
                self._nodes["node:" + uuid] = (index_id, kind, json.loads(attrs))
        self._first_seen = None

    def scan(self, start, end, after=None, limit=100):
        """扫描指定右开窗口的事件，供共享图构建与回放使用。"""
        return self._read(windows.Visibility(end), start, end, after=after, limit=limit)

    def iter_scan(self, start, end, batch_size=10000):
        """对整个时间范围只执行一次有序查询，分批产生事件。"""
        return self._read(windows.Visibility(end), start, end, stream=True, batch_size=batch_size)

    def evaluation_nodes(self):
        """复用回放条件和双端点连接，批量提取完整测试范围的节点 UUID。"""
        start = min(lo for lo, _ in self.date_intervals)
        end = max(hi for _, hi in self.date_intervals)
        where, params = self._event_filter(windows.Visibility(end), start, end)
        sql = f"""WITH selected AS MATERIALIZED (
            SELECT s.node_uuid AS src_uuid, d.node_uuid AS dst_uuid
            FROM {self.EVENT_FROM_SQL} WHERE {where}
        ) SELECT src_uuid FROM selected UNION SELECT dst_uuid FROM selected"""
        with self.connection.execute(sql, params) as cursor:
            return sorted("node:" + row[0] for row in cursor)

    def active_nodes(self, visible, start, end, seeds):
        """一次查询返回指定实体中在时间范围内活动的节点。"""
        days = " OR ".join(self.SOURCE_DAY_SQL for _ in self.date_intervals)
        sql = f"""WITH selected AS (
            SELECT src_index_id, dst_index_id FROM event_table e
            WHERE e.timestamp_rec >= ? AND e.timestamp_rec < ?
              AND list_contains(?, e.operation) AND ({days})
        ), endpoints AS (
            SELECT src_index_id AS index_id FROM selected
            UNION ALL SELECT dst_index_id FROM selected
        ) SELECT DISTINCT n.node_uuid FROM endpoints e
          JOIN nodes n ON n.index_id::text=e.index_id
          WHERE list_contains(?, n.node_uuid)"""
        params = [
            start,
            min(end, visible.event_ns),
            list(self.relations),
            *[x for pair in self.date_intervals for x in pair],
            [uuid.removeprefix("node:") for uuid in seeds],
        ]
        with self.connection.execute(sql, params) as cursor:
            return {"node:" + row[0] for row in cursor}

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
        peer_node_uuids=(),
    ):
        """在当前可见范围内按实体、方向、关系及网络属性查询事件。"""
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
            peer_node_uuids=peer_node_uuids,
        )

    def count_events(
        self, visible, start, end, seeds=None, direction="both", relations=(), node_types=(), dst_addr=None, exclude_dst_ports=(), peer_node_uuids=()
    ):
        """统计同一可见范围及过滤条件下的事件数，不加载正文。"""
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
            peer_node_uuids=peer_node_uuids,
            count_only=True,
        )

    def neighbor_activity(self, visible, start, end, uuid, direction, relations, example_limit, peer_node_uuids=()):
        """一次聚合邻居关系，按首次事件顺序返回完整统计和有界样例。"""
        where, params = self._event_filter(visible, start, end, {uuid}, direction, relations, peer_node_uuids=peer_node_uuids)
        event = "struct_pack(edge_id := edge_id, src_uuid := src_uuid, dst_uuid := dst_uuid, relation := relation, event_ns := event_ns, source_row_key := source_row_key)"
        # DuckDB 的 N 版本限制来自官方 minmax_n_helpers.hpp；大 K 保留原正整数配置语义。
        if example_limit < self.ARG_MIN_N_LIMIT:
            examples = f"arg_min({event}, row(event_ns, edge_id), ?)"
            params.append(example_limit)
        else:
            examples = f"list({event} ORDER BY event_ns, edge_id)"
        sql = f"""WITH hits AS (
            SELECT CASE WHEN 'node:' || s.node_uuid = ? THEN 'node:' || d.node_uuid ELSE 'node:' || s.node_uuid END neighbor,
                   {self.EDGE_ID_SQL} edge_id, 'node:' || s.node_uuid src_uuid, 'node:' || d.node_uuid dst_uuid,
                   e.operation relation, e.timestamp_rec event_ns, e._id::VARCHAR source_row_key
            FROM {self.EVENT_FROM_SQL} WHERE {where}
        ) SELECT neighbor, relation, count(*), min(event_ns), max(event_ns), {examples}
          FROM hits GROUP BY neighbor, relation ORDER BY min(row(event_ns, edge_id))"""
        with self.connection.execute(sql, [uuid, *params]) as cursor:
            yield from cursor

    def process_activity(self, visible, interval, uuid):
        """复用事件范围约束，先按原始索引聚合，再补对端节点属性。"""
        where, params = self._event_filter(visible, interval["start"], interval["end"])
        index = str(self._nodes[uuid][0])
        sql = f"""WITH hits AS (
            SELECT IF(e.src_index_id = ?, e.dst_index_id, e.src_index_id) peer,
                   e.src_index_id = ? outgoing, e.operation, e.timestamp_rec, {self.EDGE_ID_SQL} edge_id
            FROM event_table e WHERE {where} AND (e.src_index_id = ? OR e.dst_index_id = ?)
        ), grouped AS (
            SELECT peer, outgoing, operation, count(*) n, min(timestamp_rec) first_ns,
                   max(timestamp_rec) last_ns, arg_min(edge_id, (timestamp_rec, edge_id)) edge_id
            FROM hits GROUP BY peer, outgoing, operation
        ) SELECT n.node_uuid, n.kind, g.operation, g.outgoing, g.n, g.first_ns, g.last_ns, g.edge_id
          FROM grouped g JOIN nodes n ON n.index_id::text = g.peer ORDER BY n.node_uuid, g.operation, g.outgoing"""
        with self.connection.execute(sql, [index, index, *params, index, index]) as cursor:
            yield from cursor

    def outgoing_profile(self, visible, interval, uuid):
        """一次聚合出向活动，返回关系和目的节点频次及真实事件时间范围。"""
        where, params = self._event_filter(visible, interval["start"], interval["end"])
        index = str(self._nodes[uuid][0])
        sql = f"""WITH grouped AS (
            SELECT e.dst_index_id peer, e.operation relation, count(*) n,
                   min(e.timestamp_rec) first_ns, max(e.timestamp_rec) last_ns
            FROM event_table e WHERE {where} AND e.src_index_id = ?
            GROUP BY e.dst_index_id, e.operation
        ) SELECT 'node:' || d.node_uuid, g.relation, g.n, g.first_ns, g.last_ns
          FROM grouped g JOIN nodes d ON d.index_id::text = g.peer ORDER BY d.node_uuid, g.relation"""
        relations, destinations = {}, {}
        first = last = None
        with self.connection.execute(sql, [*params, index]) as cursor:
            for peer, relation, count, start, end in cursor:
                relations[relation] = relations.get(relation, 0) + count
                destinations[peer] = destinations.get(peer, 0) + count
                first = start if first is None else min(first, start)
                last = end if last is None else max(last, end)
        return {"relation_counts": relations, "destination_counts": destinations, "first_seen": first, "last_seen": last}

    def node(self, uuid, visible):
        """直接读取批量节点映射，用首次出现时间限制公开可见性。"""
        if self._first_seen is None:
            self._load_first_seen()
        if self._first_seen.get(uuid, visible.event_ns) >= visible.event_ns:
            raise ValueError("entity is not visible")
        return self.node_attributes(uuid)

    def node_attributes(self, uuid):
        """为已从当前事件获得的端点读取属性，不重复查询事件来源。"""
        _, kind, attrs = self._nodes[uuid]
        return events.Node.model_construct(node_uuid=uuid, node_type=kind, attributes=attrs)

    def edge(self, edge_id, visible):
        """按事件主键一次读取指定可见事件。"""
        return self.read_edges([edge_id], visible)[0]

    def read_edges(self, edge_ids, visible):
        """批量读取指定事件，按请求顺序返回结果和缺失位置。"""
        try:
            pks = [int(edge_id.rsplit(":", 1)[1]) for edge_id in edge_ids]
        except (ValueError, IndexError):
            return [None for _ in edge_ids]
        rows = self._read(visible, min(lo for lo, _ in self.date_intervals), visible.event_ns, source_pks=pks, limit=None)
        found = {edge.edge_id: edge for edge in rows}
        return [found.get(edge_id) for edge_id in edge_ids]

    def close(self):
        """关闭当前分区的数据连接。"""
        self.connection.close()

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
        source_pks=None,
        node_types=(),
        dst_addr=None,
        exclude_dst_ports=(),
        count_only=False,
        stream=False,
        batch_size=10000,
        peer_node_uuids=(),
    ):
        """用同一组过滤条件执行稳定分页或精确计数。"""
        where, params = self._event_filter(visible, start, end, seeds, direction, relations, after, source_pks, node_types, dst_addr, exclude_dst_ports, peer_node_uuids)
        if count_only:
            sql = f"SELECT COUNT(*) FROM {self.EVENT_FROM_SQL} WHERE {where}"
            with self.connection.execute(sql, params) as cursor:
                return cursor.fetchone()[0]
        sql = f"SELECT {self.EDGE_ID_SQL},s.node_uuid,d.node_uuid,e.operation,e.timestamp_rec,e._id FROM {self.EVENT_FROM_SQL} WHERE {where} ORDER BY e.timestamp_rec,{self.EDGE_ID_SQL}"
        if limit is not None and not stream:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._iter_edges(sql, params, batch_size)
        return rows if stream else list(rows)

    def _event_filter(self, visible, start, end, seeds=None, direction="both", relations=(), after=None, source_pks=None, node_types=(), dst_addr=None, exclude_dst_ports=(), peer_node_uuids=()):
        """共用事件读取、计数和邻居聚合的可见范围及筛选条件。"""
        where = ["e.timestamp_rec >= ?", "e.timestamp_rec < ?", "list_contains(?, e.operation)"]
        if direction not in ("both", "forward", "backward"):
            raise ValueError("invalid edge direction")
        if relations and not set(relations) <= set(self.relations):
            raise ValueError("relation outside upstream graph whitelist")
        params = [start, min(end, visible.event_ns), list(relations or self.relations)]
        if source_pks is not None:
            where.append("list_contains(?, e._id)")
            params.append(source_pks)
        where.append("(" + " OR ".join(self.SOURCE_DAY_SQL for _ in self.date_intervals) + ")")
        params += [x for pair in self.date_intervals for x in pair]
        if after:
            where.append(f"(e.timestamp_rec > ? OR (e.timestamp_rec = ? AND {self.EDGE_ID_SQL} > ?))")
            params += [after[0], after[0], after[1]]
        if seeds is not None:
            raw = [s.removeprefix("node:") for s in seeds]
            peers = [p.removeprefix("node:") for p in peer_node_uuids]
            clauses = []
            for mode, anchor, counterpart in (("forward", "s", "d"), ("backward", "d", "s")):
                if direction in ("both", mode):
                    clause = f"list_contains(?, {anchor}.node_uuid)"
                    params.append(raw)
                    if peers:
                        clause += f" AND list_contains(?, {counterpart}.node_uuid)"
                        params.append(peers)
                    clauses.append("(" + clause + ")")
            where.append("(" + " OR ".join(clauses) + ")")
        if node_types:
            where.append("(list_contains(?, s.kind) OR list_contains(?, d.kind))")
            params.extend([list(node_types), list(node_types)])
        if dst_addr is not None or exclude_dst_ports:
            endpoints = []
            for side in ("s", "d"):
                filters = [f"{side}.kind = 'netflow'"]
                if dst_addr is not None:
                    filters.append(f"json_extract_string({side}.attrs::JSON, '$.dst_addr') = ?")
                    params.append(dst_addr)
                if exclude_dst_ports:
                    port = f"json_extract_string({side}.attrs::JSON, '$.dst_port')"
                    filters.append(
                        f"CASE WHEN regexp_matches({port}, '^[0-9]{{1,5}}$') THEN CAST({port} AS INTEGER) BETWEEN 0 AND 65535 AND NOT list_contains(?, CAST({port} AS INTEGER)) ELSE FALSE END"
                    )
                    params.append(list(exclude_dst_ports))
                endpoints.append("(" + " AND ".join(filters) + ")")
            where.append("(" + " OR ".join(endpoints) + ")")

        return " AND ".join(where), params

    def _iter_edges(self, sql, params, batch_size):
        """在独立游标中流式转换事件，消费结束或提前关闭时释放查询。"""
        with self.connection.execute(sql, params) as cursor:
            cursor.itersize = batch_size
            for r in cursor:
                yield events.Edge.model_construct(
                    edge_id=r[0], src_uuid="node:" + r[1], dst_uuid="node:" + r[2], relation=r[3], event_ns=r[4], source_row_key=str(r[5])
                )

    def _load_first_seen(self):
        """批量建立节点首次活动时间，供独立实体查询的时间过滤使用。"""
        days = " OR ".join(self.SOURCE_DAY_SQL for _ in self.date_intervals)
        sql = f"""WITH selected AS (
            SELECT src_index_id, dst_index_id, timestamp_rec FROM event_table e
            WHERE list_contains(?, e.operation) AND ({days})
        ), endpoints AS (
            SELECT src_index_id AS index_id, timestamp_rec FROM selected
            UNION ALL SELECT dst_index_id, timestamp_rec FROM selected
        ) SELECT n.node_uuid, min(e.timestamp_rec) FROM endpoints e
          JOIN nodes n ON n.index_id::text=e.index_id GROUP BY n.node_uuid"""
        params = [list(self.relations), *[x for pair in self.date_intervals for x in pair]]
        with self.connection.execute(sql, params) as cursor:
            self._first_seen = {"node:" + uuid: timestamp for uuid, timestamp in cursor}
