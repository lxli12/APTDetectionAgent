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
from apt_detection_agent.utils.configuration import EXPERIMENT, project_paths

source_TRAIN = tuple(EXPERIMENT["train_partitions"])
source_TEST = tuple(EXPERIMENT["test_partitions"])


def public_dataset(partition):
    """读取既定实验分区的公开日期与数据属性，不读取标签。"""
    if partition not in source_TRAIN and partition not in source_TEST:
        raise ValueError("partition is outside the frozen v3 split")
    path = Path(project_paths()["data"]["metadata"]) / "dataset_public.json"
    metadata = json.loads(path.read_text())
    return metadata["datasets"][partition]


def public_platform(partition):
    """根据 PIDSMaker 数据集类别返回公开的宿主操作系统。"""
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


def public_partition(hidden_partition):
    """移除私有攻击活动字段，生成公开分区描述。"""
    return {
        k: v
        for k, v in hidden_partition.items()
        if k not in {"campaigns", "unselected_attack_windows"}
    }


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
        f"{table}|{name}|{kind}"
        for table in sorted(manifest["tables"])
        for name, kind in manifest["tables"][table]["columns"]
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

    production = True

    NODE_SQL = """SELECT node_uuid, hash_id, index_id, 'file' AS kind, to_json(struct_pack(path := path))::VARCHAR AS attrs FROM file_node_table
    UNION ALL SELECT node_uuid, hash_id, index_id, 'subject', to_json(struct_pack(path := path, cmd := cmd))::VARCHAR FROM subject_node_table
    UNION ALL SELECT node_uuid, hash_id, index_id, 'netflow', to_json(struct_pack(src_addr := src_addr, src_port := src_port, dst_addr := dst_addr, dst_port := dst_port))::VARCHAR FROM netflow_node_table"""

    def __init__(self, partition, date_intervals, relations, snapshot_id):
        """打开指定分区的数据源并检查必需的节点与事件表。"""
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
            raise ValueError(
                f"dataset {partition} is missing tables: {sorted(missing)}"
            )

    def scan(self, start, end, after=None, limit=100):
        """扫描指定右开窗口的事件，供共享图构建与回放使用。"""
        return self._read(windows.Visibility(end), start, end, after=after, limit=limit)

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
        )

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
            count_only=True,
        )

    def node(self, uuid, visible):
        """将已可见的节点属性转换为公开节点记录。"""
        _, kind, attrs = self.node_record(uuid, visible)
        return events.Node(node_uuid=uuid, node_type=kind, attributes=attrs)

    def node_record(self, uuid, visible):
        """仅通过已可见事件解析节点原始索引；多个可见索引对应同一 UUID 时拒绝歧义。"""
        intervals = " OR ".join(self.SOURCE_DAY_SQL for _ in self.date_intervals)
        branches = [
            f"(SELECT 1 FROM event_table e WHERE e.{endpoint}=n.index_id::text AND e.timestamp_rec < ? AND list_contains(?, e.operation) AND ({intervals}) ORDER BY e.timestamp_rec LIMIT 1)"
            for endpoint in ("src_index_id", "dst_index_id")
        ]
        parameters = [
            visible.event_ns,
            list(self.relations),
            *[x for pair in self.date_intervals for x in pair],
        ]
        rows = self.connection.execute(
            f"WITH nodes AS ({self.NODE_SQL}) SELECT n.index_id,n.kind,n.attrs FROM nodes n WHERE n.node_uuid=? AND EXISTS ({' UNION ALL '.join(branches)})",
            [uuid.removeprefix("node:"), *parameters, *parameters],
        ).fetchall()
        if not rows:
            raise ValueError("entity is not visible")
        if len(rows) != 1:
            raise ValueError("ambiguous visible source UUID")
        index_id, kind, attrs = rows[0]
        return index_id, kind, json.loads(attrs)

    def edge(self, edge_id, visible):
        """按事件主键定位记录，再验证来源范围、完整标识和时间可见性。"""
        try:
            pk = int(edge_id.rsplit(":", 1)[1])
        except (ValueError, IndexError):
            return None
        row = self.connection.execute(
            "SELECT timestamp_rec FROM event_table WHERE _id=?", (pk,)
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
        source_pk=None,
        node_types=(),
        dst_addr=None,
        exclude_dst_ports=(),
        count_only=False,
    ):
        """用同一组过滤条件执行稳定分页或精确计数。"""
        where = [
            "e.timestamp_rec >= ?",
            "e.timestamp_rec < ?",
            "list_contains(?, e.operation)",
        ]
        if direction not in ("both", "forward", "backward"):
            raise ValueError("invalid edge direction")
        if relations and not set(relations) <= set(self.relations):
            raise ValueError("relation outside upstream graph whitelist")
        params = [start, min(end, visible.event_ns), list(relations or self.relations)]
        if source_pk is not None:
            where.append("e._id = ?")
            params.append(source_pk)
        where.append(
            "(" + " OR ".join(self.SOURCE_DAY_SQL for _ in self.date_intervals) + ")"
        )
        params += [x for pair in self.date_intervals for x in pair]
        key = "('edge:' || e.event_uuid || ':' || lpad(e._id::text,20,'0'))"
        if after:
            where.append(
                f"(e.timestamp_rec > ? OR (e.timestamp_rec = ? AND {key} > ?))"
            )
            params += [after[0], after[0], after[1]]
        if seeds is not None:
            raw = [s.removeprefix("node:") for s in seeds]
            clauses = []
            if direction in ("both", "forward"):
                clauses.append("list_contains(?, s.node_uuid)")
                params.append(raw)
            if direction in ("both", "backward"):
                clauses.append("list_contains(?, d.node_uuid)")
                params.append(raw)
            where.append("(" + " OR ".join(clauses) + ")")
        if node_types:
            where.append("(list_contains(?, s.kind) OR list_contains(?, d.kind))")
            params.extend([list(node_types), list(node_types)])
        if dst_addr is not None or exclude_dst_ports:
            endpoints = []
            for side in ("s", "d"):
                filters = [f"{side}.kind = 'netflow'"]
                if dst_addr is not None:
                    filters.append(
                        f"json_extract_string({side}.attrs::JSON, '$.dst_addr') = ?"
                    )
                    params.append(dst_addr)
                if exclude_dst_ports:
                    port = f"json_extract_string({side}.attrs::JSON, '$.dst_port')"
                    filters.append(
                        f"CASE WHEN regexp_matches({port}, '^[0-9]{{1,5}}$') THEN CAST({port} AS INTEGER) BETWEEN 0 AND 65535 AND NOT list_contains(?, CAST({port} AS INTEGER)) ELSE FALSE END"
                    )
                    params.append(list(exclude_dst_ports))
                endpoints.append("(" + " AND ".join(filters) + ")")
            where.append("(" + " OR ".join(endpoints) + ")")

        if count_only:
            sql = f"WITH nodes AS ({self.NODE_SQL}) SELECT COUNT(*) FROM event_table e JOIN nodes s ON s.index_id::text=e.src_index_id JOIN nodes d ON d.index_id::text=e.dst_index_id WHERE {' AND '.join(where)}"
            return self.connection.execute(sql, params).fetchone()[0]
        sql = f"WITH nodes AS ({self.NODE_SQL}) SELECT {key},s.node_uuid,d.node_uuid,e.operation,e.timestamp_rec,e._id FROM event_table e JOIN nodes s ON s.index_id::text=e.src_index_id JOIN nodes d ON d.index_id::text=e.dst_index_id WHERE {' AND '.join(where)} ORDER BY e.timestamp_rec,{key} LIMIT ?"
        rows = self.connection.execute(sql, params + [limit]).fetchall()
        return [
            events.Edge(
                edge_id=r[0],
                src_uuid="node:" + r[1],
                dst_uuid="node:" + r[2],
                relation=r[3],
                event_ns=r[4],
                source_row_key=str(r[5]),
            )
            for r in rows
        ]
