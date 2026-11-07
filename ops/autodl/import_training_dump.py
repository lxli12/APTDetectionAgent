#!/usr/bin/env python3
# 将已有官方转储恢复到数据盘上的原生 PostgreSQL 数据库。
"""Import an existing official dump into native PostgreSQL on the data disk.

Follows PIDSMaker's custom-format pg_dump/pg_restore installation contract;
no raw-log parsing, relabeling, container or alternate graph schema. Original
rows/UUIDs are restored unchanged. Held-out restoration requires an explicit flag
and never invokes labels, detectors or evaluation. Administrative setup runs before read-only
publication; all large files remain under the explicitly selected data root.
"""

from pathlib import Path
import argparse
import fcntl
import json
import os
import re
import subprocess
import time

from postgres import psql

from preprocessing.datasets import (
    public_dataset,
    source_PIN as PIN,
    source_SOURCE_CONFIG_HASH as SOURCE_CONFIG_HASH,
    source_TEST as TEST,
    source_TRAIN as TRAIN,
)
from storage import atomic_json, file_hash

# 声明官方原始数据表需要保留的字段结构。
TABLE_COLUMNS = {
    "event_table": {
        "_id",
        "event_uuid",
        "src_index_id",
        "dst_index_id",
        "operation",
        "timestamp_rec",
    },
    "subject_node_table": {"node_uuid", "hash_id", "index_id", "path", "cmd"},
    "file_node_table": {"node_uuid", "hash_id", "index_id", "path"},
    "netflow_node_table": {
        "node_uuid",
        "hash_id",
        "index_id",
        "src_addr",
        "src_port",
        "dst_addr",
        "dst_port",
    },
}


# 核验管理员权限与转储路径后恢复、检查并发布数据库。
def import_dump(
    partition, dump, data_root, *, allow_held_out_import=False, target_database=None
):
    if partition not in TRAIN and not (allow_held_out_import and partition in TEST):
        raise ValueError("only official Agent-Train partitions may be imported here")
    if os.geteuid() != 0:
        raise PermissionError("native PostgreSQL administrator required")
    root, dump = Path(data_root).resolve(), Path(dump).resolve()
    if root not in dump.parents or not dump.is_file() or dump.stat().st_size == 0:
        raise ValueError("nonempty dump must already exist on the declared data disk")
    pgdata = Path(psql("postgres", "SHOW data_directory")).resolve()
    if root not in pgdata.parents:
        raise ValueError("PostgreSQL storage must also be on the declared data disk")
    listing = subprocess.run(
        ["runuser", "-u", "postgres", "--", "pg_restore", "--list", str(dump)],
        check=True,
        text=True,
        capture_output=True,
    ).stdout
    archive_names = [
        line.split(":", 1)[1].strip()
        for line in listing.splitlines()
        if line.startswith(";     dbname:")
    ]
    expected = public_dataset(partition)["database"]
    # The supplied official full-data archives use an _all database suffix.
    # This is an archive name alias only; official dates and schemas stay fixed.
    allowed_names = {expected, expected + "_all"}
    # User explicitly authorized this archive alias on 2026-09-26.
    # Preserve the original archive name in the receipt; do not generalize _new.
    if partition == "THEIA_E5":
        allowed_names.add("theia_e5_new")
    if len(archive_names) != 1 or archive_names[0] not in allowed_names:
        raise ValueError(
            "dump database identity differs from pinned partition metadata"
        )
    checksum = file_hash(dump)
    db = target_database or ("apt_snapshot_" + checksum[7:27])
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", db) or db in {
        "postgres",
        "template0",
        "template1",
    }:
        raise ValueError("safe non-system target database name required")
    output = root / "apt/source-snapshots" / (partition + ".restored.json")
    progress = output.with_suffix(".import-progress.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    identity = {
        "partition": partition,
        "database": db,
        "dump_hash": checksum,
        "dump_path": str(dump),
        "upstream_commit": PIN,
        "source_config_hash": SOURCE_CONFIG_HASH,
    }
    # 在独占导入锁内恢复转储并记录数据库检查结果。
    with output.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        exists = psql("postgres", f"SELECT 1 FROM pg_database WHERE datname='{db}'")
        if output.exists():
            prior = json.loads(output.read_text())
            if not exists or any(prior.get(k) != v for k, v in identity.items()):
                raise ValueError("published snapshot identity mismatch")
            if prior.get("status") != "RESTORED_VERIFIED":
                raise ValueError("snapshot publication is incomplete")
            return prior
        if exists and (
            not progress.exists()
            or json.loads(progress.read_text()).get("identity") != identity
        ):
            raise ValueError("existing database is not owned by this import receipt")
        atomic_json(
            progress,
            {"identity": identity, "status": "BUILDING", "started_at": time.time()},
        )
        if not exists:
            psql("postgres", f"CREATE DATABASE {db} TEMPLATE template0")
        try:
            # Only this unpublished, receipt-owned database is writable during
            # administrative setup; published snapshots return before this point.
            psql(
                "postgres", f"ALTER DATABASE {db} SET default_transaction_read_only=off"
            )
            present = psql(
                db, "SELECT count(*) FROM pg_tables WHERE schemaname='public'"
            )
            if present == "0":
                # A failed or interrupted restore rolls back as a whole. The next
                # run may reuse only this importer-owned, still-empty database.
                subprocess.run(
                    [
                        "runuser",
                        "-u",
                        "postgres",
                        "--",
                        "pg_restore",
                        "--single-transaction",
                        "--exit-on-error",
                        "--no-owner",
                        "--no-acl",
                        "--dbname",
                        db,
                        str(dump),
                    ],
                    check=True,
                )
            for table, expected in TABLE_COLUMNS.items():
                columns = set(
                    psql(
                        db,
                        "SELECT column_name FROM information_schema.columns "
                        f"WHERE table_schema='public' AND table_name='{table}'",
                    ).splitlines()
                )
                if not expected <= columns:
                    raise ValueError(
                        "dump does not have the pinned upstream table contract"
                    )
            for table in (
                "file_node_table",
                "subject_node_table",
                "netflow_node_table",
            ):
                psql(
                    db,
                    f"CREATE INDEX IF NOT EXISTS apt_{table}_index_id ON {table} ((index_id::text))",
                )
            for name, columns in [
                ("time", "timestamp_rec, event_uuid, _id"),
                ("source_time", "src_index_id, timestamp_rec"),
                ("destination_time", "dst_index_id, timestamp_rec"),
            ]:
                psql(
                    db,
                    f"CREATE INDEX IF NOT EXISTS apt_event_{name} ON event_table ({columns})",
                )
            psql(db, "ANALYZE")
            schema = psql(
                db,
                "SELECT table_name,column_name,data_type FROM information_schema.columns "
                "WHERE table_schema='public' ORDER BY table_name,ordinal_position",
            )
            dates = psql(
                db,
                "SELECT to_char(to_timestamp(timestamp_rec/1000000000.0) "
                "AT TIME ZONE 'US/Eastern','YYYY-MM-DD'),count(*) "
                "FROM event_table GROUP BY 1 ORDER BY 1",
            )
            if not dates:
                raise ValueError("dump contains no events")
            if file_hash(dump) != checksum:
                raise ValueError("dump changed while restoring")
            psql(
                db,
                f"REVOKE ALL ON DATABASE {db} FROM PUBLIC; "
                "REVOKE CREATE ON SCHEMA public FROM PUBLIC; "
                "GRANT USAGE ON SCHEMA public TO apt_prepare_readonly; "
                "GRANT SELECT ON ALL TABLES IN SCHEMA public TO apt_prepare_readonly; "
                f"GRANT CONNECT ON DATABASE {db} TO apt_prepare_readonly",
            )
            psql(
                "postgres", f"ALTER DATABASE {db} SET default_transaction_read_only=on"
            )
            result = {
                **identity,
                "status": "RESTORED_VERIFIED",
                "source_database": public_dataset(partition)["database"],
                "archive_database": archive_names[0],
                "snapshot_id": "restored-readonly:" + checksum[7:],
                "snapshot_semantics": "Restored from hashed existing dump; SELECT-only runtime; trusted administrator must not mutate snapshot",
                "schema": schema,
                "date_event_counts": dates,
                "official_dates": public_dataset(partition),
                "postgres_version": psql(db, "SHOW server_version"),
                "prepared_at": time.time(),
                "gt_coverage_verified": False,
            }
            atomic_json(output, result)
            atomic_json(progress, {"identity": identity, "status": "COMPLETE"})
            return result
        except BaseException as exc:
            atomic_json(
                progress,
                {
                    "identity": identity,
                    "status": "FAILED",
                    "error_type": type(exc).__name__,
                },
            )
            raise


# 解析分区和转储参数并执行数据库导入。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", choices=sorted({*TRAIN, *TEST}), required=True)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--allow-held-out-import",
        action="store_true",
        help="Administrative snapshot restoration only; does not authorize scoring, labels, or model selection",
    )
    parser.add_argument(
        "--target-database",
        help="Explicit restored database name; existing unrelated databases are never overwritten",
    )
    args = parser.parse_args()
    result = import_dump(
        args.partition,
        args.dump,
        args.data_root,
        allow_held_out_import=args.allow_held_out_import,
        target_database=args.target_database,
    )
    print(
        json.dumps(
            {k: result[k] for k in ("partition", "database", "dump_hash", "status")}
        )
    )


if __name__ == "__main__":
    main()
