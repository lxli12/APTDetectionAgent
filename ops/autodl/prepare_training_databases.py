#!/usr/bin/env python3
# 清点官方训练数据库、补充索引并发布一致性快照与只读权限。
"""Inventory and index existing official training databases without rewriting rows.

Run as coordinator in a detached server session. Exports a consistent pg_dump
per database; tools receive SELECT-only access. Never scans Agent-Test events.
"""

from pathlib import Path
import argparse
import json
import os
import secrets
import subprocess
import time

from postgres import psql

from storage import file_hash


# 检查训练分区并准备数据库索引、转储和工具访问配置。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--partitions", nargs="+", default=["CLEARSCOPE_E3", "CADETS_E3", "THEIA_E3"]
    )
    args = parser.parse_args()
    from preprocessing.datasets import (
        source_TRAIN as TRAIN,
        public_dataset,
        source_SOURCE_CONFIG_HASH as SOURCE_CONFIG_HASH,
        source_PIN as PIN,
    )

    if not set(args.partitions) <= set(TRAIN):
        raise ValueError("only official Agent-Train partitions may be prepared")
    root = args.data_root.resolve()
    private = root / "private"
    private.mkdir(exist_ok=True, mode=0o700)
    credentials = private / "database.json"
    if not credentials.exists():
        fd = os.open(credentials, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(
                {"user": "apt_prepare_readonly", "password": secrets.token_hex(24)}, f
            )
    auth = json.loads(credentials.read_text())
    role, password = auth["user"], auth["password"]
    if role != "apt_prepare_readonly" or not all(
        c in "0123456789abcdef" for c in password
    ):
        raise ValueError("unexpected preparation credentials")
    if not psql("postgres", f"SELECT 1 FROM pg_roles WHERE rolname='{role}'"):
        psql(
            "postgres",
            f"CREATE ROLE {role} LOGIN PASSWORD '{password}' NOSUPERUSER NOCREATEDB NOCREATEROLE",
        )
    psql("postgres", f"ALTER ROLE {role} SET default_transaction_read_only=on")
    snapshots = root / "source-snapshots"
    snapshots.mkdir(exist_ok=True)
    # 逐训练分区准备索引、一致性转储及只读工具访问。
    for partition in args.partitions:
        db = public_dataset(partition)["database"]
        if not psql("postgres", f"SELECT 1 FROM pg_database WHERE datname='{db}'"):
            print(
                json.dumps({"partition": partition, "status": "MISSING_DATABASE"}),
                flush=True,
            )
            continue
        print(f"{partition}: indexing original schema", flush=True)
        for table in ("file_node_table", "subject_node_table", "netflow_node_table"):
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
        psql(
            db,
            f"GRANT CONNECT ON DATABASE {db} TO {role}; GRANT USAGE ON SCHEMA public TO {role}; GRANT SELECT ON ALL TABLES IN SCHEMA public TO {role}",
        )
        target = snapshots / f"{partition}.dump"
        manifest = snapshots / f"{partition}.json"
        if target.exists() and not manifest.exists():
            raise ValueError("unpublished dump exists; inspect before resuming")
        if not target.exists():
            temporary = target.with_suffix(".dump.partial")
            with temporary.open("wb") as f:
                subprocess.run(
                    [
                        "runuser",
                        "-u",
                        "postgres",
                        "--",
                        "pg_dump",
                        "-Fc",
                        "-Z",
                        "1",
                        db,
                    ],
                    stdout=f,
                    check=True,
                )
            os.replace(temporary, target)
        schema = psql(
            db,
            "SELECT table_name,column_name,data_type FROM information_schema.columns WHERE table_schema='public' ORDER BY table_name,ordinal_position",
        )
        dates = psql(
            db,
            "SELECT to_char(to_timestamp(timestamp_rec/1000000000.0) AT TIME ZONE 'US/Eastern','YYYY-MM-DD'),count(*) FROM event_table GROUP BY 1 ORDER BY 1",
        )
        dump_hash = file_hash(target)
        row = {
            "partition": partition,
            "database": db,
            "upstream_commit": PIN,
            "source_config_hash": SOURCE_CONFIG_HASH,
            "dump_hash": dump_hash,
            "dump_path": str(target),
            "schema": schema,
            "date_event_counts": dates,
            "snapshot_id": "readonly-export:" + dump_hash[7:],
            "snapshot_semantics": "consistent pg_dump; live source accessed only through SELECT role; coordinator is trusted not to mutate source rows",
            "prepared_at": time.time(),
            "official_dates": public_dataset(partition),
        }
        manifest.write_text(json.dumps(row, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "partition": partition,
                    "status": "PREPARED",
                    "dump_hash": row["dump_hash"],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
