# 从已有官方训练快照准备经审阅配置指定的辅助统计产物。
"""Prepare an existing official Agent-Train snapshot with a reviewed statistical config."""

from pathlib import Path
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time

from psycopg.conninfo import make_conninfo
import yaml

from config import DetectorConfig
from preprocessing.datasets import (
    source_PIN as PIN,
    source_SOURCE_CONFIG_HASH as SOURCE_CONFIG_HASH,
    source_TRAIN as TRAIN,
)
from storage import atomic_json, file_hash


# 校验快照、凭据与配置后执行统计准备并记录结果。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--credentials", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--estimated-minutes", nargs=2, type=float, required=True)
    args = parser.parse_args()
    low, high = args.estimated_minutes
    if not 0 < low <= high:
        parser.error("positive ordered runtime estimate required")
    source = json.loads(args.snapshot.read_text())
    partition = source["partition"]
    if (
        partition not in TRAIN
        or source.get("status") != "RESTORED_VERIFIED"
        or source["upstream_commit"] != PIN
        or source["source_config_hash"] != SOURCE_CONFIG_HASH
    ):
        raise ValueError("verified official Agent-Train snapshot required")
    if args.credentials.stat().st_mode & 0o077:
        raise PermissionError("private credentials required")
    config = yaml.safe_load(args.config.read_text())
    specs = [s for s in config["detectors"] if s.get("enabled", True)]
    if (
        len(specs) != 1
        or specs[0]["adapter"] != "detectors.preparation:StatisticalAdapter"
    ):
        raise ValueError("exactly one reviewed statistical adapter required")
    if partition not in specs[0]["supported_partitions"]:
        raise ValueError("partition absent from reviewed config")
    config["detectors"] = specs
    specs[0]["supported_partitions"] = [partition]
    config["partitions"] = {
        partition: {
            **config["partitions"][partition],
            **{
                key: source[key]
                for key in ("snapshot_id", "dump_hash", "source_config_hash")
            },
        }
    }
    parsed = DetectorConfig.model_validate(config)
    if args.output.resolve() == args.config.resolve():
        raise ValueError("output must not overwrite reviewed config")
    if args.output.exists() or args.output.with_suffix(".run.json").exists():
        raise ValueError(
            "run output exists; use a new run name and reuse immutable caches"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    effective = args.output.with_suffix(".config.yaml")
    effective.write_text(yaml.safe_dump(parsed.model_dump(mode="json")))
    auth = json.loads(args.credentials.read_text())
    parameters = {
        **specs[0].get("parameters", {}),
        **config["partitions"][partition].get("parameters", {}),
        **specs[0].get("partition_parameters", {}).get(partition, {}),
    }
    env = dict(os.environ)
    env[parameters["dsn_env"]] = make_conninfo(
        host="127.0.0.1",
        port=5432,
        dbname=source["database"],
        user=auth["user"],
        password=auth["password"],
    )
    started = dt.datetime.now(dt.timezone.utc)
    record = dict(
        partition=partition,
        split_role="agent_train",
        status="running",
        started_at_utc=started.isoformat(),
        estimated_minutes=[low, high],
        next_check_at_utc=(started + dt.timedelta(minutes=min(30, low))).isoformat(),
        configuration_hash=file_hash(effective),
        snapshot_hash=file_hash(args.snapshot),
        output=str(args.output),
        acceptance="COMPLETE deployment plus score diagnostics; not detection efficacy",
    )
    receipt = args.output.with_suffix(".run.json")
    atomic_json(receipt, record)
    start_clock = time.monotonic()
    try:
        with args.output.with_suffix(".log").open("w") as log:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "main",
                    "detector",
                    "prepare",
                    "--config",
                    str(effective),
                    "--split",
                    "agent_train",
                    "--output",
                    str(args.output),
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        record.update(
            status="prepared" if result.returncode == 0 else "failed",
            exit_code=result.returncode,
        )
    except BaseException as error:
        record.update(status="interrupted", error_type=type(error).__name__)
        raise
    finally:
        record.update(
            elapsed_seconds=time.monotonic() - start_clock,
            finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        )
        atomic_json(receipt, record)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
