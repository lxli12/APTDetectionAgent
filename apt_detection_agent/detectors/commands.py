"""检测器准备、评价和测量命令。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apt_detection_agent.detectors.configuration import DetectorConfig, load_config
from apt_detection_agent.detectors.training import execute, train
from apt_detection_agent.utils.configuration import resolve_root_paths
from apt_detection_agent.utils.storage import atomic_json


def detectorctl_main(argv=None):
    """解析统一训练、验证、状态及配置结构命令并输出结果。"""
    parser = argparse.ArgumentParser(
        description="APT investigation and detector commands"
    )
    parser.add_argument("command", choices=["train", "verify", "status", "schema"])
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--datasets_name", nargs="+", help="实际执行的数据集名称"
    )
    parser.add_argument("--output", type=Path)
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args(argv))))
    if args.command == "schema":
        print(json.dumps(DetectorConfig.model_json_schema(), indent=2))
        return 0
    if not args.config:
        parser.error("--config required for a reproducible resource selection")

    if not args.datasets_name:
        parser.error("--datasets_name required")
    config = load_config(args.config)
    if (
        args.output
        and config.result_root.resolve() not in args.output.resolve().parents
    ):
        parser.error("output must remain below configured result root")
    artifacts = (
        train(config, args.datasets_name)
        if args.command == "train"
        else execute(config, args.command, args.datasets_name)
    )
    result = {
        "registry_hash": config.registry_hash,
        "datasets_name": args.datasets_name,
        "artifacts": artifacts,
    }
    if args.output:
        atomic_json(args.output, result)
    else:
        print(json.dumps(result, indent=2))
    return 0
