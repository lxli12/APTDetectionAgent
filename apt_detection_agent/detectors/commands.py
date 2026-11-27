"""检测器准备、评价和测量命令。"""

from __future__ import annotations
from pathlib import Path
import argparse
import json
from apt_detection_agent.detectors.configuration import (
    DetectorConfig,
    load_config as detectorctl_load_config,
)
from apt_detection_agent.utils.storage import atomic_json
from apt_detection_agent.utils.configuration import resolve_root_paths
from apt_detection_agent.detectors.training import execute
from apt_detection_agent.detectors.training import train


def detectorctl_main(argv=None):
    parser = argparse.ArgumentParser(
        description="APT investigation and detector commands"
    )
    parser.add_argument("command", choices=["train", "verify", "status", "schema"])
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--split", choices=["agent_train", "agent_test"], default="agent_train"
    )
    parser.add_argument("--output", type=Path)
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args(argv))))
    if args.command == "schema":
        print(json.dumps(DetectorConfig.model_json_schema(), indent=2))
        return 0
    if not args.config:
        parser.error("--config required for a reproducible resource selection")
    # 解析帮助和配置 schema 后才装载 detector 的可选训练依赖。

    config = detectorctl_load_config(args.config)
    if (
        args.output
        and config.result_root.resolve() not in args.output.resolve().parents
    ):
        parser.error("output must remain below configured result root")
    artifacts = (
        train(config, args.split)
        if args.command == "train"
        else execute(config, args.command, args.split)
    )
    result = {
        "registry_hash": config.registry_hash,
        "split_role": args.split,
        "artifacts": artifacts,
    }
    if args.output:
        atomic_json(args.output, result)
    else:
        print(json.dumps(result, indent=2))
    return 0
