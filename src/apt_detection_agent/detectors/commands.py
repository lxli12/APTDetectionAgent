"""检测器准备、评价和测量命令。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apt_detection_agent.detectors.configuration import CALIBRATION_SPLITS, DetectorConfig, load_config
from apt_detection_agent.detectors.training import execute, train
from apt_detection_agent.preprocessing.featurization import prepare_shared
from apt_detection_agent.utils.configuration import resolve_root_paths, resource_root
from apt_detection_agent.utils.runtime import configure_cuda_devices


def detectorctl_main(argv=None):
    """解析统一训练、状态及配置结构命令并输出结果。"""
    parser = argparse.ArgumentParser(description="APT investigation and detector commands")
    parser.add_argument("command", choices=["prepare-shared", "train", "status", "schema"])
    parser.add_argument("--config", type=Path, default=resource_root() / "configs/detectors.yaml")
    parser.add_argument("--datasets_name", nargs="+", help="实际执行的数据集名称")
    parser.add_argument("--exp_name")
    parser.add_argument("--detector_name", choices=list(CALIBRATION_SPLITS), help="训练必填，每次指定一个方法")
    parser.add_argument("--gpu", type=int, help="训练必填，选择 nvidia-smi 物理 GPU 编号，进程内部自动映射")
    parser.add_argument("--universe-only", action="store_true", help="仅补生成共享测试评价节点总体，不执行正常数据准备和构图")
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args(argv))))
    if args.command == "schema":
        print(json.dumps(DetectorConfig.model_json_schema(), indent=2))
        return 0
    if not args.datasets_name:
        parser.error("--datasets_name required")
    if not args.exp_name:
        parser.error("--exp_name required")
    if args.universe_only and args.command != "prepare-shared":
        parser.error("--universe-only requires prepare-shared")
    if args.command == "train":
        if not args.detector_name:
            parser.error("train requires --detector_name")
        if args.gpu is None or args.gpu < 0:
            parser.error("train requires --gpu with a nonnegative physical GPU index")
        configure_cuda_devices((f"cuda:{args.gpu}",), restart=True)
    elif args.gpu is not None:
        parser.error("--gpu is only used by train")
    config = load_config(args.config, args.exp_name)
    if args.command == "prepare-shared":
        artifacts = prepare_shared(config, args.datasets_name, universe_only=args.universe_only)
    else:
        artifacts = (
            train(config, args.datasets_name, args.detector_name, args.gpu)
            if args.command == "train"
            else execute(config, args.command, args.datasets_name, args.detector_name)
        )
    result = {"datasets_name": args.datasets_name, "artifacts": artifacts}
    print(json.dumps(result, indent=2))
    return 0
