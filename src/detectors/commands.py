"""检测器准备、评价和测量命令。"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import json
import multiprocessing

from config import DetectorConfig, load_config as detectorctl_load_config
from detectors.preparation import execute, gate, jobs, prepare_one
from storage import atomic_json


def detectorctl_main(argv=None):
    parser = argparse.ArgumentParser(
        description="APT investigation and detector commands"
    )
    parser.add_argument(
        "command", choices=["qualify", "prepare", "verify", "status", "schema"]
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--split", choices=["agent_train", "agent_test"], default="agent_train"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "schema":
        print(json.dumps(DetectorConfig.model_json_schema(), indent=2))
        return 0
    if not args.config:
        parser.error("--config required for a reproducible resource selection")
    config = detectorctl_load_config(args.config)
    if args.output and config.data_root.resolve() not in args.output.resolve().parents:
        parser.error("output must remain on configured data root")
    # 将资格测量与普通离线管理操作交给对应入口。
    if args.command == "qualify":
        if args.split != "agent_train" or not config.qualification:
            parser.error(
                "qualification requires private Agent-Train qualification config"
            )
        from evaluation.detection_metrics import run_qualification

        if not args.output:
            parser.error(
                "qualification output must be an evaluator-private path below data_root"
            )
        private = run_qualification(
            {
                **config.qualification,
                "detector_specs": [s.model_dump(mode="json") for s in config.detectors],
            }
        )
        args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
        atomic_json(args.output / "private-report.json", private)
        (args.output / "private-report.json").chmod(0o600)
        return 0
    # 并发属于命令调用层；模型准备函数只执行一个独立任务。
    if args.command == "prepare" and config.workers > 1:
        gate(config, args.split)
        selected = list(jobs(config, args.split))
        if not selected:
            raise ValueError("no enabled detector/partition/seed combinations")
        executor = (
            ProcessPoolExecutor if config.executor == "process" else ThreadPoolExecutor
        )
        options = (
            {"mp_context": multiprocessing.get_context("spawn")}
            if config.executor == "process"
            else {}
        )
        with executor(max_workers=config.workers, **options) as pool:
            artifacts = list(pool.map(partial(prepare_one, config), selected))
    else:
        artifacts = execute(config, args.command, args.split)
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


def detector_evaluation_main(argv=None):
    # 评价进程独立加载私有标签，不与策略进程共享输入。
    from evaluation.detection_metrics import evaluate_prepared

    parser = argparse.ArgumentParser(description="Evaluate prepared detector scores")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    return evaluate_prepared(args.base, args.runs)


def detector_measurement_main(argv=None):
    # 计时与效果评价分开，测量不会由训练恢复命令隐式启动。
    from evaluation.system_metrics import measure_main

    return measure_main(argv)
