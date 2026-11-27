"""检测器准备、评价和测量命令。"""

# 模块关系：检测器准备、评价和测量命令。

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import json
import multiprocessing

from config import DetectorConfig, load_config as detectorctl_load_config
from storage import atomic_json, resolve_root_paths


# 用途：解析检测器准备、状态或核验命令并调用准备流水线。
# 输入：argv：CLI 参数序列；None 时由 argparse 读取进程参数；默认 None。
# 返回：0。
def detectorctl_main(argv=None):
    parser = argparse.ArgumentParser(
        description="APT investigation and detector commands"
    )
    parser.add_argument("command", choices=["prepare", "verify", "status", "schema"])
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
    from detectors.preparation import execute, gate, jobs, prepare_one

    config = detectorctl_load_config(args.config)
    if args.output and config.result_root.resolve() not in args.output.resolve().parents:
        parser.error("output must remain below configured result root")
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
