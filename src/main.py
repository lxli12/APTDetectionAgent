from __future__ import annotations

from pathlib import Path
import argparse
import json
import sys

import yaml

from apt_agent.context import ContextBuilder
from apt_agent.loop import AgentRunner
from apt_agent.policy import APIClient, load_local_policy
from config import DetectorConfig, load_config as detectorctl_load_config
from detectors.training import execute
from env.environment import (
    build_environment as control_build_environment,
    create_environment,
    data_preflight,
)
from env.schemas import EpisodeTask
from env.knowledge import (
    build_index,
    identity,
    load_config as build_knowledge_load_config,
    normalize_to_disk,
    verify_artifact,
)
from storage import atomic_json, canonical, digest

# 集中实现 main 的职责，保留算法与边界检查。

# 装配调查运行环境，并提供 Agent 执行与续跑的命令行入口。


# 根据运行配置选择本地环境或隔离工具进程代理。


# 解析运行参数，加载任务与策略并启动调查循环。
def cli_main():
    parser = argparse.ArgumentParser(
        description="One evidence-grounded loop for teachers and policies"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    task = EpisodeTask.model_validate(config["task"])
    # 先解析策略/上下文配置，避免配置错误时已启动数据库与检测推理。
    policy_config = dict(config["policy"])
    kind = policy_config.pop("kind", "api")
    if kind == "local":
        policy, tokenizer = load_local_policy(policy_config)
        builder = ContextBuilder(
            config.get("context_budget", 16384),
            lambda text: len(tokenizer.encode(text, add_special_tokens=False)),
            limits=config.get("context_limits"),
        )
    elif kind == "api":
        policy = APIClient(**policy_config)
        builder = ContextBuilder(
            token_budget=config.get("context_budget", 65536),
            limits=config.get("context_limits"),
        )
    else:
        raise ValueError("unknown policy kind")
    env = create_environment(config["environment"], task)
    try:
        result = AgentRunner(
            env,
            policy,
            args.output,
            builder,
            ablations=config.get("ablations"),
            memory_lifecycle=config.get("memory_lifecycle"),
        ).run(
            task, resume=args.resume, source_checkpoint=config.get("source_checkpoint")
        )
        reason = result["environment"]["counters"]["reason"]
        print(
            json.dumps(
                {
                    "run_id": task.run_id,
                    "termination_reason": reason,
                    "active_alerts": len(result["alerts"]),
                }
            )
        )
        if reason in {"policy_error", "runtime_error", "tool_error"}:
            raise SystemExit(1)
    finally:
        env.adapter.close()


# 提供离线知识库规范化、索引构建与校验命令。
"""Explicit offline knowledge preparation CLI; no experiment is launched."""


# 解析知识准备参数并调用对应的离线构建或验证步骤。
def build_knowledge_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["normalize", "index", "verify"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--model-cache", type=Path)
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Explicitly download pinned encoder/reranker into --model-cache during index",
    )
    args = parser.parse_args()
    config = build_knowledge_load_config(args.config)
    if args.output_root:
        config.output_root = args.output_root.resolve()
    if args.download_models and (args.command != "index" or not args.model_cache):
        parser.error("--download-models requires index and an explicit --model-cache")
    # 根据子命令执行规范化、索引构建或已有产物校验。
    if args.command == "normalize":
        result = {
            "normalized_path": str(normalize_to_disk(config)),
            "status": "NORMALIZED",
        }
    elif args.command == "index":
        path = build_index(
            config, cache_dir=args.model_cache, download_models=args.download_models
        )
        result = {
            "artifact_path": str(path),
            "knowledge_manifest_hash": digest(verify_artifact(path)),
            "status": "COMPLETE",
        }
    else:
        path = config.output_root / digest(identity(config))[7:]
        result = {
            "artifact_path": str(path),
            "knowledge_manifest_hash": digest(verify_artifact(path)),
            "status": "COMPLETE",
        }
    print(canonical(result))


# 提供数据准备、预检和实验输入检查命令。
"""Dataset preparation, source preflight and input verification."""


# 读取指定路径的 JSON 配置或清单。
def read_json(path):
    return json.loads(Path(path).read_text())


# 分派数据准备、资源检查与输入检查子命令。
def control_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    split = sub.add_parser(
        "split", help="evaluator/preparation-only: fixed source split metadata"
    )
    split.add_argument("--upstream", type=Path, required=True)
    split.add_argument(
        "--output", type=Path, required=True, help="private evaluator manifest"
    )
    split.add_argument("--public-output", type=Path, required=True)
    command = sub.add_parser("preflight")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument(
        "--universe-output",
        type=Path,
        help="private preparation-only complete graph UUID inventory",
    )
    inputs = sub.add_parser(
        "prepare-inputs", help="record actual test inputs, without stage dependencies"
    )
    inputs.add_argument(
        "--resources", type=Path, required=True, help="JSON name -> absolute path"
    )
    inputs.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("check-inputs")
    check.add_argument("inventory", type=Path)
    schemas = sub.add_parser("tool-registry")
    schemas.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    # 分派公开数据准备、预检和输入管理命令。
    if args.command == "split":
        from preprocessing.datasets import (
            build_split_manifest,
            public_partition,
        )

        manifest = build_split_manifest(args.upstream)
        atomic_json(args.output, manifest)
        args.output.chmod(0o600)
        atomic_json(
            args.public_output,
            {
                "upstream_commit": manifest["upstream_commit"],
                "source_config_hash": manifest["source_config_hash"],
                "partitions": [
                    public_partition(partition) for partition in manifest["partitions"]
                ],
            },
        )
        print("Wrote separate private and public source manifests.")
    elif args.command == "preflight":
        env, task = control_build_environment(read_json(args.config))
        try:
            result = data_preflight(env, task, args.universe_output)
            atomic_json(args.output, result)
            print(
                json.dumps(
                    {key: value for key, value in result.items() if key != "results"}
                )
            )
            return 0 if result["ok"] else 1
        finally:
            env.adapter.close()
    elif args.command == "prepare-inputs":
        from storage import resource_inventory, verify_input_manifest

        if args.output.exists():
            raise FileExistsError("use a new input manifest path")
        body = {
            "split_role": "agent_test",
            "resources": {
                name: resource_inventory(path)
                for name, path in read_json(args.resources).items()
            },
        }
        manifest = {**body, "freeze_hash": digest(body)}
        verify_input_manifest(manifest)
        atomic_json(args.output, manifest, indent=2)
        print(manifest["freeze_hash"])
    elif args.command == "check-inputs":
        from storage import require_test_inputs

        print(require_test_inputs(args.inventory))
    elif args.command == "tool-registry":
        from env.tools import default_registry

        registry = default_registry()
        atomic_json(
            args.output,
            {
                "tool_registry_hash": registry.hash,
                "tools": [value.model_dump() for value in registry.specs.values()],
            },
        )
        print(registry.hash)
    return 0


# 提供研究人员使用的检测器准备、资格检查与状态查询命令。
"""Researcher-only detector qualify/prepare/verify/status. Never called by runtime."""


# 读取检测器配置并执行选定的离线管理操作。
def detectorctl_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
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
    result = {
        "registry_hash": config.registry_hash,
        "split_role": args.split,
        "artifacts": execute(config, args.command, args.split),
    }
    if args.output:
        atomic_json(args.output, result)
    else:
        print(json.dumps(result, indent=2))
    return 0


def main():
    """统一入口；Bash只负责环境和启动，YAML保存实验参数。"""

    actions = {
        "agent": cli_main,
        "detector": detectorctl_main,
        "control": control_main,
        "knowledge": build_knowledge_main,
    }
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("usage: main.py {agent,detector,control,knowledge} [arguments]")
        return
    action = sys.argv.pop(1)
    if action not in actions:
        raise SystemExit("unknown command: " + action)
    return actions[action]()


if __name__ == "__main__":
    main()
