"""公开命令解析与执行分派；并发只负责组织独立运行，不实现模型算法。"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
import multiprocessing
from pathlib import Path
import argparse
import json
import os
import pwd
import subprocess
import sys

import yaml

from apt_agent.context import resolve_context
from apt_agent.loop import AgentRunner
from apt_agent.policy import APIClient, load_local_policy
from config import (
    AGENT_ABLATIONS,
    DetectorConfig,
    ExperimentConfig,
    load_config as detectorctl_load_config,
    plan,
    resolve_settings,
)
from detectors.training import execute, gate, jobs, prepare_one
from env.environment import (
    build_environment as control_build_environment,
    create_environment,
    data_preflight,
    prepare_agent_environment,
)
from env.knowledge import (
    build_index,
    identity,
    load_config as build_knowledge_load_config,
    normalize_to_disk,
    verify_artifact,
)
from env.schemas import EpisodeTask
from env.trace import iter_artifact_records, run_metadata_path
from preprocessing.datasets import source_TRAIN
from storage import (
    atomic_json,
    canonical,
    digest,
    file_hash,
    require_test_inputs,
    save_settings,
)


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
        builder, output_limit = resolve_context(
            config,
            {"max_new_tokens": policy.max_new_tokens, **policy_config},
            tokenizer,
            policy.model,
        )
        policy.max_new_tokens = output_limit
    elif kind == "api":
        builder, output_limit = resolve_context(config, policy_config)
        policy_config["max_tokens"] = output_limit
        policy = APIClient(**policy_config)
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
            retain_checkpoints=config.get("artifacts", {}).get(
                "retain_checkpoints", False
            ),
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


# 解析知识准备参数并调用对应的离线构建或验证步骤。
def build_knowledge_main():
    parser = argparse.ArgumentParser(
        description="APT investigation and detector commands"
    )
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


# 读取指定路径的 JSON 配置或清单。
def read_json(path):
    return json.loads(Path(path).read_text())


# 分派数据准备、资源检查与输入检查子命令。
def control_main(argv=None):
    parser = argparse.ArgumentParser(
        description="APT investigation and detector commands"
    )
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


# 读取检测器配置并执行选定的离线管理操作。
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


# 解析单次 Agent 环境准备命令。
def agent_setup_main(argv=None):

    parser = argparse.ArgumentParser(
        description="Prepare an Agent task or evaluate a saved run"
    )
    parser.add_argument("command", choices=["prepare", "evaluate"])
    parser.add_argument("--config", type=Path, default=Path("configs/agent.yaml"))
    parser.add_argument("--partition", choices=sorted(source_TRAIN))
    parser.add_argument("--model", help="Reusable model profile in configs/agent.yaml")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--detector-seed", type=int)
    parser.add_argument("--detector-run")
    parser.add_argument("--detector-config", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Override an existing parameter, e.g. context.max_input_tokens=32768",
    )
    parser.add_argument("--job", type=Path)
    parser.add_argument("--knowledge", type=Path)
    parser.add_argument("--tool-uid", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if args.command == "prepare":
        required = (
            "partition",
            "model",
            "seed",
            "detector_run",
            "detector_config",
            "job",
            "knowledge",
            "tool_uid",
        )
        missing = [
            "--" + key.replace("_", "-")
            for key in required
            if getattr(args, key) is None
        ]
        if missing:
            parser.error("prepare requires " + ", ".join(missing))
        settings = resolve_settings(yaml.safe_load(args.config.read_text()), args)
        settings["runtime"] = {
            "job": str(args.job.resolve()),
            "knowledge": str(args.knowledge.resolve()),
            "tool_uid": args.tool_uid,
            "output": str(output),
        }
        # 先检查已有快照，避免覆盖旧任务；真正准备成功后再发布运行参数。
        saved = output / "config.yaml"
        if saved.exists() and yaml.safe_load(saved.read_text()) != settings:
            parser.error("output already contains a different experiment configuration")
        task = prepare_agent_environment(
            settings, args.job.resolve(), args.knowledge.resolve(), args.tool_uid
        )
        save_settings(settings, output)
        print(task.run_id)
    else:
        if (
            any(
                getattr(args, key) is not None
                for key in (
                    "partition",
                    "model",
                    "seed",
                    "detector_seed",
                    "detector_run",
                    "detector_config",
                    "run_id",
                    "data_root",
                )
            )
            or args.overrides
        ):
            parser.error(
                "evaluate reads the saved output/config.yaml; no experiment overrides"
            )
        settings = yaml.safe_load((output / "config.yaml").read_text())
        # 私有标签只在独立评价命令中加载。
        from evaluation.system_metrics import evaluate_agent_output

        print(json.dumps(evaluate_agent_output(settings, output)))


# 解析实验组合并选择仅规划或执行。
def agent_jobs_main(argv=None):

    argv = list(sys.argv[1:] if argv is None else argv)
    # 查看既有产物时只读取文件，保持逐条追加和续跑的数据格式。
    if argv and argv[0] == "inspect":
        parser = argparse.ArgumentParser(
            description="Read an experiment JSON/JSONL artifact"
        )
        parser.add_argument("artifact", type=Path)
        parser.add_argument(
            "--record", type=int, help="One-based trace event or JSONL record number"
        )
        args = parser.parse_args(argv[1:])
        for value in iter_artifact_records(args.artifact, args.record):
            print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))
        return
    # 同一CLI提供Agent-Train准备/评价和既有正式Agent-Test矩阵。
    if argv and argv[0] in {"prepare", "evaluate"}:
        return agent_setup_main(argv)
    parser = argparse.ArgumentParser(
        description="APT investigation and detector commands"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ablation", action="append", choices=sorted(AGENT_ABLATIONS))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    raw = yaml.safe_load(args.config.read_text())
    cfg = ExperimentConfig.model_validate(raw.get("test_grid", raw))
    result = plan(cfg, args.ablation)
    if args.execute:
        execute_plan(result)
    else:
        print(json.dumps(result, indent=2))


def main():
    """统一入口；Bash只负责环境和启动，YAML保存实验参数。"""

    actions = {
        "agent": cli_main,
        "evaluate-detectors": detector_evaluation_main,
        "measure": detector_measurement_main,
        "agent-jobs": agent_jobs_main,
        "detector": detectorctl_main,
        "control": control_main,
        "knowledge": build_knowledge_main,
    }
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(
            "usage: main.py {agent,agent-jobs,detector,evaluate-detectors,measure,control,knowledge} [arguments]"
        )
        return
    action = sys.argv.pop(1)
    if action not in actions:
        raise SystemExit("unknown command: " + action)
    return actions[action]()


# 调用公开命令执行已经展开的配置计划。
def execute_plan(plan_body):
    if (
        digest({k: v for k, v in plan_body.items() if k != "plan_hash"})
        != plan_body["plan_hash"]
    ):
        raise ValueError("plan content changed")
    for path, sha in plan_body["inputs"].items():
        if file_hash(path) != sha:
            raise ValueError("reviewed input changed")

    # 逐运行核验配置与冻结身份，再交给指定角色启动器。
    for row in plan_body["runs"]:
        launch = row["launch"]
        require_test_inputs(launch["freeze_inventory"], launch["expected_freeze_hash"])
        root = Path(row["root"])
        receipt = root / "completed.json"
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved["plan_hash"] != plan_body["plan_hash"]:
                raise ValueError("cannot reuse results from another plan")
            if (
                file_hash(run_metadata_path(root / "traces"))
                != saved["run_manifest_hash"]
            ):
                raise ValueError("completed run changed")
            continue

        if os.geteuid() != 0:
            raise PermissionError("formal runs require the administrator UID launcher")
        identity = pwd.getpwnam(launch["roles"]["agent"]["user"])
        if identity.pw_uid == 0:
            raise ValueError("agent must use a separate non-root UID")
        root.mkdir(parents=True, exist_ok=True)
        (root / "logs").mkdir(exist_ok=True)
        run_root = root / "traces"
        if run_root.exists():
            raise ValueError(
                "incomplete run exists; inspect and explicitly resume its harness before grid recovery"
            )
        run_root.mkdir(mode=0o700)
        os.chown(run_root, identity.pw_uid, identity.pw_gid)
        (root / "config.yaml").write_text(yaml.safe_dump(row["agent"]))
        atomic_json(root / "logs/launch.json", launch)
        # launcher requires root-owned non-writable config parents and actual isolated UIDs.
        subprocess.run(row["argv"], check=True)
        manifest = run_metadata_path(root / "traces")
        data = json.loads(manifest.read_text())
        if (
            data.get("policy_hash") != row["agent"]["policy"]["policy_hash"]
            or data.get("ablations") != row["agent"]["ablations"]
            or any(
                data.get("task", {}).get(k) != v
                for k, v in row["agent"]["task"].items()
            )
        ):
            raise ValueError("completed run differs from planned policy/task/ablation")
        if data.get("done") is not True:
            raise ValueError("run did not publish a completed manifest")
        atomic_json(
            receipt,
            {
                "plan_hash": plan_body["plan_hash"],
                "run_manifest_hash": file_hash(manifest),
            },
        )


# 解析已保存检测器评分的评价命令。
def detector_evaluation_main(argv=None):
    # 评价进程独立加载私有标签，不与策略进程共享输入。
    from evaluation.detection_metrics import evaluate_prepared

    parser = argparse.ArgumentParser(description="Evaluate prepared detector scores")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    return evaluate_prepared(args.base, args.runs)


# 解析检测器实际推理测量命令。
def detector_measurement_main(argv=None):
    # 计时与效果评价分开，测量不会由训练恢复命令隐式启动。
    from evaluation.system_metrics import measure_main

    return measure_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
