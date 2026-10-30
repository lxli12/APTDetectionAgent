"""Agent 运行、实验准备和任务调度命令。"""

from __future__ import annotations

from pathlib import Path
import argparse
import json
import subprocess
import sys

import yaml

from apt_agent.factory import get_model, get_environment, get_agent
from apt_agent.logging import attach_file_handler, detach_file_handler
from apt_agent.loop import AgentRunner
from experiments import save_settings
from env.environment import prepare_agent_environment
from env.schemas import EpisodeTask
from env.trace import iter_artifact_records
from experiments import AGENT_ABLATIONS, ExperimentConfig, plan, resolve_settings
from preprocessing.datasets import source_TRAIN
from storage import canonical


def run_agent(config, output, resume=False, resume_repair_from=None):
    """执行已验证的运行配置；入口负责保存最终配置。"""
    if resume_repair_from is not None:
        from env.checkpoint_store import valid_ref

        if not resume or not valid_ref(resume_repair_from):
            raise ValueError(
                "resume repair requires --resume and a sha256 implementation hash"
            )
    task = EpisodeTask.model_validate(config["task"])
    # 模型和上下文在环境初始化前解析，运行器仅接收已构造的 Agent。
    policy, builder = get_model(config)
    env = get_environment(config["environment"], task)
    handler = attach_file_handler(Path(output) / "logs/debug.log")
    try:
        agent = get_agent(
            config, env=env, policy=policy, output=output, builder=builder
        )
        agent.resume_repair_from = resume_repair_from
        result = AgentRunner(agent=agent).run(
            task, resume=resume, source_checkpoint=config.get("source_checkpoint")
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
        detach_file_handler(handler)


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
        from evaluation.report import evaluate_agent_output

        print(json.dumps(evaluate_agent_output(settings, output)))


def agent_jobs_main(argv=None):

    argv = list(sys.argv[1:] if argv is None else argv)
    # 查看既有产物时只读取文件，保持逐条追加和续跑的数据格式。
    if argv and argv[0] == "inspect":
        parser = argparse.ArgumentParser(
            description="Read an experiment JSON/JSONL artifact"
        )
        parser.add_argument("artifact", type=Path)
        parser.add_argument(
            "--record",
            type=int,
            help="One-based decision step (legacy trace event or JSONL record)",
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
        dispatch_plan(result)
    else:
        print(json.dumps(result, indent=2))


def dispatch_plan(plan_body):
    # 公开入口仅分派到计划指定的部署启动器，不在库内改变系统身份或权限。
    runs = plan_body["runs"]
    if not runs:
        raise ValueError("no planned runs")
    # 同一个计划必须由同一个隔离启动器执行。
    command = runs[0]["argv"][:3]
    if any(row["argv"][:3] != command for row in runs):
        raise ValueError("one deployment launcher is required per plan")
    # 通过标准输入传递已展开计划，不生成额外的阶段配置文件。
    subprocess.run(
        [*command, "--plan-stdin"], input=canonical(plan_body), text=True, check=True
    )
