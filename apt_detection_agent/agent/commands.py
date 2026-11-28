"""统一提供 Agent 运行、准备、实验调度、独立评价及轨迹导出命令。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Annotated

import typer
import yaml

from apt_detection_agent.agent.configuration import freeze_runtime, load_runtime
from apt_detection_agent.agent.experiments import (
    AGENT_ABLATIONS,
    ExperimentConfig,
    plan,
    resolve_settings,
    save_settings,
)
from apt_detection_agent.agent.factory import get_agent, get_environment, get_model
from apt_detection_agent.agent.logging import attach_file_handler, detach_file_handler
from apt_detection_agent.agent.runner import AgentRunner
from apt_detection_agent.agent.trace import iter_artifact_records
from apt_detection_agent.environment.apt_env import prepare_agent_environment
from apt_detection_agent.environment.event_store import export_readable
from apt_detection_agent.environment.windows import EpisodeTask, task_inputs
from apt_detection_agent.evaluation.eval_agent import evaluate_agent_output
from apt_detection_agent.utils.configuration import (
    TRAIN_PARTITIONS,
    TEST_PARTITIONS,
    load_yaml,
    project_paths,
    resolve_root_paths,
)
from apt_detection_agent.utils.storage import canonical

app = typer.Typer(add_completion=False)
export_app = typer.Typer(add_completion=False)


@app.command()
def run(
    config: Annotated[list[Path], typer.Option("--config", dir_okay=False)],
    output: Annotated[Path, typer.Option("--output")],
    resume: Annotated[bool, typer.Option("--resume")] = False,
    overrides: Annotated[list[str] | None, typer.Option("--set")] = None,
):
    """解析运行配置并冻结参数，然后运行或恢复一次 Agent 调查。"""
    config, output = resolve_root_paths((config, output))
    resolved = load_runtime(config, overrides or ())
    frozen = freeze_runtime(resolved, output, resume)
    run_agent(frozen, output, resume)


@export_app.command()
def export(
    episode: Annotated[Path, typer.Argument(file_okay=False)],
    output: Annotated[Path | None, typer.Option("--output")] = None,
):
    """将已保存轨迹导出为可读文件。"""
    episode, output = resolve_root_paths((episode, output))
    typer.echo(str(export_readable(episode, output)))


def agent_jobs_main(argv=None):
    """分派任务准备、结果检查和实验计划执行。"""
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
            help="One-based decision step or JSONL record",
        )
        args = parser.parse_args(argv[1:])
        for value in iter_artifact_records(args.artifact, args.record):
            print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))
        return
    # 同一入口处理 Agent-Train 准备、独立评价与 Agent-Test 实验计划。
    if argv and argv[0] in {"prepare", "evaluate"}:
        return agent_setup_main(argv)
    parser = argparse.ArgumentParser(
        description="APT investigation and detector commands"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ablation", action="append", choices=sorted(AGENT_ABLATIONS))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--datasets_name",
        nargs="+",
        choices=sorted((*TRAIN_PARTITIONS, *TEST_PARTITIONS)),
    )
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args(argv))))
    raw = load_yaml(args.config)
    raw = raw.get("test_grid", raw)
    if args.datasets_name:
        raw = {
            **raw,
            "partitions": args.datasets_name,
            "tasks": {name: raw["tasks"][name] for name in args.datasets_name},
        }
    cfg = ExperimentConfig.model_validate(raw)
    result = plan(cfg, args.ablation)
    if args.execute:
        dispatch_plan(result)
    else:
        print(json.dumps(result, indent=2))


def agent_setup_main(argv=None):
    """解析任务准备或独立评价参数，并调用对应执行流程。"""
    parser = argparse.ArgumentParser(
        description="Prepare an Agent task or evaluate a saved run"
    )
    parser.add_argument("command", choices=["prepare", "evaluate"])
    parser.add_argument("--config", type=Path, default=Path("configs/agent.yaml"))
    parser.add_argument(
        "--datasets_name", choices=sorted((*TRAIN_PARTITIONS, *TEST_PARTITIONS))
    )
    parser.add_argument("--model", help="Reusable model profile in configs/agent.yaml")
    parser.add_argument("--detector-run")
    parser.add_argument("--detector-config", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Override an existing parameter, e.g. context.max_input_tokens=24576",
    )
    parser.add_argument("--job", type=Path)
    parser.add_argument("--output", type=Path)
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args(argv))))
    if args.command == "evaluate" and args.output is None:
        parser.error("--output is required to evaluate a saved run")
    output = (
        args.output
        or project_paths()["result"]["agent"]
        / (args.run_id or f"{args.datasets_name}-{args.model}")
    ).resolve()
    if args.command == "prepare":
        required = (
            "datasets_name",
            "model",
            "detector_run",
            "detector_config",
            "job",
        )
        missing = [
            "--" + (key if key == "datasets_name" else key.replace("_", "-"))
            for key in required
            if getattr(args, key) is None
        ]
        if missing:
            parser.error("prepare requires " + ", ".join(missing))
        settings = resolve_settings(load_yaml(args.config), args)
        settings["runtime"] = {
            "job": str(args.job.resolve()),
            "output": str(output),
        }
        # 先检查已有快照，避免覆盖旧任务；真正准备成功后再发布运行参数。
        saved = output / "config.yaml"
        if saved.exists() and task_inputs(
            yaml.safe_load(saved.read_text())
        ) != task_inputs(settings):
            parser.error("output already contains a different experiment configuration")
        task = prepare_agent_environment(settings, args.job.resolve())
        save_settings(settings, output)
        print(task.run_id)
    else:
        if (
            any(
                getattr(args, key) is not None
                for key in (
                    "datasets_name",
                    "model",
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

        print(json.dumps(evaluate_agent_output(settings, output)))


def run_agent(config, output, resume=False):
    """执行已验证的运行配置；入口负责保存最终配置。"""
    task = EpisodeTask.model_validate(config["task"])
    # 模型和上下文在环境初始化前解析，运行器仅接收已构造的 Agent。
    policy, builder = get_model(config)
    env = get_environment(config["environment"], task)
    handler = attach_file_handler(Path(output) / "logs/debug.log")
    try:
        agent = get_agent(
            config, env=env, policy=policy, output=output, builder=builder
        )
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


def dispatch_plan(plan_body):
    # 公开入口仅分派到计划指定的部署启动器，不在库内改变系统身份或权限。
    """将完整实验计划传给同一个部署启动器执行。"""
    runs = plan_body["runs"]
    if not runs:
        raise ValueError("no planned runs")
    # 同一计划使用统一的部署启动器。
    command = runs[0]["argv"][:3]
    if any(row["argv"][:3] != command for row in runs):
        raise ValueError("one deployment launcher is required per plan")
    # 通过标准输入传递已展开计划，不生成额外的阶段配置文件。
    subprocess.run(
        [*command, "--plan-stdin"], input=canonical(plan_body), text=True, check=True
    )
