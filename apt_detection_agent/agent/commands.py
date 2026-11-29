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
)
from apt_detection_agent.agent.factory import get_agent, get_environment, get_model
from apt_detection_agent.agent.logging import attach_file_handler, detach_file_handler
from apt_detection_agent.agent.runner import AgentRunner
from apt_detection_agent.agent.trace import iter_artifact_records
from apt_detection_agent.environment.apt_env import prepare_agent_environment
from apt_detection_agent.environment.event_store import export_readable
from apt_detection_agent.environment.windows import EpisodeTask
from apt_detection_agent.evaluation.eval_agent import evaluate_agent_output
from apt_detection_agent.utils.configuration import (
    TRAIN_PARTITIONS,
    TEST_PARTITIONS,
    load_yaml,
    MethodPaths,
    agent_root,
    resolve_root_paths,
)
from apt_detection_agent.utils.storage import canonical, readable_json

app = typer.Typer(add_completion=False)
export_app = typer.Typer(add_completion=False)


@app.command()
def run(
    config: Annotated[list[Path], typer.Option("--config", dir_okay=False)],
    datasets_name: Annotated[str, typer.Option("--datasets_name")],
    exp_name: Annotated[str, typer.Option("--exp_name")],
    prepare_path: Annotated[str, typer.Option("--prepare_path")],
    resume: Annotated[bool, typer.Option("--resume")] = False,
    overrides: Annotated[list[str] | None, typer.Option("--set")] = None,
):
    """解析运行配置并冻结参数，然后运行或恢复一次 Agent 调查。"""
    config = resolve_root_paths(config)
    output = agent_root(datasets_name, exp_name)
    resolved = load_runtime(config, overrides or ())
    if (resolved.task.partition, resolved.exp_name, resolved.prepare_path) != (
        datasets_name,
        exp_name,
        prepare_path,
    ):
        raise ValueError("runtime configuration differs from selected experiment")
    frozen = freeze_runtime(resolved, output, resume)
    run_agent(frozen, output, resume)


@export_app.command()
def export(
    episode: Annotated[Path, typer.Argument(file_okay=False)],
    output: Annotated[Path | None, typer.Option("--output")] = None,
):
    """将已保存轨迹导出为可读文件。"""
    episode, output = resolve_root_paths((episode, output))
    typer.echo(str(export_readable(MethodPaths(episode, "agent").traces, output)))


def agent_jobs_main(argv=None):
    """分派任务准备、结果检查和实验计划执行。"""
    argv = list(sys.argv[1:] if argv is None else argv)
    # 查看既有产物时只读取文件，保持逐条追加和续跑的数据格式。
    if argv and argv[0] == "inspect":
        parser = argparse.ArgumentParser(
            description="Read an experiment JSON/JSONL artifact"
        )
        parser.add_argument("artifact", type=Path)
        parser.add_argument("--view", choices=("raw", "messages"), default="raw")
        parser.add_argument(
            "--record",
            type=int,
            help="One-based model call or JSONL record",
        )
        args = parser.parse_args(argv[1:])
        for value in iter_artifact_records(args.artifact, args.record):
            if args.view == "messages":
                print_call_messages(value)
            else:
                print(readable_json(value))
        return
    # 同一入口处理 Agent-Train 准备、独立评价与 Agent-Test 实验计划。
    if argv and argv[0] in {"prepare", "run", "evaluate"}:
        return agent_setup_main(argv)
    parser = argparse.ArgumentParser(
        description="APT investigation and detector commands"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--exp_name", required=True)
    parser.add_argument("--prepare_path", required=True)
    parser.add_argument("--ablation", action="append", choices=sorted(AGENT_ABLATIONS))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--datasets_name",
        nargs="+",
        choices=sorted((*TRAIN_PARTITIONS, *TEST_PARTITIONS)),
        required=True,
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
    cfg = ExperimentConfig.model_validate(
        {**raw, "exp_name": args.exp_name, "prepare_path": args.prepare_path}
    )
    result = plan(cfg, args.ablation)
    if args.execute:
        dispatch_plan(result)
    else:
        print(json.dumps(result, indent=2))


def print_call_messages(value):
    """按角色展开真实输入，JSON 正文仅在阅读时派生缩进视图。"""
    context = value["compaction" if value["kind"] == "context_compaction" else "input"][
        "context"
    ]
    for message in context["messages"]:
        print(f"\n[{message['role']}]")
        content = message["content"]
        try:
            content = readable_json(json.loads(content))
        except (json.JSONDecodeError, TypeError):
            pass
        print(content)


def agent_setup_main(argv=None):
    """按必填数据集和实验名准备、执行或评价同一调查。"""
    parser = argparse.ArgumentParser(
        description="Prepare, run or evaluate an Agent experiment"
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "run", "evaluate"):
        sub = subcommands.add_parser(command)
        sub.add_argument(
            "--datasets_name",
            required=True,
            choices=sorted((*TRAIN_PARTITIONS, *TEST_PARTITIONS)),
        )
        sub.add_argument("--exp_name", required=True)
        sub.add_argument(
            "--prepare_path",
            required=True,
            help="准备产物目录名，例如 26112802，读取 outputs/<数据集>/26112802/",
        )
        if command == "prepare":
            sub.add_argument("--config", type=Path, default=Path("configs/agent.yaml"))
            sub.add_argument("--model", required=True)
            sub.add_argument(
                "--detector-config", type=Path, default=Path("configs/detectors.yaml")
            )
            sub.add_argument("--data-root", type=Path)
            sub.add_argument(
                "--source-run",
                type=Path,
                help="已有 Agent 实验目录，读取指定窗口开始前的检查点",
            )
            # 窗口从 1 开始编号；--from-window 10 --window-count 1 只调查第 10 窗。
            sub.add_argument(
                "--from-window",
                type=int,
                default=1,
                help="从第 x 窗开始；10 配合 count=1 只跑第 10 窗",
            )
            sub.add_argument(
                "--window-count",
                type=int,
                help="连续调查 n 个实际回放窗口，不按自然日空档计数",
            )
            sub.add_argument(
                "--reuse-detectors-from",
                type=Path,
                help="复用已有实验的 detector 线索，从第 1 窗建立新调查",
            )
        if command in {"prepare", "run"}:
            sub.add_argument("--set", dest="overrides", action="append", default=[])
        if command == "run":
            sub.add_argument("--resume", action="store_true")
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args(argv))))
    output = agent_root(args.datasets_name, args.exp_name)
    paths = MethodPaths(output, "agent")
    saved = paths.results / "config.yaml"
    if args.command == "prepare":
        settings = resolve_settings(load_yaml(args.config), args)
        task = prepare_agent_environment(
            settings,
            output / "runtime/environment",
            source_run=args.source_run,
            start_window=args.from_window,
            window_count=args.window_count,
            reuse_detectors_from=args.reuse_detectors_from,
        )
        print(json.dumps({"run_id": task.run_id, "config": str(saved)}))
    elif args.command == "run":
        resolved = load_runtime([saved], args.overrides)
        if resolved.prepare_path != args.prepare_path:
            raise ValueError("prepare_path differs from the saved Agent configuration")
        frozen = freeze_runtime(resolved, output, args.resume)
        run_agent(frozen, output, args.resume)
    else:
        settings = yaml.safe_load(saved.read_text())
        if settings["prepare_path"] != args.prepare_path:
            raise ValueError("prepare_path differs from the saved Agent configuration")
        print(json.dumps(evaluate_agent_output(settings, output)))


def run_agent(config, output, resume=False):
    """执行已验证的运行配置；入口负责保存最终配置。"""
    task = EpisodeTask.model_validate(config["task"])
    # 模型和上下文在环境初始化前解析，运行器仅接收已构造的 Agent。
    policy, builder = get_model(config)
    env = get_environment(config["environment"], task)
    handler = attach_file_handler(MethodPaths(Path(output), "agent").logs / "debug.log")
    try:
        agent = get_agent(
            config, env=env, policy=policy, output=output, builder=builder
        )
        result = AgentRunner(agent=agent).run(
            task,
            resume=resume,
            source_checkpoint=None if resume else config.get("source_checkpoint"),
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
