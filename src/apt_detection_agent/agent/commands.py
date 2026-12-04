"""统一提供 Agent 运行、准备、实验调度、独立评价及轨迹导出命令。"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import subprocess
import sys
from typing import Annotated

import typer
import yaml

from apt_detection_agent.agent.configuration import freeze_runtime, load_runtime
from apt_detection_agent.agent.context import load_prompt
from apt_detection_agent.agent.experiments import ExperimentConfig, plan, resolve_settings
from apt_detection_agent.agent.factory import get_agent, get_environment, get_model, get_tool_route, get_context_builder
from apt_detection_agent.agent.logging import attach_file_handler, configure_logging, detach_file_handler
from apt_detection_agent.agent.model_adapter import chat_messages, configure_thinking, tool_definitions, validate_resume_options
from apt_detection_agent.agent.vllm import local_execution_policy, VLLMPolicy, load_vllm_resources
from apt_detection_agent.agent.runner import AgentRunner
from apt_detection_agent.agent.trace import iter_artifact_records, prepare_agent_run, record_execution_devices
from apt_detection_agent.environment.apt_env import prepare_agent_environment, select_agent_detectors
from apt_detection_agent.environment.event_store import export_readable
from apt_detection_agent.environment.tools.registry import default_registry, model_tools, ToolRegistry
from apt_detection_agent.agent.tool_route import route_specs
from apt_detection_agent.environment.windows import EpisodeTask
from apt_detection_agent.evaluation.eval_agent import evaluate_agent_output
from apt_detection_agent.utils.configuration import MODELS_CONFIG, TRAIN_PARTITIONS, TEST_PARTITIONS, load_yaml, MethodPaths, agent_root, resolve_root_paths, agent_cuda_roles, ABLATION_FLAGS, select_ablations, ablation_settings
from apt_detection_agent.utils.storage import atomic_json, canonical, readable_json
from apt_detection_agent.utils.runtime import configure_cuda_devices

app = typer.Typer(add_completion=False)
export_app = typer.Typer(add_completion=False)


@app.command()
def run(
    config: Annotated[list[Path], typer.Option("--config", dir_okay=False)],
    datasets_name: Annotated[str, typer.Option("--datasets_name")],
    exp_name: Annotated[str, typer.Option("--exp_name")],
    prepare_path: Annotated[str, typer.Option("--prepare_path")],
    resume: Annotated[bool, typer.Option("--resume")] = False,
    llm_gpu: Annotated[list[int] | None, typer.Option("--llm-gpu", min=0, help="模型物理卡；Typer入口重复该选项，数量等于TP")] = None,
    mini_agent_gpu: Annotated[list[int] | None, typer.Option("--mini-agent-gpu", min=0, help="自管mini-agent物理卡；独立共享服务不传")] = None,
    detector_gpu: Annotated[int | None, typer.Option("--detector-gpu", min=0, help="原生检测器运行时必填的物理 GPU 编号")] = None,
    detectors: Annotated[list[str] | None, typer.Option("--detectors", help="选择可查询检测器；此入口重复选项提供多个 ID")] = None,
    overrides: Annotated[list[str] | None, typer.Option("--set")] = None,
    thinking: Annotated[str | None, typer.Option("--thinking")] = None,
    reasoning_effort: Annotated[str | None, typer.Option("--reasoning-effort")] = None,
    ablation: Annotated[list[str] | None, typer.Option("--ablation")] = None,
):
    """解析运行配置并冻结参数，然后运行或恢复一次 Agent 调查。"""
    config = resolve_root_paths(config)
    output = agent_root(datasets_name, exp_name)
    validate_resume_options(resume, thinking, reasoning_effort, overrides or ())
    resolved = load_runtime(config, overrides or ())
    select_agent_detectors(resolved.environment, detectors, resume=resume)
    selected = select_ablations(resolved.model_dump(mode="python"), ablation or (), resume)
    resolved = type(resolved).model_validate(selected)
    if thinking is not None or reasoning_effort is not None:
        settings = resolved.model_dump(mode="python")
        configure_thinking(settings, thinking, reasoning_effort)
        resolved = type(resolved).model_validate(settings)
    if (resolved.task.partition, resolved.exp_name, resolved.prepare_path) != (datasets_name, exp_name, prepare_path):
        raise ValueError("runtime configuration differs from selected experiment")
    execute_agent_run(resolved, output, resume, llm_gpu=llm_gpu, detector_gpu=detector_gpu, mini_agent_gpu=mini_agent_gpu)


@export_app.command()
def export(episode: Annotated[Path, typer.Argument(file_okay=False)], output: Annotated[Path | None, typer.Option("--output")] = None):
    """将已保存轨迹导出为可读文件。"""
    episode, output = resolve_root_paths((episode, output))
    typer.echo(str(export_readable(MethodPaths(episode, "agent").traces, output)))


def agent_jobs_main(argv=None):
    """分派任务准备、结果检查和实验计划执行。"""
    argv = list(sys.argv[1:] if argv is None else argv)
    # 查看既有产物时只读取文件，保持逐条追加和续跑的数据格式。
    if argv and argv[0] == "inspect":
        parser = argparse.ArgumentParser(description="Read an experiment JSON/JSONL artifact")
        parser.add_argument("artifact", type=Path)
        parser.add_argument("--view", choices=("raw", "messages"), default="raw")
        parser.add_argument("--record", type=int, help="One-based model call or JSONL record")
        args = parser.parse_args(argv[1:])
        for value in iter_artifact_records(args.artifact, args.record):
            if args.view == "messages":
                print_call_messages(value)
            else:
                print(readable_json(value))
        return
    # 同一入口处理 Agent-Train 准备、独立评价与 Agent-Test 实验计划。
    if argv and argv[0] in {"prepare", "check-model", "run", "evaluate", "serve-model"}:
        return agent_setup_main(argv)
    parser = argparse.ArgumentParser(description="APT investigation and detector commands")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--exp_name", required=True)
    parser.add_argument("--prepare_path", required=True)
    parser.add_argument("--variant", action="append", help="选择预注册实验组合名；多个值表示选择多个实验")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--datasets_name", nargs="+", choices=sorted((*TRAIN_PARTITIONS, *TEST_PARTITIONS)), required=True)
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args(argv))))
    raw = load_yaml(args.config)
    raw = raw.get("test_grid", raw)
    if args.datasets_name:
        raw = {**raw, "partitions": args.datasets_name, "tasks": {name: raw["tasks"][name] for name in args.datasets_name}}
    cfg = ExperimentConfig.model_validate({**raw, "exp_name": args.exp_name, "prepare_path": args.prepare_path})
    result = plan(cfg, args.variant)
    if args.execute:
        dispatch_plan(result)
    else:
        print(json.dumps(result, indent=2))


def print_call_messages(value):
    """按角色展开真实输入，JSON 正文仅在阅读时派生缩进视图。"""
    context = value["compaction" if value["kind"] == "context_compaction" else "input"]["context"]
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
    configure_logging()
    parser = argparse.ArgumentParser(description="Prepare, run or evaluate an Agent experiment")
    subcommands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "check-model", "run", "evaluate", "serve-model"):
        sub = subcommands.add_parser(command)
        sub.add_argument("--datasets_name", required=True, choices=sorted((*TRAIN_PARTITIONS, *TEST_PARTITIONS)))
        sub.add_argument("--exp_name", required=True)
        sub.add_argument("--prepare_path", required=True, help="准备产物目录名，例如 26112802，读取 outputs/<数据集>/26112802/")
        if command == "prepare":
            sub.add_argument("--config", type=Path, default=Path("configs/agent.yaml"))
            sub.add_argument("--model", required=True)
            sub.add_argument("--mini-agent-model", help="明确启用mini-agent并选择注册模型；省略则关闭需求筛选")
            sub.add_argument("--mini-agent-context-window-tokens", type=int, help="mini-agent总容量；独立输出比例，默认取agent.yaml的mini_agent_defaults")
            sub.add_argument("--models-config", type=Path, default=MODELS_CONFIG)
            sub.add_argument("--detector-config", type=Path, default=Path("configs/detectors.yaml"))
            sub.add_argument("--detector-python", type=Path, help="本次原生检测器的 Python；默认沿用 execution.yaml 或部署产物")
            sub.add_argument("--data-root", type=Path)
            sub.add_argument("--source-run", type=Path, help="已有 Agent 实验目录，读取指定窗口开始前的检查点")
            # 窗口从 1 开始编号；--from-window 10 --window-count 1 只调查第 10 窗。
            sub.add_argument("--from-window", type=int, default=1, help="从第 x 窗开始；10 配合 count=1 只跑第 10 窗")
            sub.add_argument("--window-count", type=int, help="连续调查 n 个实际回放窗口，不按自然日空档计数")
            sub.add_argument("--reuse-detectors-from", type=Path, help="复用已有实验的 detector 线索，从第 1 窗建立新调查")
        if command in {"prepare", "run"}:
            sub.add_argument("--detectors", nargs="+", action="extend", metavar="ID", help="prepare 选择要部署的方法，run 从已部署方法中选择 Agent 可查询的方法")
            sub.add_argument("--ablation", action="append", default=[], choices=ABLATION_FLAGS, help="关闭一个组件；重复该选项可同时关闭多个组件")
            sub.add_argument("--thinking", choices=("on", "off"))
            sub.add_argument("--reasoning-effort", choices=("low", "high", "max"))
            sub.add_argument("--set", dest="overrides", action="append", default=[])
            sub.add_argument("--detector-gpu", type=int, help="本次所有原生检测器使用的物理 GPU 编号；run 中实际启动检测器时必填")
        if command == "run":
            sub.add_argument("--resume", action="store_true")
        if command in {"check-model", "run", "serve-model"}:
            sub.add_argument("--llm-gpu", nargs="+", action="extend", type=int, help="模型物理卡列表，数量等于policy.vllm.tensor_parallel_size")
            sub.add_argument("--mini-agent-gpu", nargs="+", action="extend", type=int, help="自管mini-agent物理卡列表；连接共享服务时省略")
        if command == "serve-model":
            sub.add_argument("--role", choices=("main", "mini-agent"), default="mini-agent", help="独立启动已冻结角色的常驻服务")
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args(argv))))
    output = agent_root(args.datasets_name, args.exp_name)
    paths = MethodPaths(output, "agent")
    saved = paths.results / "config.yaml"
    if args.command == "prepare":
        settings = resolve_settings(load_yaml(args.config), args)
        configure_thinking(settings, args.thinking, args.reasoning_effort)
        select_ablations(settings, args.ablation)
        task = prepare_agent_environment(
            settings,
            output / "runtime/environment",
            source_run=args.source_run,
            start_window=args.from_window,
            window_count=args.window_count,
            reuse_detectors_from=args.reuse_detectors_from,
            detector_gpu=args.detector_gpu,
            detector_python=args.detector_python,
        )
        print(json.dumps({"run_id": task.run_id, "config": str(saved)}))
    elif args.command == "serve-model":
        config = load_runtime([saved]).model_dump(mode="python")
        if config["prepare_path"] != args.prepare_path:
            raise ValueError("prepare_path differs from the saved Agent configuration")
        serve_model(config, output, args.role, llm_gpu=args.llm_gpu, mini_agent_gpu=args.mini_agent_gpu)
    elif args.command == "check-model":
        config = load_runtime([saved]).model_dump(mode="python")
        if config["prepare_path"] != args.prepare_path:
            raise ValueError("prepare_path differs from the saved Agent configuration")
        check_model(config, output, llm_gpu=args.llm_gpu, mini_agent_gpu=args.mini_agent_gpu)
    elif args.command == "run":
        validate_resume_options(args.resume, args.thinking, args.reasoning_effort, args.overrides)
        resolved = load_runtime([saved], args.overrides)
        select_agent_detectors(resolved.environment, args.detectors, resume=args.resume)
        settings = select_ablations(resolved.model_dump(mode="python"), args.ablation, args.resume)
        resolved = type(resolved).model_validate(settings)
        if args.thinking is not None or args.reasoning_effort is not None:
            settings = resolved.model_dump(mode="python")
            configure_thinking(settings, args.thinking, args.reasoning_effort)
            resolved = type(resolved).model_validate(settings)
        if resolved.prepare_path != args.prepare_path:
            raise ValueError("prepare_path differs from the saved Agent configuration")
        execute_agent_run(resolved, output, args.resume, llm_gpu=args.llm_gpu, detector_gpu=args.detector_gpu, mini_agent_gpu=args.mini_agent_gpu)
    else:
        settings = yaml.safe_load(saved.read_text())
        if settings["prepare_path"] != args.prepare_path:
            raise ValueError("prepare_path differs from the saved Agent configuration")
        print(json.dumps(evaluate_agent_output(settings, output)))


def check_model(config, output, *, llm_gpu=None, mini_agent_gpu=None):
    """独立验证真实模型的工具调用与摘要，不执行工具或启动检测器。"""
    devices, _ = agent_cuda_roles(config, llm_gpu, None, model_only=True, mini_agent_gpu=mini_agent_gpu)
    configure_cuda_devices(devices, restart=True)
    local = config["policy"].get("kind", "api") == "local"
    options = local_execution_policy(config["policy"], llm_gpu) if local else config["policy"]
    paths = MethodPaths(Path(output), "agent")
    policy, builder = get_model({**config, "policy": options}, output=paths.runtime / "model-check")
    route = None
    report = {"model_name": config["model_name"], "llm_gpu": llm_gpu, "checks": [], "passed": False}
    try:
        registry = default_registry(config["task"]["tool_limits"]).for_investigation(ablation_settings(config.get("ablations")))
        expected = {"action": {"tool_name": "read_audit_events", "arguments": {"exclude_dst_ports": [22, 443]}}}
        if config.get("mini_agent"):
            registry = ToolRegistry(route_specs(registry.specs.values()), registry.executors)
            expected["action"]["arguments"]["information_need"] = "Select relevant network interactions and their necessary context."
        requests = [
            {
                "messages": chat_messages(load_prompt("system"), {
                    "request": "This is a model preflight only. Make exactly the requested native tool call; no tool will execute.",
                    "requested_call": expected["action"],
                }),
                "tools": tool_definitions(model_tools(registry)),
            },
            {
                "purpose": "history_compaction",
                "messages": chat_messages("Return only a JSON object with a nonempty 'summary' string.", {"history": "The audit lookup returned no events. No alert was published."}),
                "decision_schema": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"], "additionalProperties": False},
                "max_output_tokens": builder.compaction["max_output_tokens"],
            },
        ]
        for context in requests:
            response = policy.act(context)
            report["checks"].append({"purpose": context.get("purpose", "investigation"), "decision": response.decision, "raw_response": response.raw_response, "usage": response.usage})
            decision = response.decision
            if context.get("purpose") == "history_compaction":
                valid = set(decision) == {"summary"} and isinstance(decision["summary"], str) and bool(decision["summary"].strip())
            else:
                valid = decision == expected
            if not valid:
                raise ValueError(f"model preflight failed: {decision}")
        route = get_tool_route(config, policy, builder, output, mini_agent_gpu=mini_agent_gpu)
        if route:
            context = route.request("Select entries containing the word network.", [{"content": {"text": "network activity"}}, {"content": {"text": "ordinary file read"}}])
            response = route.policy.act(context)
            child_report = {"model": route.config["model_name"], "mini_agent_gpu": mini_agent_gpu, "context_window": route.builder.model_context["context_window"], "checks": [{"purpose": "material_selection", "decision": response.decision, "raw_response": response.raw_response, "usage": response.usage}], "passed": response.decision == {"status": "completed", "selected_indices": [0]}}
            atomic_json(route.paths.results / "model-check.json", child_report)
            if not child_report["passed"]:
                raise ValueError("FORMAT_ERROR: mini-agent preflight did not select the requested original entry.")
        report["passed"] = True
        print(json.dumps({"status": "model_check_passed", "model": config["model_name"], "llm_gpu": llm_gpu, "mini_agent": route.config["model_name"] if route else None, "mini_agent_gpu": mini_agent_gpu, "context_window": builder.model_context["context_window"], "report": str(paths.results / "model-check.json")}))
    finally:
        if route:
            route.close()
        policy.close()
        atomic_json(paths.results / "model-check.json", report)


def serve_model(config, output, role, *, llm_gpu=None, mini_agent_gpu=None):
    """独立持有共享服务生命周期，调查客户端结束不关闭服务。"""
    selected = config if role == "main" else config.get("mini_agent")
    if not selected or selected["policy"].get("kind") != "local" or not selected["policy"]["vllm"]["service_url"]:
        raise ValueError("serve-model requires a local role with an explicit policy.vllm.service_url")
    gpu = llm_gpu if role == "main" else mini_agent_gpu
    if (mini_agent_gpu if role == "main" else llm_gpu) is not None:
        raise ValueError("serve-model accepts only the selected role's GPU arguments")
    configured = selected["policy"]
    options = local_execution_policy({**configured, "vllm": {**configured["vllm"], "service_url": None}}, gpu)
    options["vllm"] = configured["vllm"]
    tokenizer, model_config = load_vllm_resources(options)
    builder = get_context_builder(selected, tokenizer, model_config)
    service_root = Path(output) / "runtime/services" / role
    policy = VLLMPolicy(options, builder, builder.model_context["max_output_tokens"], service_root, tokenizer, model_config, serve=True)
    try:
        atomic_json(service_root / "execution.json", {"gpus": gpu, "tensor_parallel_size": policy.settings.tensor_parallel_size, "base_url": policy.base_url, "served_model": policy.served_model})
        print(json.dumps({"status": "service_ready", "role": role, "base_url": policy.base_url, "model": policy.served_model, "gpus": gpu, "log": str(policy.log_path)}), flush=True)
        status = policy.process.wait()
        if status:
            raise RuntimeError(f"vLLM service exited with status {status}; inspect {policy.log_path}")
    finally:
        policy.close()


def execute_agent_run(resolved, output, resume=False, *, llm_gpu=None, detector_gpu=None, mini_agent_gpu=None):
    """按完整产物判定复用、续跑或覆盖，然后保存并执行本次配置。"""
    config = resolved.model_dump(mode="json")
    agent_cuda_roles(config, llm_gpu, detector_gpu, mini_agent_gpu=mini_agent_gpu)
    ablation_settings(config.get("ablations"))
    devices = {"llm": llm_gpu, "detector": detector_gpu, "mini-agent": mini_agent_gpu}
    complete, resume = prepare_agent_run(config, output, resume, execution_devices=devices)
    if complete:
        print(json.dumps({"run_id": config["task"]["run_id"], "status": "complete", "output": str(output)}))
        return
    frozen = freeze_runtime(resolved, output, resume)
    run_agent(frozen, output, resume, llm_gpu=llm_gpu, detector_gpu=detector_gpu, mini_agent_gpu=mini_agent_gpu)
    record_execution_devices(output, devices)


def run_agent(config, output, resume=False, *, llm_gpu=None, detector_gpu=None, mini_agent_gpu=None):
    """保留冻结实验配置，仅在本次模型和检测器装载时覆盖执行设备。"""
    devices, _ = agent_cuda_roles(config, llm_gpu, detector_gpu, mini_agent_gpu=mini_agent_gpu)
    local = config["policy"].get("kind", "api") == "local"
    policy_options = local_execution_policy(config["policy"], llm_gpu) if local else config["policy"]
    configure_cuda_devices(devices, restart=True)
    task = EpisodeTask.model_validate(config["task"])
    # 模型和上下文在环境初始化前解析，运行器仅接收已构造的 Agent。
    logger = logging.getLogger("apt_detection_agent.agent")
    logger.info("正在加载模型与分词器：%s", config.get("model_name", "local"))
    policy, builder = get_model({**config, "policy": policy_options}, output=output)
    logger.info("模型与分词器加载完成；正在装配检测器与调查环境")
    handler = None
    try:
        env = get_environment(config["environment"], task, detector_gpu=detector_gpu)
        handler = attach_file_handler(MethodPaths(Path(output), "agent").logs / "debug.log")
        logging.getLogger("apt_detection_agent.agent").info(
            "执行设备（物理卡号）：模型=%s；检测器=%s",
            policy_options["device"] if local else "API",
            f"cuda:{detector_gpu}" if detector_gpu is not None else "沿用已保存配置",
        )
        agent = get_agent(config, env=env, policy=policy, output=output, builder=builder, mini_agent_gpu=mini_agent_gpu)
        agent.execution_devices = {"llm": llm_gpu, "detector": detector_gpu, "mini-agent": mini_agent_gpu}
        result = AgentRunner(agent=agent).run(task, resume=resume, source_checkpoint=None if resume else config.get("source_checkpoint"))
        reason = result["environment"]["counters"]["reason"]
        print(json.dumps({"run_id": task.run_id, "termination_reason": reason, "active_alerts": len(result["alerts"])}))
        if reason in {"policy_error", "runtime_error", "tool_error", "summary_error"}:
            raise SystemExit(1)
    finally:
        policy.close()
        if handler is not None:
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
    subprocess.run([*command, "--plan-stdin"], input=canonical(plan_body), text=True, check=True)
