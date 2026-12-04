"""提供系统 baseline 的共享数据回放、模型装配、调用记录和分类产物保存。"""

from copy import deepcopy
from importlib import import_module
import json
import logging
from types import SimpleNamespace
import time

import yaml
import torch

from apt_detection_agent.agent.experiments import apply_setting_overrides, model_settings
from apt_detection_agent.agent.factory import get_model
from apt_detection_agent.agent.model_adapter import configure_thinking
from apt_detection_agent.agent.logging import attach_file_handler, detach_file_handler
from apt_detection_agent.agent.vllm import local_execution_policy
from apt_detection_agent.detectors.configuration import load_config
from apt_detection_agent.environment.apt_env import TimeGatedReplayEngine
from apt_detection_agent.environment.windows import SourceCalendar, ToolExecution
from apt_detection_agent.preprocessing.dataset import DatasetAdapter
from apt_detection_agent.preprocessing.events import source_relations
from apt_detection_agent.utils.configuration import WINDOW_NS, context_budgets, context_settings, execution_settings, resource_root
from apt_detection_agent.utils.runtime import measure_resources
from apt_detection_agent.utils.storage import atomic_json
from apt_detection_agent.baselines.predictions import update_alerts, offline_alerts


def run(args, options, paths, device):
    """按协议发布事件并调用方法自身流程，不接管其角色编排。"""
    torch.set_num_threads(execution_settings()["detector_inference"]["cpu_threads"])
    method = import_module("apt_detection_agent.baselines." + args.baseline + ".runner")
    method.configure(args, options)
    settings = model_settings({}, args.llm_model, args.models_config)
    settings = {key: settings[key] for key in ("policy", "context", "model_name")}
    if any(not item.partition("=")[0].startswith(("policy.", "context.")) or item.partition("=")[0] == "policy.max_tokens" for item in args.overrides):
        raise ValueError("baseline overrides must target policy/context; output budget is configured through context")
    apply_setting_overrides(settings, args.overrides)
    settings["context"] = context_settings(settings["context"])
    settings["policy"]["max_tokens"] = context_budgets(settings["context"])["max_output_tokens"]
    configure_thinking(settings, args.thinking, args.reasoning_effort)
    if settings["policy"]["kind"] == "local":
        settings["policy"] = local_execution_policy(settings["policy"], args.llm_gpu)
    elif args.llm_gpu:
        raise ValueError("API models do not accept --llm-gpu")
    settings["baseline"] = deepcopy(options)
    settings.update(partition=args.datasets_name, prepare_path=args.prepare_path, protocol=args.protocol, detector_source=getattr(args, "detector_source", None))
    settings["inputs"] = method.resources(args)
    paths.results.mkdir(parents=True, exist_ok=True)
    paths.runtime.mkdir(parents=True, exist_ok=True)
    paths.traces.mkdir(parents=True, exist_ok=True)
    # 新运行不覆盖已有调查；训练产物可以位于同一实验根。
    status_path = paths.results / "run.json"
    with status_path.open("x") as handle:
        json.dump({"status": "running", "partition": args.datasets_name}, handle)
    log_handler = attach_file_handler(paths.logs / "run.log")
    logger = logging.getLogger("apt_detection_agent.baselines")
    policy = pipeline = adapter = None
    totals = {key: 0 for key in ("policy_decisions", "tool_calls_attempted", "tool_calls_successful", "tool_calls_failed_or_invalid", "tool_output_bytes", "analytical_tool_calls")}
    usage_rows, window_times, history, active, observed_nodes = [], [], [], {}, {}
    previous_report = ""
    model_seconds, embedding_usage = [], []
    sequence = 0

    def model_record(context, response, seconds):
        """保存每个角色的真实请求、响应、用量和墙钟时间。"""
        totals["policy_decisions"] += 1
        usage_rows.append(response.usage)
        model_seconds.append(seconds)
        atomic_json(paths.traces / "calls" / f"win-{sequence:06d}" / f"call-{totals['policy_decisions']:06d}.json", {
            "window": sequence, "input": context, "raw_response": response.raw_response,
            "usage": response.usage, "provider": response.provider_metadata, "seconds": seconds,
        })

    def tool_record(name, command, output, failed=False):
        """保存实际工具输出，嵌入调用与模型生成用量分别记录。"""
        if name in {"cti_embedding", "embedding"}:
            embedding_usage.append(json.loads(output))
            with (paths.traces / "embeddings.jsonl").open("a") as handle:
                handle.write(json.dumps({"window": sequence, "query": command, "usage": json.loads(output)}) + "\n")
            return
        totals["analytical_tool_calls"] += 1
        if args.baseline != "provseek":
            totals["tool_calls_attempted"] += 1
            totals["tool_calls_failed_or_invalid" if failed else "tool_calls_successful"] += 1
        totals["tool_output_bytes"] += len(output.encode())
        atomic_json(paths.traces / "tools" / f"win-{sequence:06d}" / f"tool-{totals['analytical_tool_calls']:06d}.json", {"window": sequence, "tool": name, "command": command, "output": output, "failed": failed})

    def step_record(step_log, agent):
        """沿用作者框架实际动作，累计内置工具、代码执行及失败，不以文本推断次数。"""
        calls = step_log.tool_calls or []
        totals["tool_calls_attempted"] += len(calls)
        failed = step_log.error is not None
        totals["tool_calls_failed_or_invalid" if failed else "tool_calls_successful"] += len(calls)
        atomic_json(paths.traces / "steps" / f"win-{sequence:06d}" / f"step-{totals['tool_calls_attempted']:06d}-{totals['policy_decisions']:06d}.json", {
            "window": sequence, "agent": type(agent).__name__, "calls": [vars(call) for call in calls],
            "observations": step_log.observations, "error": str(step_log.error) if failed else None,
        })

    try:
        with measure_resources(device) as resources:
            (paths.results / "config.yaml").write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False))
            detector_config = load_config(resource_root() / "configs/detectors.yaml", args.prepare_path)
            calendar = SourceCalendar.for_partition(args.datasets_name)
            task = SimpleNamespace(partition=args.datasets_name, start_ns=calendar.intervals[0][0], end_ns=calendar.intervals[-1][1], tool_execution=ToolExecution())
            adapter = DatasetAdapter(args.datasets_name, list(calendar.intervals), source_relations(args.datasets_name), detector_config.partitions[args.datasets_name].snapshot_id)
            policy, builder = get_model(settings, output=paths.runtime / "llm", log_path=paths.logs / "vllm.log")
            pipeline = method.create(args, options, paths, device, adapter, policy, builder,
                                     {"model": model_record, "tool": tool_record, "step": step_record})
            replay = TimeGatedReplayEngine(adapter, task)
            for sequence in range(1, len(replay.windows) + 1):
                started = time.monotonic()
                window = replay.advance()
                nodes = {uuid: adapter.node_attributes(uuid).model_dump() for uuid in replay.new_node_ids}
                # 属性缓存只承担已发布实体的特征读取，沿用原始节点身份。
                observed_nodes.update(nodes)
                pipeline.publish(replay.batch, observed_nodes, window, nodes)
                if args.protocol == "streaming":
                    prior = [{"alert_id": key, "predicted_malicious_nodes": row["predicted_malicious_nodes"],
                              "evidence_edges": [edge["edge_id"] for edge in row["evidence_edges"]], "conclusion": row["conclusion"]}
                             for key, row in active.items()]
                    report = pipeline.investigate(window, {"report": previous_report, "alerts": prior})
                    previous_report = report["report"]
                    active = update_alerts(active, report["alerts"], pipeline.evidence, window["window_end"], sequence, history)
                elapsed = time.monotonic() - started
                window_times.append(elapsed)
                atomic_json(paths.predictions / f"window-{sequence:06d}.json", {"window": window, "active_alerts": list(active.values()), "seconds": elapsed})
                logger.info("baseline=%s protocol=%s window=%s active_alerts=%s seconds=%.3f", args.baseline, args.protocol, sequence, len(active), elapsed)
            if args.protocol == "offline":
                started = time.monotonic()
                report = pipeline.investigate({"window_start": replay.windows[0][0], "window_end": replay.windows[-1][1], "protocol": "offline"}, {"report": "", "alerts": []})
                active = offline_alerts(report["alerts"], pipeline.evidence)
                previous_report = report["report"]
                offline_seconds = time.monotonic() - started
            else:
                offline_seconds = 0.0
            atomic_json(paths.predictions / "investigation.json", {"alerts": list(active.values()), "alert_history": history})
            atomic_json(paths.artifacts / "universe.json", sorted(replay.nodes))
            (paths.predictions / "report.md").write_text(previous_report)
        for key in ("input_tokens", "output_tokens", "cached_input_tokens", "thinking_tokens", "final_tokens"):
            values = [row.get(key) for row in usage_rows]
            totals[key] = sum(values) if values and all(value is not None for value in values) else None
        totals.update(window_latency_seconds=window_times if args.protocol == "streaming" else [], decision_latency_seconds=model_seconds,
                      replayed_span_seconds=len(window_times) * WINDOW_NS / 1e9 if args.protocol == "streaming" else None,
                      active_seconds=sum(window_times) + offline_seconds, end_to_end_wall_seconds=resources["wall_seconds"],
                      peak_cpu_rss_bytes=resources["peak_cpu_rss_bytes"],
                      measurement_scope="shared_event_replay_and_all_baseline_roles")
        resource_path = paths.results / "resources.json"
        prior_resources = json.loads(resource_path.read_text()) if resource_path.exists() else {}
        atomic_json(resource_path, {**prior_resources, "runtime": totals, "measured": resources, "windows": sequence,
                                    "data_window_seconds": window_times, "offline_investigation_seconds": offline_seconds,
                                    "embedding_usage": embedding_usage, "tool_count_basis": "framework_actions" if args.baseline == "provseek" else "explicit_provenance_operations"})
        atomic_json(status_path, {"status": "complete", "partition": args.datasets_name, "windows": sequence})
    except BaseException as error:
        logger.exception("baseline运行失败，保留已保存现场，不生成完整实验指标")
        atomic_json(status_path, {"status": "failed", "partition": args.datasets_name, "windows": sequence, "error": str(error)})
        raise
    finally:
        if policy is not None:
            policy.close()
        if pipeline is not None:
            pipeline.close()
        if adapter is not None:
            adapter.close()
        detach_file_handler(log_handler)
