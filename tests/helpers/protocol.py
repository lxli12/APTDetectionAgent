# 以确定性及带种子的随机动作检查工具预算和事件可见协议。
"""Deterministic and seeded-random, no-LLM tool protocol checks.

These exercise the same reset/step budgets and visible stream as an Agent.
They submit detector-threshold nodes only; raw evidence is never automatically
declared malicious. They make no independent incident/causal-graph claims.
"""

import random

from env.schemas import ToolCall
from storage import digest


# 运行无语言模型的工具动作序列并汇总协议检查结果。
def run_protocol_check(env, task, mode="scripted", seed=0):
    if mode not in {"scripted", "random"}:
        raise ValueError("unknown protocol check")
    randomizer = random.Random(seed)
    env.reset(task)
    results, predictions = [], set()
    detectors = sorted(t["detector_id"] for t in env.observe()["catalog"] if t["ready"])
    step_in_window = 0
    while not env.done:
        if not env.invocation():
            break
        now = env.replay.visible.event_ns
        observation = env.observe()
        if observation["background_due"]:
            name, args = "sample_background", {
                "time_range": {"start": task.start_ns, "end": now},
                "sample_size": min(
                    10, task.tool_limits["sample_background"]["sample_size"]
                ),
            }
        else:
            options = [
                (
                    "query_detector",
                    {
                        "detector_id": detector,
                        "target_scope": task.partition,
                        "time_range": {"start": task.start_ns, "end": now},
                        "top_k": min(10, task.tool_limits["query_detector"]["top_k"]),
                    },
                )
                for detector in detectors
            ]
            options.append(
                (
                    "sample_background",
                    {
                        "time_range": {"start": task.start_ns, "end": now},
                        "sample_size": min(
                            10, task.tool_limits["sample_background"]["sample_size"]
                        ),
                    },
                )
            )
            if env.observed_nodes:
                options.append(
                    (
                        "inspect_entity",
                        {
                            "node_uuid": sorted(env.observed_nodes)[0],
                            "time_range": {"start": task.start_ns, "end": now},
                        },
                    )
                )
            if step_in_window >= len(options):
                name, args = "advance_time", {}
                step_in_window = 0
            else:
                name, args = (
                    randomizer.choice(options)
                    if mode == "random"
                    else options[step_in_window]
                )
                step_in_window += 1
        env.step(ToolCall(tool_name=name, arguments=args))
        result = env.last_result
        results.append(result.model_dump())
        if name == "query_detector" and result.status == "ok":
            for card in result.payload["anomalies"]:
                if card["raw_score"] > card["threshold"]:
                    predictions.update(card["node_uuids"])
    return {
        "partition": task.partition,
        "run_id": task.run_id,
        "mode": mode,
        "seed": seed,
        "production_data": env.adapter.production,
        "node_only": True,
        "predicted_nodes": sorted(predictions),
        "tool_results": results,
        "termination_reason": env.reason,
        "counters": env.snapshot()["counters"],
        "state_hash": digest(env.snapshot()),
        "resource_hashes": task.resource_hashes,
    }
