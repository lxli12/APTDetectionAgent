# 回归测试：完整右开窗口、检测器状态与耗时归属。
"""Runtime contracts for the exclusive, complete-window Agent clock."""

import json
import pytest
from tests.test_runtime import environment, call
from apt_agent.loop import AgentRunner
from apt_agent.context import ContextBuilder
from env.schemas import ToolCall


# 验证窗口边界事件和空证据结果处理正确。
def test_boundary_event_and_empty_evidence():
    env, task = environment()
    call(
        env,
        "sample_background",
        {"time_range": {"start": 0, "end": 5}, "sample_size": 100},
    )
    empty = next(iter(env.evidence.values()))
    assert not empty.edge_ids
    assert empty.event_time_min is empty.event_time_max is None
    call(
        env,
        "sample_background",
        {"time_range": {"start": 5, "end": task.interval_ns}, "sample_size": 100},
    )
    card = env.evidence[env.last_result.evidence_card_ids[0]]
    assert card.edge_ids == ["edge:0", "edge:1", "edge:2"]
    assert card.event_time_max < task.interval_ns
    call(env, "advance_time", {})
    call(
        env,
        "sample_background",
        {
            "time_range": {"start": task.interval_ns, "end": task.end_ns},
            "sample_size": 100,
        },
    )
    assert env.evidence[env.last_result.evidence_card_ids[0]].edge_ids == ["edge:3"]


# 验证直接监视查询不推进检测器状态。
def test_direct_monitor_query_does_not_change_detector_state():
    env, task = environment()
    before = env.detectors.snapshot()
    call(
        env,
        "query_detector",
        {
            "detector_id": "velox_edge_semantic",
            "target_scope": task.partition,
            "time_range": {"start": 0, "end": task.interval_ns},
            "top_k": 1,
        },
    )
    assert env.last_result.status == "ok"
    assert env.detectors.snapshot() == before
    with pytest.raises(ValueError, match="cross-partition"):
        env.validate(
            ToolCall(
                tool_name="query_detector",
                arguments={
                    "detector_id": "velox_edge_semantic",
                    "target_scope": "OTHER",
                    "time_range": {"start": 0, "end": task.interval_ns},
                    "top_k": 1,
                },
            )
        )


# 验证检测器耗时归属其实际执行窗口。
@pytest.mark.parametrize(
    "profile,expected", [("cold_integrated", [17, 17]), ("warm_cached", [10, 10])]
)
def test_window_timing_attributes_detector_to_its_own_window(
    tmp_path, monkeypatch, profile, expected
):
    env, task = environment()
    clock = [100.0]
    monkeypatch.setattr("time.perf_counter", lambda: clock[0])
    advance = env.detectors.advance_window

    # 在窗口推进时增加固定检测器耗时。
    def measured(start, end, edges):
        value = advance(start, end, edges)
        clock[0] += 7
        return {**value, "profile": profile, "warm_cached": profile == "warm_cached"}

    monkeypatch.setattr(env.detectors, "advance_window", measured)

    # 提供带固定决策耗时的时间推进策略。
    class AdvancePolicy:
        policy_hash = "synthetic-window-clock"

        # 累加模拟时钟并返回推进完整窗口的动作。
        def act(self, context, tools):
            clock[0] += 10
            return {
                "decision_id": str(clock[0]),
                "decision_summary": "Advance complete window",
                "memory_ops": [],
                "next_action": {
                    "tool_name": "advance_time",
                    "arguments": {},
                    "workflow_phase": "wait",
                    "target_level": "window",
                    "temporal_scope": "current_window",
                    "knowledge_level": "none",
                },
            }

    AgentRunner(env, AdvancePolicy(), tmp_path, ContextBuilder(100000)).run(task)
    usage = json.loads((tmp_path / "resource_usage.json").read_text())
    assert usage["window_latency_seconds"] == expected
    assert usage["active_seconds"] == sum(expected)
    assert usage["execution_profile"] == profile
    assert usage["warm_cached"] == (profile == "warm_cached")
    assert len(usage["detector_window_timings"]) == 2


# 验证过滤后的空背景页仍保留继续分页信息。
def test_empty_filtered_background_page_preserves_continuation():
    env, task = environment()
    env.adapter.nodes["node:d"] = env.adapter.nodes["node:d"].model_copy(
        update={"node_type": "file"}
    )
    args = {
        "time_range": {"start": 0, "end": task.interval_ns},
        "sample_size": 1,
        "node_types": ["file"],
    }
    for _ in range(2):
        call(env, "sample_background", args)
        result = env.last_result
        assert result.status == "ok"
        assert env.evidence[result.evidence_card_ids[0]].edge_ids == []
        assert result.page["truncated"] is True
        assert result.page["cursor"]
        args["cursor"] = result.page["cursor"]
    call(env, "sample_background", args)
    result = env.last_result
    assert result.status == "ok"
    assert env.evidence[result.evidence_card_ids[0]].edge_ids == ["edge:2"]
    assert result.page == {"cursor": None, "truncated": False}
