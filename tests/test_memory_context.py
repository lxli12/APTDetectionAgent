# 回归测试：案件记忆事务、证据约束与上下文预算。
import pytest
from apt_agent.memory import MemoryController
from env.schemas import DecisionEnvelope
from apt_agent.context import ContextBuilder
from env.tools import default_registry
from tests.test_runtime import environment, call


# 通过结构化决策校验后应用测试记忆事务。
def apply(memory, env, ops, focus="c"):
    decision = DecisionEnvelope.model_validate(
        {
            "decision_id": "d",
            "focus_case_id": focus,
            "decision_summary": "check",
            "memory_ops": ops,
            "next_action": {
                "tool_name": "advance_time",
                "arguments": {},
                "workflow_phase": "wait",
                "target_level": "window",
                "temporal_scope": "current_window",
                "knowledge_level": "none",
            },
        }
    )
    memory.transaction(decision.memory_ops, env, memory.record_ids(), "d")


# 构建已取得原始证据的案件测试状态。
def setup_case():
    env, _ = environment()
    call(
        env,
        "sample_background",
        {"time_range": {"start": 0, "end": 6}, "sample_size": 100},
    )
    m = MemoryController("r1", "CADETS_E3")
    m.ingest(env)
    ref = next(iter(m.evidence))
    apply(
        m,
        env,
        [
            {
                "op": "open_case",
                "arguments": {
                    "case_id": "c",
                    "seed_entities": ["node:a"],
                    "question": "Why the write?",
                },
                "evidence_refs": [ref],
            }
        ],
    )
    return env, m, ref


# 验证告警要求已评估正常解释且证据支持预测节点。
def test_alert_requires_checked_benign_and_supports_nodes():
    env, m, ref = setup_case()
    op = {
        "op": "emit_alert",
        "arguments": {
            "case_id": "c",
            "alert_id": "a",
            "predicted_malicious_nodes": ["node:a"],
            "evidence_edge_ids": ["edge:0"],
            "anchor_nodes": ["node:a"],
            "summary": "Observed write",
        },
        "evidence_refs": [ref],
    }
    with pytest.raises(ValueError):
        apply(m, env, [op])
    apply(
        m,
        env,
        [
            {
                "op": "add_benign_alternative",
                "arguments": {
                    "case_id": "c",
                    "hypothesis_id": "h",
                    "kind": "benign",
                    "claim": "Routine write",
                    "status": "rejected",
                },
                "evidence_refs": [ref],
            }
        ],
    )
    apply(
        m,
        env,
        [
            {
                "op": "create_hypothesis",
                "arguments": {
                    "case_id": "c",
                    "hypothesis_id": "attack",
                    "kind": "attack",
                    "claim": "Malicious write",
                    "status": "supported",
                },
                "evidence_refs": [ref],
            }
        ],
    )
    apply(m, env, [op])
    assert len(m.active_alerts()) == 1
    bad = {
        **op,
        "op": "update_alert",
        "arguments": {**op["arguments"], "predicted_malicious_nodes": ["node:d"]},
    }
    with pytest.raises(ValueError):
        apply(m, env, [bad])
    assert m.alerts["a"]["version"] == 1


# 验证延后案件由真实新事件唤醒并保留事实。
def test_defer_real_new_event_wakeup_and_preserve_facts():
    env, m, ref = setup_case()
    apply(
        m,
        env,
        [
            {
                "op": "defer_case",
                "arguments": {
                    "case_id": "c",
                    "reason": "Wait for activity",
                    "wake_triggers": [
                        {"type": "entity_activity", "node_uuid": "node:a"}
                    ],
                },
            }
        ],
    )
    evidence = dict(m.evidence)
    call(env, "advance_time", {})
    m.wake(env)
    assert m.cases["c"]["status"] == "ready_for_review"
    assert m.evidence == evidence


# 验证案件叙事不能虚构事件边或方向。
def test_storyline_cannot_invent_edge_or_direction():
    env, m, ref = setup_case()
    op = {
        "op": "append_story_edge",
        "arguments": {
            "case_id": "c",
            "story_edge_id": "s",
            "source_ref": "node:b",
            "target_ref": "node:a",
            "relation": "wrote",
            "edge_id": "edge:0",
        },
        "evidence_refs": [ref],
    }
    with pytest.raises(ValueError):
        apply(m, env, [op])
    op["arguments"].update(source_ref="node:a", target_ref="node:b")
    apply(m, env, [op])
    assert len(m.cases["c"]["storyline"]) == 1


# 验证上下文哈希绑定真实记录且预算覆盖完整消息。
def test_context_hash_real_records_and_full_message_budget():
    env, m, ref = setup_case()
    builder = ContextBuilder(token_budget=100000, token_counter=lambda text: len(text))
    a = builder.build(env.observe(), m, default_registry())
    b = builder.build(env.observe(), m, default_registry())
    assert a["context_hash"] == b["context_hash"]
    assert ref in a["included_record_ids"]
    from storage import canonical

    assert a["serialized_token_count"] == len(canonical(a["messages"]))
    with pytest.raises(ValueError):
        ContextBuilder(token_budget=20).build(env.observe(), m, default_registry())
