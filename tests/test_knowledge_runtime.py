# 回归测试：知识服务与调查环境、记忆及轨迹的集成。
"""Local synthetic integration checks; no model, network or dataset access."""

import copy
import json

import pytest
from storage import digest
from env.schemas import KnowledgeCard, ToolCall
from apt_agent.context import ContextBuilder
from env.schemas import DecisionEnvelope
from apt_agent.loop import AgentRunner
from apt_agent.loop import ActionValidator
from apt_agent.memory import MemoryController
from env.trace import validate_trace
from tests.test_runtime import environment, call


# 提供用于环境集成检查的合成知识服务。
class KnowledgeFixture:
    manifest_hash = digest("frozen knowledge fixture")
    mapping = {"primitives": {"file_write": {"relations": ["EVENT_WRITE"]}}}

    # 按工具请求返回带固定来源身份的知识结果。
    def execute(self, name, arguments, call_id):
        query = digest([name, arguments])
        return {
            "knowledge_cards": [
                KnowledgeCard(
                    knowledge_id="KN-" + query[7:20],
                    attack_id="T1059",
                    object_type="technique",
                    name="Command and Scripting Interpreter",
                    description="Generic frozen knowledge",
                    source_object_ids=["attack-pattern--fixture"],
                    knowledge_version="fixture-v1",
                    source_refs=["official-stix-object"],
                    produced_by_call_id=call_id,
                    query_hash=query,
                ).model_dump()
            ],
            "page": {"cursor": None, "truncated": False},
        }


# 构建含知识服务与记忆控制器的测试环境。
def setup():
    env, task = environment()
    env.knowledge_service = KnowledgeFixture()
    task.resource_hashes["knowledge_manifest_hash"] = (
        env.knowledge_service.manifest_hash
    )
    env.reset(task)
    call(
        env,
        "sample_background",
        {"time_range": {"start": 0, "end": 6}, "sample_size": 2},
    )
    memory = MemoryController(task.run_id, task.partition)
    memory.ingest(env)
    return env, task, memory


# 封装带工作流属性的测试决策。
def envelope(name, arguments, phase="explain", **extra):
    return {
        "decision_id": "test",
        "decision_summary": "check",
        "memory_ops": [],
        "next_action": {
            "tool_name": name,
            "arguments": arguments,
            "workflow_phase": phase,
            "target_level": (
                "case"
                if phase == "explain"
                else "entity" if name == "inspect_entity" else "window"
            ),
            "temporal_scope": (
                "case_lifetime" if phase == "explain" else "current_window"
            ),
            "knowledge_level": "technique" if phase == "explain" else "none",
        },
        **extra,
    }


# 检索真实合成证据并创建关联案件。
def open_case(memory, env):
    ref = next(iter(memory.evidence))
    decision = DecisionEnvelope.model_validate(
        envelope(
            "advance_time",
            {},
            "wait",
            memory_ops=[
                {
                    "op": "open_case",
                    "arguments": {
                        "case_id": "c",
                        "seed_entities": ["node:a"],
                        "question": "Explain write",
                    },
                    "evidence_refs": [ref],
                }
            ],
        )
    )
    memory.transaction(decision.memory_ops, env, memory.record_ids(), "open")
    return ref


# 验证知识记录往返、去重、独立计数与快照一致。
def test_knowledge_roundtrip_dedup_separate_accounting_and_snapshot():
    env, task, memory = setup()
    before_nodes, before_edges = set(env.observed_nodes), set(env.observed_edges)
    for _ in range(2):
        call(env, "get_attack_object", {"attack_id": "T1059"})
        assert env.last_result.status == "ok"
        assert env.last_result.knowledge_card_ids
        assert not env.last_result.evidence_card_ids
        memory.ingest(env)
    assert len(memory.knowledge) == 1
    assert env.categories["knowledge"] == 2
    assert env.observed_nodes == before_nodes and env.observed_edges == before_edges
    card = next(iter(memory.knowledge.values()))
    assert card["produced_by_call_id"] == "CALL-000002"
    state = env.snapshot()
    fresh, _ = environment()
    fresh.knowledge_service = KnowledgeFixture()
    fresh.reset(task)
    fresh.restore(state)
    assert fresh.snapshot() == state
    detached = memory.knowledge[card["knowledge_id"]]
    detached["source_object_ids"].append("forged")
    assert memory.knowledge[card["knowledge_id"]] == card
    with pytest.raises(ValueError, match="immutable"):
        memory.knowledge.add({**card, "name": "forged"})


# 验证通用知识不能替代假设、叙事或告警的原始证据。
def test_knowledge_cannot_support_hypothesis_story_or_alert():
    env, _, memory = setup()
    open_case(memory, env)
    call(env, "get_attack_object", {"attack_id": "T1059"})
    memory.ingest(env)
    kn = next(iter(memory.knowledge))
    for op in [
        {
            "op": "create_hypothesis",
            "arguments": {
                "case_id": "c",
                "hypothesis_id": "h",
                "kind": "attack",
                "claim": "Attack",
                "status": "supported",
            },
        },
        {
            "op": "emit_alert",
            "arguments": {
                "case_id": "c",
                "alert_id": "a",
                "summary": "Attack",
                "predicted_malicious_nodes": ["node:a"],
            },
        },
        {
            "op": "append_story_edge",
            "arguments": {
                "case_id": "c",
                "story_edge_id": "s",
                "source_ref": kn,
                "target_ref": "node:a",
                "relation": "supports",
            },
        },
    ]:
        op["knowledge_refs"] = [kn]
        d = DecisionEnvelope.model_validate(
            envelope("advance_time", {}, "wait", memory_ops=[op])
        )
        before = memory.snapshot()
        with pytest.raises(ValueError):
            memory.transaction(d.memory_ops, env, memory.record_ids(), "bad")
        assert memory.snapshot() == before
    d = DecisionEnvelope.model_validate(
        envelope(
            "advance_time",
            {},
            "wait",
            memory_ops=[
                {
                    "op": "attach_knowledge",
                    "arguments": {
                        "case_id": "c",
                        "reason": "Guide next evidence question",
                    },
                    "knowledge_refs": [kn],
                }
            ],
        )
    )
    memory.transaction(d.memory_ops, env, memory.record_ids(), "attach")
    assert memory.cases["c"]["knowledge_refs"] == [kn]
    assert not memory.cases["c"]["supporting_evidence"]


# 验证动作阶段前置条件和既有上下文引用有效。
def test_phase_preconditions_and_prior_context_references():
    env, _, memory = setup()
    ref = open_case(memory, env)
    context = ContextBuilder(100000).build(env.observe(), memory, env.registry)
    d = envelope("get_attack_object", {"attack_id": "T1059"}, focus_case_id="c")
    with pytest.raises(ValueError, match="prior evidence"):
        ActionValidator().validate(d, context, memory, env)
    d["next_action"]["basis_refs"] = [ref]
    assert ActionValidator().validate(d, context, memory, env)
    d["next_action"].update(
        tool_name="inspect_entity",
        arguments={"node_uuid": "node:a", "time_range": {"start": 0, "end": 6}},
        workflow_phase="corroborate",
        target_level="entity",
        temporal_scope="current_window",
        knowledge_level="none",
    )
    with pytest.raises(ValueError, match="hypothesis"):
        ActionValidator().validate(d, context, memory, env)
    for dim in ("workflow_phase", "target_level", "temporal_scope", "knowledge_level"):
        broken = copy.deepcopy(d)
        del broken["next_action"][dim]
        with pytest.raises(ValueError):
            DecisionEnvelope.model_validate(broken)


# 验证知识工具遵守任务限制与分区可观测范围。
def test_task_limits_and_partition_observable_gate():
    env, task, _ = setup()
    task.tool_limits["search_attack_knowledge"]["top_k"] = 1
    env.reset(task)
    args = {"query": "write", "knowledge_gap_id": "G", "top_k": 2}
    call(env, "search_attack_knowledge", args)
    assert env.last_result.status == "invalid"
    args.update(top_k=1, observable_types=["process_exec"])
    call(env, "search_attack_knowledge", args)
    assert env.last_result.status == "invalid"
    assert env.categories["knowledge"] == 2
    assert not env.knowledge


# 按预设步骤查询知识并验证其进入后续上下文。
class KnowledgePolicy:
    policy_hash = "knowledge-fixture-policy"

    # 初始化 KnowledgePolicy 的依赖与内部状态。
    def __init__(self):
        self.index = 0

    # 生成知识查询、案件更新与时间推进动作。
    def act(self, context, tools):
        self.index += 1
        now = context["visible_until_exclusive"]
        tr = {"start": 0, "end": now}
        if self.index == 1:
            d = envelope(
                "describe_detector",
                {"template_id": "velox_edge_semantic"},
                "bootstrap",
            )
        elif self.index == 2:
            d = envelope(
                "sample_background", {"time_range": tr, "sample_size": 2}, "monitor"
            )
        elif self.index == 3:
            ref = context["body"]["L1"]["observation"]["last_result"][
                "evidence_card_ids"
            ][0]
            d = envelope(
                "inspect_entity",
                {"node_uuid": "node:a", "time_range": tr},
                "triage",
                focus_case_id="c",
                memory_ops=[
                    {
                        "op": "open_case",
                        "arguments": {"case_id": "c", "seed_entities": ["node:a"]},
                        "evidence_refs": [ref],
                    }
                ],
            )
        elif self.index == 4:
            ref = context["body"]["L1"]["observation"]["last_result"][
                "evidence_card_ids"
            ][0]
            d = envelope("get_attack_object", {"attack_id": "T1059"}, focus_case_id="c")
            d["next_action"]["basis_refs"] = [ref]
        elif self.index == 5:
            kn = context["body"]["L1"]["observation"]["last_result"][
                "knowledge_card_ids"
            ][0]
            d = envelope(
                "get_attack_object",
                {"attack_id": "T1059"},
                "explain",
                focus_case_id="c",
                memory_ops=[
                    {
                        "op": "attach_knowledge",
                        "arguments": {
                            "case_id": "c",
                            "reason": "Question for next window",
                        },
                        "knowledge_refs": [kn],
                    }
                ],
            )
            d["next_action"]["basis_refs"] = context["body"]["L2"]["evidence_ids"][-1:]
        else:
            d = envelope("advance_time", {}, "wait")
        d["decision_id"] = str(self.index)
        return d


# 验证知识查询完整进入轨迹和后续上下文。
def test_trace_and_context_knowledge_end_to_end(tmp_path):
    env, task = environment()
    env.knowledge_service = KnowledgeFixture()
    task.resource_hashes["knowledge_manifest_hash"] = (
        env.knowledge_service.manifest_hash
    )
    run = AgentRunner(env, KnowledgePolicy(), tmp_path, ContextBuilder(100000)).run(
        task
    )
    calls = validate_trace(run["spans"])
    assert run["environment"]["counters"]["reason"] == "stream_exhausted"
    cards = [c for call in calls for c in call["cards"].get("knowledge", [])]
    assert len(cards) == 2
    assert cards[0] == cards[1]
    assert (
        json.loads((tmp_path / "knowledge_cards.jsonl").read_text())["knowledge_id"]
        == cards[0]["knowledge_id"]
    )
    telemetry = json.loads((tmp_path / "resource_usage.json").read_text())
    assert telemetry["knowledge_retrieval_calls"] == 2
    assert (
        telemetry["analytical_tool_calls"]
        == telemetry["detector_tool_calls"] + telemetry["provenance_tool_calls"] + 2
    )
    assert (
        calls[4]["llm"]["context"]["body"]["L1"]["cards"][cards[0]["knowledge_id"]][
            "knowledge_version"
        ]
        == "fixture-v1"
    )


# 验证知识调用仅获得相应时间信用。
def test_knowledge_only_gets_temporal_credit():
    from learning.dec_grpo import evidence_credit

    # Knowledge IDs are excluded from raw evidence/anomaly production and refs.
    credit = evidence_credit(
        [0, 1], [set(), set()], [set(), set()], [set(), set()], [set(), {"KN-1"}]
    )
    assert credit["temporal"][0] > 0
    assert credit["evidence"] == [0, 0]
    assert credit["lead"] == [0, 0]


# 验证消融配置隐藏相关工具并约束恢复身份。
def test_ablations_hide_tools_and_restore_identity(tmp_path):
    from tests.test_runtime import WaitPolicy

    env, task = environment()
    result = AgentRunner(
        env,
        WaitPolicy(),
        tmp_path,
        ContextBuilder(100000),
        ablations={"disable_knowledge": True},
    ).run(task)
    first = next(s["payload"]["context"] for s in result["spans"] if s["kind"] == "llm")
    tools = json.loads(first["messages"][1]["content"])["tools"]
    assert "search_attack_knowledge" not in {t["function"]["name"] for t in tools}
    assert result["environment"]["counters"]["reason"] == "stream_exhausted"
    with pytest.raises(ValueError, match="ablations"):
        AgentRunner(env, WaitPolicy(), tmp_path, ContextBuilder(100000)).run(
            task, resume=True
        )


# 验证知识内容变化和跨版本热启动被拒绝。
def test_knowledge_mutation_and_cross_version_warm_start_rejected():
    env, task, memory = setup()
    call(env, "get_attack_object", {"attack_id": "T1059"})
    original = env.knowledge_service.execute

    # 修改知识返回内容以模拟同标识下的篡改。
    def forged(name, args, call_id):
        result = original(name, args, call_id)
        result["knowledge_cards"][0]["name"] = "changed official text"
        return result

    env.knowledge_service.execute = forged
    call(env, "get_attack_object", {"attack_id": "T1059"})
    assert env.last_result.status == "invalid"
    task.resource_hashes["knowledge_manifest_hash"] = digest("other version")
    with pytest.raises(ValueError, match="knowledge manifest"):
        env.reset(task)


# 验证缺口查询与扩展保留显式案件归属。
def test_gap_only_get_and_expand_keep_explicit_case_ownership():
    env, _, memory = setup()
    open_case(memory, env)
    op = {
        "op": "add_causal_gap",
        "arguments": {
            "case_id": "c",
            "gap_id": "G",
            "question": "Which generic technique explains the observed write?",
        },
    }
    decision = DecisionEnvelope.model_validate(
        envelope("advance_time", {}, "wait", memory_ops=[op])
    )
    memory.transaction(decision.memory_ops, env, memory.record_ids(), "gap")
    context = ContextBuilder(100000).build(env.observe(), memory, env.registry)
    request = envelope("get_attack_object", {"attack_id": "T1059"}, focus_case_id="c")
    request["next_action"]["basis_refs"] = ["G"]
    validated = ActionValidator().validate(request, context, memory, env)
    assert not validated.next_action.arguments.get("evidence_refs")
    env.step(validated.next_action)
    memory.ingest(env)
    kn = next(iter(memory.knowledge))
    context = ContextBuilder(100000).build(env.observe(), memory, env.registry)
    request = envelope(
        "expand_attack_relations",
        {
            "attack_id": "T1059",
            "relation_types": ["belongs_to"],
            "depth": 1,
            "limit": 1,
        },
        focus_case_id="c",
    )
    request["next_action"]["basis_refs"] = ["G", kn]
    assert ActionValidator().validate(request, context, memory, env)
    memory.gaps["G"]["case_id"] = "other-case"
    with pytest.raises(ValueError, match="gap outside"):
        ActionValidator().validate(request, context, memory, env)


# 验证动作目标层级与时间范围作为实际约束执行。
def test_target_level_and_time_scopes_are_executable_constraints():
    env, task, memory = setup()
    ref = open_case(memory, env)
    context = ContextBuilder(100000).build(env.observe(), memory, env.registry)
    request = envelope(
        "inspect_entity",
        {"node_uuid": "node:a", "time_range": {"start": 0, "end": 6}},
        "investigate",
        focus_case_id="c",
    )
    request["next_action"]["basis_refs"] = [ref]
    assert ActionValidator().validate(request, context, memory, env)
    request["next_action"]["target_level"] = "window"
    with pytest.raises(ValueError, match="target level"):
        ActionValidator().validate(request, context, memory, env)
    request["next_action"]["target_level"] = "entity"
    request["next_action"]["temporal_scope"] = "case_lifetime"
    with pytest.raises(ValueError, match="precedes case"):
        ActionValidator().validate(request, context, memory, env)
    request["next_action"]["arguments"]["time_range"]["start"] = 5
    assert ActionValidator().validate(request, context, memory, env)
    task.short_horizon_ns = task.interval_ns - 3
    request["next_action"]["temporal_scope"] = "short_horizon"
    request["next_action"]["arguments"]["time_range"]["start"] = 0
    with pytest.raises(ValueError, match="frozen task horizon"):
        ActionValidator().validate(request, context, memory, env)
    request["next_action"]["arguments"]["time_range"]["start"] = 3
    assert ActionValidator().validate(request, context, memory, env)
    call(env, "advance_time", {})
    context = ContextBuilder(100000).build(env.observe(), memory, env.registry)
    assert (
        context["body"]["L1"]["observation"]["window"]["window_start"]
        == task.interval_ns
    )
    request["next_action"].update(temporal_scope="current_window")
    request["next_action"]["arguments"]["time_range"] = {"start": 0, "end": task.end_ns}
    with pytest.raises(ValueError, match="window boundary"):
        ActionValidator().validate(request, context, memory, env)
    request["next_action"]["arguments"]["time_range"]["start"] = task.interval_ns
    assert ActionValidator().validate(request, context, memory, env)


# 验证适用目标引用与依据引用均接受校验。
def test_applicable_target_refs_and_basis_refs_are_validated_not_ignored():
    env, task, memory = setup()
    ref = open_case(memory, env)
    for name in (
        "compare_baseline",
        "query_detector",
        "search_observed_entities",
        "fetch_evidence",
        "get_attack_object",
    ):
        props = env.registry.specs[name].input_schema["properties"]
        assert "target_refs" in props and "basis_refs" in props
    baseline = ToolCall(
        tool_name="compare_baseline",
        arguments={
            "node_uuid": "node:a",
            "feature_set": ["count"],
            "reference_scope": task.partition,
            "target_refs": ["node:b"],
            "basis_refs": [ref],
        },
        basis_refs=[ref],
    )
    with pytest.raises(ValueError, match="target refs differ"):
        env.validate(baseline)
    baseline.arguments["target_refs"] = ["node:a"]
    baseline.arguments["basis_refs"] = []
    with pytest.raises(ValueError, match="argument basis differs"):
        env.validate(baseline)
    request = envelope(
        "query_detector",
        {
            "detector_id": "velox_edge_semantic",
            "target_scope": task.partition,
            "time_range": {"start": 0, "end": 6},
            "top_k": 1,
        },
        "monitor",
    )
    request["next_action"]["target_level"] = "entity"
    context = ContextBuilder(100000).build(env.observe(), memory, env.registry)
    with pytest.raises(ValueError, match="one explicit observed target"):
        ActionValidator().validate(request, context, memory, env)
    request["next_action"]["arguments"]["target_refs"] = ["node:a"]
    assert ActionValidator().validate(request, context, memory, env)
