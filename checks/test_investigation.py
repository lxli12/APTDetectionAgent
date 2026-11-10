"""合成图验证新合同与恢复闭环，不代表模型实验效果。"""

import pytest


from apt_agent.context import ContextBuilder, ContextBudgetExceeded
from apt_agent.validation import ActionValidator, utc_ns
from apt_agent.memory.controller import MemoryController
from apt_agent.memory.retrieval import Scheduler
from env.tools.registry import default_registry


@pytest.fixture
def runtime():
    env, task = fixture_environment()
    env.reset(task)
    memory = MemoryController(task.run_id, task.partition)
    env.configure_investigation({}, memory.read_memory)
    yield env, memory
    env.close()


def act(runtime, name, **args):
    env, memory = runtime
    context = ContextBuilder(100000).build(env.observe(), memory, env.registry)
    env.invocation()
    decision = ActionValidator().validate(
        {
            "decision_summary": "test",
            "next_action": {"tool_name": name, "arguments": args},
        },
        context,
        memory,
        env,
    )
    if decision.memory_ops:
        memory.transaction(
            decision.memory_ops,
            env,
            set(context["included_record_ids"]),
            decision.decision_id,
        )
    env.step(decision.next_action, memory_committed=bool(decision.memory_ops))
    assert env.last_result.status == "ok", env.last_result.error
    memory.ingest(env)
    memory.record_query(
        decision,
        env.last_result,
        context,
        env.visible_until,
        requested={
            "decision_summary": "test",
            "next_action": {"tool_name": name, "arguments": args},
        },
    )
    return env.last_result


def opened(runtime):
    result = act(runtime, "read_audit_events")
    ref = result.evidence_card_ids[0]
    act(
        runtime,
        "manage_case",
        operation="open",
        question="Explain writes",
        sources=[{"record_id": ref}],
    )
    return ref


def test_only_canonical_tools_and_no_model_control_fields(runtime):
    specs = default_registry().specs
    assert len(specs) == 11
    assert (
        not {
            "describe_detector",
            "scan_statistical_anomalies",
            "query_attack_knowledge",
            "inspect_entity",
        }
        & specs.keys()
    )
    context = ContextBuilder(100000).build(
        runtime[0].observe(), runtime[1], runtime[0].registry
    )
    assert set(context["decision_schema"]["properties"]) == {
        "decision_summary",
        "next_action",
    }
    for spec in specs.values():
        assert "basis_refs" not in str(spec.input_schema)
        assert "short_horizon" not in str(spec.input_schema)


def test_read_and_memory_are_separate_and_notes_restored(runtime):
    ref = opened(runtime)
    act(
        runtime,
        "update_investigation",
        operation="note",
        notes=[
            {
                "kind": "hypothesis",
                "text": "writes may be routine",
                "judgment": "benign",
                "sources": [{"record_id": ref}],
            }
        ],
    )
    mem = runtime[1]
    note_id = next(iter(mem.notes))
    act(runtime, "query_entity_events", operation="entities", node_uuid="node:0")
    act(
        runtime,
        "update_investigation",
        operation="note",
        notes=[
            {"note_id": note_id, "text": "same interpretation, further evidence needed"}
        ],
    )
    assert len(mem.notes) == 1
    clone = MemoryController(mem.run_id, mem.partition)
    clone.restore(mem.snapshot())
    context = ContextBuilder(100000).build(
        runtime[0].observe(), clone, runtime[0].registry
    )
    assert context["body"]["L1"]["notes"][0]["note_id"] == note_id
    assert ref in clone.presented_records


def test_transaction_rolls_back_all_notes(runtime):
    ref = opened(runtime)
    mem = runtime[1]
    before = mem.snapshot()
    with pytest.raises(ValueError):
        act(
            runtime,
            "update_investigation",
            operation="note",
            notes=[
                {
                    "kind": "finding",
                    "text": "write observed",
                    "sources": [{"record_id": ref}],
                },
                {
                    "kind": "finding",
                    "text": "bad",
                    "sources": [{"record_id": "EV-missing"}],
                },
            ],
        )
    assert mem.notes == before["notes"]
    assert mem.cases == before["cases"]


def test_task_controls_context_and_survives_yield(runtime):
    opened(runtime)
    act(
        runtime,
        "update_investigation",
        operation="task",
        question="what was written",
        next_step="inspect destination",
    )
    env, mem = runtime
    cid = mem.focus
    context = ContextBuilder(100000).build(env.observe(), mem, env.registry)
    assert context["body"]["L1"]["current_task"]["next_step"] == "inspect destination"
    assert Scheduler().select(mem, env.visible_until, excluded=[cid]) is None
    assert Scheduler().select(mem, env.visible_until) == cid
    act(runtime, "advance_time")
    assert next(iter(mem.tasks.values()))["state"] == "ready"


def test_full_page_enters_context(runtime):
    act(runtime, "query_detector", detector_id="velox_edge_semantic")
    env, mem = runtime
    payload = env.last_result.payload["anomalies"]
    context = ContextBuilder(100000).build(env.observe(), mem, env.registry)
    assert len(context["body"]["L1"]["cards"]) == len(payload) > 1
    assert all("entities" in card for card in context["body"]["L1"]["cards"].values())
    with pytest.raises(ContextBudgetExceeded):
        ContextBuilder(1).build(env.observe(), mem, env.registry)


@pytest.mark.parametrize(
    "name,args",
    [
        (
            "read_audit_events",
            {"time": {"start": "1970-01-01T00:00:00", "end": "1970-01-01T01:00:00"}},
        ),
        ("query_entity_events", {"operation": "entities", "node_uuid": "node:unseen"}),
        ("read_records", {"record_ids": ["EV-missing"]}),
    ],
)
def test_invalid_queries_rejected_before_execution(runtime, name, args):
    calls = runtime[0].calls
    with pytest.raises((ValueError, ValueError)):
        act(runtime, name, **args)
    assert runtime[0].calls == calls


def test_nanosecond_utc_and_optional_z():
    assert utc_ns("1970-01-01T00:00:00.000000001Z") == 1
    assert utc_ns("1970-01-01T00:00:00.000000001") == 1
    with pytest.raises(ValueError):
        utc_ns("1970-01-01T00:00:00.1234567891Z")


def test_alert_has_node_evidence_without_forced_hypothesis_pair(runtime):
    ref = opened(runtime)
    act(
        runtime,
        "manage_alert",
        operation="publish",
        summary="Synthetic attributed write",
        nodes=[
            {
                "node_uuid": "node:0",
                "reason": "test attribution",
                "sources": [{"record_id": ref}],
            }
        ],
    )
    alert = next(iter(runtime[1].alerts.values()))
    assert alert["predicted_malicious_nodes"] == ["node:0"]
    assert alert["nodes"][0]["sources"][0]["record_id"] == ref
    assert not [n for n in runtime[1].notes.values() if n["kind"] == "hypothesis"]
    act(
        runtime,
        "manage_alert",
        operation="retract",
        alert_id=alert["alert_id"],
        reason="test counterevidence",
    )
    assert runtime[1].alerts[alert["alert_id"]]["status"] == "retracted"


def test_case_link_is_consumed_on_restore(runtime):
    ref = opened(runtime)
    first = runtime[1].focus
    act(
        runtime,
        "manage_case",
        operation="open",
        question="Another branch",
        sources=[{"record_id": ref}],
    )
    act(
        runtime,
        "update_investigation",
        operation="link",
        related_case_id=first,
        reason="shared observed source",
        sources=[{"record_id": ref}],
    )
    context = ContextBuilder(100000).build(
        runtime[0].observe(), runtime[1], runtime[0].registry
    )
    assert context["body"]["L1"]["focus_case"]["links"][0]["related_case_id"] == first


def test_waiting_task_not_scheduled_before_deadline(runtime):
    opened(runtime)
    act(
        runtime,
        "update_investigation",
        operation="task",
        question="later writes",
        next_step="query new events",
        state="waiting",
        reason="need next window",
        wake={"after": "1970-01-01T00:30:00Z"},
    )
    env, mem = runtime
    assert Scheduler().select(mem, env.visible_until) is None
    assert Scheduler().select(mem, 1_800_000_000_000) == mem.focus


def test_wrong_time_shape_and_combined_memory_are_rejected(runtime):
    env, mem = runtime
    context = ContextBuilder(100000).build(env.observe(), mem, env.registry)
    with pytest.raises(ValueError):
        ActionValidator().validate(
            {
                "decision_summary": "test",
                "memory_ops": [],
                "next_action": {"tool_name": "advance_time", "arguments": {}},
            },
            context,
            mem,
            env,
        )


def test_actor_loop_saves_and_restores_committed_window(tmp_path):
    from apt_agent.agent import APTDetectionAgent
    from apt_agent.policy import StatelessPolicy
    from apt_agent.interfaces import ModelResponse
    import json

    class Policy(StatelessPolicy):
        policy_hash = "synthetic"

        def act(self, context):
            decision = {
                "decision_summary": "advance synthetic window",
                "next_action": {"tool_name": "advance_time", "arguments": {}},
            }
            return ModelResponse(
                decision=decision, usage={}, raw_response=json.dumps(decision)
            )

    env, task = fixture_environment()
    agent = APTDetectionAgent(
        env,
        Policy(),
        tmp_path,
        ContextBuilder(100000),
        MemoryController,
        ActionValidator(),
    )
    try:
        agent.reset(task)
        agent.step()
        assert (tmp_path / "state/checkpoint.json").exists()
    finally:
        agent.close()
    env, task = fixture_environment()
    restored = APTDetectionAgent(
        env,
        Policy(),
        tmp_path,
        ContextBuilder(100000),
        MemoryController,
        ActionValidator(),
    )
    try:
        restored.reset(task, resume=True)
        assert restored.state.resumed
        restored.step()
        from env.trace import validate_trace

        validate_trace(restored.state.recorder.read())
    finally:
        restored.close()


def test_actor_query_memory_and_trace_agree(tmp_path):
    from apt_agent.agent import APTDetectionAgent
    from apt_agent.policy import StatelessPolicy
    from apt_agent.interfaces import ModelResponse
    from env.trace import validate_trace
    import json

    class Policy(StatelessPolicy):
        policy_hash = "synthetic-investigate"
        index = 0
        ref = None

        def act(self, context):
            if self.index == 0:
                name, args = "query_detector", {"detector_id": "velox_edge_semantic"}
            elif self.index == 1:
                name, args = "read_audit_events", {}
            elif self.index == 2:
                self.ref = next(iter(context["body"]["L1"]["cards"]))
                name, args = "manage_case", {
                    "operation": "open",
                    "question": "explain writes",
                    "sources": [{"record_id": self.ref}],
                }
            elif self.index == 3:
                name, args = "update_investigation", {
                    "operation": "note",
                    "notes": [
                        {
                            "kind": "finding",
                            "text": "writes observed",
                            "sources": [{"record_id": self.ref}],
                        }
                    ],
                }
            else:
                name, args = "advance_time", {}
            self.index += 1
            decision = {
                "decision_summary": "synthetic",
                "next_action": {"tool_name": name, "arguments": args},
            }
            return ModelResponse(decision=decision, raw_response=json.dumps(decision))

    env, task = fixture_environment()
    agent = APTDetectionAgent(
        env,
        Policy(),
        tmp_path,
        ContextBuilder(100000),
        MemoryController,
        ActionValidator(),
    )
    try:
        agent.reset(task)
        for _ in range(5):
            agent.step()
        assert agent.state.memory.notes
        validate_trace(agent.state.recorder.read())
    finally:
        agent.close()


def test_saved_record_pagination_and_case_memory_pagination(runtime):
    ref = opened(runtime)
    env, mem = runtime
    env.task.tool_limits["read_records"]["limit"] = 1
    first = act(runtime, "read_records", record_ids=[ref])
    token = first.page["next_page_token"]
    second = act(runtime, "read_records", page_token=token)
    assert (
        first.payload["cards"][0]["edge_ids"] != second.payload["cards"][0]["edge_ids"]
    )
    for i in range(2):
        act(
            runtime,
            "update_investigation",
            operation="note",
            notes=[
                {
                    "kind": "finding",
                    "text": f"observation {i}",
                    "sources": [{"record_id": ref}],
                }
            ],
        )
    page1 = mem.read_memory({"operation": "case", "case_id": mem.focus}, size=1)
    mem.version += 1  # 查询审计版本变化不应使不可变内容续页失效。
    page2 = mem.read_memory(
        {
            "operation": "case",
            "case_id": mem.focus,
            "page_token": page1["next_page_token"],
        },
        size=1,
    )
    assert page1["records"] != page2["records"]


def test_history_summary_is_used_and_invalidated(runtime):
    from apt_agent.agent import APTDetectionAgent
    from apt_agent.interfaces import ModelResponse
    from types import SimpleNamespace

    ref = opened(runtime)
    for i in range(4):
        act(
            runtime,
            "update_investigation",
            operation="note",
            notes=[
                {
                    "kind": "finding",
                    "text": f"observed write {i}",
                    "sources": [{"record_id": ref}],
                }
            ],
        )
    env, mem = runtime
    events = []
    agent = object.__new__(APTDetectionAgent)
    agent.env = env
    agent.builder = ContextBuilder(100000)
    agent.policy = SimpleNamespace(
        act=lambda context: ModelResponse(
            decision={"summary": "Earlier writes observed; their intent is unresolved."}
        )
    )
    run = SimpleNamespace(
        memory=mem,
        loop_control=SimpleNamespace(yielded_case_ids=[]),
        recorder=SimpleNamespace(
            append=lambda kind, payload: events.append((kind, payload))
        ),
    )
    assert agent._summarize_context(run)
    context = agent.builder.build(env.observe(), mem, env.registry)
    assert "history_summary" in context["body"]["L1"]
    assert len(context["body"]["L1"]["notes"]) == 2
    nid = next(iter(mem.notes))
    act(
        runtime,
        "update_investigation",
        operation="note",
        notes=[{"note_id": nid, "text": "Changed interpretation"}],
    )
    assert (
        "history_summary"
        not in agent.builder.build(env.observe(), mem, env.registry)["body"]["L1"]
    )
    assert events[0][0] == "context_compaction"


from storage import digest


class FixtureDatasetAdapter:
    """Small explicit test fixture, never accepted by production preflight."""

    production = False

    # 初始化 FixtureDatasetAdapter 的依赖与内部状态。
    def __init__(self, partition, nodes, edges):
        self.partition = partition
        self.nodes = {n.node_uuid: n for n in nodes}
        self.edges = sorted(edges, key=lambda e: (e.event_ns, e.edge_id))
        self.relations = sorted({e.relation for e in edges})

    # 按时间和游标筛选合成事件并限制返回数量。
    def scan(self, start, end, after=None, limit=100):
        return [
            e
            for e in self.edges
            if start <= e.event_ns < end
            and (after is None or (e.event_ns, e.edge_id) > after)
        ][:limit]

    # 按可见性、方向、关系和游标筛选合成事件。
    def query(
        self,
        visible,
        start,
        end,
        seeds=None,
        direction="both",
        relations=(),
        after=None,
        limit=100,
    ):
        return [
            e
            for e in self.edges
            if start <= e.event_ns < end
            and visible.allows(e)
            and (after is None or (e.event_ns, e.edge_id) > after)
            and (not relations or e.relation in relations)
            and (
                seeds is None
                or (direction in ("both", "forward") and e.src_uuid in seeds)
                or (direction in ("both", "backward") and e.dst_uuid in seeds)
            )
        ][:limit]

    # 仅在节点参与可见事件时返回其记录。
    def node(self, uuid, visible):
        if not any(
            visible.allows(e) and uuid in (e.src_uuid, e.dst_uuid) for e in self.edges
        ):
            raise ValueError("entity is not visible")
        return self.nodes[uuid]

    # 查找指定标识的可见合成事件。
    def edge(self, edge_id, visible):
        return next(
            (e for e in self.edges if e.edge_id == edge_id and visible.allows(e)), None
        )

    # 提供无需释放外部资源的测试关闭接口。
    def close(self):
        pass


# 构建包含合成节点、事件和检测评分的测试环境。
def fixture_environment():
    """Explicit synthetic contract exercise, never a substitute for real data."""
    from env.schemas import EpisodeTask, Node, Edge
    from detectors.service import FrozenDetectorRegistry
    from env.environment import APTStreamEnv

    nodes = [
        Node(node_uuid=f"node:{i}", node_type="subject" if i == 0 else "file")
        for i in range(4)
    ]
    edges = [
        Edge(
            edge_id=f"edge:{i}",
            src_uuid="node:0",
            dst_uuid=f"node:{i}",
            relation="EVENT_WRITE",
            event_ns=i * 1_000_000_000,
            source_row_key=str(i),
        )
        for i in range(1, 4)
    ]
    rows = [
        {
            "event_ns": edge.event_ns,
            "available_ns": edge.event_ns,
            "required_edge_ids": [edge.edge_id],
            "node_uuids": [edge.src_uuid, edge.dst_uuid],
            "edge_ids": [edge.edge_id],
            "score": 1.0,
            "percentile": 1.0,
        }
        for edge in edges
    ]
    artifact = {
        "partition": "fixture",
        "rows": rows,
        "score_hash": digest(rows),
        "threshold": 0.5,
    }
    manager = FrozenDetectorRegistry("fixture", {"velox_edge_semantic": artifact})
    env = APTStreamEnv(FixtureDatasetAdapter("fixture", nodes, edges), manager)
    task = EpisodeTask(
        run_id="fixture-smoke",
        partition="fixture",
        host="fixture-host",
        split_role="agent_train",
        start_ns=0,
        end_ns=1_800_000_000_000,
        resource_hashes={
            "tool_registry": env.registry.hash,
            "detector_registry": manager.hash,
        },
    )
    return env, task


def test_format_repairs_have_their_own_bound(runtime):
    from apt_agent.loop import LoopControl

    control = LoopControl()
    budget = runtime[0].task.budgets
    control.route(100, budget)
    for _ in range(budget.format_repair_attempts):
        control.record_rejection(None, format_error=True)
        assert control.route(100, budget) is None
    control.record_rejection(None, format_error=True)
    assert control.route(100, budget)["reason"] == "format_repair_attempts"
    assert control.phase_action_count == 0


def test_format_feedback_supplies_exact_valid_candidate(runtime):
    env, memory = runtime
    context = ContextBuilder(100000).build(env.observe(), memory, env.registry)
    with pytest.raises(ValueError, match="Corrected format .*not executed"):
        ActionValidator().resolve(
            {
                "invalid_raw_response": 'Explanation: {"decision_summary":"inspect", "next_action":{"tool_name":"read_audit_events","arguments":{}}}'
            },
            context,
            env,
            memory,
        )


def test_group_navigation_preserves_all_returned_records(runtime):
    from copy import deepcopy

    env, memory = runtime
    result = act(runtime, "read_audit_events")
    observation = env.observe()
    first = result.payload["evidence"][0]
    second = deepcopy(first)
    second["evidence_id"] = "EVIDENCE-navigation-test"
    observation["last_result"]["payload"]["evidence"].append(second)
    context = ContextBuilder(100000).build(observation, memory, env.registry)
    assert context["body"]["L1"]["lead_groups"] == [
        [second["evidence_id"], first["evidence_id"]]
    ]
    assert len(context["body"]["L1"]["cards"]) == 2


def test_event_id_pages_and_direction_contract(runtime):
    env, memory = runtime
    act(runtime, "read_audit_events")
    env.task.tool_limits["read_audit_events"]["sample_size"] = 1
    ids = sorted(env.observed_edges)
    first = act(runtime, "read_audit_events", event_ids=ids)
    assert first.payload["evidence"][0]["edge_ids"] == ids[:1]
    second = act(runtime, "read_audit_events", page_token=first.page["next_page_token"])
    assert second.payload["evidence"][0]["edge_ids"] == ids[1:2]
    result = act(
        runtime,
        "query_entity_events",
        operation="events",
        node_uuid="node:0",
        direction="outgoing",
    )
    assert all(
        e["src_uuid"] == "node:0"
        for e in result.payload["evidence"][0]["observation"]["edges"]
    )
    context = ContextBuilder(100000).build(env.observe(), memory, env.registry)
    with pytest.raises(ValueError):
        ActionValidator().resolve(
            {
                "decision_summary": "bad mixed pagination",
                "next_action": {
                    "tool_name": "read_audit_events",
                    "arguments": {
                        "page_token": first.page["next_page_token"],
                        "time": "current",
                    },
                },
            },
            context,
            env,
            memory,
        )


def test_current_contract_rejects_removed_operations_and_snapshot_fields(runtime):
    from env.schemas import MemoryOp, ToolCall
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        MemoryOp.model_validate({"op": "create_hypothesis", "arguments": {}})
    with pytest.raises(ValidationError):
        ToolCall(tool_name="read_audit_events", arguments={}, target_level="window")
    memory = runtime[1]
    state = memory.snapshot()
    assert not (
        {"candidates", "hypotheses", "gaps", "conflicts", "entities"} & state.keys()
    )
    state["hypotheses"] = {}
    with pytest.raises(ValueError, match="fields differ"):
        memory.restore(state)


def test_alert_update_submits_full_process_file_flow_set(runtime):
    env, memory = runtime
    env.adapter.nodes["node:3"].node_type = "netflow"
    ref = opened(runtime)

    def member(index):
        return {
            "node_uuid": f"node:{index}",
            "reason": "synthetic participation evidence",
            "sources": [{"record_id": ref}],
        }

    act(
        runtime,
        "manage_alert",
        operation="publish",
        summary="initial supported branch",
        nodes=[member(0)],
    )
    alert_id = next(iter(memory.alerts))
    act(
        runtime,
        "manage_alert",
        operation="update",
        alert_id=alert_id,
        summary="expanded supported branches",
        nodes=[member(i) for i in range(4)],
    )
    assert memory.alerts[alert_id]["predicted_malicious_nodes"] == [
        f"node:{i}" for i in range(4)
    ]
    assert memory.alert_history[0]["predicted_malicious_nodes"] == ["node:0"]
    assert memory.active_alerts()[0]["version"] == 2


def test_normal_reference_survives_statistical_detector_removal(runtime, tmp_path):
    from detectors.inference import (
        NormalReference,
        reference_profile,
        validate_reference,
        compare_reference,
    )

    edges = runtime[0].adapter.edges
    model = NormalReference("fixture", 900_000_000_000)
    model.fit_windows([(0, 900_000_000_000, edges)], tmp_path / "reference.jsonl")
    reference = reference_profile(
        model.profile,
        {"snapshot_id": "fixture", "dump_hash": "fixture"},
        0,
        model.feature_distributions,
    )
    validate_reference(reference, "fixture")
    result = compare_reference(
        edges,
        reference,
        ["event_count", "fanout"],
        {"truncated": False, "start_ns": 0, "end_ns": 900_000_000_000},
    )
    assert result["current"]["event_count"] == len(edges)
    assert result["reference"]["fanout"]["comparison_complete"]


def test_credit_consumes_explicit_anomaly_sources():
    from learning.dec_grpo import evidence_credit

    credit = evidence_credit(
        [0, 1], [[], []], [[], []], [["ANOM-a"], []], [[], ["ANOM-a"]]
    )
    assert credit["lead"][0] > 0
    assert credit["anomaly_lead_links"][0] == {
        "producer": 0,
        "update": 1,
        "credit": 0.8,
    }
