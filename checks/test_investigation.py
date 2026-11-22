"""合成图验证新合同与恢复闭环，不代表模型实验效果。"""

# 模块关系：夹具与模拟输入 → 调用真实实现 → 核验状态、边界和返回合同；通过检查不代表真实攻击检测效果。

import pytest


from apt_agent.context import ContextBuilder, ContextBudgetExceeded
from apt_agent.validation import ActionValidator, utc_ns
from apt_agent.memory.controller import MemoryController
from apt_agent.memory.retrieval import Scheduler
from env.tools.registry import default_registry


# 用途：创建并关闭合成环境与调查记忆，作为测试夹具。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：迭代产出：(env, memory)。
@pytest.fixture
def runtime():
    env, task = fixture_environment()
    env.reset(task)
    memory = MemoryController(task.run_id, task.partition)
    env.configure_investigation({}, memory.read_memory)
    yield env, memory
    env.close()


# 用途：经过真实校验、事务和工具执行完成一次合成动作，并把结果接入记忆。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
#       name：当前对象、资源或字段的名称。
#       args：当前函数或工具操作的入参集合。
# 返回：env.last_result。
def act(runtime, name, **args):
    env, memory = runtime
    context = ContextBuilder(100000, disable_detector=True).build(
        env.observe(), memory, env.registry
    )
    env.invocation()
    decision = ActionValidator().validate(
        {
            "decision_summary": "test",
            "action": {"tool_name": name, "arguments": args},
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
    env.step(decision.action, memory_committed=bool(decision.memory_ops))
    assert env.last_result.status == "ok", env.last_result.error
    memory.ingest(env)
    memory.record_query(
        decision,
        env.last_result,
        context,
        env.visible_until,
        requested={
            "decision_summary": "test",
            "action": {"tool_name": name, "arguments": args},
        },
    )
    return env.last_result


# 用途：读取证据并建立初始案件，返回该来源证据 ID。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：ref。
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


# 用途：验证工具名字统一、移除旧入口且模型不填内部控制字段。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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
    context = ContextBuilder(100000, disable_detector=True).build(
        runtime[0].observe(), runtime[1], runtime[0].registry
    )
    assert set(context["decision_schema"]["properties"]) == {
        "decision_summary",
        "action",
    }
    for spec in specs.values():
        assert "basis_refs" not in str(spec.input_schema)
        assert "short_horizon" not in str(spec.input_schema)


# 用途：验证读取与记忆写入分离，笔记修改和恢复可进入后续上下文。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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
    context = ContextBuilder(100000, disable_detector=True).build(
        runtime[0].observe(), clone, runtime[0].registry
    )
    assert context["body"]["investigation"]["notes"][0]["note_id"] == note_id
    assert ref in clone.presented_records


# 用途：验证一组笔记中任一引用非法时整笔事务回滚。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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


# 用途：验证当前任务影响上下文选择并能跨窗口继续。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_task_controls_context_and_survives_yield(runtime):
    opened(runtime)
    act(
        runtime,
        "update_investigation",
        operation="task",
        question="what was written",
    )
    env, mem = runtime
    cid = mem.focus
    context = ContextBuilder(100000, disable_detector=True).build(
        env.observe(), mem, env.registry
    )
    assert (
        context["body"]["investigation"]["current_task"]["question"]
        == "what was written"
    )
    assert Scheduler().select(mem, env.visible_until) == cid
    assert Scheduler().select(mem, env.visible_until) == cid
    act(runtime, "advance_time")
    assert next(iter(mem.tasks.values()))["state"] == "ready"


# 用途：验证工具返回的完整页面全部进入上下文，没有二次缩减卡片。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_full_page_enters_context(runtime):
    act(runtime, "query_detector", detector_id="velox")
    env, mem = runtime
    payload = env.last_result.payload["records"]
    context = ContextBuilder(100000, disable_detector=True).build(
        env.observe(), mem, env.registry
    )
    assert len(context["body"]["investigation"]["records"]) == len(payload) > 1
    assert all(
        "entities" in card for card in context["body"]["investigation"]["records"]
    )
    with pytest.raises(ContextBudgetExceeded):
        ContextBuilder(1).build(env.observe(), mem, env.registry)


# 用途：验证非法查询在执行前被拒绝，错误不伪装成空结果。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
#       name：当前对象、资源或字段的名称。
#       args：当前函数或工具操作的入参集合。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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


# 用途：验证 UTC 纳秒精度和可省略 Z 的统一解析。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_nanosecond_utc_and_optional_z():
    assert utc_ns("1970-01-01T00:00:00.000000001Z") == 1
    assert utc_ns("1970-01-01T00:00:00.000000001") == 1
    with pytest.raises(ValueError):
        utc_ns("1970-01-01T00:00:00.1234567891Z")


# 用途：验证告警需要节点证据，但不强迫模型人为构造一对假设。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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


# 用途：验证案件关联保存后在恢复上下文中被真实使用。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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
    context = ContextBuilder(100000, disable_detector=True).build(
        runtime[0].observe(), runtime[1], runtime[0].registry
    )
    assert (
        context["body"]["investigation"]["focus_case"]["links"][0]["related_case_id"]
        == first
    )


# 用途：验证等待任务截止时间未到前不会被当成 ready 调度。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_waiting_task_not_scheduled_before_deadline(runtime):
    opened(runtime)
    act(
        runtime,
        "update_investigation",
        operation="task",
        question="later writes",
        state="waiting",
        reason="need next window",
        wake={"after": "1970-01-01T00:30:00Z"},
    )
    env, mem = runtime
    assert Scheduler().select(mem, env.visible_until) is None
    assert Scheduler().select(mem, 1_800_000_000_000) is None
    act(runtime, "advance_time")
    env.open_next_window()
    mem.wake(env)
    task = next(iter(mem.tasks.values()))
    assert task["state"] == "ready"
    assert task["wake_matches"]
    assert Scheduler().select(mem, env.visible_until) == mem.focus


# 用途：验证错误时间结构及旧组合记忆格式被新合同拒绝。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_wrong_time_shape_and_combined_memory_are_rejected(runtime):
    env, mem = runtime
    context = ContextBuilder(100000, disable_detector=True).build(
        env.observe(), mem, env.registry
    )
    with pytest.raises(ValueError):
        ActionValidator().validate(
            {
                "decision_summary": "test",
                "memory_ops": [],
                "action": {"tool_name": "advance_time", "arguments": {}},
            },
            context,
            mem,
            env,
        )


# 用途：验证真实 Agent 窗口提交、LoopControl 恢复和事件链一致。
# 输入：tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_actor_loop_saves_and_restores_committed_window(tmp_path):
    from apt_agent.agent import APTDetectionAgent
    from apt_agent.policy import StatelessPolicy
    from apt_agent.interfaces import ModelResponse
    import json

    class Policy(StatelessPolicy):
        policy_hash = "synthetic"

        # 用途：经过真实校验、事务和工具执行完成一次合成动作，并把结果接入记忆。
        # 输入：context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
        # 返回：ModelResponse(decision=decision, usage={},
        # raw_response=json.dumps(decision))。
        def act(self, context):
            decision = {
                "decision_summary": "advance synthetic window",
                "action": {"tool_name": "advance_time", "arguments": {}},
            }
            return ModelResponse(
                decision=decision, usage={}, raw_response=json.dumps(decision)
            )

    env, task = fixture_environment()
    agent = APTDetectionAgent(
        env,
        Policy(),
        tmp_path,
        ContextBuilder(100000, disable_detector=True),
        MemoryController,
        ActionValidator(),
    )
    try:
        agent.reset(task)
        agent.step()
        checkpoint = tmp_path / "state/checkpoint.json"
        assert checkpoint.exists()
        committed_control = json.loads(checkpoint.read_text())["loop_control"]
        assert committed_control["submission_reason"] == "agent_requested"
        assert isinstance(agent.state.window_summary, str)
    finally:
        agent.close()
    env, task = fixture_environment()
    restored = APTDetectionAgent(
        env,
        Policy(),
        tmp_path,
        ContextBuilder(100000, disable_detector=True),
        MemoryController,
        ActionValidator(),
    )
    try:
        restored.reset(task, resume=True)
        assert restored.state.resumed
        assert restored.state.loop_control.snapshot() == committed_control
        assert isinstance(restored.state.window_summary, str)
        restored.step()
        from env.trace import validate_trace

        validate_trace(restored.state.recorder.read())
    finally:
        restored.close()


# 用途：验证 Agent 实际查询、记忆事务、轨迹和评价读取器使用一致状态。
# 输入：tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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

        # 用途：经过真实校验、事务和工具执行完成一次合成动作，并把结果接入记忆。
        # 输入：context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
        # 返回：ModelResponse(decision=decision, raw_response=json.dumps(decision))。
        def act(self, context):
            if self.index == 0:
                name, args = "query_detector", {"detector_id": "velox"}
            elif self.index == 1:
                name, args = "read_audit_events", {}
            elif self.index == 2:
                self.ref = context["body"]["investigation"]["records"][0]["record_id"]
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
                "action": {"tool_name": name, "arguments": args},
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
        while not env.done:
            agent.step()
        agent.finish()
        from evaluation.report import read_completed_run

        completed = read_completed_run(tmp_path)
        assert completed["manifest"]["ablations"] == agent.ablations
    finally:
        agent.close()


# 用途：验证已保存卡片成员分页和案件记忆分页可分别续接。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_saved_record_pagination_and_case_memory_pagination(runtime):
    ref = opened(runtime)
    env, mem = runtime
    env.task.tool_limits["read_records"]["record_members_per_page"] = 1
    first = act(runtime, "read_records", record_ids=[ref])
    token = first.page["next_page_token"]
    second = act(runtime, "read_records", page_token=token)
    assert (
        first.payload["records"][0]["edge_ids"]
        != second.payload["records"][0]["edge_ids"]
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


# 用途：验证历史摘要进入上下文且绑定原动作前缀哈希。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
#       tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_history_summary_is_used_and_bound_to_original_history(runtime, tmp_path):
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
    agent.output = tmp_path
    agent.builder = ContextBuilder(100000, disable_detector=True)
    agent.policy = SimpleNamespace(
        act=lambda context: ModelResponse(
            decision={"summary": "Earlier writes observed; their intent is unresolved."}
        )
    )
    run = SimpleNamespace(
        memory=mem,
        recorder=SimpleNamespace(
            append=lambda kind, payload: events.append((kind, payload))
        ),
    )
    assert agent._summarize_context(run)
    context = agent.builder.build(env.observe(), mem, env.registry)
    assert "history_summary" in context["body"]["investigation"]
    assert len(context["body"]["investigation"]["notes"]) == 4
    nid = next(iter(mem.notes))
    act(
        runtime,
        "update_investigation",
        operation="note",
        notes=[{"note_id": nid, "text": "Changed interpretation"}],
    )
    assert (
        "history_summary"
        in agent.builder.build(env.observe(), mem, env.registry)["body"][
            "investigation"
        ]
    )
    mem.queries[0]["status"] = "tampered"
    with pytest.raises(ValueError, match="summary source mismatch"):
        agent.builder.build(env.observe(), mem, env.registry)
    assert events[0][0] == "context_compaction"


# 用途：验证摘要失败后带准确反馈重试，失败摘要不覆盖正式记忆。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
#       tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
@pytest.mark.parametrize(
    "rejected, expected_reason",
    [
        (
            {"invalid_raw_response": "unfinished reasoning"},
            "JSON parse error at line 1, column 1",
        ),
        ({}, "Missing fields: summary"),
        ({"summary": []}, "string"),
        ({"summary": "ok", "extra": True}, "Undeclared fields: extra"),
        ({"invalid_truncated_response": True}, "truncated at the generation limit"),
    ],
)
def test_history_compaction_retry_receives_feedback_without_committing_rejection(
    runtime, tmp_path, rejected, expected_reason
):
    from apt_agent.agent import APTDetectionAgent
    from apt_agent.interfaces import ModelResponse
    from types import SimpleNamespace
    import copy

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
    before = copy.deepcopy(mem.snapshot())
    seen, events = [], []

    # 用途：根据测试轮次生成响应，验证压缩失败反馈和成功提交的先后关系。
    # 输入：context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
    # 返回：首次为参数指定的失败响应，第二次为合法摘要；失败期间正式记忆必须保持不变。
    def respond(context):
        seen.append(copy.deepcopy(context))
        assert mem.snapshot() == before
        return ModelResponse(
            decision=(
                rejected
                if len(seen) == 1
                else {"summary": "Writes observed; intent unresolved."}
            )
        )

    agent = object.__new__(APTDetectionAgent)
    agent.env, agent.output = env, tmp_path
    agent.builder = ContextBuilder(100000, disable_detector=True)
    agent.policy = SimpleNamespace(act=respond)
    run = SimpleNamespace(
        memory=mem,
        recorder=SimpleNamespace(
            append=lambda kind, payload: events.append((kind, payload))
        ),
    )
    assert agent._summarize_context(run)
    assert len(seen) == 2
    assert seen[0]["messages"] == seen[1]["messages"][:2]
    feedback = seen[1]["messages"][-1]["content"]
    assert expected_reason in feedback
    assert 'only the key "summary", whose value is a string' in feedback
    assert '{"summary":""}' in feedback
    assert events[0][1]["error"] in feedback
    assert "unfinished reasoning" not in str(seen[1]["messages"])
    assert [p["accepted"] for _, p in events] == [False, True]
    assert events[0][1]["source_hash"] == events[1][1]["source_hash"]
    assert mem.summaries["history"]["text"] == "Writes observed; intent unresolved."
    assert len(mem.notes) == 4


from storage import digest


class FixtureDatasetAdapter:
    """Small explicit test fixture, never accepted by production preflight."""

    production = False

    # 初始化 FixtureDatasetAdapter 的依赖与内部状态。
    # 用途：保存合成测试对象的依赖及初始状态。
    # 输入：partition：数据分区标识；不能与其他分区的资源混用。
    #       nodes：当前图窗口的实体集合或实体映射。
    #       edges：当前图窗口的事件边集合。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, partition, nodes, edges):
        self.partition = partition
        self.nodes = {n.node_uuid: n for n in nodes}
        self.edges = sorted(edges, key=lambda e: (e.event_ns, e.edge_id))
        self.relations = sorted({e.relation for e in edges})

    # 按时间和游标筛选合成事件并限制返回数量。
    # 用途：按窗口与稳定排序游标返回受限的合成事件页。
    # 输入：start：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    #       end：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    #       after：上一页最后记录的稳定排序键，用于 keyset 续页。
    #       limit：本次读取／处理的数量限制；其具体单位由当前函数定义。
    # 返回：[e for e in self.edges if start <= e.event_ns < end and (after is None or
    # (e.event_ns, e.edge_id) > after)][:limit]。
    def scan(self, start, end, after=None, limit=100):
        return [
            e
            for e in self.edges
            if start <= e.event_ns < end
            and (after is None or (e.event_ns, e.edge_id) > after)
        ][:limit]

    # 按可见性、方向、关系和游标筛选合成事件。
    # 用途：按可见时间、方向和关系过滤合成事件，使用真实分页约定。
    # 输入：visible：携带公开时间上界的 Visibility 对象。
    #       start：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    #       end：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    #       seeds：查询起始实体集合或实验随机种子集合，由所属模块区分。
    #       direction：图查询方向；forward 为出边，backward 为入边，both 为两者。
    #       relations：允许的事件关系类型集合。
    #       after：上一页最后记录的稳定排序键，用于 keyset 续页。
    #       limit：本次读取／处理的数量限制；其具体单位由当前函数定义。
    # 返回：[e for e in self.edges if start <= e.event_ns < end and visible.allows(e) and
    # (after is None or (e.event_ns, e.edge_id) > after) and (not relations…。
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
        node_types=(),
    ):
        return [
            e
            for e in self.edges
            if start <= e.event_ns < end
            and visible.allows(e)
            and (
                not node_types
                or any(
                    self.node(n, visible).node_type in node_types
                    for n in (e.src_uuid, e.dst_uuid)
                )
            )
            and (after is None or (e.event_ns, e.edge_id) > after)
            and (not relations or e.relation in relations)
            and (
                seeds is None
                or (direction in ("both", "forward") and e.src_uuid in seeds)
                or (direction in ("both", "backward") and e.dst_uuid in seeds)
            )
        ][:limit]

    def count_events(
        self,
        visible,
        start,
        end,
        seeds=None,
        direction="both",
        relations=(),
        node_types=(),
    ):
        return len(
            self.query(
                visible,
                start,
                end,
                seeds,
                direction,
                relations,
                limit=len(self.edges),
                node_types=node_types,
            )
        )

    # 仅在节点参与可见事件时返回其记录。
    # 用途：构造含明确属性的合成实体，不从标识猜测缺失字段。
    # 输入：uuid：目标实体记录或 node: 前缀的实体标识。
    #       visible：携带公开时间上界的 Visibility 对象。
    # 返回：self.nodes[uuid]。
    def node(self, uuid, visible):
        if not any(
            visible.allows(e) and uuid in (e.src_uuid, e.dst_uuid) for e in self.edges
        ):
            raise ValueError("entity is not visible")
        return self.nodes[uuid]

    # 查找指定标识的可见合成事件。
    # 用途：按 ID 返回已经可见的合成事件。
    # 输入：edge_id：目标事件记录或 edge: 前缀的事件标识。
    #       visible：携带公开时间上界的 Visibility 对象。
    # 返回：next((e for e in self.edges if e.edge_id == edge_id and visible.allows(e)),
    # None)。
    def edge(self, edge_id, visible):
        return next(
            (e for e in self.edges if e.edge_id == edge_id and visible.allows(e)), None
        )

    # 提供无需释放外部资源的测试关闭接口。
    # 用途：结束合成资源生命周期；夹具无需释放外部数据库。
    # 输入：无外部参数，使用函数内明确构造的测试数据。
    # 返回：None；结果通过本函数中的状态更新、文件写入或调用副作用交付。
    def close(self):
        pass


# 构建包含合成节点、事件和检测评分的测试环境。
# 用途：构造具有明确节点、事件和检测评分的合成双窗口环境。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：(env, task)。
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
    manager = FrozenDetectorRegistry("fixture", {"velox": artifact})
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


# 用途：验证正常画像续页累计全范围统计；重复页不重复计入，精确计数只执行一次。
# 输入：合成环境及 monkeypatch；每页一条事件，实际共有三条出边。
# 返回：None；累计数、覆盖范围、续页重试或首次计数复用错误时断言失败。
def test_profile_pages_accumulate_once_and_reuse_exact_total(runtime, monkeypatch):
    from env.schemas import ToolCall

    env, _ = runtime
    act(runtime, "read_audit_events")
    counts = []
    original = env.adapter.count_events

    def counted(*args, **kwargs):
        counts.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(env.adapter, "count_events", counted)
    args = {
        "node_uuid": "node:0",
        "time_range": {"start": 0, "end": env.visible_until},
        "feature_set": ["event_count", "fanout"],
        "profile_event_read_limit": 1,
    }
    for expected in (1, 2, 3):
        call = ToolCall(tool_name="compare_normal_profile", arguments=args)
        env.invocation()
        env.step(call)
        assert env.last_result.status == "ok", env.last_result.error
        payload, page = (
            env.last_result.payload["records"][0]["observation"],
            env.last_result.page,
        )
        env.invocation()
        env.step(call)
        assert env.last_result.status == "ok", env.last_result.error
        repeated, same_page = (
            env.last_result.payload["records"][0]["observation"],
            env.last_result.page,
        )
        assert payload["current"] == {"event_count": expected, "fanout": expected}
        assert repeated["current"] == payload["current"]
        assert same_page == page
        assert page["total"] == 3
        assert page["start"] == page["end"] == expected
        assert payload["coverage"]["processed_events"] == expected
        assert payload["coverage"]["truncated"] == (expected < 3)
        if expected < 3:
            args = {**args, "page_token": page["next_page_token"]}
        else:
            assert page["next_page_token"] is None
    assert len(counts) == 1


# 用途：验证预算缩页只改模型展示，余下异常可真实续读且不提前登记已读。
# 输入：三张合成异常卡及真实环境；输出：None，执行次数或覆盖错误时断言失败。
def test_context_page_projection_preserves_unread_cards_and_continuation(runtime):
    env, memory = runtime
    result = act(runtime, "query_detector", detector_id="velox")
    original = result.model_dump()
    calls = env.calls
    builder = ContextBuilder(
        150,
        disable_history=True,
        message_counter=lambda messages: 100
        * len(
            json.loads(messages[1]["content"])["context"]["investigation"]["records"]
        ),
    )
    context = builder.build(
        env.observe(),
        memory,
        env.registry,
        result_presenter=env.present_result,
        allow_paging=True,
    )
    shown = json.loads(context["messages"][1]["content"])["context"]["investigation"]
    assert len(shown["records"]) == 1
    assert env.calls == calls
    assert env.last_result.model_dump() == original
    assert len(memory.presented_records) == 1
    page = shown["observation"]["last_result"]["page"]
    assert page["displayed_ranges"] == [[1, 1]]
    assert page["undisplayed_ranges"] == [[2, 3]]
    following = act(runtime, "query_detector", page_token=page["next_page_token"])
    assert [row["record_id"] for row in following.payload["records"]] == [
        row["record_id"] for row in original["payload"]["records"][1:]
    ]


# 用途：案件限定检索包含开案的明确证据来源，不能只搜带 case_id 的笔记。
# 输入：真实开案动作生成的合成证据；返回：None。
def test_case_search_includes_explicit_source_evidence(runtime):
    _, memory = runtime
    source = opened(runtime)
    result = memory.read_memory(
        {"operation": "search", "query": "EVENT_WRITE", "case_id": memory.focus}
    )
    assert source in {row["record_id"] for row in result["records"]}


# 用途：验证格式和动作错误统一使用连续拒绝上限。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_all_rejections_share_one_bound(runtime):
    from apt_agent.loop import LoopControl

    control = LoopControl()
    budget = runtime[0].task.budgets
    control.route(100, budget)
    for _ in range(budget.consecutive_rejection_limit - 1):
        control.record_rejection()
        assert control.route(100, budget) is None
    control.record_rejection()
    assert control.route(100, budget) is None
    assert control.submission_reason == "correction_limit"
    assert control.window_action_count == 0


# 用途：验证可解析的格式修复候选会出现在反馈中，但不会被自动执行。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_format_feedback_supplies_exact_valid_candidate(runtime):
    env, memory = runtime
    context = ContextBuilder(100000, disable_detector=True).build(
        env.observe(), memory, env.registry
    )
    with pytest.raises(ValueError, match="Corrected format .*not executed"):
        ActionValidator().resolve(
            {
                "invalid_raw_response": 'Explanation: {"decision_summary":"inspect", "action":{"tool_name":"read_audit_events","arguments":{}}}'
            },
            context,
            env,
            memory,
        )


# 用途：验证线索关联导航不丢弃任何已返回卡片。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_group_navigation_preserves_all_returned_records(runtime):
    from copy import deepcopy

    env, memory = runtime
    result = act(runtime, "read_audit_events")
    observation = env.observe()
    first = result.payload["records"][0]
    second = deepcopy(first)
    second["record_id"] = "EVIDENCE-navigation-test"
    observation["last_result"]["payload"]["records"].append(second)
    context = ContextBuilder(100000, disable_detector=True).build(
        observation, memory, env.registry
    )
    assert any(
        set(group["record_ids"]) == {second["record_id"], first["record_id"]}
        for group in context["body"]["investigation"]["related_leads"]
    )
    assert len(context["body"]["investigation"]["records"]) == 2


# 用途：验证按事件 ID 读取的分页和实体方向参数合同。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_event_id_pages_and_direction_contract(runtime):
    env, memory = runtime
    act(runtime, "read_audit_events")
    env.task.tool_limits["read_audit_events"]["audit_events_per_page"] = 1
    ids = sorted(env.observed_edges)
    first = act(runtime, "read_audit_events", event_ids=ids)
    assert first.payload["records"][0]["edge_ids"] == ids[:1]
    second = act(runtime, "read_audit_events", page_token=first.page["next_page_token"])
    assert second.payload["records"][0]["edge_ids"] == ids[1:2]
    result = act(
        runtime,
        "query_entity_events",
        operation="events",
        node_uuid="node:0",
        direction="outgoing",
    )
    assert all(
        e["src_uuid"] == "node:0"
        for e in result.payload["records"][0]["observation"]["events"]
    )
    context = ContextBuilder(100000, disable_detector=True).build(
        env.observe(), memory, env.registry
    )
    with pytest.raises(ValueError):
        ActionValidator().resolve(
            {
                "decision_summary": "bad mixed pagination",
                "action": {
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


# 用途：验证已移除操作和旧快照字段不能混入当前运行。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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


# 用途：验证告警更新能保留进程、文件与网络流完整恶意实体集合。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_alert_update_submits_full_process_file_flow_set(runtime):
    env, memory = runtime
    env.adapter.nodes["node:3"].node_type = "netflow"
    ref = opened(runtime)

    # 用途：构造测试卡片中的成员记录，保持 ID 和语义属性对应。
    # 输入：index：当前对象中的位置或索引集合。
    # 返回：字典（node_uuid, reason, sources）。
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


# 用途：验证移除旧统计检测入口后正常参照比较仍有效。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
#       tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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


# 用途：验证训练信用计算实际消费明确的异常来源引用。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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


"""窗口预算、结束提交与真实Agent输入的端到端合成检查。"""
import json
from types import SimpleNamespace

import pytest

from apt_agent.loop import LoopControl, AgentRunner
from apt_agent.factory import get_agent
from apt_agent.policy import StatelessPolicy
from apt_agent.interfaces import ModelResponse
from env.schemas import Budgets


# 用途：创建窗口额度测试所需的环境与任务。
# 输入：budgets：统一的运行额度与窗口／连续拒绝上限。
# 返回：(env, task)。
def environment(budgets=None):
    env, task = fixture_environment()
    if budgets:
        task.budgets = budgets
    return env, task


# 用途：验证切换案件、动作拒绝和恢复不会重置窗口成功动作数。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_window_count_survives_case_switch_rejection_and_restore():
    control = LoopControl(window_end_ns=100)
    budget = Budgets(window_action_limit=2)
    for case in ("a", "b"):
        control.record_success(
            SimpleNamespace(
                action=SimpleNamespace(tool_name="read_audit_events"),
                focus_case_id=case,
            )
        )
        control.record_rejection()
    control = LoopControl(**control.snapshot())
    assert control.window_action_count == 2
    assert control.route(100, budget) is None
    assert control.observation(budget) == {
        "window_actions_remaining": 0,
        "submission_required": "window_action_limit",
    }
    for _ in range(budget.consecutive_rejection_limit):
        control.record_rejection()
    assert control.route(100, budget)["reason"] == "window_submission_failed"
    control.route(200, budget)
    assert control.observation(budget) == {"window_actions_remaining": 2}


class WindowPolicy(StatelessPolicy):
    policy_hash = "window-contract"

    # 用途：保存合成测试对象的依赖及初始状态。
    # 输入：reject：本测试参数化提供的 reject 场景值，具体取值见对应装饰器或调用点。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, reject=False):
        self.seen = []
        self.reject = reject

    # 用途：经过真实校验、事务和工具执行完成一次合成动作，并把结果接入记忆。
    # 输入：context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
    # 返回：ModelResponse(decision={'decision_summary': 'fixture', 'action': {'tool_name':
    # name, 'arguments': args}})。
    def act(self, context):
        self.seen.append(context)
        control = context["body"]["investigation"]["observation"]["loop_control"]
        if control.get("submission_required"):
            name, args = (
                ("read_audit_events", {}) if self.reject else ("advance_time", {})
            )
        else:
            name, args = "read_audit_events", {}
        return ModelResponse(
            decision={
                "decision_summary": "fixture",
                "action": {"tool_name": name, "arguments": args},
            }
        )


# 用途：验证最新结果在结束提交时可见，提交后按协议推进窗口。
# 输入：tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
#       reject：本测试参数化提供的 reject 场景值，具体取值见对应装饰器或调用点。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
@pytest.mark.parametrize("reject", [False, True])
def test_last_result_reaches_submission_and_window_finishes(tmp_path, reject):
    env, task = environment(Budgets(window_action_limit=2))
    policy = WindowPolicy(reject)
    result = AgentRunner(
        get_agent(
            {},
            env=env,
            policy=policy,
            output=tmp_path,
            builder=ContextBuilder(100000, disable_detector=True),
        )
    ).run(task)
    assert result["environment"]["counters"]["reason"] == "stream_exhausted"
    final_inputs = [
        c
        for c in policy.seen
        if c["body"]["investigation"]["observation"]["loop_control"].get(
            "submission_required"
        )
    ]
    assert final_inputs
    first = final_inputs[0]
    assert (
        first["body"]["investigation"]["observation"]["last_result"]["status"] == "ok"
    )
    assert len(first["body"]["investigation"]["history"]) == 2
    assert [
        t["properties"]["tool_name"]["const"]
        for t in first["decision_schema"]["properties"]["action"]["oneOf"]
    ] == ["advance_time"]
    assert "window_actions_remaining" in first["messages"][1]["content"]
    checkpoint = json.loads((tmp_path / "state/checkpoint.json").read_text())
    assert checkpoint["loop_control"]["window_action_count"] == 2


# 用途：验证窗口动作上限拒绝非法配置。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_invalid_window_limit():
    with pytest.raises(ValueError):
        Budgets(window_action_limit=0)


# 用途：验证结束提交复用同一记忆工具合同并保持原子性。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_end_submission_is_atomic_and_uses_existing_memory_contract(runtime):
    from copy import deepcopy

    env, memory = runtime
    ref = opened(runtime)
    before = deepcopy(memory.snapshot())
    updates = [
        {
            "tool_name": "update_investigation",
            "arguments": {
                "operation": "note",
                "notes": [
                    {
                        "kind": "finding",
                        "text": "observed writes",
                        "sources": [{"record_id": ref}],
                    }
                ],
            },
        },
        {
            "tool_name": "manage_alert",
            "arguments": {
                "operation": "publish",
                "summary": "unsupported",
                "nodes": [
                    {
                        "node_uuid": "node:unknown",
                        "reason": "test",
                        "sources": [{"record_id": ref}],
                    }
                ],
            },
        },
    ]
    context = ContextBuilder(100000, disable_detector=True).build(
        env.observe(), memory, env.registry
    )
    with pytest.raises(ValueError):
        ActionValidator().validate(
            {
                "decision_summary": "finish",
                "action": {
                    "tool_name": "advance_time",
                    "arguments": {"updates": updates},
                },
            },
            context,
            memory,
            env,
        )
    assert memory.snapshot() == before
    assert not env.pending_advance
    updates[1] = {
        "tool_name": "update_investigation",
        "arguments": {
            "operation": "task",
            "question": "query node:0 neighbors",
            "state": "ready",
        },
    }
    act(runtime, "advance_time", updates=updates)
    assert memory.notes and memory.tasks and env.pending_advance
    assert env.visible_until == 900_000_000_000
    env.open_next_window()
    body = ContextBuilder(100000, disable_detector=True).build(
        env.observe(), memory, env.registry
    )["body"]["investigation"]
    assert body["current_task"]["question"] == "query node:0 neighbors"
    assert body["notes"][0]["text"] == "observed writes"


# 用途：验证邻居按公开范围聚合，再按邻居实体分页。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_neighbors_aggregate_visible_range_and_page_by_entity(runtime):
    env, memory = runtime
    act(runtime, "read_audit_events")
    env.task.tool_limits["query_entity_events"]["neighbors_per_page"] = 1
    result = act(
        runtime, "query_entity_events", operation="neighbors", node_uuid="node:0"
    )
    first = result.payload["records"][0]["observation"]["neighbors"]
    assert len(first) == 1 and first[0]["relations"] == {"EVENT_WRITE": 1}
    second = act(
        runtime, "query_entity_events", page_token=result.page["next_page_token"]
    )
    assert (
        first[0]["entity"]
        != second.payload["records"][0]["observation"]["neighbors"][0]["entity"]
    )


# 用途：验证记忆检索按词项排序，不依赖整个自然语言查询的子串匹配。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_memory_search_ranks_terms_instead_of_whole_sentence(runtime):
    opened(runtime)
    act(
        runtime,
        "update_investigation",
        operation="task",
        question="Firefox wrote a mail implant",
    )
    result = act(runtime, "read_memory", operation="search", query="implant Firefox")
    assert any(
        r["kind"] == "tasks" and "Firefox" in r["snippet"]
        for r in result.payload["records"]
    )


class SubmitProgressPolicy(StatelessPolicy):
    policy_hash = "atomic-window-progress"

    # 用途：保存合成测试对象的依赖及初始状态。
    # 输入：无外部参数，使用函数内明确构造的测试数据。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self):
        self.seen = []

    # 用途：经过真实校验、事务和工具执行完成一次合成动作，并把结果接入记忆。
    # 输入：context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
    # 返回：ModelResponse(decision=decision, raw_response=json.dumps(decision))。
    def act(self, context):
        self.seen.append(context)
        body = context["body"]["investigation"]
        if body.get("current_task"):
            name, arguments = "advance_time", {}
        elif body.get("focus_case"):
            ref = body["focus_case"]["source_refs"][0]
            name, arguments = "advance_time", {
                "updates": [
                    {
                        "tool_name": "update_investigation",
                        "arguments": {
                            "operation": "note",
                            "notes": [
                                {
                                    "kind": "finding",
                                    "text": "Synthetic write confirmed; network activity remains unresolved.",
                                    "sources": [{"record_id": ref}],
                                }
                            ],
                        },
                    },
                    {
                        "tool_name": "update_investigation",
                        "arguments": {
                            "operation": "task",
                            "question": "Inspect network activity",
                            "state": "ready",
                        },
                    },
                    {
                        "tool_name": "manage_alert",
                        "arguments": {
                            "operation": "publish",
                            "summary": "Synthetic attribution only",
                            "nodes": [
                                {
                                    "node_uuid": "node:0",
                                    "reason": "synthetic attributed write",
                                    "sources": [{"record_id": ref}],
                                }
                            ],
                        },
                    },
                ]
            }
        elif body["records"]:
            name, arguments = "manage_case", {
                "operation": "open",
                "question": "Explain writes",
                "sources": [{"record_id": body["records"][0]["record_id"]}],
            }
        else:
            name, arguments = "read_audit_events", {}
        decision = {
            "decision_summary": "Synthetic progress submission",
            "action": {"tool_name": name, "arguments": arguments},
        }
        return ModelResponse(decision=decision, raw_response=json.dumps(decision))


# 用途：验证提交产生的记录 ID 和调查进度能进入恢复后的上下文。
# 输入：tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_committed_progress_and_generated_ids_reach_resumed_context(tmp_path):
    from env.trace import validate_trace

    env, task = fixture_environment()
    task.budgets.window_action_limit = 2
    agent = get_agent(
        {},
        env=env,
        policy=SubmitProgressPolicy(),
        output=tmp_path,
        builder=ContextBuilder(100000, disable_detector=True),
    )
    agent.reset(task)
    for _ in range(3):
        agent.step()
    checkpoint = json.loads((tmp_path / "state/checkpoint.json").read_text())
    assert (
        checkpoint["memory"]["notes"]
        and checkpoint["memory"]["tasks"]
        and checkpoint["memory"]["alerts"]
    )
    assert checkpoint["loop_control"]["window_action_count"] == 2
    agent.close()
    env, _ = fixture_environment()
    policy = SubmitProgressPolicy()
    resumed = get_agent(
        {},
        env=env,
        policy=policy,
        output=tmp_path,
        builder=ContextBuilder(100000, disable_detector=True),
    )
    try:
        resumed.reset(task, resume=True)
        resumed.step()
        body = policy.seen[0]["body"]["investigation"]
        assert body["observation"]["loop_control"]["window_actions_remaining"] == 2
        assert body["notes"][0]["text"].startswith("Synthetic write")
        assert body["current_task"]["question"]
        assert body["alerts"][0]["nodes"][0]["node_uuid"] == "node:0"
        assert {c["kind"] for c in body["history"][-1]["memory_changes"]} == {
            "notes",
            "tasks",
            "alerts",
        }
        validate_trace(resumed.state.recorder.read())
    finally:
        resumed.close()


# 用途：在本地测试进程提供工具 RPC 服务，供真实协议回归。
# 输入：env：实现 Environment 合同的当前调查环境。
#       task：一次调查任务，包含数据边界、身份、工具限制与总预算。
#       root：所属组件的根目录或产物存储对象。
#       socket：本测试参数化提供的 socket 场景值，具体取值见对应装饰器或调用点。
#       uid：本测试参数化提供的 uid 场景值，具体取值见对应装饰器或调用点。
# 返回：None；结果通过本函数中的状态更新、文件写入或调用副作用交付。
def serve_progress_worker(env, task, root, socket, uid):
    from env.tools.server import ToolWorker

    ToolWorker(env, task, root).serve(socket, uid)


# 用途：验证真实本地 RPC 路径与进程内路径使用相同提交合同。
# 输入：tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_same_submission_contract_through_actual_local_rpc(tmp_path):
    import multiprocessing
    import os
    import time
    from pathlib import Path
    from env.tools.server import RemoteEnvironment
    from env.trace import validate_trace

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("requires fork and local Unix socket")
    env, task = fixture_environment()
    task.budgets.window_action_limit = 2
    sock = Path("/tmp") / ("apt-progress-" + digest(str(tmp_path))[7:19] + ".sock")
    process = multiprocessing.get_context("fork").Process(
        target=serve_progress_worker,
        args=(env, task, tmp_path / "worker", sock, os.getuid()),
    )
    process.start()
    agent = None
    try:
        for _ in range(100):
            if sock.exists():
                break
            time.sleep(0.01)
        remote = RemoteEnvironment(sock, task)
        agent = get_agent(
            {},
            env=remote,
            policy=SubmitProgressPolicy(),
            output=tmp_path / "actor",
            builder=ContextBuilder(100000, disable_detector=True),
        )
        agent.reset(task)
        agent.step()
        original = remote.last_result.model_dump()
        action = agent.state.memory.queries[-1]["resolved_action"]
        shown = remote.present_result(original, action, 1)
        assert remote.last_result.model_dump() == original
        assert len(shown["payload"]["records"][0]["observation"]["events"]) == 1
        assert shown["payload"]["records"][0]["page"]["next_page_token"]
        for _ in range(2):
            agent.step()
        assert remote.visible_until == 1_800_000_000_000
        assert len(agent.state.memory.alerts) == 1
        assert agent.state.memory.tasks
        validate_trace(agent.state.recorder.read())
    finally:
        if agent:
            agent.close()
        process.terminate()
        process.join(5)
        sock.unlink(missing_ok=True)


# 用途：验证异常页展示的每条事件都有对应端点实体信息。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_anomaly_page_contains_every_displayed_event_endpoint(runtime):
    from env.tools.executors import anomaly_view

    env, memory = runtime
    act(runtime, "read_audit_events")
    raw = {
        "record_id": "ANOM-synthetic",
        "node_uuids": ["node:3", "node:2", "node:1", "node:0"],
        "edge_ids": ["edge:1", "edge:2", "edge:3"],
    }
    view = anomaly_view(env, raw, 0, 1)
    assert len(view["events"]) == 1
    assert {n["node_uuid"] for n in view["entities"]} == {"node:0", "node:1"}
    assert view["page"]["next_page_token"]


# 用途：验证实际压缩流程保持原轨迹哈希、来源及恢复能力。
# 输入：tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_real_history_compaction_keeps_trace_hashes_and_resume(tmp_path):
    from env.trace import validate_trace

    class Policy(WindowPolicy):
        # 用途：经过真实校验、事务和工具执行完成一次合成动作，并把结果接入记忆。
        # 输入：context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
        # 返回：ModelResponse(decision={'summary': 'Synthetic reads observed writes; no
        # attribution yet.'})；或 super().act(context)。
        def act(self, context):
            if "summary" in context["decision_schema"].get("properties", {}):
                return ModelResponse(
                    decision={
                        "summary": "Synthetic reads observed writes; no attribution yet."
                    }
                )
            return super().act(context)

    env, task = fixture_environment()
    policy = Policy()
    agent = get_agent(
        {},
        env=env,
        policy=policy,
        output=tmp_path,
        builder=ContextBuilder(100000, disable_detector=True),
    )
    try:
        agent.reset(task)
        for _ in range(4):
            agent.step()
        assert not agent.state.memory.notes
        assert agent._summarize_context(agent.state)
        context = agent.builder.build(
            agent.state.observation, agent.state.memory, env.registry
        )
        assert context["body"]["investigation"]["history_summary"]["text"].startswith(
            "Synthetic reads"
        )
        validate_trace(agent.state.recorder.read())
        # 强制走实际超预算分支：最近轨迹压缩后必须被下一次调用使用。
        count = context["serialized_token_count"]
        agent.builder.token_budget = count
        agent.step()
        assert not env.done
        assert "history_summary" in policy.seen[-1]["body"]["investigation"]
        validate_trace(agent.state.recorder.read())
    finally:
        agent.close()


# 用途：验证邻居读取和事件示例数量使用配置而非硬编码。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
#       monkeypatch：pytest 替换依赖的夹具，测试结束自动还原。
#       events_per_read：本测试参数化提供的 events_per_read 场景值，具体取值见对应装饰器或调用点。
#       example_limit：本测试参数化提供的 example_limit 场景值，具体取值见对应装饰器或调用点。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
@pytest.mark.parametrize("events_per_read,example_limit", [(1, 1), (2, 2), (7, 4)])
def test_configured_neighbor_scan_and_examples_are_executed(
    runtime, monkeypatch, events_per_read, example_limit
):
    env, memory = runtime
    act(runtime, "read_audit_events")
    original = env.adapter.edges[0]
    # 同一邻居有五次交互；改变读取批量不能改变完整统计。
    env.adapter.edges = [
        original.model_copy(
            update={"edge_id": f"edge:config:{i}", "event_ns": original.event_ns + i}
        )
        for i in range(5)
    ]
    env.task.tool_execution.neighbor_query_events_per_read = events_per_read
    env.task.tool_execution.neighbor_event_example_limit = example_limit
    query = env.adapter.query
    calls = []

    # 用途：记录实际底层查询参数，核验配置限制确实进入执行。
    # 输入：args：当前函数或工具操作的入参集合。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：query(*args, **kwargs)。
    def observe_query(*args, **kwargs):
        calls.append(args[-1] if len(args) == 8 else kwargs["limit"])
        return query(*args, **kwargs)

    monkeypatch.setattr(env.adapter, "query", observe_query)
    result = act(
        runtime,
        "query_entity_events",
        operation="neighbors",
        node_uuid=original.src_uuid,
    )
    neighbors = result.payload["records"][0]["observation"]["neighbors"]
    assert calls and set(calls) == {events_per_read}
    assert len(neighbors) == 1
    assert sum(neighbors[0]["relations"].values()) == 5
    assert len(neighbors[0]["event_ids"]) == example_limit
    saved = env.task.model_dump()
    assert saved["tool_execution"]["neighbor_query_events_per_read"] == events_per_read
    assert (
        "tool_execution"
        not in ContextBuilder(100000, disable_detector=True).build(
            env.observe(), memory, env.registry
        )["body"]["investigation"]
    )


# 用途：验证检索片段配置实际改变输出并在恢复后保留。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_memory_retrieval_configuration_changes_actual_snippet_and_survives_restore():
    memory = MemoryController(
        "test",
        "THEIA_E3",
        retrieval={
            "bm25_k1": 2.0,
            "bm25_b": 0.1,
            "snippet_before_chars": 0,
            "snippet_after_chars": 6,
        },
    )
    restored = MemoryController("test", "THEIA_E3")
    restored.restore(memory.snapshot())
    assert restored.retrieval == memory.retrieval
    memory = restored
    memory.notes["N1"] = {"text": "prefix needle suffix"}
    result = memory.read_memory({"operation": "search", "query": "needle"})
    assert result["records"][0]["snippet"] == "needle"
    # 配置属于持久状态，而不是只存在于 YAML 中。
    assert memory.snapshot()["retrieval"] == memory.retrieval
    for config in (
        {"bm25_k1": 0},
        {"bm25_k1": float("inf")},
        {"bm25_b": 1.1},
        {"snippet_before_chars": -1},
        {"snippet_after_chars": 0},
        {"unknown": 1},
    ):
        with pytest.raises(ValueError):
            MemoryController("test", "THEIA_E3", retrieval=config)


# 用途：验证底层工具执行限制拒绝非法参数。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_tool_execution_rejects_invalid_parameters():
    from env.schemas import ToolExecution

    for config in (
        {"neighbor_query_events_per_read": 0},
        {"neighbor_query_events_per_read": True},
        {"neighbor_event_example_limit": -1},
        {"unknown": 2},
    ):
        with pytest.raises(ValueError):
            ToolExecution.model_validate(config)


# 用途：验证每窗先取得当前检测结果，之后仍可比较多个检测器。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_new_window_requires_current_detector_then_allows_comparison(runtime):
    env, memory = runtime
    builder = ContextBuilder(100000)
    observation = {**env.observe(), "loop_control": {"window_actions_remaining": 20}}
    context = builder.build(observation, memory, env.registry)
    assert context["available_tool_names"] == ["query_detector"]
    with pytest.raises(ValueError, match="tool_not_available"):
        ActionValidator().resolve(
            {
                "decision_summary": "skip",
                "action": {"tool_name": "read_audit_events", "arguments": {}},
            },
            context,
            env,
            memory,
        )
    with pytest.raises(ValueError, match="current_detector_query_required"):
        ActionValidator().resolve(
            {
                "decision_summary": "old scope",
                "action": {
                    "tool_name": "query_detector",
                    "arguments": {
                        "detector_id": "velox",
                        "time": {
                            "start": "1970-01-01T00:00:01Z",
                            "end": "1970-01-01T00:00:02Z",
                        },
                    },
                },
            },
            context,
            env,
            memory,
        )
    act(runtime, "query_detector", detector_id="velox")
    context = builder.build(
        {**env.observe(), "loop_control": observation["loop_control"]},
        memory,
        env.registry,
    )
    assert {"query_detector", "read_audit_events", "manage_case"} <= set(
        context["available_tool_names"]
    )
    act(runtime, "query_detector", detector_id="velox")
    context = builder.build(
        {**env.observe(), "loop_control": observation["loop_control"]},
        memory,
        env.registry,
    )
    assert len(context["body"]["investigation"]["detector_queries"]) == 2
    act(runtime, "advance_time")
    env.open_next_window()
    context = builder.build(
        {**env.observe(), "loop_control": observation["loop_control"]},
        memory,
        env.registry,
    )
    assert context["available_tool_names"] == ["query_detector"]


# 用途：验证事件续页跨窗和恢复后仍使用首次查询边界。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
#       tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_event_page_survives_window_advance_and_environment_restore(runtime, tmp_path):
    env, memory = runtime
    task = env.task
    env.close()
    env.configure_storage(tmp_path / "detector")
    task.tool_limits["read_audit_events"]["audit_events_per_page"] = 1
    env.reset(task)
    first = act(runtime, "read_audit_events")
    token = first.page["next_page_token"]
    original_end = env.visible_until
    act(runtime, "advance_time")
    env.open_next_window()
    saved = env.snapshot()
    env.restore(saved)
    second = act(runtime, "read_audit_events", page_token=token)
    card = second.payload["records"][0]
    assert card["edge_ids"] == ["edge:2"]
    assert card["visible_until_exclusive"] == original_end < env.visible_until
    assert second.page["next_page_token"]
    third = act(runtime, "read_audit_events", page_token=second.page["next_page_token"])
    assert third.payload["records"][0]["edge_ids"] == ["edge:3"]


# 用途：验证记忆续页在记录更新和恢复后保持原查询版本。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_memory_page_keeps_query_version_after_update_and_restore(runtime):
    env, memory = runtime
    ref = opened(runtime)
    for text in ("first finding", "second finding"):
        act(
            runtime,
            "update_investigation",
            operation="note",
            notes=[
                {
                    "kind": "hypothesis",
                    "judgment": "unknown",
                    "status": "open",
                    "text": text,
                    "sources": [{"record_id": ref}],
                }
            ],
        )
    first = memory.read_memory({"operation": "case", "case_id": memory.focus}, size=1)
    token = first["next_page_token"]
    expected = memory.read_memory({"page_token": token}, size=1)
    note_id = next(iter(memory.notes))
    act(
        runtime,
        "update_investigation",
        operation="note",
        notes=[{"note_id": note_id, "text": "later version"}],
    )
    clone = MemoryController(memory.run_id, memory.partition)
    clone.restore(memory.snapshot())
    assert clone.read_memory({"page_token": token}, size=1) == expected


# 用途：验证历史和压缩消融开关改变实际模型输入及压缩行为。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_history_and_compaction_switches_change_actual_context(runtime):
    env, memory = runtime
    act(runtime, "read_audit_events")
    regular = ContextBuilder(100000, disable_detector=True).build(
        env.observe(), memory, env.registry
    )
    disabled = ContextBuilder(
        100000, disable_detector=True, disable_history=True
    ).build(env.observe(), memory, env.registry)
    assert regular["body"]["investigation"]["history"]
    assert disabled["body"]["investigation"]["history"] == []
    assert (
        disabled["body"]["investigation"]["records"]
        == regular["body"]["investigation"]["records"]
    )
    from apt_agent.context import deduplicate_records

    event = {"event_id": "edge:1", "relation": "EVENT_WRITE"}
    shown = deduplicate_records({"latest": event, "history": [event]})
    assert shown["latest"] == event
    assert "relation" not in shown["history"][0]


# 用途：验证空摘要仍受预算控制，正式记忆变化会刷新摘要依赖。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
#       tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_compaction_empty_summary_remains_valid_after_memory_changes(runtime, tmp_path):
    from apt_agent.agent import APTDetectionAgent

    env, memory = runtime
    ref = opened(runtime)
    act(
        runtime,
        "update_investigation",
        operation="note",
        notes=[
            {
                "kind": "finding",
                "text": "Observed write",
                "sources": [{"record_id": ref}],
            }
        ],
    )
    builder = ContextBuilder(100000, disable_detector=True)
    builder.build(env.observe(), memory, env.registry)
    calls = []

    # 用途：生成合成历史摘要并捕获压缩输入，用于核验预算和记忆依赖刷新。
    # 输入：context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
    # 返回：ModelResponse(decision={'summary': ''})。
    def summarize(context):
        calls.append(context)
        return ModelResponse(decision={"summary": ""})

    agent = object.__new__(APTDetectionAgent)
    agent.env, agent.output, agent.builder = env, tmp_path, builder
    agent.policy = SimpleNamespace(act=summarize)
    run = SimpleNamespace(
        memory=memory, recorder=SimpleNamespace(append=lambda *args: None)
    )
    assert agent._summarize_context(run)
    assert calls[0]["max_output_tokens"] == builder.compaction_max_output_tokens
    assert "retained_context" in json.loads(calls[0]["messages"][1]["content"])
    assert (
        "history_summary"
        not in builder.build(env.observe(), memory, env.registry)["body"][
            "investigation"
        ]
    )
    act(
        runtime,
        "update_investigation",
        operation="note",
        notes=[{"note_id": next(iter(memory.notes)), "text": "Changed explanation"}],
    )
    previous_calls = len(calls)
    builder.build(env.observe(), memory, env.registry)
    assert len(calls) == previous_calls
    before = len(calls)
    builder.disable_compaction = True
    assert not agent._summarize_context(run)
    assert len(calls) == before


# 用途：验证检索结果只复用上下文中的同版本笔记。
# 输入：runtime：本文件 fixture 提供的合成环境与调查记忆。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_search_hit_reuses_same_version_context_note(runtime):
    env, memory = runtime
    ref = opened(runtime)
    act(
        runtime,
        "update_investigation",
        operation="note",
        notes=[
            {
                "kind": "finding",
                "text": "Specific observed write",
                "sources": [{"record_id": ref}],
            }
        ],
    )
    act(runtime, "read_memory", operation="search", query="Specific observed write")
    context = ContextBuilder(100000, disable_detector=True).build(
        env.observe(), memory, env.registry
    )
    shown = json.loads(context["messages"][1]["content"])["context"]
    hits = shown["investigation"]["records"]
    assert hits and "snippet" not in hits[0] and hits[0]["record_id"] in memory.notes
    assert "content_ref" not in json.dumps(shown)
    assert "content_hash" not in json.dumps(shown)


# 用途：验证无离线评分的资源可进入在线窗口并返回异常卡，且不能回放或评价不存在的评分。
# 输入：tmp_path 保存合成权重；monkeypatch 替代昂贵推理，真实执行资源校验、窗口发布与查询。
# 返回：None；资源变更、预计算模式误用或查询仍依赖 score_hash 时测试失败。
def test_runtime_resources_support_window_queries_without_offline_scores(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    from storage import file_hash
    from detectors.artifacts import verify_prepared_artifact, verify_score_artifact
    from detectors.service import FrozenDetectorRegistry
    from preprocessing.datasets import Visibility
    import detectors.service as service

    env, task = fixture_environment()
    rows = env.detectors.artifacts["velox"]["rows"]
    weights = tmp_path / "weights.pt"
    weights.write_bytes(b"synthetic-weights")
    artifact = {
        "artifact_kind": "runtime_resources",
        "partition": "fixture",
        "fit_split": "train",
        "calibration_split": "validation",
        "threshold": 0.5,
        "runtime_backend": {"kind": "synthetic"},
        "resource_files": [{"path": str(weights), "hash": file_hash(weights)}],
    }
    assert "row_count" not in verify_prepared_artifact(artifact)
    with pytest.raises(ValueError, match="offline scores unavailable"):
        verify_score_artifact(artifact)
    with pytest.raises(ValueError, match="window inference"):
        FrozenDetectorRegistry("fixture", {"velox": artifact})
    backend = SimpleNamespace(reset=lambda: None)
    calls = []

    def infer(actual, detector, start, end, edges):
        calls.append((actual, detector, start, end))
        return rows, {"detector_id": detector, "edge_count": len(edges)}

    monkeypatch.setattr(service, "measure_window", infer)
    manager = FrozenDetectorRegistry(
        "fixture",
        {"velox": artifact},
        profile="cold_integrated",
        backends={"velox": backend},
    )
    manager.advance_window(0, 900_000_000_000, [])
    cards = manager.query(
        "velox", 0, 900_000_000_000, Visibility(900_000_000_000), "call"
    )
    assert len(calls) == 1 and len(cards) == len(rows)
    assert all(card.artifact_hash == digest(artifact) for card in cards)
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="resource changed"):
        verify_prepared_artifact(artifact)


# 用途：验证同层异常、证据和通用记录进入实际模型消息时均保留，输入原文不变。
# 输入：reverse 控制容器顺序；返回：None，任一记录被覆盖或身份改变时失败。
@pytest.mark.parametrize("reverse", [False, True])
def test_model_message_preserves_all_record_containers(reverse):
    import copy
    from apt_agent.context import JSONFormatter

    entries = [
        {"record_id": "A1", "kind": "anomaly", "raw_score": 8.2},
        {"record_id": "E1", "kind": "evidence", "observation": {"text": "write"}},
        {"record_id": "E2", "kind": "evidence", "observation": {"text": "read"}},
        {"record_id": "N1", "kind": "note", "text": "finding"},
    ]
    if reverse:
        entries.reverse()
    original = {"result": {"records": entries}}
    saved = copy.deepcopy(original)
    messages = JSONFormatter().format(original, [], "test")
    records = json.loads(messages[1]["content"])["context"]["result"]["records"]
    expected = ["A1", "E1", "E2", "N1"]
    assert [row["record_id"] for row in records] == (
        expected[::-1] if reverse else expected
    )
    assert {row["record_id"]: row["kind"] for row in records} == {
        "A1": "anomaly",
        "E1": "evidence",
        "E2": "evidence",
        "N1": "note",
    }
    assert original == saved


# 用途：验证记忆检索不按内部字段匹配，也不在模型片段中泄露内部字段；原记录仍保留。
# 输入：无外部数据，使用合成证据；返回：None，过滤或版本身份错误时失败。
def test_memory_search_uses_public_record_content():
    import copy
    from apt_agent.context import JSONFormatter
    from storage import digest

    memory = MemoryController(
        "audit-search", "THEIA_E3", retrieval={"snippet_after_chars": 10000}
    )
    card = {
        "record_id": "E1",
        "query_id": "internalquerysentinel",
        "raw_refs": ["internalrawsentinel"],
        "observation": {
            "description": "observed write",
            "produced_by_call_id": "internalcallsentinel",
        },
    }
    memory.evidence["E1"] = copy.deepcopy(card)
    for query in (
        "internalquerysentinel",
        "internalrawsentinel",
        "internalcallsentinel",
    ):
        assert (
            memory.read_memory({"operation": "search", "query": query})["records"] == []
        )
    result = memory.read_memory({"operation": "search", "query": "E1"})
    assert len(result["records"]) == 1
    assert result["records"][0]["content_hash"] == digest(card)
    shown = json.loads(JSONFormatter().format(result, [], "test")[1]["content"])[
        "context"
    ]
    snippet = shown["records"][0]["snippet"]
    assert "observed write" in snippet
    for internal in (
        "query_id",
        "raw_refs",
        "produced_by_call_id",
        "sentinel",
    ):
        assert internal not in snippet
    assert memory.evidence["E1"] == card
