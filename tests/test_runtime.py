# 回归测试：调查环境、统一执行循环与远程工具进程。
from pathlib import Path
import pytest
from env.schemas import Node, Edge, EpisodeTask, Budgets, ToolCall
from tests.fixtures import FixtureDatasetAdapter
from env.environment import APTStreamEnv
from detectors.service import FrozenDetectorRegistry
from apt_agent.memory import MemoryController
from env.schemas import DecisionEnvelope
from apt_agent.loop import AgentRunner
from apt_agent.context import ContextBuilder
from storage import digest


# 构建包含原始事件、空评分和可调整预算的调查环境。
def environment(budgets=None):
    nodes = [
        Node(node_uuid="node:" + n, node_type="subject", attributes={"path": n})
        for n in "abcd"
    ]
    edges = [
        Edge(
            edge_id="edge:" + str(i),
            src_uuid="node:a",
            dst_uuid="node:" + n,
            relation="write",
            event_ns=t,
            source_row_key=str(i),
        )
        for i, (n, t) in enumerate(
            [("b", 5), ("c", 5), ("d", 5), ("b", 900_000_000_000)]
        )
    ]
    task = EpisodeTask(
        run_id="r1",
        partition="CADETS_E3",
        host="h",
        split_role="agent_train",
        start_ns=0,
        end_ns=1_800_000_000_000,
        resource_hashes={},
        budgets=budgets or Budgets(),
    )
    env = APTStreamEnv(
        FixtureDatasetAdapter(task.partition, nodes, edges),
        FrozenDetectorRegistry(
            task.partition,
            {
                "velox_edge_semantic": {
                    "partition": task.partition,
                    "rows": [],
                    "score_hash": digest([]),
                    "threshold": 1,
                }
            },
        ),
    )
    env.reset(task)
    return env, task


# 登记一次调用并执行指定测试工具。
def call(env, name, args):
    env.invocation()
    return env.step(ToolCall(tool_name=name, arguments=args))


# 验证事件检索遵守当前可见时间前缀。
def test_hot_timestamp_prefix():
    env, task = environment()
    call(
        env,
        "sample_background",
        {"time_range": {"start": 0, "end": 6}, "sample_size": 100},
    )
    card = next(iter(env.evidence.values()))
    assert card.edge_ids == ["edge:0", "edge:1", "edge:2"]
    assert "node:d" in env.observed_nodes
    call(env, "advance_time", {})
    call(
        env,
        "sample_background",
        {"time_range": {"start": 0, "end": 900_000_000_000}, "sample_size": 100},
    )
    assert "node:d" in env.observed_nodes


# 验证未来时间查询被拒绝且计入无效调用成本。
def test_future_invalid_cost():
    env, _ = environment()
    out = call(
        env,
        "sample_background",
        {"time_range": {"start": 0, "end": 900_000_000_001}, "sample_size": 100},
    )
    assert out["last_result"]["status"] == "invalid"
    assert env.calls == 1 and env.decisions == 1 and not env.observed_nodes


# 验证证据超预算在向策略暴露数据之前处理。
def test_evidence_budget_before_exposure():
    env, _ = environment(budgets=Budgets(max_unique_nodes_retrieved=1))
    out = call(
        env,
        "sample_background",
        {"time_range": {"start": 0, "end": 6}, "sample_size": 100},
    )
    assert out["done"] and out["last_result"]["status"] == "budget_exceeded"
    assert not env.observed_nodes and not env.evidence


# 验证记忆事务原子性与同轮证据引用限制有效。
def test_memory_atomic_and_same_round_evidence():
    env, _ = environment()
    call(
        env,
        "sample_background",
        {"time_range": {"start": 0, "end": 6}, "sample_size": 100},
    )
    memory = MemoryController("r1", "CADETS_E3")
    memory.ingest(env)
    ref = next(iter(memory.evidence))
    before = memory.snapshot()
    d = DecisionEnvelope.model_validate(
        {
            "decision_id": "d",
            "decision_summary": "x",
            "focus_case_id": "c",
            "memory_ops": [
                {
                    "op": "open_case",
                    "arguments": {
                        "case_id": "c",
                        "seed_entities": ["node:a"],
                        "question": "why",
                    },
                    "evidence_refs": [ref],
                },
                {"op": "defer_case", "arguments": {"case_id": "c", "reason": "wait"}},
            ],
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
    with pytest.raises(ValueError):
        memory.transaction(d.memory_ops, env, {ref}, "d")
    assert memory.snapshot() == before


# 验证环境快照恢复前后的状态和回放行为一致。
def test_snapshot_equivalence():
    env, task = environment()
    call(
        env,
        "sample_background",
        {"time_range": {"start": 0, "end": 6}, "sample_size": 100},
    )
    state = env.snapshot()
    other, _ = environment()
    other.restore(state)
    assert other.snapshot() == state
    call(env, "advance_time", {})
    call(other, "advance_time", {})
    assert env.replay.snapshot() == other.replay.snapshot()


# 依次检查目录、检索事件并推进时间的合成策略。
class WaitPolicy:
    policy_hash = "fixture-policy"

    # 初始化 WaitPolicy 的依赖与内部状态。
    def __init__(self):
        self.n = 0

    # 根据调用次数生成对应工具决策。
    def act(self, context, tools):
        self.n += 1
        if self.n == 1:
            name, args = "describe_detector", {"template_id": "velox_edge_semantic"}
        elif self.n == 2:
            name, args = "sample_background", {
                "time_range": {"start": 0, "end": context["visible_until_exclusive"]},
                "sample_size": 100,
            }
        else:
            name, args = "advance_time", {}
        return {
            "decision_id": "d" + str(self.n),
            "decision_summary": "No pending case",
            "memory_ops": [],
            "next_action": {
                "tool_name": name,
                "arguments": args,
                "workflow_phase": (
                    "bootstrap"
                    if name == "describe_detector"
                    else "wait" if name == "advance_time" else "monitor"
                ),
                "target_level": "window",
                "temporal_scope": "current_window",
                "knowledge_level": "none",
            },
        }


# 验证完整调查循环生成有效有序轨迹。
def test_complete_loop_and_trace(tmp_path):
    env, task = environment()
    result = AgentRunner(
        env, WaitPolicy(), tmp_path, ContextBuilder(token_budget=100000)
    ).run(task)
    assert result["environment"]["counters"]["done"]
    assert result["environment"]["counters"]["reason"] == "stream_exhausted"
    assert result["alerts"] == []
    from env.trace import validate_trace

    assert validate_trace(result["spans"])
    assert (tmp_path / "checkpoint.json").exists()


# 验证IPC 调度限制任务身份并隐藏私有状态。
def test_ipc_dispatch_restricts_tasks_and_private_state(tmp_path):
    from env.tool_server import ToolWorker

    env, task = environment()
    next_task = task.model_copy(update={"run_id": "r2", "seed": 1})
    worker = ToolWorker(env, task, tmp_path, [task, next_task])
    result = worker.dispatch("reset", {"task": next_task.model_dump()})
    assert result["state"]["observation"]["run_id"] == "r2"
    assert "detector_runtime" not in result["state"]
    assert not result["state"]["anomalies"]
    with pytest.raises(ValueError):
        worker.dispatch(
            "reset",
            {"task": task.model_copy(update={"run_id": "invented"}).model_dump()},
        )
    with pytest.raises(ValueError):
        worker.dispatch("shell", {"cmd": "anything"})
    state = worker.dispatch("snapshot", {})["result"]
    assert "worker_state_ref" in state and "replay" not in state


# 验证真实本地 Unix 工具进程支持同一调查循环。
def test_unix_remote_worker_same_loop(tmp_path):
    import multiprocessing, os, time
    from env.tool_server import ToolWorker, RemoteEnvironment

    env, task = environment()
    worker = ToolWorker(env, task, tmp_path / "private")
    # Short portable path: pytest's nested directory can exceed AF_UNIX limits.
    sock = Path("/tmp") / ("apt-test-" + digest(str(tmp_path))[7:19] + ".sock")
    process = multiprocessing.get_context("fork").Process(
        target=worker.serve, args=(sock, os.getuid())
    )
    process.start()
    try:
        for _ in range(100):
            if sock.exists():
                break
            time.sleep(0.01)
        remote = RemoteEnvironment(sock, task)
        for _ in range(task.background_interval_decisions):
            remote.invocation()
        with pytest.raises(ValueError, match="background_monitoring_due"):
            remote.validate(
                ToolCall(
                    tool_name="describe_detector",
                    arguments={"template_id": "velox_edge_semantic"},
                )
            )
        run = AgentRunner(
            remote, WaitPolicy(), tmp_path / "run", ContextBuilder(token_budget=100000)
        ).run(task)
        assert run["environment"]["counters"]["reason"] == "stream_exhausted"
        assert "worker_state_ref" in run["environment"]
        assert "replay" not in run["environment"]
    finally:
        process.terminate()
        process.join(5)
        sock.unlink(missing_ok=True)


# 验证新窗口重复查询异常保留原始生产者。
def test_anomaly_requery_new_window_preserves_producer():
    env, task = environment()
    row = {
        "event_ns": 5,
        "available_ns": 5,
        "node_uuids": ["node:a"],
        "edge_ids": ["edge:0"],
        "required_edge_ids": ["edge:0"],
        "score": 2.0,
        "percentile": 1.0,
    }
    env.detectors.artifacts["velox_edge_semantic"].update(
        rows=[row], score_hash=digest([row])
    )
    env.reset(task)
    call(
        env,
        "query_detector",
        {
            "detector_id": "velox_edge_semantic",
            "target_scope": task.partition,
            "time_range": {"start": 0, "end": 6},
            "top_k": 10,
        },
    )
    original = next(iter(env.anomalies.values())).model_dump()
    call(env, "advance_time", {})
    call(
        env,
        "query_detector",
        {
            "detector_id": "velox_edge_semantic",
            "target_scope": task.partition,
            "time_range": {"start": 0, "end": 900_000_000_000},
            "top_k": 10,
        },
    )
    assert len(env.anomalies) == 1
    assert next(iter(env.anomalies.values())).model_dump() == original


# 验证经过验证的检查点可用于真实续跑。
def test_verified_checkpoint_continuation(tmp_path):
    from env.trace import export_checkpoint, load_checkpoint
    from learning.trajectory_generation.generate import continuation
    from env.trace import validate_trace
    import json

    env, task = environment()
    AgentRunner(
        env, WaitPolicy(), tmp_path / "source", ContextBuilder(token_budget=100000)
    ).run(task)
    checkpoints = [
        json.loads(line)
        for line in (tmp_path / "source" / "checkpoint_index.jsonl")
        .read_text()
        .splitlines()
    ]
    bundle_path = tmp_path / "warm.json"
    export_checkpoint(tmp_path / "source", checkpoints[1]["state_hash"], bundle_path)
    bundle = load_checkpoint(bundle_path)
    specification = continuation(bundle_path, "calendar_monitor", run_id="continued")
    warm_task = EpisodeTask.model_validate(specification["task"])
    fresh, _ = environment()
    policy = WaitPolicy()
    policy.n = 2
    run = AgentRunner(
        fresh, policy, tmp_path / "continued", ContextBuilder(token_budget=100000)
    ).run(warm_task, source_checkpoint=bundle_path)
    assert run["spans"][0]["kind"] == "initial_state"
    assert run["spans"][0]["payload"]["initial_policy_decisions"] == 2
    assert run["environment"]["counters"]["reason"] == "stream_exhausted"
    assert validate_trace(run["spans"])
    from evaluation.system_metrics import read_completed_run, training_signals

    completed = read_completed_run(tmp_path / "continued")
    signals = training_signals(completed, {}, [])
    assert signals["potentials"] == [1] * (len(completed["decisions"]) + 1)
    assert signals["deltas"] == [0] * len(completed["decisions"])
    bundle["state"]["memory"]["version"] += 1
    bundle_path.write_text(json.dumps(bundle))
    with pytest.raises(ValueError):
        load_checkpoint(bundle_path)


# 验证公开候选注册表已冻结且不含标签。
def test_public_candidate_registry_is_frozen_and_gt_free(tmp_path):
    from config import CORE, CANDIDATE_METADATA
    from detectors.service import load_public_registry
    from storage import atomic_json
    import copy

    templates = copy.deepcopy({**CORE, **CANDIDATE_METADATA})
    path = tmp_path / "registry.json"
    atomic_json(
        path,
        {
            "schema_version": 1,
            "templates": templates,
            "registry_hash": digest(templates),
        },
    )
    assert load_public_registry(path, digest(templates)) == templates
    manager = FrozenDetectorRegistry(
        "CADETS_E3",
        {
            "ocrapt_local_subgraph": {
                "partition": "CADETS_E3",
                "rows": [],
                "score_hash": digest([]),
                "threshold": 1,
            }
        },
        templates,
    )
    assert manager.catalog()
    with pytest.raises(ValueError):
        load_public_registry(path, "sha256:wrong")
    templates["ocrapt_local_subgraph"]["campaign_hits"] = ["hidden"]
    atomic_json(
        path,
        {
            "schema_version": 1,
            "templates": templates,
            "registry_hash": digest(templates),
        },
    )
    with pytest.raises(ValueError):
        load_public_registry(path, digest(templates))


# 验证工具进程热启动能解析私有快照。
def test_worker_warm_start_resolves_private_snapshot(tmp_path):
    from env.tool_server import ToolWorker

    env, task = environment()
    worker = ToolWorker(env, task, tmp_path)
    call(env, "list_detector_capabilities", {})
    public = worker.dispatch("snapshot", {})["result"]
    warm = task.model_copy(
        update={
            "run_id": "warm",
            "source_checkpoint_hash": "sha256:" + 64 * "a",
            "initial_environment_ref": public["worker_state_ref"],
            "initial_memory_hash": "sha256:" + 64 * "b",
            "initial_visible_until_exclusive": env.replay.visible.event_ns,
        }
    )
    restored, _ = environment()
    next_worker = ToolWorker(restored, task, tmp_path, [task, warm])
    result = next_worker.dispatch(
        "warm_start", {"task": warm.model_dump(), "state": public}
    )
    assert restored.task.run_id == "warm" and restored.decisions == 1
    assert result["state"]["observation"]["run_id"] == "warm"
    assert "replay" not in result["state"]


# 验证窗口完整释放且检测器快照保持私有。
def test_complete_windows_and_private_detector_checkpoint():
    env, task = environment()
    assert len(env.replay.batch) == 3
    assert "batch" not in env.observe()["window"]
    assert not env.observed_edges and not env.anomalies
    before = env.detectors.snapshot()
    call(
        env,
        "query_detector",
        {
            "detector_id": "velox_edge_semantic",
            "target_scope": task.partition,
            "time_range": {"start": 0, "end": task.interval_ns},
            "top_k": 10,
        },
    )
    assert env.last_result.status == "ok"
    assert env.detectors.snapshot() == before
    call(env, "advance_time", {})
    assert len(env.replay.batch) == 1
    state = env.snapshot()
    other, _ = environment()
    other.restore(state)
    assert other.detectors.snapshot() == env.detectors.snapshot()
    assert len(state["detector_window_timings"]) == 2


# 验证多次决策复用完整大块状态，恢复后行为与旧格式相同。
def test_worker_snapshots_share_components_and_restore_legacy(tmp_path):
    from env.tool_server import ToolWorker
    from storage import atomic_json

    env, task = environment()
    worker = ToolWorker(env, task, tmp_path)
    original = env.snapshot()
    first = worker.dispatch("snapshot", {})["result"]
    assert first["worker_state_ref"] == digest(original)
    components = set((tmp_path / "components").iterdir())
    worker.dispatch("invocation", {})
    second = worker.dispatch("snapshot", {})["result"]
    assert first["worker_state_ref"] != second["worker_state_ref"]
    assert set((tmp_path / "components").iterdir()) == components
    worker.dispatch("restore", {"state": first})
    assert env.snapshot() == original
    # 已落盘的原格式无需迁移即可继续恢复。
    atomic_json(tmp_path / (first["worker_state_ref"][7:] + ".json"), original)
    worker.dispatch("restore", {"state": first})
    assert env.snapshot() == original
    # 共享内容被修改时拒绝恢复，不静默接受不完整的检查点。
    component = next(iter(components))
    import gzip

    with gzip.open(component, "wt") as stream:
        stream.write("{}")
    with pytest.raises(ValueError, match="component corrupt"):
        worker.dispatch("restore", {"state": second})
