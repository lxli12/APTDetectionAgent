# 回归测试：双教师批处理、冷推理测量与评分存储。
from copy import deepcopy
import json
from pathlib import Path
import pytest
import yaml
from storage import atomic_json, digest
from env.schemas import EpisodeTask, Edge
from learning.trajectory_generation.generate import (
    plan_batch,
    execute_batch,
    family_for,
)
from learning.trajectory_generation.filter import version_inventory

W = 900_000_000_000


# 构造带隔离工具进程地址的最小训练任务。
def episode():
    return {
        "task": EpisodeTask(
            run_id="seed",
            partition="CLEARSCOPE_E3",
            host="host",
            split_role="agent_train",
            start_ns=0,
            end_ns=W,
            resource_hashes={"detector_registry": "sha256:fixed"},
        ).model_dump(),
        "environment": {"worker_socket": "/tmp/test-tool.sock", "worker_uid": 123},
    }


# 读取仓库固定的官方双教师协议配置。
def protocol():
    return yaml.safe_load(Path("configs/learning/teacher.yaml").read_text())


# 验证双教师配对确定、彼此独立且属于相同任务族。
def test_batch_pairs_are_deterministic_independent_and_same_family(tmp_path):
    p = plan_batch(protocol(), [episode()], tmp_path)
    assert p == plan_batch(protocol(), [episode()], tmp_path)
    a, b = p["jobs"]
    assert a["run_id"] != b["run_id"] and a["root"] != b["root"]
    assert a["config"]["task_family_id"] == b["config"]["task_family_id"]
    assert a["config"]["task"]["budgets"] == b["config"]["task"]["budgets"]
    e = episode()
    e["task"]["seed"] = 42
    e["task"]["run_id"] = "other"
    e["task"]["budgets"]["max_policy_decisions"] = 100
    assert family_for(e) == family_for(episode())
    assert len(p["worker_tasks"]["/tmp/test-tool.sock"]) == 2
    with pytest.raises(ValueError, match="duplicate"):
        plan_batch(protocol(), [episode(), episode()], tmp_path)
    e["task_family_id"] = "fabricated"
    with pytest.raises(ValueError, match="family"):
        plan_batch(protocol(), [e], tmp_path)
    e = episode()
    e["environment"] = {"database": {"dsn_env": "DB"}}
    with pytest.raises(ValueError, match="isolated"):
        plan_batch(protocol(), [e], tmp_path)


# 验证批次恢复重新检查任务并保留失败记录。
def test_batch_resume_rechecks_jobs_and_preserves_failure(tmp_path, monkeypatch):
    import learning.trajectory_generation.generate as module

    plan = plan_batch(protocol(), [episode()], tmp_path)
    calls = []
    fail = [True]

    # 模拟教师尝试成功或连接失败并记录恢复参数。
    def run(config, root, resume=False):
        calls.append((config["teacher"], resume))
        if config["teacher"] == "deepseek4pro" and fail[0]:
            raise ConnectionError("do not copy potentially sensitive exception details")
        root.mkdir(exist_ok=True)
        result = {"programmatic_quality": {"accepted": True}, "version_inventory": {}}
        atomic_json(root / "candidate.json", result)
        return result

    monkeypatch.setattr(module, "run_attempt", run)
    report = execute_batch(plan, tmp_path)
    assert not report["complete"] and [j["status"] for j in report["jobs"]] == [
        "failed",
        "completed",
    ]
    assert "sensitive" not in (tmp_path / "batch-progress.json").read_text()
    fail[0] = False
    report = execute_batch(plan, tmp_path, resume=True)
    assert report["complete"] and not report["accepted_corpus"]
    assert len(calls) == 4  # completed outputs must be rechecked, not silently skipped
    changed = deepcopy(plan)
    changed["protocol_hash"] = "other"
    with pytest.raises(ValueError, match="checksum"):
        execute_batch(changed, tmp_path, resume=True)
    with pytest.raises(ValueError, match="resume"):
        execute_batch(plan, tmp_path)


# 验证版本清单保留指纹变化和缺失记录。
def test_version_inventory_keeps_changed_fingerprints_and_missing_records():
    # 构造带模型指纹和观测时间的调用跨度。
    def span(date, fp):
        return {
            "kind": "llm",
            "payload": {
                "provider_metadata": {
                    "observed_at_utc": date,
                    "system_fingerprint": fp,
                    "reported_model": "same-alias",
                    "request_hash": "a",
                    "raw_response_hash": "b",
                },
                "usage": {"input_tokens": 10},
            },
        }

    result = version_inventory(
        [
            span("2026-09-23T00:00:00+00:00", "a"),
            span("2026-09-23T01:00:00+00:00", "b"),
            {"kind": "llm", "payload": {}},
        ]
    )
    assert len(result["identities"]) == 2 and result["missing_provenance"] == 1
    assert result["usage"]["input_tokens"] == 20


# 验证冷推理测量覆盖空窗口并拒绝变化的缓存。
def test_cold_measurement_checks_empty_windows_and_rejects_changed_cache(
    tmp_path, monkeypatch
):
    from evaluation.system_metrics import collect
    from detectors.service import FrozenDetectorRegistry
    from config import STATISTICAL_METADATA
    from detectors.service import FrozenStatisticalBackend, measure_window
    from detectors.inference import StatisticalProfile
    from tests.fixtures import FixtureDatasetAdapter

    edge = Edge(
        edge_id="edge:1",
        src_uuid="node:1",
        dst_uuid="node:2",
        relation="write",
        event_ns=1,
        source_row_key="1",
    )
    profile = StatisticalProfile("fixture", W).fit([edge])
    backend = FrozenStatisticalBackend(profile, [0.5, 1.0], 1.0)
    rows, _ = measure_window(backend, "statistical_profile", 0, W, [edge])

    # 构造冷推理测试注册表，并可注入损坏缓存。
    def manager(corrupt=False):
        cached = deepcopy(rows)
        if corrupt:
            cached[0]["node_uuids"] = ["node:wrong"]
        artifact = {
            "partition": "fixture",
            "rows": cached,
            "score_hash": digest(cached),
            "threshold": 1.0,
        }
        return FrozenDetectorRegistry(
            "fixture",
            {"statistical_profile": artifact},
            {"statistical_profile": STATISTICAL_METADATA},
            profile="cold_integrated",
            qualification_mode=True,
            backends={"statistical_profile": backend},
        )

    dataset = FixtureDatasetAdapter("fixture", [], [edge])
    result = collect(
        manager(), dataset, [[0, W], [W, 2 * W]], tmp_path / "good", page_size=1
    )
    assert (
        result["complete"] and result["equivalence_passed"] and not result["admitted"]
    )
    report = json.loads((tmp_path / "good/timing-evidence.json").read_text())
    assert (
        len(report["windows"]) == 2
        and report["windows"][1]["detectors"][0]["edge_count"] == 0
    )
    result = collect(manager(True), dataset, [[0, W]], tmp_path / "bad")
    assert not result["equivalence_passed"] and not result["admitted"]
    with pytest.raises(ValueError, match="cold/cache mismatch"):
        collect(
            manager(True),
            dataset,
            [[0, W], [W, 2 * W]],
            tmp_path / "stop",
            stop_on_mismatch=True,
        )
    mismatch = json.loads((tmp_path / "stop/first-identity-mismatch.json").read_text())
    assert mismatch["detectors"]["statistical_profile"]["cached"][0]["node_uuids"] == [
        "node:wrong"
    ]
    failure = json.loads((tmp_path / "stop/failure.json").read_text())
    assert failure["completed_windows"] == 1 and not failure["complete"]

    # A preceding numeric failure must not suppress later identity evidence.
    import evaluation.system_metrics as measure

    original = measure.comparison_summary
    sequence = iter(["numeric_equal", "identity_equal"])

    # 依次使不同数值比较条件失败。
    def fail_in_sequence(*args, **kwargs):
        result = original(*args, **kwargs)
        result[next(sequence)] = False
        result["passed"] = False
        return result

    monkeypatch.setattr(measure, "comparison_summary", fail_in_sequence)
    collect(manager(), dataset, [[0, W], [W, 2 * W]], tmp_path / "classes")
    numeric = json.loads((tmp_path / "classes/first-numeric-mismatch.json").read_text())
    identity = json.loads(
        (tmp_path / "classes/first-identity-mismatch.json").read_text()
    )
    assert numeric["window_start_ns"] == 0
    assert identity["window_start_ns"] == W


# 验证逐窗口拟合匹配原统计并清理临时文件。
def test_windowwise_exact_fit_matches_original_and_cleans_scratch(tmp_path):
    from detectors.inference import StatisticalProfile

    edges = [
        Edge(
            edge_id=f"edge:{i}",
            src_uuid="node:a" if i % 2 else "node:b",
            dst_uuid=f"node:{i%3}",
            relation="write" if i % 3 else "read",
            event_ns=i * W // 2,
            source_row_key=str(i),
        )
        for i in range(8)
    ]
    expected = StatisticalProfile("fixture", W)
    expected.fit(edges)
    actual = StatisticalProfile("fixture", W)
    actual.fit_windows(
        [
            (s, s + W, [e for e in edges if s <= e.event_ns < s + W])
            for s in range(0, 4 * W, W)
        ],
        tmp_path / "samples",
    )
    assert expected.profile == actual.profile
    assert expected.feature_distributions == actual.feature_distributions
    assert not (tmp_path / "samples").exists()


# 验证候选评分遵守原生窗口与可用时间边界。
def test_candidate_window_boundaries_and_score_availability():
    from tests.audit.test_feature_views import tiny_view
    from preprocessing.features import validate_view, view_manifest
    from detectors.training import (
        ReconstructionTrainer as ExternalDetectorAdapter,
    )

    view = tiny_view()
    view["split"] = "test"
    view["edges"][0]["event_ns"] = view["start_ns"]
    validate_view(view)
    manifest = view_manifest(view, ["node:p"], "sha256:extractor")
    candidate = object.__new__(ExternalDetectorAdapter)
    candidate.partition = "CADETS_E3"
    candidate.template = "ocrapt_local_subgraph"
    candidate.threshold = 1.0
    candidate.seed = 11
    candidate.benign_scores = [0.2, 1.0]
    candidate.score = lambda features, metadata: [0.5]
    row = candidate.score_stream(None, manifest)["rows"][0]
    assert row["event_ns"] == 15 and row["available_ns"] == 20
    assert row["event_time_max"] < row["available_ns"]
    view["edges"][0]["event_ns"] = view["end_ns"]
    with pytest.raises(ValueError, match="time"):
        validate_view(view)


# 验证评分分片写入不长期保留全部输入列表。
def test_score_shards_do_not_retain_all_input_lists(tmp_path):
    import weakref, gc
    from storage import write_score_shards, iter_visible_rows

    # 提供支持弱引用的输入列表以检查对象释放。
    class InputList(list):
        pass

    refs = []

    # 逐条生成评分并检查历史输入列表未被长期保留。
    def rows():
        for i in range(80):
            required = InputList([f"edge:{i}"])
            refs.append(weakref.ref(required))
            gc.collect()
            assert sum(ref() is not None for ref in refs) <= 3
            yield {
                "event_ns": i,
                "available_ns": i + 1,
                "required_edge_ids": required,
                "score": 0.5,
            }

    artifact = write_score_shards(tmp_path, rows(), max_rows=10)
    assert len(list(iter_visible_rows(artifact, 100))) == 80


# 验证正式教师尝试拒绝测试夹具并关闭适配器。
def test_attempt_rejects_fixture_and_closes_adapter(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from learning.trajectory_generation.generate import run_attempt

    closed = []
    # 模型元数据/分词器预检在独立测试覆盖；此测试只验证拒绝fixture及资源关闭。
    from apt_agent.context import ContextBuilder

    monkeypatch.setattr(
        "learning.trajectory_generation.generate.resolve_context",
        lambda config, provider: (ContextBuilder(100000), provider["max_tokens"]),
    )
    monkeypatch.setattr(
        "env.environment.create_environment",
        lambda *args: SimpleNamespace(
            adapter=SimpleNamespace(production=False, close=lambda: closed.append(True))
        ),
    )
    job = plan_batch(protocol(), [episode()], tmp_path)["jobs"][0]
    with pytest.raises(ValueError, match="real data"):
        run_attempt(job["config"], job["root"])
    assert closed == [True] and not (Path(job["root"]) / "candidate.json").exists()
    changed = deepcopy(job["config"])
    changed["provider"]["max_tokens"] += 1
    with pytest.raises(ValueError, match="unchanged"):
        run_attempt(changed, job["root"], resume=True)


# 验证人工审阅绑定精确轨迹且不能自动批准。
def test_human_review_binds_exact_spans_and_cannot_auto_approve():
    from tests.fixtures import fixture_review_fields
    from learning.trajectory_generation.filter import verify_corpus_review
    from learning.trajectory_generation.filter import pending_receipt

    corpus = fixture_review_fields()
    verify_corpus_review(corpus)
    pending = deepcopy(corpus)
    pending["trajectory_review"]["receipt"] = pending_receipt(
        pending["trajectory_review"]["packet"]
    )
    with pytest.raises(ValueError):
        verify_corpus_review(pending)
    changed = deepcopy(corpus)
    changed["source_span_hashes"] = ["sha256:changed"]
    with pytest.raises(ValueError):
        verify_corpus_review(changed)
    rejected = deepcopy(corpus)
    rejected["trajectory_review"]["receipt"]["decisions"][0]["verdict"] = "reexecute"
    with pytest.raises(ValueError):
        verify_corpus_review(rejected)


# 验证教师批次拒绝测试分区与混合工具预算。
def test_batch_rejects_test_partition_and_mixed_worker_budgets(tmp_path):
    e = episode()
    e["task"]["partition"] = "CADETS_E5"
    with pytest.raises(ValueError, match="Agent-Test"):
        plan_batch(protocol(), [e], tmp_path)
    e = episode()
    e["task"]["seed"] = 13
    e["task"]["budgets"]["max_policy_decisions"] = 100
    with pytest.raises(ValueError, match="socket"):
        plan_batch(protocol(), [episode(), e], tmp_path)


# 验证候选语料不能改写实际执行教师身份。
def test_candidate_cannot_relabel_executed_teacher(tmp_path, monkeypatch):
    from learning.trajectory_generation.filter import verify_candidate

    task = episode()["task"]
    actual = {"task": task, "policy_hash": "policy"}
    monkeypatch.setattr(
        "evaluation.system_metrics.read_completed_run",
        lambda root: {"manifest": actual, "spans": []},
    )
    atomic_json(
        tmp_path / "attempt.json",
        {
            **actual,
            "config_hash": "configuration",
            "teacher": {"family": "qwen35"},
            "task_family_id": "family",
            "protocol_hash": "protocol",
        },
    )
    candidate = {
        "run_path": str(tmp_path),
        "config_hash": "configuration",
        "teacher": {"family": "deepseek4pro"},
        "task_family_id": "family",
        "protocol_hash": "protocol",
    }
    with pytest.raises(ValueError, match="teacher/family"):
        verify_candidate(candidate)


# 验证部署复用共享输入但仍校验每一评分行。
def test_deployment_reuses_shared_inputs_but_checks_every_row(monkeypatch):
    import storage as deployment

    # 记录共享输入列表被遍历的次数。
    class Counted(list):
        iterations = 0

        # 递增遍历计数后返回原列表迭代器。
        def __iter__(self):
            self.iterations += 1
            return super().__iter__()

    shared = Counted(["a", "b"])
    other = Counted(["c"])
    rows = [
        dict(
            event_ns=0,
            available_ns=1,
            score=0.1,
            percentile=0.5,
            node_uuids=["node:x"],
            edge_ids=["a"],
            required_edge_ids=shared,
        )
        for _ in range(100)
    ]
    rows.append({**rows[0], "edge_ids": ["c"], "required_edge_ids": other})
    artifact = dict(
        rows=[],
        score_hash=digest([]),
        fit_split="train",
        calibration_split="validation",
        threshold=1.0,
    )
    monkeypatch.setattr(deployment, "iter_visible_rows", lambda *_: iter(rows))
    assert deployment.verify_score_artifact(artifact)["row_count"] == 101
    assert shared.iterations == other.iterations == 1
    rows[99]["edge_ids"] = ["not-an-input"]
    with pytest.raises(ValueError, match="lineage"):
        deployment.verify_score_artifact(artifact)


# 验证助手审阅要求全量覆盖、身份及逐轨迹说明。
def test_assistant_review_requires_full_coverage_identity_and_per_trace_notes():
    from tests.fixtures import fixture_review_fields
    from learning.trajectory_generation.filter import (
        review_packet,
        pending_receipt,
    )
    from learning.trajectory_generation.filter import verify_corpus_review

    corpus = fixture_review_fields()
    candidates = [
        dict(
            trajectory_id=f"t{i}",
            run_path=f"/fixture/{i}",
            teacher={"family": "fixture"},
            quality={"primary_type": "fixture"},
            spans=[{"span_hash": f"sha256:span{i}"}],
        )
        for i in range(3)
    ]
    corpus["source_span_hashes"] = [c["spans"][-1]["span_hash"] for c in candidates]
    packet = review_packet(candidates, corpus, count=1, reviewer_type="assistant")
    assert len(packet["samples"]) == 3
    receipt = pending_receipt(packet)
    receipt.update(
        reviewer="fixture-assistant",
        reviewer_model="fixture-model",
        reviewed_at_utc="2026-09-23T00:00:00+00:00",
    )
    for decision in receipt["decisions"]:
        decision.update(
            verdict="approve", note="Synthetic test fixture, not an actual review."
        )
    corpus["trajectory_review"] = dict(packet=packet, receipt=receipt)
    verify_corpus_review(corpus)
    wrong = deepcopy(corpus)
    wrong["trajectory_review"]["receipt"]["reviewer_type"] = "human"
    with pytest.raises(ValueError, match="reviewer type"):
        verify_corpus_review(wrong)
    wrong = deepcopy(corpus)
    wrong["trajectory_review"]["receipt"]["decisions"][0]["note"] = ""
    with pytest.raises(ValueError, match="individual notes"):
        verify_corpus_review(wrong)


# 验证延迟评分在实际可用窗口接受测量核验。
def test_measurement_checks_delayed_scores_when_they_become_available(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    from evaluation.system_metrics import collect
    from storage import score_release_end
    from tests.fixtures import FixtureDatasetAdapter

    row = {
        "event_ns": 1,
        "available_ns": W + 1,
        "score": 1.0,
        "percentile": 0.5,
        "node_uuids": ["node:a"],
        "edge_ids": ["edge:a"],
        "required_edge_ids": ["edge:a"],
    }
    assert score_release_end(row) == 2 * W
    assert score_release_end({**row, "available_ns": W}) == W
    assert score_release_end({**row, "event_time_max": W}) == 2 * W
    monkeypatch.setattr(
        "evaluation.system_metrics.verify_timing_evidence",
        lambda *a, **k: {},
    )
    for missing in (False, True):
        manager = SimpleNamespace(
            profile="cold_integrated",
            qualification_mode=True,
            partition="fixture",
            hardware_profile={},
            concurrency_profile={},
            artifact_hashes={},
            artifacts={"fixture": {"rows": [row], "threshold": 1.0}},
            rows={"fixture": []},
            reset=lambda: None,
        )

        # 在指定后续窗口注入延迟可用评分。
        def advance(start, end, edges):
            if end == 2 * W and not missing:
                manager.rows["fixture"].append(row)
            return {"all_detectors_ms": 0}

        manager.advance_window = advance
        result = collect(
            manager,
            FixtureDatasetAdapter("fixture", [], []),
            [[0, W], [W, 2 * W]],
            tmp_path / str(missing),
        )
        assert result["equivalence_passed"] is not missing
        report = json.loads(
            (tmp_path / str(missing) / "timing-evidence.json").read_text()
        )
        assert report["equivalence"][0]["detectors"]["fixture"]["cached_rows"] == 0
        assert report["equivalence"][1]["detectors"]["fixture"]["cached_rows"] == 1


# 验证注册表延迟原生输出遵守释放窗口。
@pytest.mark.parametrize("invalid", [None, "backdated", "future", "unreleased"])
def test_registry_delayed_native_return_obeys_release_window(monkeypatch, invalid):
    """Registry contract only; this fixture does not validate native inference."""
    from detectors.service import FrozenDetectorRegistry
    from detectors.service import FrozenStatisticalBackend
    from detectors.inference import StatisticalProfile

    edge = Edge(
        edge_id="edge:old",
        src_uuid="node:a",
        dst_uuid="node:b",
        relation="write",
        event_ns=1,
        source_row_key="old",
    )
    backend = FrozenStatisticalBackend(
        StatisticalProfile("fixture", W).fit([edge]), [0.5, 1.0], 1.0
    )
    row = {
        "event_ns": 1,
        "available_ns": 2 * W,
        "score": 1.0,
        "required_edge_ids": [edge.edge_id],
    }
    if invalid == "backdated":
        row["available_ns"] = W
    elif invalid == "future":
        row["event_time_max"] = 2 * W
    elif invalid == "unreleased":
        row["required_edge_ids"] = ["edge:future"]
    artifact = {"partition": "fixture", "rows": [], "score_hash": digest([])}
    registry = FrozenDetectorRegistry(
        "fixture",
        {"statistical_profile": artifact},
        profile="cold_integrated",
        qualification_mode=True,
        backends={"statistical_profile": backend},
    )

    # 模拟原生后端在第二窗口才返回评分。
    def measured(backend, detector_id, start, end, edges):
        return ([] if end == W else [row]), {"detector_id": detector_id}

    monkeypatch.setattr("detectors.service.measure_window", measured)
    result = registry.advance_window(0, W, [edge])
    assert result["processing"]["statistical_profile"] == {
        "execution": "completed",
        "input_state": "waiting_input",
        "pending_events": 1,
        "new_score_rows": 0,
    }
    before = registry.snapshot()
    if invalid:
        with pytest.raises(ValueError):
            registry.advance_window(W, 2 * W, [])
        assert registry.snapshot() == before
    else:
        result = registry.advance_window(W, 2 * W, [])
        assert result["processing"]["statistical_profile"]["input_state"] == "complete"
        assert registry.rows["statistical_profile"] == [row]


# 验证缓存处理计数仅统计首次释放。
def test_warm_processing_counts_only_first_release(monkeypatch):
    from detectors.service import FrozenDetectorRegistry

    edge = Edge(
        edge_id="edge:1",
        src_uuid="node:a",
        dst_uuid="node:b",
        relation="write",
        event_ns=1,
        source_row_key="1",
    )
    rows = [{"event_ns": 1, "available_ns": W, "required_edge_ids": ["edge:1"]}]
    registry = FrozenDetectorRegistry(
        "fixture",
        {
            "statistical_profile": {
                "partition": "fixture",
                "rows": rows,
                "score_hash": digest(rows),
            }
        },
    )
    first = registry.advance_window(0, W, [edge])

    # 若空输出重新哈希历史评分则令测试失败。
    def reject_history_hash(value):
        raise AssertionError("empty output must not rehash prior scores")

    monkeypatch.setattr("detectors.service.digest", reject_history_hash)
    later = registry.advance_window(W, 2 * W, [])
    assert first["processing"]["statistical_profile"]["new_score_rows"] == 1
    assert later["processing"]["statistical_profile"]["new_score_rows"] == 0
    assert len(registry.rows["statistical_profile"]) == 1


# 验证数值比较保持阈值告警与结构身份要求。
def test_numeric_comparison_preserves_alarm_and_identity():
    from evaluation.system_metrics import comparison_summary

    reference = [{"node_id": "a", "score": 0.1, "percentile": 0.5}]
    actual = [{**reference[0], "score": 0.1000004}]
    assert comparison_summary(actual, reference, threshold=1.0)["passed"]
    assert not comparison_summary(actual, reference, threshold=0.1000002)["passed"]
    assert not comparison_summary([{**actual[0], "node_id": "b"}], reference)["passed"]
    assert not comparison_summary([{**actual[0], "score": 0.11}], reference)["passed"]
    assert not comparison_summary([{**actual[0], "score": float("nan")}], reference)[
        "passed"
    ]
    assert comparison_summary([], [], threshold=1.0)["passed"]
    zero = [{**reference[0], "score": 0.0}]
    assert comparison_summary([{**zero[0], "score": 1e-9}], zero)["passed"]
    assert not comparison_summary([{**zero[0], "score": 1e-7}], zero)["passed"]


# 验证测量命令保留 JSON 科学计数数值。
def test_measurement_cli_preserves_json_scientific_numbers(tmp_path, monkeypatch):
    import evaluation.system_metrics as measure

    cfg = {
        "partition": "CLEARSCOPE_E3",
        "hardware_profile": {},
        "data_root": str(tmp_path),
        "output": str(tmp_path / "out"),
        "measurement": {"atol": 1e-8, "rtol": 1e-5},
    }
    path = tmp_path / "measurement.json"
    path.write_text(json.dumps(cfg))
    monkeypatch.setattr(measure, "hardware_inventory", lambda: {})

    # 标记命令已经到达准备阶段的测试异常。
    class ReachedPreparation(Exception):
        pass

    # 断言科学计数参数正确解析后终止模拟准备。
    def preparation(config, partition):
        assert config["measurement"] == {"atol": 1e-8, "rtol": 1e-5}
        raise ReachedPreparation

    monkeypatch.setattr(measure, "measurement_templates", preparation)
    with pytest.raises(ReachedPreparation):
        measure.measure_main(["--config", str(path)])


# 验证数值比较严格核对经验分布阶梯。
def test_numeric_comparison_checks_ecdf_steps_without_extra_tolerance():
    from evaluation.system_metrics import comparison_summary

    calibration = [0.1, 0.5, 0.9]
    a = [{"node": "a", "score": 0.4999999, "percentile": 1 / 3}]
    b = [{"node": "a", "score": 0.5000001, "percentile": 2 / 3}]
    result = comparison_summary(a, b, threshold=0.9, calibration=calibration)
    assert result["passed"] and result["percentiles_valid"]
    assert result["percentile_changed_rows"] == 1
    assert not comparison_summary(a, b, threshold=0.5, calibration=calibration)[
        "passed"
    ]
    assert not comparison_summary(
        [{**a[0], "percentile": 2 / 3}], b, calibration=calibration
    )["passed"]
    assert not comparison_summary([{**a[0], "score": 0.4}], b, calibration=calibration)[
        "passed"
    ]


# 验证紧凑评分保留源输入且共享列表只哈希一次。
def test_compact_runtime_scores_preserve_inputs_and_hash_once(monkeypatch):
    import storage as score_store
    from evaluation.system_metrics import comparison_summary

    required = ["edge:1", "edge:2"]
    rows = [
        {"node": str(i), "required_edge_ids": required, "score": 1.0, "percentile": 0.5}
        for i in range(100)
    ]
    original = score_store.digest
    calls = []

    # 记录哈希输入并调用原始哈希函数。
    def counted(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(score_store, "digest", counted)
    inputs = {}
    compact = list(score_store.compact_score_rows(rows, inputs))
    assert len(calls) == 1
    restored = [
        {
            **{k: v for k, v in row.items() if k != "required_input_ref"},
            "required_edge_ids": inputs[row["required_input_ref"]],
        }
        for row in compact
    ]
    assert restored == rows
    assert comparison_summary(restored, rows)["passed"]
    changed = [{**row, "required_edge_ids": ["edge:other"]} for row in rows]
    assert not comparison_summary(changed, rows)["identity_equal"]
    assert required == ["edge:1", "edge:2"]


# 验证节点最大分数的见证边可变化而节点集合不变。
def test_node_max_score_can_change_witness_without_changing_node_set():
    from detectors.service import core_score_rows
    from evaluation.system_metrics import comparison_summary

    edges = [
        Edge(
            edge_id=f"edge:{i}",
            src_uuid="node:shared",
            dst_uuid=f"node:{i}",
            relation="read",
            event_ns=i,
            source_row_key=str(i),
        )
        for i in (1, 2)
    ]
    args = (
        [0.1, 0.9],
        "orthrus_ano_temporal_node",
        [e.edge_id for e in edges],
        2,
        W,
        0,
    )
    left = core_score_rows(edges, [0.5, 0.5000001], *args)
    right = core_score_rows(edges, [0.5000001, 0.5], *args)
    assert {tuple(r["node_uuids"]) for r in left} == {
        tuple(r["node_uuids"]) for r in right
    }
    a = next(r for r in left if r["node_uuids"] == ["node:shared"])
    b = next(r for r in right if r["node_uuids"] == ["node:shared"])
    assert a["score"] == b["score"] and a["edge_ids"] != b["edge_ids"]
    # Evidence changes remain a failure, even if the aggregated score is equal.
    assert not comparison_summary(left, right, threshold=0.9)["identity_equal"]
