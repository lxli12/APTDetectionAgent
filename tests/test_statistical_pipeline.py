# 回归测试：统计参考、官方窗口与离线产物缓存。
import copy
import json
import pytest
from env.schemas import (
    Node,
    Edge,
    EpisodeTask,
    Budgets,
    ToolCall,
    AGENT_WINDOW_NS,
    default_tool_limits,
)
from tests.fixtures import FixtureDatasetAdapter
from preprocessing.datasets import public_dataset, date_bounds
from detectors.service import FrozenDetectorRegistry
from detectors.inference import (
    StatisticalProfile,
    reference_profile,
    validate_reference,
)
from detectors.training import prepare_statistical_detector as cached_prepare
from storage import iter_visible_rows
from env.environment import APTStreamEnv


# 构造指定标识、时间和目标节点的统计事件。
def edge(index, time, dst="node:b"):
    return Edge(
        edge_id=f"edge:{index:04d}",
        src_uuid="node:a",
        dst_uuid=dst,
        relation="EVENT_WRITE",
        event_ns=time,
        source_row_key=str(index),
    )


# 用正常合成事件拟合并封装冻结统计参考。
def profile():
    scorer = StatisticalProfile("CADETS_E3", 2 * AGENT_WINDOW_NS)
    scorer.fit([edge(1, 1), edge(2, 2)])
    return reference_profile(
        scorer.profile,
        {
            "snapshot_id": "source",
            "dump_hash": "sha256:" + "1" * 64,
            "production_data": False,
        },
        0,
        scorer.feature_distributions,
    )


# 构造带统计参考、查询限额和已观察节点的环境。
def env_with_reference(budgets=None):
    nodes = [Node(node_uuid="node:" + n, node_type="subject") for n in "abcd"]
    adapter = FixtureDatasetAdapter(
        "CADETS_E3",
        nodes,
        [
            edge(1, 5),
            edge(2, 5, "node:c"),
            edge(3, 5, "node:d"),
            edge(4, AGENT_WINDOW_NS + 5),
        ],
    )
    env = APTStreamEnv(adapter, FrozenDetectorRegistry("CADETS_E3", {}), profile())
    limits = default_tool_limits()
    limits["compare_baseline"]["limit"] = 2
    task = EpisodeTask(
        run_id="baseline",
        partition="CADETS_E3",
        host="h",
        split_role="agent_train",
        start_ns=0,
        end_ns=2 * AGENT_WINDOW_NS,
        interval_ns=AGENT_WINDOW_NS,
        tool_limits=limits,
        resource_hashes={},
        budgets=budgets or Budgets(),
    )
    env.reset(task)
    env.observed_nodes.add("node:a")
    return env


# 执行统计基线比较工具并返回最后结果。
def compare(env):
    env.invocation()
    return env.step(
        ToolCall(
            tool_name="compare_baseline",
            arguments={
                "node_uuid": "node:a",
                "feature_set": ["burst", "fanout", "rarity", "unknown"],
                "reference_scope": "CADETS_E3",
            },
        )
    )["last_result"]


# 验证统计基线只计算已释放前沿且遵守预算。
def test_baseline_computes_only_released_frontier_and_preserves_budget():
    env = env_with_reference()
    result = compare(env)
    assert result["status"] == "ok"
    card = result["payload"]["evidence"][0]
    observed = card["observation"]
    assert observed["current"]["burst"] == 2 and observed["current"]["fanout"] == 2
    assert observed["coverage"]["partial_window"]
    assert observed["reference"]["unknown"]["insufficient_reference"]
    assert observed["reference"]["burst"]["sample_size"] == 1
    assert card["edge_ids"] == ["edge:0001", "edge:0002"]
    assert "node:d" not in card["node_uuids"]
    assert observed["reference"]["burst"]["normal_percentile"] is None
    constrained = env_with_reference(Budgets(max_unique_edges_retrieved=1))
    assert compare(constrained)["status"] == "budget_exceeded"
    assert not constrained.evidence


# 验证版本化统计参考拒绝篡改与正式环境旧格式。
def test_versioned_reference_rejects_tamper_and_production_legacy():
    body = profile()
    validate_reference(body, "CADETS_E3")
    corrupt = copy.deepcopy(body)
    corrupt["features"]["fanout"]["sample_size"] += 1
    with pytest.raises(ValueError):
        validate_reference(corrupt, "CADETS_E3")

    # 提供正式数据标记以触发生产参考校验。
    class ProductionAdapter:
        production = True
        partition = "CADETS_E3"

    with pytest.raises(ValueError):
        APTStreamEnv(
            ProductionAdapter(),
            FrozenDetectorRegistry("CADETS_E3", {}),
            {"fanout": {"mean": 1}},
        )
    with pytest.raises(ValueError):
        APTStreamEnv(ProductionAdapter(), FrozenDetectorRegistry("CADETS_E3", {}), body)


# 验证官方日期产物图记录首次出现信息并复用缓存。
def test_official_dates_dag_first_seen_and_cache_reuse(tmp_path, monkeypatch):
    metadata = public_dataset("CADETS_E3")
    times = {
        role: date_bounds(metadata[field][0])[0]
        for role, field in [
            ("train", "train_dates"),
            ("validation", "val_dates"),
            ("test", "test_dates"),
        ]
    }
    interval = 900_000_000_000
    rows = [
        edge(1, times["train"] + 1),
        edge(2, times["validation"] + 1),
        edge(3, times["test"] + 1),
        edge(4, times["test"] + interval + 1, "node:c"),
    ]
    nodes = [Node(node_uuid="node:" + n, node_type="subject") for n in "abc"]
    adapter = FixtureDatasetAdapter("CADETS_E3", nodes, rows)
    cfg = {
        "partition": "CADETS_E3",
        "snapshot_id": "fixture-snapshot",
        "dump_hash": "sha256:" + "1" * 64,
        "interval_ns": interval,
        "seed": 7,
        "artifact_store": str(tmp_path / "cache"),
        "output": str(tmp_path / "out"),
    }
    result = cached_prepare(cfg, adapter)
    normal = json.loads(open(result["normal_profiles"]).read())
    artifact = json.loads(open(result["score_stream"]).read())
    assert normal["profile"]["total"] == 1 and normal["fit_split"] == "train"
    assert "node:c" not in normal["profile"]["destination_counts"]
    assert artifact["calibration_split"] == "validation"
    scores = list(iter_visible_rows(artifact, times["test"] + 3 * interval))
    assert [r["features"]["first_seen_in_stream"] for r in scores] == [1.0, 0.0]
    assert scores[0]["available_ns"] == times["test"] + interval
    assert list(iter_visible_rows(artifact, times["test"] + interval - 1)) == []
    assert not list(iter_visible_rows(artifact, times["test"] + 2))
    monkeypatch.setattr(
        adapter,
        "query",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("cached preparation read source again")
        ),
    )
    assert (
        cached_prepare(cfg, adapter)["dependency_hashes"] == result["dependency_hashes"]
    )


# 验证测试分区冻结检查先于数据库访问。
def test_test_partition_guard_runs_before_database_access(tmp_path, monkeypatch):
    from preprocessing.datasets import source_TEST as TEST
    from detectors.training import public_source

    calls = []

    # 记录冻结检查调用并模拟 Stage J 未完成。
    def denied(*args):
        calls.append(args)
        raise ValueError("test inputs unavailable")

    monkeypatch.setattr("storage.require_test_inputs", denied)
    with pytest.raises(ValueError, match="test inputs unavailable"):
        public_source(
            {
                "partition": next(iter(TEST)),
                "frozen_inventory": str(tmp_path / "missing"),
                "frozen_config_hash": "sha256:missing",
            }
        )
    assert len(calls) == 1


# 验证正式统计参考身份在回放前接受校验。
def test_production_profile_pin_is_checked_before_replay():
    from storage import digest

    env = env_with_reference()
    env.adapter.production = True
    env.adapter.snapshot_id = "source"
    env.adapter.dump_hash = "sha256:" + "1" * 64
    body = profile()
    body["source"]["production_data"] = True
    body["profile_hash"] = digest(
        {k: v for k, v in body.items() if k != "profile_hash"}
    )
    from types import SimpleNamespace

    knowledge = SimpleNamespace(manifest_hash="sha256:" + "3" * 64)
    production = APTStreamEnv(
        env.adapter, env.detectors, body, knowledge_service=knowledge
    )
    with pytest.raises(ValueError, match="pin normal profile"):
        production.reset(env.task)
    task = env.task.model_copy(
        update={
            "platform": "FreeBSD",
            "resource_hashes": {
                "normal_profiles": body["profile_hash"],
                "knowledge_manifest_hash": knowledge.manifest_hash,
                "tool_registry": env.registry.hash,
            },
        }
    )
    assert production.reset(task)["run_id"] == task.run_id


# 验证离线窗口覆盖最后纳秒且互不重叠。
def test_offline_windows_include_last_nanosecond_without_overlap(monkeypatch):
    import detectors.training as pipeline

    monkeypatch.setattr(pipeline, "date_bounds", lambda day: (0, 20))
    events = [edge(1, 0), edge(2, 9), edge(3, 10), edge(4, 19), edge(5, 20)]
    adapter = FixtureDatasetAdapter("CADETS_E3", [], events)
    windows = list(pipeline.iter_windows(adapter, ["fixture"], 10, page_size=1))
    assert [(start, stop) for start, stop, _ in windows] == [(0, 10), (10, 20)]
    assert [[e.event_ns for e in rows] for _, _, rows in windows] == [[0, 9], [10, 19]]
