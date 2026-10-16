# 回归测试：教师版本来源、部署绑定与双时钟评分。
"""CPU acceptance for teacher provenance, deployment wiring and two-clock scores."""

import json
from unittest.mock import patch
import pytest
from storage import digest
from env.schemas import EpisodeTask, Edge
from apt_agent.policy import APIClient
from detectors.inference import StatisticalProfile
from detectors.service import FrozenStatisticalBackend, measure_window
from env.environment import execution_resources

W = 900_000_000_000


# 验证滚动教师记录真实版本身份而不伪造固定快照。
def test_rolling_teacher_records_real_identity_not_fake_snapshot(monkeypatch):
    monkeypatch.setenv("TEST_KEY", "fixture")

    # 模拟包含真实模型身份字段的 API 响应对象。
    class Response:
        # 返回模拟响应供上下文管理器读取。
        def __enter__(self):
            return self

        # 提供模拟响应的空清理接口。
        def __exit__(self, *args):
            pass

        # 序列化带模型名和系统指纹的合成响应。
        def read(self):
            return json.dumps(
                {
                    "id": "request-1",
                    "model": "deepseek-v4-pro",
                    "system_fingerprint": "f1",
                    "choices": [
                        {
                            "message": {"content": '{"probe":"ok"}'},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {},
                }
            ).encode()

    with patch("urllib.request.urlopen", return_value=Response()):
        client = APIClient(
            "https://api.deepseek.com",
            "DeepSeek-V4-Pro",
            None,
            "TEST_KEY",
            wire_model="deepseek-v4-pro",
            reported_model="deepseek-v4-pro",
            version_kind="rolling_api",
            version_evidence={"official_model_version": "DeepSeek-V4-Pro-0813"},
        )
        result = client.act({"messages": []}, [])
    metadata = result["provider_metadata"]
    assert metadata["snapshot"] is None and metadata["version_kind"] == "rolling_api"
    assert (
        metadata["reported_model"] == "deepseek-v4-pro"
        and metadata["system_fingerprint"] == "f1"
    )
    assert metadata["observed_at_utc"].endswith("+00:00")
    assert metadata["version_evidence"]["official_model_version"].endswith("0813")
    with pytest.raises(ValueError):
        APIClient(
            "https://api.deepseek.com",
            "m",
            "fake-date",
            "TEST_KEY",
            version_kind="rolling_api",
        )


# 验证原生统计评分与离线窗口语义一致。
def test_native_statistical_rows_match_prepared_window_semantics():
    # 构造指定时间与端点的统计测试事件。
    def edge(i, t):
        return Edge(
            edge_id=f"edge:{i}",
            src_uuid="node:a",
            dst_uuid=f"node:{i}",
            relation="write",
            event_ns=t,
            source_row_key=str(i),
        )

    edges = [edge(1, 0), edge(2, 299_999_999_999), edge(3, 300_000_000_000)]
    scorer = StatisticalProfile("fixture", 300_000_000_000)
    profile = scorer.fit(edges)
    calibration = [0.2, 0.5, 1.0]
    backend = FrozenStatisticalBackend(profile, calibration, 1.0)
    rows, timing = measure_window(backend, "statistical_profile", 0, W, edges)
    assert rows[0]["required_edge_ids"] == ["edge:1", "edge:2"]
    assert rows[0]["available_ns"] == 300_000_000_000
    assert rows[2]["available_ns"] == 600_000_000_000
    from bisect import bisect_right

    expected = []
    seen = set()
    for start, batch in [(0, edges[:2]), (300_000_000_000, edges[2:])]:
        for row in scorer.score(batch, seen):
            row.update(
                available_ns=start + 300_000_000_000,
                window_start_ns=start,
                required_edge_ids=[e.edge_id for e in batch],
                percentile=bisect_right(calibration, row["score"]) / len(calibration),
            )
            expected.append(row)
    assert rows == expected and timing["edge_count"] == 3
    assert backend.snapshot()["seen"] == ["node:a"]


# 验证环境工厂绑定完整计时覆盖与所有部署身份。
def test_execution_factory_pins_timing_coverage_and_all_deployments(tmp_path):
    template = {"statistical_profile": {"supported_partitions": ["fixture"]}}
    artifact = {
        "production_data": True,
        "partition": "fixture",
        "runtime_backend": {"kind": "statistical"},
    }
    paths = {}
    for name, body in [
        ("artifact", artifact),
        ("timing", {"expected_windows": [[0, W]]}),
    ]:
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(body))
        paths[name] = str(p)
    execution = {
        "profile": "warm_cached",
        "hardware_profile": {"fixture": True},
        "concurrency_profile": {"workers": 1, "order": ["statistical_profile"]},
        "timing_evidence": paths["timing"],
    }
    task = EpisodeTask(
        run_id="r",
        partition="fixture",
        host="h",
        split_role="agent_train",
        start_ns=0,
        end_ns=W,
        resource_hashes={},
    )
    identity = {
        **execution,
        "timing_evidence": digest({"expected_windows": [[0, W]]}),
        "backend_descriptors": {"statistical_profile": artifact["runtime_backend"]},
    }
    task.resource_hashes["execution_profile"] = digest(identity)
    cfg = {
        "execution": execution,
        "detector_registry": "fixture",
        "detector_artifacts": {"statistical_profile": paths["artifact"]},
    }
    with (
        patch("detectors.service.load_public_registry", return_value=template),
        patch("runtime_metrics.verify_timing_evidence"),
    ):
        assert execution_resources(cfg, task)[0]["profile"] == "warm_cached"
        # Agent 直接引用可读结果路径，不复制评分文件。
        run_path = tmp_path / "run.json"
        run_artifact = {**artifact, "deployment_manifest": str(run_path)}
        run_path.write_text(json.dumps({"deployment": {"artifact": run_artifact}}))
        run_cfg = {**cfg, "detector_artifacts": {"statistical_profile": str(run_path)}}
        assert (
            execution_resources(run_cfg, task)[2]["statistical_profile"] == run_artifact
        )
        run_path.write_text(json.dumps({"status": "failed"}))
        with pytest.raises(FileNotFoundError, match="completed deployment"):
            execution_resources(run_cfg, task)
        with pytest.raises(ValueError, match="cover every"):
            execution_resources(cfg, task.model_copy(update={"end_ns": 2 * W}))
        with pytest.raises(ValueError, match="every admitted"):
            execution_resources({**cfg, "detector_artifacts": {}}, task)
        task.resource_hashes["execution_profile"] = "changed"
        with pytest.raises(ValueError, match="pin"):
            execution_resources(cfg, task)
