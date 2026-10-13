# 回归测试：离线检测器管理、阶段缓存与部署校验。
"""Offline fixtures only: no PostgreSQL, torch fitting, HTTP or real experiments."""

import json
from pathlib import Path
import sys
import types
from concurrent.futures import ThreadPoolExecutor
import pytest
from storage import atomic_json, digest
from config import DetectorConfig
from detectors.training import execute, jobs
from storage import ResultStore, detector_result_root
from storage import load_deployment


# 通过轻量产物模拟离线检测器适配器。
class FixtureAdapter:
    calls = []
    fail = None

    # 构造阶段缓存与评分产物以检查准备调度。
    def prepare(self, spec, partition, seed, source, config, work):
        store = ResultStore(
            config.artifact_store,
            detector_result_root(
                config.data_root, partition, spec.template_id, seed, config.experiment
            ),
            partition,
        )
        deps = {}
        for stage, params in [
            ("features", {"view": spec.feature_view, "source": source.dump_hash}),
            ("fit", spec.fit),
            ("calibrate", spec.calibration.model_dump()),
            ("score", spec.scoring.model_dump()),
        ]:
            key = store.key(
                stage, {"partition": partition, "seed": seed, **params}, deps
            )

            def build(root):
                self.calls.append((partition, seed, stage))
                if self.fail == stage:
                    raise RuntimeError("fixture crash")
                atomic_json(root / "payload.json", {"fixture": True})

            store.materialize(
                stage, {"partition": partition, "seed": seed, **params}, deps, build
            )
            deps = {stage: key}
        rows = [
            {
                "event_ns": 1,
                "available_ns": 2,
                "score": 1.0,
                "percentile": 0.9,
                "node_uuids": ["node:fixture"],
                "edge_ids": ["edge:fixture"],
                "required_edge_ids": ["edge:fixture"],
            }
        ]
        return {
            "partition": partition,
            "seed": seed,
            "template_id": spec.template_id,
            "rows": rows,
            "score_hash": digest(rows),
            "threshold": 0.5,
            "fit_split": "train",
            "calibration_split": "validation",
            "dependency_hashes": deps,
            "production_data": False,
        }


# 生成带可调整参数的检测器测试配置。
@pytest.fixture
def cfg(tmp_path, monkeypatch):
    module = types.ModuleType("fixture_detector_plugin")
    module.__file__ = __file__
    module.Adapter = FixtureAdapter
    monkeypatch.setitem(sys.modules, module.__name__, module)
    FixtureAdapter.calls = []
    FixtureAdapter.fail = None
    return DetectorConfig.model_validate(
        {
            "data_root": str(tmp_path),
            "artifact_store": str(tmp_path / "cache"),
            "output_root": str(tmp_path / "result/detectors"),
            "workers": 2,
            "executor": "thread",
            "partitions": {
                "CADETS_E3": {
                    "snapshot_id": "fixture",
                    "dump_hash": "sha256:" + "1" * 64,
                    "source_config_hash": "sha256:" + "2" * 64,
                }
            },
            "detectors": [
                {
                    "template_id": "fixture_detector",
                    "adapter": "fixture_detector_plugin:Adapter",
                    "adapter_version": "fixture-v1",
                    "supported_partitions": ["CADETS_E3"],
                    "feature_view": "fixture",
                    "output_granularity": "node",
                    "seeds": [11],
                    "fit": {"epochs": 2},
                }
            ],
        }
    )


# 验证状态查询不触发构建且准备可复用缓存。
def test_status_does_not_build_and_prepare_reuses(cfg):
    assert execute(cfg, "status", "agent_train")[0]["status"] == "MISSING"
    assert not cfg.output_root.exists()
    result = execute(cfg, "prepare", "agent_train")
    assert result[0]["status"] == "COMPLETE"
    before = list(FixtureAdapter.calls)
    assert execute(cfg, "prepare", "agent_train") == result
    assert FixtureAdapter.calls == before
    execute(cfg, "verify", "agent_train")


# 验证校准配置变化仍复用特征与拟合产物。
def test_calibration_change_reuses_features_and_fit(cfg):
    execute(cfg, "prepare", "agent_train")
    FixtureAdapter.calls = []
    cfg.detectors[0].calibration.quantile = 0.9
    cfg.experiment = "different-calibration"
    execute(cfg, "prepare", "agent_train")
    assert [x[2] for x in FixtureAdapter.calls] == ["calibrate", "score"]


# 验证失败阶段恢复时保留已完成祖先产物。
def test_failed_node_resume_keeps_complete_ancestors(cfg):
    FixtureAdapter.fail = "calibrate"
    with pytest.raises(RuntimeError):
        execute(cfg, "prepare", "agent_train")
    assert execute(cfg, "status", "agent_train")[0]["status"] == "FAILED"
    FixtureAdapter.calls = []
    FixtureAdapter.fail = None
    execute(cfg, "prepare", "agent_train")
    assert [x[2] for x in FixtureAdapter.calls] == ["calibrate", "score"]


# 验证扩展分区不改变已有任务缓存键。
def test_partition_extension_keeps_old_job_key(cfg):
    old = list(jobs(cfg, "agent_train"))[0][3]
    cfg.partitions["THEIA_E3"] = cfg.partitions["CADETS_E3"].model_copy()
    cfg.detectors[0].supported_partitions.append("THEIA_E3")
    assert list(jobs(cfg, "agent_train"))[0][3] == old
    result = execute(cfg, "prepare", "agent_train")
    assert len(result) == 2 and all(x["status"] == "COMPLETE" for x in result)


# 验证损坏卡片索引不会激活或被静默覆盖。
def test_corrupt_cards_index_is_never_activated_or_overwritten(cfg):
    path = Path(execute(cfg, "prepare", "agent_train")[0]["manifest"])
    body = json.loads(path.read_text())
    body["deployment"]["verification"] = {}
    atomic_json(path, body)
    with pytest.raises(ValueError):
        load_deployment(path)
    with pytest.raises(ValueError):
        execute(cfg, "prepare", "agent_train")


# 验证测试划分在构建前要求冻结验证。
def test_test_split_requires_freeze_before_build(cfg):
    with pytest.raises(ValueError, match="input manifest"):
        execute(cfg, "prepare", "agent_test")
    assert FixtureAdapter.calls == []


# 验证严格配置拒绝未知 YAML 字段。
def test_unknown_yaml_fields_rejected(cfg):
    raw = cfg.model_dump(mode="json")
    raw["online_fit"] = True
    with pytest.raises(ValueError):
        DetectorConfig.model_validate(raw)


# 验证公开插件注册表支持移除且不包含私有字段。
def test_public_plugin_registry_allows_removal_and_no_private_fields(tmp_path):
    from detectors.service import load_public_registry

    templates = {
        "new_plugin": {
            "granularity": "node",
            "anomaly_view": "structural",
            "feature_view": "v1",
            "supported_partitions": ["CADETS_E3"],
        }
    }
    path = tmp_path / "registry.json"
    atomic_json(
        path,
        {
            "schema_version": 2,
            "templates": templates,
            "registry_hash": digest(templates),
        },
    )
    assert load_public_registry(path, digest(templates)) == templates
    templates["new_plugin"]["fit"] = {"epochs": 10}
    atomic_json(
        path,
        {
            "schema_version": 2,
            "templates": templates,
            "registry_hash": digest(templates),
        },
    )
    with pytest.raises(ValueError):
        load_public_registry(path, digest(templates))


# 验证插件源码变化使已有部署失效。
def test_plugin_source_change_invalidates_ready_deployment(cfg, tmp_path):
    module = sys.modules["fixture_detector_plugin"]
    source = tmp_path / "plugin" / "adapter.py"
    source.parent.mkdir()
    source.write_text("# fixture implementation v1\n")
    module.__file__ = str(source)
    first = execute(cfg, "prepare", "agent_train")[0]
    source.write_text("# fixture implementation v2\n")
    missing = execute(cfg, "status", "agent_train")[0]
    assert missing["status"] == "FAILED" and missing["key"] != first["key"]
    with pytest.raises(ValueError, match="experiment configuration changed"):
        execute(cfg, "prepare", "agent_train")
    cfg.experiment = "implementation-v2"
    assert Path(first["manifest"]).is_file()
    second = execute(cfg, "prepare", "agent_train")[0]
    assert second["key"] != first["key"] and second["status"] == "COMPLETE"


# 验证私有测量选择固定且仅限训练分区。
def test_private_measurement_selection_is_pinned_and_train_only(cfg, tmp_path):
    from storage import file_hash
    from evaluation.detection_metrics import measurement_templates

    path = tmp_path / "preparation.json"
    atomic_json(path, cfg.model_dump(mode="json"))
    selection = {
        "preparation_config": str(path),
        "preparation_config_hash": file_hash(path),
        "seed": 11,
    }
    assert set(measurement_templates(selection, "CADETS_E3")) == {"fixture_detector"}
    with pytest.raises(PermissionError, match="Train-only"):
        measurement_templates(selection, "CADETS_E5")
    with pytest.raises(ValueError, match="seed"):
        measurement_templates({**selection, "seed": 42}, "CADETS_E3")
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="changed"):
        measurement_templates(selection, "CADETS_E3")


def test_adapter_parameter_precedence_and_input_preservation():
    from detectors.training import _parameters

    spec = types.SimpleNamespace(
        parameters={"db": {"host": "template", "port": 5432}, "use_cpu": True},
        partition_parameters={"CADETS_E3": {"db": {"host": "partition"}}},
    )
    source = types.SimpleNamespace(parameters={"db": {"host": "source"}, "seed": 12})
    result = _parameters(spec, "CADETS_E3", source)
    assert result == {"db": {"host": "partition"}, "use_cpu": True, "seed": 12}
    result.pop("seed")
    assert source.parameters["seed"] == 12
    assert spec.parameters["db"]["port"] == 5432
    assert _parameters(spec, "THEIA_E3", source)["db"] == {"host": "source"}


def test_registered_detector_adapters_resolve():
    """配置中的真实入口必须随源码重构同步，包含默认关闭的方法。"""
    import importlib
    import yaml

    registry = yaml.safe_load(
        (
            Path(__file__).resolve().parents[1] / "configs/detectors/registry.yaml"
        ).read_text()
    )
    for spec in registry["detectors"]:
        module, name = spec["adapter"].split(":")
        adapter = getattr(importlib.import_module(module), name)
        assert callable(adapter().prepare), spec["template_id"]
