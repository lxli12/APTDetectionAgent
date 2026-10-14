# 回归测试：候选来源导出、内容身份与缓存复用。
"""Candidate source export fixtures; no database, model fitting or network."""

import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from storage import atomic_json, file_hash, digest
from preprocessing.datasets import (
    source_PIN as PIN,
    source_SOURCE_CONFIG_HASH as SOURCE_CONFIG_HASH,
    source_TRAIN as TRAIN,
    source_TEST as TEST,
    public_dataset,
)
from preprocessing.datasets import make_source_identity
from config import PartitionSource
from preprocessing.features import prepare_source, input_identity
from tests.audit.test_feature_views import tiny_view


# 验证来源导出按内容寻址、可迁移且可复用。
def test_export_is_content_addressed_relocatable_and_reused(tmp_path, monkeypatch):
    public = tmp_path / "public.json"
    partitions = []
    for partition in [*TRAIN, *TEST]:
        data = public_dataset(partition)
        partitions.append(
            {
                "partition": partition,
                "split_role": "agent_train" if partition in TRAIN else "agent_test",
                "database": data["database"],
                "train_dates": data["train_dates"],
                "validation_dates": data["val_dates"],
                "test_dates": data["test_dates"],
            }
        )
    atomic_json(
        public,
        {
            "upstream_commit": PIN,
            "source_config_hash": SOURCE_CONFIG_HASH,
            "partitions": partitions,
        },
    )
    params = {
        "source_export": {
            "public_source_manifest": str(public),
            "public_source_manifest_hash": file_hash(public),
            "database": {"dsn_env": "FIXTURE", "relations": ["EVENT_READ"]},
            "window_ns": 20,
        }
    }
    source = PartitionSource(
        snapshot_id="fixture",
        dump_hash="sha256:" + "1" * 64,
        source_config_hash=SOURCE_CONFIG_HASH,
    )
    cfg = SimpleNamespace(
        data_root=tmp_path,
        output_root=tmp_path / "result/detectors",
        experiment="fixture",
        artifact_store=tmp_path / "cache",
        frozen_config_hash=None,
        frozen_inventory=None,
    )
    calls = []

    # 模拟公开来源导出并生成可校验视图文件。
    def export(config):
        calls.append(config)
        root = Path(config["output"])
        identity = make_source_identity(source, public, file_hash(public))
        index = {
            "partition": "CADETS_E3",
            "source_identity": identity,
            "source_snapshot_hash": digest(identity),
            "views": {},
        }
        for role in ("train", "validation", "test"):
            view = tiny_view()
            view["split"] = role
            view["source_snapshot_hash"] = index["source_snapshot_hash"]
            path = root / role / "view.json"
            atomic_json(path, view)
            index["views"][role] = [{"path": str(path), "hash": file_hash(path)}]
        atomic_json(root / "feature_views.json", index)
        return index

    monkeypatch.setattr("preprocessing.features.export_views", export)
    first = prepare_source(params, "CADETS_E3", source, cfg, tmp_path / "work1", "v1")
    second = prepare_source(params, "CADETS_E3", source, cfg, tmp_path / "work2", "v1")
    assert len(calls) == 1 and first.read_text() == second.read_text()
    for rows in json.loads(first.read_text())["views"].values():
        assert Path(rows[0]["path"]).is_file() and ".building-" not in rows[0]["path"]
    prepare_source(params, "CADETS_E3", source, cfg, tmp_path / "work3", "v2")
    assert len(calls) == 2
    pinned = {"source_index": str(first), "source_index_hash": file_hash(first)}
    input_identity(pinned, "CADETS_E3", source)
    for changed in (
        {"snapshot_id": "other-snapshot"},
        {"dump_hash": "sha256:" + "3" * 64},
    ):
        with pytest.raises(ValueError, match="snapshot/dump/config identity"):
            input_identity(pinned, "CADETS_E3", source.model_copy(update=changed))
    legacy = tmp_path / "legacy-index.json"
    old = json.loads(first.read_text())
    old.pop("source_identity")
    atomic_json(legacy, old)
    with pytest.raises(ValueError, match="legacy indexes"):
        input_identity(
            {"source_index": str(legacy), "source_index_hash": file_hash(legacy)},
            "CADETS_E3",
            source,
        )
    original = public.read_text()
    drift = json.loads(original)
    drift["partitions"][0]["train_dates"] = ["2099-01-01"]
    atomic_json(public, drift)
    forged = {
        "source_export": {
            **params["source_export"],
            "public_source_manifest_hash": file_hash(public),
        }
    }
    with pytest.raises(ValueError, match="official metadata/date contract"):
        input_identity(forged, "CADETS_E3", source)
    public.write_text(original)
    row = json.loads(first.read_text())["views"]["train"][0]
    Path(row["path"]).write_text("{}")
    with pytest.raises(ValueError, match="FeatureView hash"):
        input_identity(pinned, "CADETS_E3", source)


# 验证候选适配器先导出来源再执行评分准备。
def test_candidate_adapter_invokes_source_export_before_scorer(tmp_path, monkeypatch):
    from detectors.training import (
        ReconstructionPreparation as ExternalDetectorAdapter,
    )
    from config import DetectorSpec

    source = PartitionSource(
        snapshot_id="fixture",
        dump_hash="sha256:" + "1" * 64,
        source_config_hash=SOURCE_CONFIG_HASH,
    )
    cfg = SimpleNamespace(
        data_root=tmp_path,
        output_root=tmp_path / "result/detectors",
        experiment="fixture",
        artifact_store=tmp_path / "cache",
        frozen_config_hash=None,
        frozen_inventory=None,
    )
    spec = DetectorSpec(
        template_id="ocrapt_local_subgraph",
        adapter="detectors.training:ReconstructionPreparation",
        adapter_version="fixture-v1",
        supported_partitions=["CADETS_E3"],
        seeds=[11],
        feature_view="fixture",
        output_granularity="local_subgraph",
        parameters={
            "implementation_root": str(tmp_path / "upstream"),
            "source_export": {"fixture": "intercepted"},
        },
    )
    index = tmp_path / "index.json"
    index.write_text("{}")
    called = []

    # 记录来源导出已执行并返回准备结果。
    def exported(params, partition, source, config, work, version):
        called.append(("export", partition, version))
        return index

    # 记录评分准备调用以核对来源导出顺序。
    def scored(config):
        called.append(("score", config["source_index"]))
        return {"fixture": True}

    monkeypatch.setattr("preprocessing.features.prepare_source", exported)
    monkeypatch.setattr("detectors.training.prepare_reconstruction_detector", scored)
    assert ExternalDetectorAdapter().prepare(
        spec, "CADETS_E3", 11, source, cfg, tmp_path / "work"
    ) == {"fixture": True}
    assert called == [("export", "CADETS_E3", "fixture-v1"), ("score", str(index))]


# 验证来源导出先校验身份再打开数据库。
def test_export_validates_identity_before_opening_database(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import preprocessing.datasets as feature_source
    import preprocessing.features as feature_views
    import preprocessing.datasets as adapter

    manifest = {
        "partitions": [
            {
                "partition": "CADETS_E3",
                "split_role": "agent_train",
                "train_dates": ["2018-04-02"],
                "validation_dates": ["2018-04-03"],
                "test_dates": ["2018-04-06"],
            }
        ]
    }
    monkeypatch.setattr(
        feature_source, "validate_public_manifest", lambda *args: manifest
    )
    connect = Mock()
    monkeypatch.setattr(adapter, "DatasetAdapter", connect)
    config = {
        "public_source_manifest": "unused",
        "public_source_manifest_hash": "unused",
        "partition": "CADETS_E3",
        "window_ns": 900_000_000_000,
        "output": str(tmp_path / "views"),
        "source_config_hash": "sha256:" + "0" * 64,
        "database": {
            "dsn_env": "UNSET_DATABASE",
            "relations": ["EVENT_READ"],
            "snapshot_id": "fixture",
            "dump_hash": "sha256:" + "1" * 64,
        },
    }
    with pytest.raises(ValueError, match="source configuration differs"):
        feature_views.export_views(config)
    connect.assert_not_called()


def test_native_view_boundary_allows_only_distinct_same_timestamp_events():
    from detectors.training import validate_source_view_order

    views = [
        {"start_ns": 1, "end_ns": 11, "input_edge_ids": ["a", "b"]},
        {"start_ns": 10, "end_ns": 21, "input_edge_ids": ["c", "d"]},
    ]
    validate_source_view_order(views, "pidsmaker")
    with pytest.raises(ValueError, match="overlap"):
        validate_source_view_order(views, "fixed")
    views[1]["input_edge_ids"] = ["b", "d"]
    with pytest.raises(ValueError, match="overlap"):
        validate_source_view_order(views, "pidsmaker")
    views[1]["input_edge_ids"] = ["c", "d"]
    views[1]["start_ns"] = 9
    with pytest.raises(ValueError, match="overlap"):
        validate_source_view_order(views, "pidsmaker")
    views[1]["start_ns"] = 11
    validate_source_view_order(views, "fixed")
