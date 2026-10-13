"""目录迁移后，准备流程仍验证来源版本并读取四份原始配置。"""

from types import SimpleNamespace
import pytest
from detectors.training import prepare_temporal_detector
from preprocessing.datasets import source_PIN
from storage import ArtifactStore


def test_preparation_reaches_feature_stage_with_project_profiles(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    seen = []

    class FeatureBoundary(Exception):
        pass

    def materialize(self, kind, config, dependencies, builder):
        seen.append(kind)
        if kind == "features":
            assert set(config["profiles"]) == {
                "default.yml",
                "velox.yml",
                "orthrus.yml",
                "orthrus_non_snooped.yml",
            }
            assert all(
                value.startswith("sha256:") for value in config["profiles"].values()
            )
            raise FeatureBoundary
        return "sha256:source", tmp_path

    monkeypatch.setattr(ArtifactStore, "materialize", materialize)
    adapter = SimpleNamespace(
        partition="CLEARSCOPE_E3",
        template_id="velox",
        feature_view="fixture",
        adapter_version="fixture",
        seed=12,
        source_identity={},
        cfg=SimpleNamespace(dataset={}),
    )
    source = {
        key: "fixture" for key in ("snapshot_id", "dump_hash", "source_config_hash")
    }
    source.update(partition="CLEARSCOPE_E3", upstream_commit=source_PIN)
    with pytest.raises(FeatureBoundary):
        prepare_temporal_detector(adapter, tmp_path, source)
    assert seen == ["source_snapshot", "features"]
