"""实验输入只验证所需文件与划分，不再依赖其他实验阶段。"""

import json
from pathlib import Path
import pytest
from storage import (
    atomic_json,
    digest,
    resource_inventory,
    verify_resources,
    verify_input_manifest,
    require_test_inputs,
)


def manifest(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"epochs": 3, "learning_rate": 0.0001}))
    body = {
        "split_role": "agent_test",
        "resources": {"experiment_config": resource_inventory(config)},
    }
    return {**body, "freeze_hash": digest(body)}


def test_independent_test_inputs_do_not_require_stage_history_or_fixed_hyperparameters(
    tmp_path,
):
    data = manifest(tmp_path)
    assert verify_input_manifest(data) == data["freeze_hash"]
    path = tmp_path / "inputs.json"
    atomic_json(path, data)
    assert require_test_inputs(path, data["freeze_hash"]) == data["freeze_hash"]
    with pytest.raises(ValueError, match="identity differs"):
        require_test_inputs(path, "sha256:wrong")


def test_changed_file_or_manifest_is_rejected(tmp_path):
    data = manifest(tmp_path)
    with pytest.raises(ValueError, match="identity mismatch"):
        verify_input_manifest({**data, "freeze_hash": "sha256:wrong"})
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        verify_input_manifest(data)


def test_wrong_split_and_missing_inputs_are_rejected(tmp_path):
    data = manifest(tmp_path)
    with pytest.raises(ValueError, match="agent_test"):
        verify_input_manifest({**data, "split_role": "agent_train"})
    with pytest.raises(ValueError, match="empty"):
        verify_input_manifest({"split_role": "agent_test", "resources": {}})


def test_resource_directory_detects_extra_files_and_links(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "part").write_bytes(b"fixture")
    original = resource_inventory(weights)
    (weights / "extra").write_bytes(b"extra")
    with pytest.raises(ValueError, match="changed"):
        verify_resources({"model": original})
    (weights / "link").symlink_to(weights / "part")
    with pytest.raises(ValueError, match="symlinks"):
        resource_inventory(weights)
