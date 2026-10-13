# 回归测试：正式实验网格、消融配置与执行计划完整性。
"""Plan-only formal grid/approval tests. No worker or experimental run executes."""

import json
from pathlib import Path
import yaml
import pytest
from scripts.run_agent import ExperimentConfig, plan, execute_plan
from storage import atomic_json
from preprocessing.datasets import source_TEST as TEST
from evaluation.system_metrics import summarize_usage


# 验证正式实验网格、消融与计划指纹完整。
def test_grid_ablations_and_plan_integrity(tmp_path, monkeypatch):
    agent = tmp_path / "agent.yaml"
    agent.write_text(
        yaml.safe_dump(
            {
                "policy": {
                    "kind": "local",
                    "base_model_path": str(tmp_path / "base"),
                    "adapter_path": str(tmp_path / "sft"),
                }
            }
        )
    )
    launch = tmp_path / "launch.json"
    atomic_json(
        launch, {"roles": {"agent": {"public_receipt": "/root/receipts/example.json"}}}
    )
    freeze = tmp_path / "freeze.json"
    atomic_json(
        freeze,
        {
            "resources": {
                "policy_base": {
                    "path": str(tmp_path / "base"),
                    "files": {"model.safetensors": "1" * 64},
                },
                "policy_sft_final": {
                    "path": str(tmp_path / "sft"),
                    "files": {"adapter.safetensors": "2" * 64},
                },
            }
        },
    )
    tasks = {}
    for part in TEST:
        path = tmp_path / (part + ".json")
        atomic_json(path, {"partition": part, "split_role": "agent_test"})
        tasks[part] = str(path)
    cfg = ExperimentConfig.model_validate(
        {
            "experiment_id": "fixture",
            "data_root": str(tmp_path),
            "output_root": str(tmp_path / "results"),
            "python": "/trusted/python",
            "launcher": "/trusted/launch.py",
            "seeds": [11, 23],
            "partitions": list(TEST),
            "tasks": tasks,
            "variants": [
                {
                    "policy": "sft",
                    "ablation": "no_knowledge",
                    "frozen_inventory": str(freeze),
                    "freeze_hash": "sha256:fixture",
                    "agent_template": str(agent),
                    "launch_template": str(launch),
                }
            ],
        }
    )
    body = plan(cfg)
    assert len(body["runs"]) == 8
    for run in body["runs"]:
        command = run["launch"]["roles"]["agent"]["argv"]
        assert command[2:5] == ["-m", "main", "agent"]
    assert {r["agent"]["policy"]["seed"] for r in body["runs"]} == {11, 23}
    assert all(r["launch"]["freeze_inventory"] == str(freeze) for r in body["runs"])
    mismatched = cfg.model_copy(deep=True)
    mismatched.variants[0].policy = "base"
    with pytest.raises(ValueError, match="base variant"):
        plan(mismatched)
    assert all(r["agent"]["ablations"]["disable_knowledge"] for r in body["runs"])
    called = []
    monkeypatch.setattr("subprocess.run", lambda *a, **k: called.append(a))
    with pytest.raises(ValueError, match="plan content changed"):
        execute_plan({**body, "plan_hash": "wrong"})
    assert not called and not cfg.output_root.exists()


# 验证知识、分析记忆和控制操作分别计数。
def test_knowledge_counts_analytical_memory_and_control_separate():
    cost, _ = summarize_usage(
        {
            "detector_tool_calls": 2,
            "provenance_tool_calls": 3,
            "knowledge_retrieval_calls": 4,
            "memory_retrieval_calls": 5,
            "control_actions": 6,
            "memory_write_operations": 7,
        }
    )
    assert cost["analytical_tool_calls"] == 9 and cost["memory_retrieval_calls"] == 5
    with pytest.raises(ValueError):
        summarize_usage(
            {
                "detector_tool_calls": 2,
                "provenance_tool_calls": 3,
                "knowledge_retrieval_calls": 4,
                "analytical_tool_calls": 8,
            }
        )
