# 回归测试：训练指标绘图、恢复与凭据过滤。
import json
import pytest
from runtime_metrics import (
    append_metrics,
    plot_metrics,
    record_run,
    resume_metrics,
)


# 验证零损失与负损失可绘图并正确恢复遥测。
def test_zero_negative_loss_plots_and_resume(tmp_path):
    for step, value in enumerate([1.0, 0.0, -1.0], 1):
        append_metrics(
            tmp_path,
            {"algorithm": "dec_grpo", "step": step, "loss": value, "reward_mean": step},
        )
    paths = plot_metrics(tmp_path)
    assert len(paths) == 2
    assert (tmp_path / "figures/loss.png").read_bytes().startswith(b"\x89PNG")
    assert not (tmp_path / "figures/loss.pdf").exists()
    resume_metrics(tmp_path, 2)
    rows = [
        json.loads(x)
        for x in (tmp_path / "metrics/history.jsonl").read_text().splitlines()
    ]
    assert [r["loss"] for r in rows] == [1.0, 0.0]
    assert len(list((tmp_path / "metrics").glob("discarded-*.json"))) == 1
    resume_metrics(tmp_path, 0)
    assert not (tmp_path / "figures/loss.png").exists()
    with pytest.raises(FloatingPointError):
        append_metrics(tmp_path, {"step": 3, "loss": float("nan")})


# 验证调用元数据保留配置但不记录凭据。
def test_invocation_metadata_preserves_config_without_credentials(tmp_path):
    config = {
        "seed": 42,
        "lora_rank": 16,
        "database": {"password": "private"},
        "nested": {"api_key": "private", "batch_size": 8},
    }
    a = record_run(tmp_path, config, stage="sft", identity={"dataset_hash": "example"})
    b = record_run(tmp_path, config, stage="sft", identity={"dataset_hash": "example"})
    assert a != b and a.exists()
    text = a.read_text()
    assert "private" not in text
    data = json.loads(text)
    assert data["config"]["lora_rank"] == 16 and data["seed"] == 42
    assert "src/runtime_metrics.py" in data["source_hashes"]
    assert "src/learning/trajectory_generation/generate.py" in data["source_hashes"]
    assert "src/learning/sft.py" in data["source_hashes"]
    assert "scripts/run_agent.py" in data["source_hashes"]
