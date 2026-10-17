"""通用Agent配置与CLI运行快照；不访问GPU、数据库或API。"""

from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from config import resolve_settings
from storage import save_settings
from main import agent_jobs_main as main


def shared():
    return yaml.safe_load(Path("configs/agent.yaml").read_text())


def arguments(tmp_path, **changes):
    args = dict(
        model="deepseek-v4-pro",
        overrides=[],
        seed=42,
        detector_seed=None,
        data_root=tmp_path,
        partition="CADETS_E3",
        run_id=None,
        detector_run="frozen-detectors",
        detector_config=tmp_path / "detectors.yaml",
    )
    return Namespace(**{**args, **changes})


def test_reuse_shared_config_across_datasets_models_and_seeds(tmp_path):
    config = shared()
    before = deepcopy(config)
    first = resolve_settings(
        config, arguments(tmp_path, overrides=["context.max_input_tokens=32768"])
    )
    second = resolve_settings(
        config,
        arguments(
            tmp_path,
            partition="THEIA_E3",
            seed=2026,
            model="local",
            overrides=["policy.base_model_path=/models/base"],
        ),
    )
    assert first["policy"]["seed"] == 42
    assert first["context"]["max_input_tokens"] == 32768
    assert second["policy"]["kind"] == "local"
    assert second["detector_seed"] == 2026
    assert second["evaluation"]["universe"].endswith("THEIA_E3.json")
    assert config == before
    assert not Path("configs/agent-cadets.yaml").exists()
    with pytest.raises(ValueError, match="unknown configuration"):
        resolve_settings(config, arguments(tmp_path, overrides=["context.typo=7"]))


def test_snapshot_preserves_resolved_settings_and_rejects_overwrite(tmp_path):
    settings = resolve_settings(shared(), arguments(tmp_path))
    save_settings(settings, tmp_path)
    save_settings(settings, tmp_path)
    assert yaml.safe_load((tmp_path / "config.yaml").read_text()) == settings
    with pytest.raises(ValueError, match="different experiment"):
        save_settings({**settings, "seed": 2026}, tmp_path)


def test_unified_cli_prepare_and_evaluate_uses_saved_configuration(
    tmp_path, monkeypatch
):
    import main as module
    import evaluation.system_metrics as evaluation

    captured = []
    monkeypatch.setattr(
        module,
        "prepare_agent_environment",
        lambda settings, *args: SimpleNamespace(run_id=settings["run_id"]),
    )
    monkeypatch.setattr(
        evaluation,
        "evaluate_agent_output",
        lambda settings, output: captured.append(settings) or {"complete": True},
    )
    output = tmp_path / "result"
    main(
        [
            "prepare",
            "--partition",
            "CADETS_E3",
            "--model",
            "deepseek-v4-pro",
            "--seed",
            "42",
            "--detector-run",
            "run",
            "--detector-config",
            str(tmp_path / "detector.yaml"),
            "--job",
            str(tmp_path / "job"),
            "--knowledge",
            str(tmp_path / "knowledge"),
            "--tool-uid",
            "1001",
            "--output",
            str(output),
        ]
    )
    # 评价不读取当前共享配置，即使指定不存在的配置路径也使用保存的参数。
    main(
        ["evaluate", "--output", str(output), "--config", str(tmp_path / "absent.yaml")]
    )
    assert captured[0]["seed"] == 42
    assert captured[0]["runtime"]["tool_uid"] == 1001
    with pytest.raises(SystemExit):
        main(["evaluate", "--output", str(output), "--seed", "2026"])
