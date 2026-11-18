"""Public source releases must run without private design documents."""

import importlib.util
import json
import shutil

from apt_agent.context import load_prompt
from config import bundled_identity, load_profile
import storage


def test_runtime_resources_without_private_docs(tmp_path, monkeypatch):
    repository = storage.resource_root()
    shutil.copytree(repository / "configs", tmp_path / "configs")
    shutil.copytree(repository / "prompts", tmp_path / "prompts")
    monkeypatch.setattr(storage, "ROOT", tmp_path)
    storage._agent_defaults.cache_clear()
    try:
        assert storage.agent_defaults()
        assert load_profile("velox")
        assert load_prompt("agent")
        assert load_prompt("history_compaction")
        identity = bundled_identity()
        assert identity["source_hash"]
        assert identity["profiles"]
        assert "manifest_hash" not in identity
        assert "integration_hash" not in identity
        assert not (tmp_path / "docs").exists()
    finally:
        storage._agent_defaults.cache_clear()


def test_release_staging_excludes_private_docs(tmp_path, monkeypatch):
    operations = storage.resource_root() / "ops/autodl"
    monkeypatch.syspath_prepend(str(operations))
    spec = importlib.util.spec_from_file_location("source_sync", operations / "sync.py")
    sync = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync)
    source, release = tmp_path / "source", tmp_path / "release"
    release.mkdir()
    for name in (
        "src/main.py",
        "configs/agent.yaml",
        "prompts/agent.txt",
        "prompts/history_compaction.txt",
        "docs/detector-source-manifest.json",
        "docs/private.md",
    ):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    manifest = sync.stage_source(source, release)
    assert set(manifest) == {
        "src/main.py",
        "configs/agent.yaml",
        "prompts/agent.txt",
        "prompts/history_compaction.txt",
    }
    assert not (release / "docs").exists()
    assert json.loads((release / "source-manifest.json").read_text()) == manifest


# 用途：验证发布工作流是合法 YAML，且 shell 命令未被冒号等字符误解析成映射。
# 输入：仓库中受版本控制的工作流；返回：None，解析失败或 run 不是字符串时失败。
def test_published_workflow_commands_are_yaml_strings():
    from pathlib import Path
    import yaml

    root = Path(__file__).resolve().parents[1]
    workflow = yaml.safe_load((root / ".github/workflows/source.yml").read_text())
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            if "run" in step:
                assert isinstance(step["run"], str)
