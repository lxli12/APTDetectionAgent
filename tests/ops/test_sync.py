# 回归测试：源码暂存、发布范围及资源传输计划。
"""Small temporary source staging checks; no SSH or installed packages required."""

from pathlib import Path
import tempfile
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ops/autodl"))
from sync import stage_source


# 验证源码发布范围与内置资源暂存规则。
class SyncTests(unittest.TestCase):
    # 验证发布包包含新包名和内置核心资源。
    def test_renamed_package_and_bundled_core_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            paths = [
                "pyproject.toml",
                "src/main.py",
                "docs/detector-source-manifest.json",
                "ops/build_knowledge.sh",
                "src/detectors/models.py",
                "baseline/__main__.py",
                "baseline/ocr_apt/LICENSE",
                "configs/detectors/profiles/velox.yml",
                "licenses/detectors/LICENSE",
                "NOTICE",
                "ops/autodl/README.md",
            ]
            for name in paths:
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture")
            stage = root / "stage"
            stage.mkdir()
            self.assertEqual(set(stage_source(source, stage)), set(paths))

    # 验证发布排除外部检出、标签与符号链接。
    def test_external_checkout_gt_and_symlinks_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            for name in [
                "PIDSMaker/module.py",
                "configs/local/connection.yaml",
                "src/apt_agent/Ground_Truth/labels.json",
            ]:
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("private")
            (source / "src/apt_agent/link.py").symlink_to(
                source / "PIDSMaker/module.py"
            )
            stage = root / "stage"
            stage.mkdir()
            self.assertEqual(stage_source(source, stage), {})


# 直接运行本文件时启动命令行入口。
if __name__ == "__main__":
    unittest.main()


# 验证知识资源包与源码发布范围分离。
def test_knowledge_bundles_separate_from_source(tmp_path):
    source = tmp_path / "source"
    for name in [
        "resources/attack/v19.2/enterprise.json",
        "resources/attack/v19.2/SOURCE_MANIFEST.json",
        "resources/attack/v19.2/LICENSE.txt",
        "development/private.py",
        "scripts/run_agent.sh",
    ]:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    stage = tmp_path / "stage"
    stage.mkdir()
    assert set(stage_source(source, stage)) == {
        "resources/attack/v19.2/SOURCE_MANIFEST.json",
        "resources/attack/v19.2/LICENSE.txt",
        "scripts/run_agent.sh",
    }


# 验证资源计划验证指纹且不连接服务器。
def test_asset_plan_hashes_and_never_connects(tmp_path, monkeypatch):
    from asset_plan import asset_plan
    import hashlib
    import json
    import subprocess

    root = tmp_path / "resources/attack/v19.2"
    root.mkdir(parents=True)
    (root / "enterprise.json").write_text("{}")
    (root / "SOURCE_MANIFEST.json").write_text(
        json.dumps(
            {
                "files": {
                    "enterprise.json": "sha256:" + hashlib.sha256(b"{}").hexdigest()
                }
            }
        )
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network")),
    )
    result = asset_plan(tmp_path, {"data_root": "/data/apt", "ssh_alias": "autodl"})
    assert result["destination"] == "/data/apt/assets/attack/v19.2"
    assert "--chmod=F444,D555" in result["commands"][1]
    (root / "enterprise.json").write_text("changed")
    import pytest

    with pytest.raises(ValueError):
        asset_plan(tmp_path, {"data_root": "/data/apt", "ssh_alias": "autodl"})
