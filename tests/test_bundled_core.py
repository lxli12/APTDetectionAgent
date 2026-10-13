# 回归测试：内置核心组件配置与依赖闭包。
import ast
import json
import pytest
from config import ROOT, build_config, bundled_identity
from detectors.training import DetectorTrainer as BaseDetectorAdapter


# 验证核心配置不依赖外部检出且只含公开信息。
def test_core_configuration_is_checkout_independent_and_public(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name, encoder in [
        ("velox_edge_semantic", "none"),
        ("orthrus_ano_temporal_node", "tgn,graph_attention"),
    ]:
        adapter = BaseDetectorAdapter(
            name, "CADETS_E3", str(tmp_path / name), {"port": "5432"}, seed=3
        )
        cfg = adapter.cfg
        assert cfg.training.encoder.used_methods == encoder
        assert cfg.featurization.training_split == "train"
        assert cfg.training.seed == cfg.featurization.seed == 3
        assert cfg.database.port == 5432
        assert (
            not {"ground_truth_relative_path", "attack_to_time_window"}
            & cfg.dataset.keys()
        )
        assert not {"evaluation", "triage"} & cfg.keys()
        assert adapter.source_identity == bundled_identity()
    with pytest.raises(ValueError):
        build_config("orthrus", "CADETS_E3", tmp_path, {}, 0)


# 验证内置依赖闭包不引用外部上游或真实标签。
def test_bundled_dependency_closure_has_no_external_upstream_or_gt():
    # 合并后逐一检查原组件的全部定义，不因共享文件新增其他职责而漏检或误判。
    repository = ROOT.parent
    manifest = json.loads(
        (repository / "docs/detector-source-manifest.json").read_text()
    )
    assert manifest["repository"] == "https://github.com/ubc-provenance/PIDSMaker"
    assert len(manifest["files"]) < 40
    checked = 0
    for row in manifest["files"]:
        assert len(row["upstream_sha256"]) == 64
        path = repository / row["project_path"]
        text = path.read_text()
        assert row["upstream_path"] in text
        if path.suffix != ".py":
            continue
        tree = ast.parse(text)
        definitions = {
            n.name: n
            for n in tree.body
            if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for name in row["project_symbols"]:
            assert name in definitions, (row["path"], name)
            code = ast.get_source_segment(text, definitions[name])
            assert "nltk.download(" not in code
            assert "os.chdir(" not in code and "sys.path" not in code
            assert (
                "attack_to_time_window" not in code
                and "ground_truth_relative_path" not in code
            )
            for node in ast.walk(definitions[name]):
                if isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    assert not module.startswith(("pidsmaker", "pygod"))
                    assert not any(
                        part in module.split(".")
                        for part in ("labelling", "triage", "evaluation", "experiments")
                    )
                elif isinstance(node, ast.Import):
                    assert all(
                        not a.name.startswith(("pidsmaker", "pygod"))
                        for a in node.names
                    )
            checked += 1
    assert checked > 0


# 验证核心实现读取的配置属性均存在。
def test_core_read_config_attributes_exist(tmp_path):
    cfg = build_config("orthrus_non_snooped", "CADETS_E3", tmp_path, {})
    # Only paths read in the selected implementation, not alternative model cfgs.
    missing = set()
    manifest = json.loads(
        (ROOT.parent / "docs/detector-source-manifest.json").read_text()
    )
    for row in manifest["files"]:
        path = ROOT.parent / row["project_path"]
        if path.name == "config.py":
            continue
        if path.suffix != ".py":
            continue
        complete = ast.parse(path.read_text())
        tree = ast.Module(
            body=[
                n
                for n in complete.body
                if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                and n.name in row["project_symbols"]
            ],
            type_ignores=[],
        )
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute) or not isinstance(
                node.ctx, ast.Load
            ):
                continue
            parts = []
            value = node
            while isinstance(value, ast.Attribute):
                parts.append(value.attr)
                value = value.value
            if not isinstance(value, ast.Name) or value.id != "cfg":
                continue
            current = cfg
            try:
                for part in reversed(parts):
                    current = (
                        current[part]
                        if isinstance(current, dict)
                        else getattr(current, part)
                    )
            except (KeyError, TypeError):
                missing.add(".".join(reversed(parts)))
    # Generic persisted-model helpers are not called by the core pipeline.
    assert missing <= {"learning.sft._trained_models_dir"}


# 验证首次发布和缓存命中特征路径一致且不修改产物。
def test_published_feature_paths_match_cache_hit_without_mutating_artifact(tmp_path):
    from storage import ArtifactStore
    from config import bind_work_paths

    store = ArtifactStore(tmp_path / "store")
    with store.build("fixture_features", {}, {}) as (key, temporary):
        fresh = build_config("velox", "CADETS_E3", temporary / "prepared", {}, seed=12)
        (temporary / "data.txt").write_text("fixture")
    published, before = store.read(key)
    assert not temporary.exists()
    cached = build_config("velox", "CADETS_E3", tmp_path / "other-work", {}, seed=12)
    bind_work_paths(fresh, published / "prepared")
    bind_work_paths(cached, published / "prepared")
    assert fresh == cached
    assert str(temporary) not in json.dumps(fresh)
    assert fresh.featurization._model_dir == str(
        published / "prepared/featurization/models"
    )
    assert store.read(key)[1] == before
