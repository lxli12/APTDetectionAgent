"""接口边界回归：防止合并文件再次引入循环导入、旧路径及空壳模型。"""

import ast
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_source_imports_and_dependency_direction():
    source = ROOT / "src"
    dependencies = {}
    for path in source.rglob("*.py"):
        module = ".".join(path.relative_to(source).with_suffix("").parts)
        tree = ast.parse(path.read_text())
        definitions_started = False
        dependencies[module] = set()
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                definitions_started = True
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                assert not definitions_started, (path, node.lineno)
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                (
                    "apt_agent",
                    "env",
                    "detectors",
                    "preprocessing",
                    "evaluation",
                    "learning",
                    "config",
                    "storage",
                    "runtime_metrics",
                    "protocol",
                )
            ):
                dependencies[module].add(node.module)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith(
                    "apt_agent.trajectory_generation"
                )
                assert node.module != "learning.trajectory_generation.sft_dataset"

    def visit(module, stack):
        assert module not in stack, " -> ".join(stack + [module])
        for dependency in dependencies.get(module, ()):
            visit(dependency, stack + [module])

    for module in dependencies:
        visit(module, [])


def test_model_constructors_reject_wrong_architecture():
    pytest.importorskip("torch_geometric")
    from detectors.models import VeloxModel, ORTHRUSModel, model_factory
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="LinearEncoder"):
        VeloxModel(encoder=object())
    with pytest.raises(ValueError, match="TGNEncoder"):
        ORTHRUSModel(encoder=object())
    config = SimpleNamespace(
        training=SimpleNamespace(encoder=SimpleNamespace(used_methods="unknown"))
    )
    with pytest.raises(ValueError, match="unsupported detector encoder"):
        model_factory(None, [], None, config, "cpu")
