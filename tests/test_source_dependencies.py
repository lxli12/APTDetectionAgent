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


# 固定已确认的业务模块，防止再次引入未批准的平行入口。
def test_approved_source_layout_and_shell_only_scripts():
    expected = {
        "main.py",
        "config.py",
        "storage.py",
        "runtime_metrics.py",
        "apt_agent/loop.py",
        "apt_agent/policy.py",
        "apt_agent/context.py",
        "apt_agent/memory.py",
        "env/environment.py",
        "env/schemas.py",
        "env/tools.py",
        "env/tool_server.py",
        "env/knowledge.py",
        "env/trace.py",
        "preprocessing/datasets.py",
        "preprocessing/graphs.py",
        "preprocessing/features.py",
        "detectors/models.py",
        "detectors/training.py",
        "detectors/inference.py",
        "detectors/service.py",
        "learning/trajectory_generation/generate.py",
        "learning/trajectory_generation/filter.py",
        "learning/sft_dataset.py",
        "learning/sft.py",
        "learning/rl.py",
        "learning/dec_grpo.py",
        "evaluation/ground_truth.py",
        "evaluation/detection_metrics.py",
        "evaluation/system_metrics.py",
    }
    actual = {
        str(p.relative_to(ROOT / "src"))
        for p in (ROOT / "src").rglob("*.py")
        if p.name != "__init__.py"
    }
    assert actual == expected
    assert all(p.suffix == ".sh" for p in (ROOT / "scripts").iterdir() if p.is_file())


# 通用脚本只转发公开命令，不夹带服务器队列或数据库身份。
def test_detector_shell_forwards_cli_without_server_configuration(tmp_path):
    import os
    import subprocess

    recorder = tmp_path / "python-recorder"
    recorder.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$ARGUMENTS"\n')
    recorder.chmod(0o700)
    arguments = tmp_path / "arguments.txt"
    env = {**os.environ, "PYTHON": str(recorder), "ARGUMENTS": str(arguments)}
    subprocess.run(
        [
            "bash",
            str(ROOT / "scripts/run_detectors.sh"),
            "prepare",
            "--config",
            "a config.yaml",
            "--split",
            "agent_train",
        ],
        env=env,
        check=True,
        cwd=tmp_path,
    )
    assert arguments.read_text().splitlines() == [
        "-m",
        "main",
        "detector",
        "prepare",
        "--config",
        "a config.yaml",
        "--split",
        "agent_train",
    ]


# 模型训练模块不承担机器队列、凭据装配或暂停文件处理。
def test_training_has_no_machine_scheduler():
    source = (ROOT / "src/detectors/training.py").read_text()
    assert not any(
        marker in source
        for marker in (
            "SCHEDULER",
            "pause-request.json",
            "parallel_capacity",
            "apt_cadets_prepare",
            "jobs/detectors",
            "single_disk_gib",
        )
    )
    assert not (ROOT / "configs/detectors/queue.yaml").exists()


# 核心实现新增或修改语句时必须同步维护中文说明。
def test_core_statements_keep_chinese_comments():
    import re

    roots = [ROOT / "src/apt_agent", ROOT / "src/learning"]
    for path in [p for root in roots for p in root.rglob("*.py")]:
        source = path.read_text()
        lines = source.splitlines()
        assert re.search(r"[\u4e00-\u9fff]", lines[0]), path
        # 续行中的实参、字段及条件也需要说明；字符串正文与纯定界符除外。
        import io
        import tokenize

        string_lines = set()
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.STRING and token.end[0] > token.start[0]:
                string_lines.update(range(token.start[0], token.end[0] + 1))
        for index, line in enumerate(lines):
            text = line.strip()
            if (
                not text
                or text.startswith(("#", chr(34) * 3, chr(39) * 3))
                or index + 1 in string_lines
                or not re.search(r"[A-Za-z0-9_]", text)
            ):
                continue
            preceding = lines[index - 1] if index else ""
            comment = (
                line.split("#", 1)[1]
                if "#" in line
                else preceding if preceding.lstrip().startswith("#") else ""
            )
            assert re.search(r"[\u4e00-\u9fff]", comment), (path, index + 1)
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.stmt):
                continue
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue
            line = lines[node.lineno - 1]
            previous = lines[node.lineno - 2] if node.lineno > 1 else ""
            comment = (
                line.split("#", 1)[1]
                if "#" in line
                else (
                    previous.lstrip().removeprefix("#")
                    if previous.lstrip().startswith("#")
                    else ""
                )
            )
            assert re.search(r"[\u4e00-\u9fff]", comment), (path, node.lineno)


# 并发在命令层展开，训练接口保持单任务职责；不依赖真实 GPU。
@pytest.mark.parametrize("workers", [1, 3])
def test_detector_cli_owns_parallel_execution(monkeypatch, capsys, workers):
    from types import SimpleNamespace
    import main

    config = SimpleNamespace(
        workers=workers, executor="process", registry_hash="fixture"
    )
    calls = []
    monkeypatch.setattr(main, "detectorctl_load_config", lambda path: config)
    monkeypatch.setattr(main, "gate", lambda *args: calls.append("gate"))
    monkeypatch.setattr(main, "jobs", lambda *args: iter(["a", "b"]))
    monkeypatch.setattr(main, "prepare_one", lambda cfg, job: {"job": job})
    monkeypatch.setattr(main, "execute", lambda *args: calls.append("serial") or [])

    class Pool:
        def __init__(self, max_workers, mp_context):
            calls.append((max_workers, mp_context.get_start_method()))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, function, jobs):
            return map(function, jobs)

    monkeypatch.setattr(main, "ProcessPoolExecutor", Pool)
    assert main.detectorctl_main(["prepare", "--config", "fixture.yaml"]) == 0
    if workers == 1:
        assert calls == ["serial"]
    else:
        assert calls == ["gate", (3, "spawn")]
        assert '"job": "b"' in capsys.readouterr().out
