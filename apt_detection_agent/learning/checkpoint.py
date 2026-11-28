"""SFT 与 RL 共享的训练身份、原子代际发布及中断采样管理。"""

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import uuid

import yaml

from apt_detection_agent.utils.configuration import (
    MethodPaths,
    experiment_root,
    load_yaml,
)
from apt_detection_agent.utils.storage import (
    atomic_json,
    digest,
    file_hash,
    sync_directory,
)


@dataclass(frozen=True)
class TrainingPreparation:
    """保存训练输出目录及已核验的恢复代际。"""

    output: Path
    resume_path: Path | None
    resume_manifest: dict | None


def run_training_cli(train, method):
    """SFT 与 RL 共用配置读取入口，算法各自实现。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--datasets_name", required=True)
    parser.add_argument("--exp_name", required=True)
    args = parser.parse_args()
    config = load_yaml(args.config)
    config.update(
        datasets_name=args.datasets_name, exp_name=args.exp_name, method=method
    )
    train(config)


def prepare_training(config, identity) -> TrainingPreparation:
    """绑定训练输出，保存配置，并验证恢复身份和最新已提交代际。"""
    paths = MethodPaths(
        experiment_root(config["datasets_name"], config["exp_name"]), config["method"]
    )
    output = bind_output(paths.runtime, identity, bool(config.get("resume_from")))
    paths.results.mkdir(parents=True, exist_ok=True)
    (paths.results / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    )
    entry = (
        verify_checkpoint(config["resume_from"], identity)
        if config.get("resume_from")
        else None
    )
    require_latest_generation(output, entry, identity)
    return TrainingPreparation(
        output=output,
        resume_path=entry[0] if entry else None,
        resume_manifest=entry[1] if entry else None,
    )


def publish_checkpoint(output, step, identity, save):
    """完整保存模型和优化器后原子发布检查点及恢复指针。"""
    root = Path(output).resolve()
    directory = MethodPaths.from_method_directory(root).artifacts / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"step-{step:08d}"
    # 复用已校验代际，或在临时目录完整保存后发布新代际。
    if target.exists():
        verify_checkpoint(target, identity)
    else:
        temporary = Path(tempfile.mkdtemp(prefix=".pending-", dir=directory))
        try:
            save(temporary)
            checksums = {
                str(p.relative_to(temporary)): file_hash(p)
                for p in temporary.rglob("*")
                if p.is_file()
            }
            if not checksums:
                raise ValueError("empty checkpoint")
            atomic_json(
                temporary / "checkpoint_manifest.json",
                {"step": step, "identity": identity, "checksums": checksums},
            )
            (temporary / "READY").write_text("complete\n")
            for p in temporary.rglob("*"):
                if p.is_file():
                    with p.open("rb") as f:
                        os.fsync(f.fileno())
            sync_directory(temporary)
            os.replace(temporary, target)
            sync_directory(directory)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    atomic_json(
        root / "recovery.json",
        {
            "path": str(target),
            "manifest_hash": file_hash(target / "checkpoint_manifest.json"),
        },
    )
    return target


def archive_incomplete_group(output, run_ids, policy_hash):
    """归档未提交采样组，供恢复后从同一优化器代际重新采样。"""
    root = Path(output)
    existing = [
        root / "rollouts" / name
        for name in run_ids
        if (root / "rollouts" / name).exists()
    ]
    if not existing:
        return None
    archive = root / "aborted_groups" / uuid.uuid4().hex
    archive.mkdir(parents=True)
    atomic_json(
        archive / "reason.json",
        {
            "reason": "optimizer generation was not committed; entire group will be resampled",
            "next_policy_hash": policy_hash,
            "run_ids": run_ids,
        },
    )
    for path in existing:
        os.replace(path, archive / path.name)
    return archive


def validate_final_checkpoint(checkpoint):
    """检查选中检查点；实际路径由 results/<method>/summary.json 记录，不另建 final。"""
    if checkpoint is None or not Path(checkpoint).is_dir():
        raise ValueError("training did not produce a checkpoint")


def optimizer_options(config):
    """解析共享 AdamW 参数；配置覆盖值与实际优化器使用同一合同。"""
    options = {"weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1e-8}
    supplied = config.get("optimizer", {})
    if not isinstance(supplied, dict) or supplied.keys() - options.keys():
        raise ValueError("optimizer accepts only weight_decay, betas and eps")
    options.update(supplied)
    for key in ("weight_decay", "eps"):
        value = options[key]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0
            or (key == "eps" and value == 0)
        ):
            raise ValueError(f"invalid optimizer.{key}")
    betas = options["betas"]
    if (
        not isinstance(betas, (list, tuple))
        or len(betas) != 2
        or any(
            type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v < 1
            for v in betas
        )
    ):
        raise ValueError("optimizer.betas must contain two values in [0, 1)")
    return {**options, "betas": tuple(betas)}


def training_identity(config, files=(), trees=()):
    """固定恢复时不得改变的训练参数与输入资源。"""
    fixed = {k: v for k, v in config.items() if k != "resume_from"}
    return {
        "config_hash": digest(fixed),
        "files": {key: file_hash(config[key]) for key in files},
        "trees": {key: tree_identity(config[key]) for key in trees},
    }


def tree_identity(root):
    """计算训练资源目录内容身份。"""
    root = Path(root).resolve()
    files = {
        str(p.relative_to(root)): file_hash(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    if not files:
        raise ValueError("empty training resource tree")
    return digest(files)


def bind_output(output, identity, resuming):
    """绑定训练身份并防止无恢复配置覆盖既有训练。"""
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "training_identity.json"
    if path.exists() and json.loads(path.read_text()) != identity:
        raise ValueError("training inputs changed")
    if not resuming and (
        (root / "recovery.json").exists()
        or (root / "rollouts").exists()
        or any(
            (MethodPaths.from_method_directory(root).artifacts / "checkpoints").glob(
                "step-*/READY"
            )
        )
    ):
        raise ValueError(
            "existing training requires an explicit verified resume checkpoint"
        )
    atomic_json(path, identity)
    return root


def verify_checkpoint(path, identity):
    """核验完整检查点，恢复指针滞后时选择最新已提交代际。"""
    path = Path(path)
    if path.is_file():
        pointer = json.loads(path.read_text())
        path = Path(pointer["path"])
        if file_hash(path / "checkpoint_manifest.json") != pointer["manifest_hash"]:
            raise ValueError("recovery pointer changed")
        # 进程可能在代际提交后、恢复指针发布前退出。
        # 恢复时以已完成的同级代际为准，忽略未提交目录。
        completed = []
        for candidate in path.parent.glob("step-*"):
            if (candidate / "READY").is_file():
                verified, meta = verify_checkpoint(candidate, identity)
                completed.append((meta["step"], verified))
        if completed:
            path = max(completed, key=lambda item: item[0])[1]
    manifest = json.loads((path / "checkpoint_manifest.json").read_text())
    if not (path / "READY").is_file() or manifest["identity"] != identity:
        raise ValueError("checkpoint identity or completion mismatch")
    actual = {
        str(p.relative_to(path)): file_hash(p)
        for p in path.rglob("*")
        if p.is_file() and p.name not in {"checkpoint_manifest.json", "READY"}
    }
    if actual != manifest["checksums"]:
        raise ValueError("checkpoint files changed or incomplete")
    return path, manifest


def require_latest_generation(output, entry, identity):
    """拒绝从早于已提交输出的代际继续训练。"""
    if entry is None:
        return
    for candidate in (
        MethodPaths.from_method_directory(output).artifacts / "checkpoints"
    ).glob("step-*"):
        if (candidate / "READY").is_file():
            _, manifest = verify_checkpoint(candidate, identity)
            if manifest["step"] > entry[1]["step"]:
                raise ValueError(
                    "resume must use latest committed generation; use recovery.json"
                )
