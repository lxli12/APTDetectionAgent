"""SFT 与 RL 共享的训练身份、原子代际发布及中断采样管理。"""

# 模块关系：训练链路：任务／轨迹输入 → 本模块的生成、筛选、分词或优化 → 可恢复训练产物；复用同一调查接口，标签评价与模型输入分开。

import argparse
from dataclasses import dataclass
from pathlib import Path
import json
import math
import os
import shutil
import tempfile
import uuid

import yaml

from storage import atomic_json, digest, file_hash, load_yaml


def run_training_cli(train):
    """SFT 与 RL 共用配置读取入口，算法各自实现。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = load_yaml(args.config)
    train(config)


# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：字典（betas）。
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


# 用途：对目录中的训练资源生成可复现身份清单。
# 输入：root：所属组件的根目录或产物存储对象。
# 返回：digest(files)。
def tree_identity(root):
    root = Path(root).resolve()
    files = {
        str(p.relative_to(root)): file_hash(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    if not files:
        raise ValueError("empty training resource tree")
    return digest(files)


# ── 训练身份与输出目录 ──
# 用途：计算排除输出与恢复路径后的训练输入身份。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       files：需要计算身份的文件或目录集合；默认 ()。
#       trees：需要计算身份的文件或目录集合；默认 ()。
# 返回：字典（config_hash, files, trees）。
def training_identity(config, files=(), trees=()):
    fixed = {k: v for k, v in config.items() if k not in {"resume_from", "output"}}
    return {
        "config_hash": digest(fixed),
        "files": {key: file_hash(config[key]) for key in files},
        "trees": {key: tree_identity(config[key]) for key in trees},
    }


# 用途：将本次训练身份绑定到输出目录，拒绝混用不一致的训练产物。
# 输入：output：本阶段的输出位置。
#       identity：本阶段身份与上游依赖身份。
#       resuming：当前训练是否从检查点恢复。
# 返回：root。
def bind_output(output, identity, resuming):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "training_identity.json"
    if path.exists() and json.loads(path.read_text()) != identity:
        raise ValueError("training inputs changed")
    if not resuming and (
        (root / "recovery.json").exists()
        or (root / "rollouts").exists()
        or any((root / "checkpoints").glob("step-*/READY"))
    ):
        raise ValueError(
            "existing training requires an explicit verified resume checkpoint"
        )
    atomic_json(path, identity)
    return root


# 类型职责：以声明字段保存 TrainingPreparation 配置／状态；字段含义见下方逐项说明。
@dataclass(frozen=True)
class TrainingPreparation:
    # 字段：output — 本阶段的输出位置。
    output: Path
    # 字段：resume_path — 本次训练实际选定的恢复检查点路径。
    resume_path: Path | None
    # 字段：resume_manifest — 恢复检查点的已验证清单。
    resume_manifest: dict | None


# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       identity：本阶段身份与上游依赖身份。
# 返回类型：TrainingPreparation：TrainingPreparation(output=output, resume_path=entry[0]
# if entry else None, resume_manifest=entry[1] if entry else None)。
def prepare_training(config, identity) -> TrainingPreparation:
    """绑定训练输出，保存配置，并验证恢复身份和最新已提交代际。"""
    output = bind_output(config["output"], identity, bool(config.get("resume_from")))
    (output / "config.yaml").write_text(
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


# ── 检查点校验与发布 ──
# 用途：校验恢复指针、完整代际清单及训练身份。
# 输入：path：待读取、写入或核验的路径。
#       identity：本阶段身份与上游依赖身份。
# 返回：(path, manifest)。
def verify_checkpoint(path, identity):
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


# 用途：保存临时代际并原子发布检查点和恢复指针。
# 输入：output：本阶段的输出位置。
#       step：训练更新步或轮次。
#       identity：本阶段身份与上游依赖身份。
#       save：是否执行保存或保存回调。
# 返回：target。
def publish_checkpoint(output, step, identity, save):
    root = Path(output).resolve()
    directory = root / "checkpoints"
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
            handle = os.open(temporary, os.O_RDONLY)
            try:
                os.fsync(handle)
            finally:
                os.close(handle)
            os.replace(temporary, target)
            handle = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(handle)
            finally:
                os.close(handle)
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


# 用途：归档未完成的采样组，保留中断尝试来源。
# 输入：output：本阶段的输出位置。
#       run_ids：入选运行的唯一标识集合。
#       policy_hash：模型策略身份摘要。
# 返回：None；或 archive。
def archive_incomplete_group(output, run_ids, policy_hash):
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


# 输入：checkpoint：待读取或发布的检查点。
# 返回：None；具体状态／文件更新见下方执行步骤。
def validate_final_checkpoint(checkpoint):
    """检查选中检查点；实际路径由 training/summary.json 记录，不另建 final。"""
    if checkpoint is None or not Path(checkpoint).is_dir():
        raise ValueError("training did not produce a checkpoint")


# 用途：拒绝恢复到比已提交最新代际更早的检查点。
# 输入：output：本阶段的输出位置。
#       entry：当前处理的一条记录或序列元素。
#       identity：本阶段身份与上游依赖身份。
# 返回：None。
def require_latest_generation(output, entry, identity):
    if entry is None:
        return
    for candidate in (Path(output) / "checkpoints").glob("step-*"):
        if (candidate / "READY").is_file():
            _, manifest = verify_checkpoint(candidate, identity)
            if manifest["step"] > entry[1]["step"]:
                raise ValueError(
                    "resume must use latest committed generation; use recovery.json"
                )
