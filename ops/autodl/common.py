# 提供标准库实现的服务器配置、挂载校验与环境变量工具。
"""Standard-library-only operations helpers. Config contains paths, never secrets."""

import json
from pathlib import Path
import subprocess

# 定义大型数据、缓存与运行产物的数据盘相对目录。
DEFAULT_PATHS = {
    "datasets": "datasets",
    "dumps": "dumps",
    "graphs": "graphs",
    "pgdata": "postgres/data",
    "pg_socket": "postgres/socket",
    "venv": "envs/runtime",
    "upstream_env": "envs/detectors",
    "conda_pkgs": "cache/conda",
    "cache": "cache",
    "hf": "cache/huggingface",
    "pip": "cache/pip",
    "torch": "cache/torch",
    "tmp": "tmp",
    "models": "models",
    "artifacts": "artifacts/train",
    "sealed_artifacts": "sealed/artifacts",
    "trajectories": "trajectories",
    "checkpoints": "checkpoints",
    "logs": "logs",
    "results": "result",
    "hidden": "evaluator-private",
    "freeze": "sealed/freeze",
}


# 读取并校验已确认的数据盘和源码路径配置。
def config(file):
    c = json.loads(Path(file).read_text())
    for key in ("data_mount", "data_root", "code_root"):
        value = c[key]
        if (
            not isinstance(value, str)
            or not value.startswith("/")
            or "CONFIRM" in value
        ):
            raise ValueError(f"{key}: supply a confirmed absolute path")
        c[key] = str(Path(value).resolve())
    root = Path(c["data_root"])
    mount = Path(c["data_mount"])
    if mount == Path("/") or root == mount or mount not in root.parents:
        raise ValueError("data_root must be strictly below a non-root data_mount")
    overrides = c.get("paths", {})
    if set(overrides) - set(DEFAULT_PATHS):
        raise ValueError("unknown path override")
    c["paths"] = {
        k: str(Path(overrides.get(k, root / v)).resolve())
        for k, v in DEFAULT_PATHS.items()
    }
    for k, v in c["paths"].items():
        if root not in Path(v).parents:
            raise ValueError(f"{k}: resolved path escapes data_root")
    for key in ("ssh_port", "pg_port"):
        if not 1 <= int(c.get(key, 22 if key == "ssh_port" else 5432)) <= 65535:
            raise ValueError(f"invalid {key}")
    return c


# 执行带超时的命令并捕获文本输出。
def run(args, **kwargs):
    return subprocess.run(args, text=True, capture_output=True, timeout=30, **kwargs)


# 检查指定挂载点真实存在且不属于系统根文件系统。
def check_mount(c):
    """Fail closed: bind mounts accepted by findmnt; root filesystem rejected."""
    mount = Path(c["data_mount"])
    if not mount.is_dir():
        raise ValueError("confirmed data mount does not exist")
    result = run(["findmnt", "-J", "-T", str(mount), "-o", "TARGET,SOURCE,FSTYPE"])
    if result.returncode:
        raise ValueError("findmnt failed")
    info = json.loads(result.stdout)["filesystems"][0]
    if Path(info["target"]).resolve() != mount:
        raise ValueError(
            "data_mount is not an exact mount point (refuse system disk fallback)"
        )
    if info.get("fstype") in {"tmpfs", "ramfs", "overlay", "squashfs"}:
        raise ValueError(
            "data mount is ephemeral/memory/overlay, not a confirmed data disk"
        )
    if mount.stat().st_dev == Path("/").stat().st_dev:
        raise ValueError("data mount uses the root filesystem device")
    for value in c["paths"].values():
        ancestor = Path(value)
        while not ancestor.exists():
            ancestor = ancestor.parent
        if ancestor.stat().st_dev != mount.stat().st_dev:
            raise ValueError("a data path crosses onto a different filesystem")
    return info


# 根据数据盘布局生成运行目录与缓存环境变量。
def environment(c):
    p = c["paths"]
    return {
        "APT_DATA_ROOT": c["data_root"],
        "APT_MODEL_ROOT": p["models"],
        "APT_ARTIFACT_ROOT": p["artifacts"],
        "APT_TRAJECTORY_ROOT": p["trajectories"],
        "APT_CHECKPOINT_ROOT": p["checkpoints"],
        "APT_RESULT_ROOT": p["results"],
        "HF_HOME": p["hf"],
        "HF_HUB_CACHE": p["hf"] + "/hub",
        "HF_DATASETS_CACHE": p["hf"] + "/datasets",
        "PIP_CACHE_DIR": p["pip"],
        "TORCH_HOME": p["torch"],
        "TORCH_EXTENSIONS_DIR": p["cache"] + "/torch_extensions",
        "TRITON_CACHE_DIR": p["cache"] + "/triton",
        "CUDA_CACHE_PATH": p["cache"] + "/cuda",
        "XDG_CACHE_HOME": p["cache"],
        "CONDA_PKGS_DIRS": p["conda_pkgs"],
        "CONDA_ENVS_PATH": str(Path(p["upstream_env"]).parent),
        "TMPDIR": p["tmp"],
        "WANDB_DIR": p["logs"],
        "WANDB_MODE": "offline",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
