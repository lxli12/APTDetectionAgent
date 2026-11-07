#!/usr/bin/env python3
# 在已确认的数据盘创建虚拟环境，并可按审阅锁文件安装依赖。
"""Create agent venv on the data disk; optional installation from a reviewed hash lock."""

from pathlib import Path
import argparse
import os
import subprocess

from common import check_mount, config, environment

# 读取环境创建参数，只有显式锁文件才启用依赖安装。
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--config", required=True)
p.add_argument(
    "--lock",
    type=Path,
    help="pip requirements with exact pins and hashes; explicitly enables network install",
)
a = p.parse_args()
c = config(a.config)
# 确认数据盘挂载后设置缓存和虚拟环境路径。
check_mount(c)
env = dict(os.environ, **environment(c))
venv = Path(c["paths"]["venv"])
for key in ("tmp", "pip"):
    Path(c["paths"][key]).mkdir(parents=True, exist_ok=True, mode=0o700)
# 缺少虚拟环境时创建，拒绝覆盖已有非环境目录。
if not (venv / "pyvenv.cfg").exists():
    if venv.exists() and any(venv.iterdir()):
        p.error("refuse to replace nonempty non-venv directory")
    subprocess.run(
        [c.get("python", "python3"), "-m", "venv", str(venv)], env=env, check=True
    )
# 按精确版本与哈希锁文件安装依赖。
if a.lock:
    subprocess.run(
        [
            str(venv / "bin/python"),
            "-m",
            "pip",
            "install",
            "--require-hashes",
            "-r",
            str(a.lock.resolve()),
        ],
        env=env,
        check=True,
    )
print(
    "Agent venv prepared. Bundled detector core needs a separate Python >=3.10 environment with pinned torch/PyG dependencies; no external PIDSMaker package install."
)
