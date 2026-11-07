#!/usr/bin/env python3
# 规划或创建数据盘目录，并输出对应 shell 环境变量。
"""Plan/init data directories or print shell exports. Never installs dependencies."""

from pathlib import Path
import argparse
import json
import shlex

from common import check_mount, config, environment

# 解析目录规划、初始化或环境变量输出操作。
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--config", required=True)
p.add_argument("action", choices=["plan", "init", "env"])
a = p.parse_args()
c = config(a.config)
# 按所选操作输出 shell 变量，或检查挂载并创建私有目录。
if a.action == "env":
    for k, v in environment(c).items():
        print(f"export {k}={shlex.quote(v)}")
else:
    if a.action == "init":
        check_mount(c)
        # The administrator must assign distinct owners/groups before running jobs.
        # 初始化只建公共运行目录；各阶段在真正执行时创建自己的产物目录。
        for key in ("venv", "cache", "tmp", "results"):
            Path(c["paths"][key]).mkdir(parents=True, exist_ok=True, mode=0o700)
    print(json.dumps(c["paths"], indent=2))
