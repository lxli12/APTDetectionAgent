#!/usr/bin/env python3
# 以运行角色身份检查指定私有目录的访问拒绝情况。
"""Run AS agent/teacher/tool/trainer UID; verify denial of audited sensitive roots.

Admin must first establish that every listed path exists. A negative access check
alone cannot distinguish missing files from denied files or find unlisted copies.
"""

from pathlib import Path
import argparse
import os

# 读取管理员已审计的私有目录列表。
p = argparse.ArgumentParser(description=__doc__)
p.add_argument(
    "--deny",
    action="append",
    required=True,
    type=Path,
    help="repeat for GT, upstream full checkout, evaluator rewards, attack metadata",
)
a = p.parse_args()
# 禁止以可绕过文件权限的 root 身份执行拒绝访问检查。
if os.geteuid() == 0:
    p.exit(1, "Root bypasses DAC; run under the actual unprivileged service UID.\n")
failed = []
# 逐目录检查读取与遍历权限，记录任何可访问路径。
for path in a.deny:
    if not path.is_absolute():
        p.error("deny paths must be absolute and administrator-audited")
    # Directory search permission leaks known filenames even without list permission.
    if os.access(path, os.R_OK) or os.access(path, os.X_OK):
        failed.append(str(path))
# 存在可访问的私有目录时返回失败状态。
if failed:
    p.exit(1, "Sensitive paths accessible: " + ", ".join(failed) + "\n")
print(
    "Listed paths are inaccessible to this UID. Audit copies, capabilities, ACLs, DB grants and IPC separately."
)
