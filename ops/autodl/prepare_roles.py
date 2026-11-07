#!/usr/bin/env python3
# 准备服务器独立角色、目录权限与运行环境访问规则。
"""Prepare distinct Linux runtime identities and private work directories.

Does not authorize IPC, expose datasets, or claim full isolation acceptance.
"""

from pathlib import Path
import argparse
import json
import os
import pwd
import shutil
import subprocess
import sys

ROLES = ("agent", "tool", "teacher", "trainer", "evaluator")


# 校验数据盘与运行环境后配置各角色隔离资源。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "linux" or os.geteuid() != 0:
        parser.error("Linux root coordinator required")
    root = args.data_root.resolve(strict=True)
    code = args.code_root.resolve(strict=True)
    if not (root / "envs/runtime/pyvenv.cfg").is_file():
        parser.error("validated runtime venv required")
    roles = {}
    # 为各独立角色创建账户及其允许访问的目录。
    for role in ROLES:
        user = "apt-" + role
        work = root / "tmp" / "roles" / role
        try:
            identity = pwd.getpwnam(user)
        except KeyError:
            subprocess.run(
                [
                    "useradd",
                    "--system",
                    "--user-group",
                    "--no-create-home",
                    "--home-dir",
                    str(work),
                    "--shell",
                    "/usr/sbin/nologin",
                    user,
                ],
                check=True,
            )
            identity = pwd.getpwnam(user)
        if identity.pw_uid == 0 or identity.pw_gid == 0:
            raise ValueError("root identities forbidden")
        work.mkdir(parents=True, exist_ok=True)
        os.chown(work, identity.pw_uid, identity.pw_gid)
        work.chmod(0o700)
        roles[role] = {
            "user": user,
            "uid": identity.pw_uid,
            "gid": identity.pw_gid,
            "work": str(work),
        }
    if len({r["uid"] for r in roles.values()}) != len(ROLES):
        raise ValueError("roles must have distinct UIDs")
    private = root / "private"
    private.mkdir(exist_ok=True)
    os.chown(private, 0, roles["evaluator"]["gid"])
    private.chmod(0o710)
    metadata = private / "source-metadata"
    if metadata.is_dir():
        # Only this dedicated metadata tree, not databases or unrelated user files.
        for item in [metadata, *metadata.rglob("*")]:
            if item.is_symlink():
                raise ValueError("unexpected symlink in private metadata")
            os.chown(item, 0, roles["evaluator"]["gid"])
            item.chmod(0o750 if item.is_dir() else 0o640)
    evaluator = private / "evaluator"
    evaluator.mkdir(exist_ok=True)
    os.chown(evaluator, roles["evaluator"]["uid"], roles["evaluator"]["gid"])
    evaluator.chmod(0o700)
    # A real executable within the venv preserves pyvenv.cfg under -I, whereas
    # resolving its symlink into the old conda prefix silently selects old packages.
    source = root / "envs/runtime/bin/python"
    binary = source.parent / "python-isolated"
    if not binary.exists():
        shutil.copy2(source.resolve(strict=True), binary)
        os.chown(binary, 0, 0)
        binary.chmod(0o755)
    manifest = {
        "roles": roles,
        "python": str(binary),
        "code_root": str(code),
        "status": "IDENTITIES_PREPARED_NOT_FULL_ISOLATION_ACCEPTANCE",
    }
    (root / "envs/metadata").mkdir(parents=True, exist_ok=True)
    (root / "envs/metadata/roles.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
