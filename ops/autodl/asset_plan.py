#!/usr/bin/env python3
# 生成经校验的 ATT&CK 资源传输计划。
"""Print a verified ATT&CK asset transfer plan. Never contacts a server."""

from pathlib import Path
import argparse
import hashlib
import json
import re
import shlex

from common import config


# 校验资源版本、来源指纹与目标路径并组织传输命令。
def asset_plan(source, settings, version="v19.2"):
    if not re.fullmatch(r"v[0-9]+\.[0-9]+", version):
        raise ValueError("invalid asset version")
    alias = settings.get("ssh_alias", "")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", alias):
        raise ValueError("confirmed SSH alias required")
    target = Path(settings["data_root"]) / "assets" / "attack" / version
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", str(target)):
        raise ValueError("simple absolute data-disk path required")
    local = Path(source).resolve() / "resources" / "attack" / version
    manifest = json.loads((local / "SOURCE_MANIFEST.json").read_text())
    files = []
    for name, expected in manifest["files"].items():
        path = local / name
        if Path(name).name != name or path.is_symlink() or not path.is_file():
            raise ValueError(
                "asset must be a regular file inside the version directory"
            )
        actual = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"asset checksum mismatch: {name}")
        files.append(path)
    ssh = [
        "ssh",
        "-p",
        str(settings.get("ssh_port", 22)),
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
    ]
    # A new directory is mandatory. Existing immutable versions are never overwritten.
    commands = [
        shlex.join(ssh + [alias, f"mkdir -m 755 {target}"]),
        shlex.join(
            [
                "rsync",
                "-rlt",
                "--checksum",
                "--itemize-changes",
                "--chmod=F444,D555",
                "-e",
                shlex.join(ssh),
                *map(str, files),
                str(local / "SOURCE_MANIFEST.json"),
                f"{alias}:{target}/",
            ]
        ),
        shlex.join(ssh + [alias, f"chmod 555 {target}"]),
    ]
    return {
        "mode": "plan_only",
        "requires": "server preflight verifies data mount; parent assets/attack exists; run only after acceptance",
        "destination": str(target),
        "source_hashes": manifest["files"],
        "knowledge_sources": [
            str(target / p.name) for p in files if p.suffix == ".json"
        ],
        "commands": commands,
    }


# 读取服务器配置并打印资源传输计划。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--version", default="v19.2")
    args = parser.parse_args()
    print(
        json.dumps(asset_plan(args.source, config(args.config), args.version), indent=2)
    )


if __name__ == "__main__":
    main()
