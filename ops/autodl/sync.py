#!/usr/bin/env python3
# 暂存小型源码发布包，并可同步到新的服务器版本目录。
"""Stage small source files; optionally rsync a new release. No activation or deletion."""

from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile

from common import config

# 限定源码发布允许收集的根目录。
ROOTS = [
    "ops",
    "baseline",
    "src",
    "configs",
    "scripts",
    "prompts",
    "resources/attack",
    "licenses",
]
EXTENSIONS = {".py", ".sh", ".toml", ".yaml", ".yml", ".json", ".txt"}
# 列出发布包必须保留的许可证和来源声明。
SOURCE_NOTICES = {
    "LICENSE",
    "LICENSE.txt",
    "LICENSE.md",
    "NOTICE",
    "NOTICE.txt",
    "THIRD_PARTY.md",
    "THIRD_PARTY_NOTICES.md",
    "README.md",
    "USAGE.md",
}
# 排除发布目录中的依赖、缓存与私有数据。
EXCLUDED = {
    "__pycache__",
    ".git",
    "hidden",
    "Ground_Truth",
    "data",
    "artifacts",
    "outputs",
    "runs",
    "checkpoints",
    "envs",
    ".venv",
    "node_modules",
    "development",
}


# 按源码白名单复制文件并生成发布指纹清单。
def stage_source(source, stage):
    source = source.resolve()
    files = [
        source / "pyproject.toml",
        source / "src/main.py",
        source / "docs/detector-source-manifest.json",
    ]
    files.extend(source / name for name in SOURCE_NOTICES)
    for root in ROOTS:
        base = source / root
        if base.exists():
            files.extend(base.rglob("*"))
    manifest = {}
    # 按发布白名单过滤文件，复制源码并计算指纹。
    for file in sorted(set(files)):
        rel = file.relative_to(source)
        # Check symlinks only INSIDE source, not canonical OS ancestors (/tmp on macOS).
        parents = [source.joinpath(*rel.parts[:i]) for i in range(1, len(rel.parts))]
        if (
            rel.parts[:2] == ("configs", "local")
            or file.is_symlink()
            or (
                rel.parts[:2] == ("resources", "attack")
                and file.suffix == ".json"
                and file.name != "SOURCE_MANIFEST.json"
            )
            or not file.is_file()
            or (file.suffix not in EXTENSIONS and file.name not in SOURCE_NOTICES)
            or any(x in EXCLUDED for x in rel.parts)
            or any(x.is_symlink() for x in parents)
        ):
            continue
        if file.stat().st_size > 2 * 1024 * 1024:
            raise ValueError(f"oversized source requires review: {rel}")
        if any(x in file.name.lower() for x in ("secret", ".local.", "credential")):
            continue
        dest = stage / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, dest)
        manifest[str(rel)] = hashlib.sha256(dest.read_bytes()).hexdigest()
    (stage / "source-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


# 生成本地发布暂存包，或按参数同步指定版本。
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config")
    p.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--release", help="unique reviewed release name")
    p.add_argument(
        "--stage-only",
        type=Path,
        help="create local staging directory; no SSH/config needed",
    )
    p.add_argument("--apply", action="store_true")
    a = p.parse_args()
    if a.stage_only:
        if a.apply:
            p.error("--stage-only and --apply are mutually exclusive")
        a.stage_only.mkdir(parents=True, exist_ok=False)
        files = stage_source(a.source, a.stage_only)
        print(f"Staged {len(files)} source files at {a.stage_only}; no network used.")
        return
    if not a.config or not a.release:
        p.error("--config and --release required for synchronization")
    c = config(a.config)
    alias = c.get("ssh_alias", "")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", alias):
        p.error("configure a confirmed SSH Host alias; raw SSH command is not accepted")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", a.release):
        p.error("invalid release name")
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", c["code_root"]):
        p.error("remote code_root must be a simple absolute path")
    with tempfile.TemporaryDirectory(prefix="apt-code-") as tmp:
        stage = Path(tmp)
        manifest = stage_source(a.source, stage)
        remote = c["code_root"] + "/" + a.release
        destination = f"{alias}:{remote}/"
        ssh = [
            "ssh",
            "-p",
            str(c.get("ssh_port", 22)),
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
        ]
        cmd = ["rsync", "-rlt", "--checksum", "--itemize-changes", "-e", " ".join(ssh)]
        if not a.apply:
            cmd += ["--dry-run"]
        else:
            # Atomic mkdir refuses existing releases, including interrupted uploads.
            subprocess.run(ssh + [alias, "mkdir -m 700 " + remote], check=True)
        cmd += [str(stage) + "/", destination]
        print(
            f"{len(manifest)} source files; target {destination}; apply={a.apply}",
            flush=True,
        )
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
