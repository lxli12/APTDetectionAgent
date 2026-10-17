"""合并已发布缓存中完全相同的文件实体；保持路径、内容、权限和清单不变。"""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import time
import fcntl


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def open_files():
    paths = set()
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            for fd in (proc / "fd").iterdir():
                try:
                    paths.add(os.readlink(fd))
                except OSError:
                    pass
            for line in (proc / "maps").read_text().splitlines():
                fields = line.split(maxsplit=5)
                if len(fields) == 6:
                    paths.add(fields[5])
        except OSError:
            pass
    return paths


def merge(root, status):
    groups = defaultdict(list)
    for manifest in root.glob("*/manifest.json"):
        if not (manifest.parent / "READY").is_file():
            continue
        data = json.loads(manifest.read_text())
        for name, digest in data["checksums"].items():
            p = manifest.parent / name
            if (
                p.is_symlink()
                or not p.is_file()
                or not p.resolve().is_relative_to(manifest.parent.resolve())
            ):
                continue
            st = p.stat()
            if st.st_size >= 1024**2:
                groups[(digest, st.st_size, st.st_mode, st.st_uid, st.st_gid)].append(p)
    saved = count = 0

    def report(state):
        tmp = status.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {
                    "status": state,
                    "merged_files": count,
                    "reclaimed_bytes": saved,
                    "time_ns": time.time_ns(),
                },
                indent=2,
            )
            + "\n"
        )
        os.replace(tmp, status)

    report("verifying_and_deduplicating")
    for identity, paths in groups.items():
        if len({(p.stat().st_dev, p.stat().st_ino) for p in paths}) < 2:
            continue
        source = paths[0]
        if fingerprint(source) != identity[0]:
            raise ValueError("source checksum mismatch")
        for target in paths[1:]:
            if source.samefile(target):
                continue
            # 不碰打开的文件；持有发布锁，避免与缓存构建器竞争。
            if str(target) in open_files() or str(source) in open_files():
                continue
            artifact = next(p for p in target.parents if p.parent == root)
            with artifact.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                before = target.stat()
                if fingerprint(target) != identity[0]:
                    raise ValueError("target checksum mismatch")
                after = target.stat()
                if (before.st_ino, before.st_size, before.st_mtime_ns) != (
                    after.st_ino,
                    after.st_size,
                    after.st_mtime_ns,
                ):
                    raise ValueError("target changed during verification")
                temp = target.with_name(target.name + ".deduplicate")
                assert not temp.exists()
                os.link(source, temp)
                os.replace(temp, target)
                if before.st_nlink == 1:
                    saved += before.st_size
                count += 1
                report("verifying_and_deduplicating")
    report("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Deduplicate identical immutable cache files"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    args = parser.parse_args()
    merge(args.root, args.status)
