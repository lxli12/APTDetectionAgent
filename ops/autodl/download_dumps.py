# 支持官方数据库转储的断点下载、来源校验与下载互斥。
"""Resumable official PIDSMaker Drive dumps; credentials read only from a file."""

from pathlib import Path
import argparse
import datetime as dt
import email.parser
import fcntl
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

# File IDs from PIDSMaker download_datasets.sh, commit
# 32602734bc9f896be5fc0f03f0a185c967cd6624 (official UBC provenance repository).
FILES = {
    "trace_e3": "1xZNBbhWQO0xGVBsg6ujdPh9UMUXiUQQd",
    "cadets_e5": "1Xiq7w0Ofz4jZG2PVFuNqi_i0fm28kRcT",
    "fivedirections_e5": "1EkxlbReJgMHW4TwAypPggQBA-RTRVxs4",
}
SOURCE = "https://github.com/ubc-provenance/PIDSMaker/blob/32602734bc9f896be5fc0f03f0a185c967cd6624/download_datasets.sh"


# 通过临时文件原子保存下载状态。
def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


# 从私有凭据文件读取令牌并以受限 curl 请求获取响应。
def request(url, token_file, headers=None):
    if token_file.stat().st_mode & 0o077:
        raise ValueError("credential file must be private")
    token = token_file.read_text().strip()
    if not token or "\n" in token or "\r" in token:
        raise ValueError("invalid credential file")
    # curl bounds the complete request, including repeated DNS addresses.
    # Authorization goes through stdin, never argv, URLs, or logs.
    if not re.fullmatch(r"[A-Za-z0-9._-]+", token):
        raise ValueError("invalid credential characters")
    with tempfile.TemporaryDirectory(
        prefix="apt-drive-", dir=token_file.parent
    ) as temporary:
        headers_path = Path(temporary) / "headers"
        command = [
            "curl",
            "--config",
            "-",
            "--silent",
            "--show-error",
            "--connect-timeout",
            "10",
            "--max-time",
            "180",
            "--dump-header",
            str(headers_path),
            url,
        ]
        for key, value in (headers or {}).items():
            command += ["--header", f"{key}: {value}"]
        result = subprocess.run(
            command,
            input=f'header = "Authorization: Bearer {token}"\n'.encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=190,
        )
        if result.returncode:
            raise OSError(f"HTTP transport failed (curl exit {result.returncode})")
        blocks = headers_path.read_text().strip().split("\n\n")
        lines = blocks[-1].splitlines()
        status = int(lines[0].split()[1])
        response_headers = email.parser.Parser().parsestr("\n".join(lines[1:]))
        if status >= 400:
            raise urllib.error.HTTPError(
                url, status, "Drive request failed", response_headers, None
            )
        response = io.BytesIO(result.stdout)
        response.status = status
        response.headers = response_headers
        return response


# 核验远端身份、续传转储并验证下载文件完整性。
def fetch(name, output, token_file):
    base = "https://www.googleapis.com/drive/v3/files/" + FILES[name]
    meta_path = output / (name + ".download.json")
    with request(
        base + "?fields=id,name,size,md5Checksum,modifiedTime", token_file
    ) as response:
        remote = json.load(response)
    if remote["id"] != FILES[name] or remote["name"] != name + ".dump":
        raise ValueError("unexpected remote identity")
    size = int(remote["size"])
    if size <= 0 or not re.fullmatch("[0-9a-f]{32}", remote.get("md5Checksum", "")):
        raise ValueError("remote size/checksum missing")
    if meta_path.exists() and json.loads(meta_path.read_text())["remote"] != remote:
        raise ValueError("remote changed; existing partial preserved")
    metadata = {"remote": remote, "source": SOURCE, "verified": False}
    save(meta_path, metadata)
    part = output / (name + ".dump.part")
    final = output / (name + ".dump")
    if final.exists():
        part = final
    offset = part.stat().st_size if part.exists() else 0
    if offset > size or (final.exists() and offset != size):
        raise ValueError("unexpected existing file size; preserved")
    chunk = 32 * 1024 * 1024
    # 按当前位置请求剩余字节并核验范围响应，避免错误追加。
    while offset < size:
        end = min(offset + chunk, size) - 1
        # Buffer only one bounded chunk. Never append an HTTP error, HTML or
        # full-body response when the server ignores Range.
        with request(
            base + "?alt=media", token_file, {"Range": f"bytes={offset}-{end}"}
        ) as response:
            expected_range = f"bytes {offset}-{end}/{size}"
            if (
                response.status != 206
                or response.headers.get("Content-Range") != expected_range
            ):
                raise ValueError("server did not honor exact requested range")
            data = response.read(end - offset + 2)
        if len(data) != end - offset + 1:
            raise OSError("incomplete chunk; retry from last durable offset")
        if offset == 0 and not data.startswith(b"PGDMP"):
            raise ValueError("not a PostgreSQL custom dump")
        with part.open("ab") as target:
            target.write(data)
            target.flush()
            os.fsync(target.fileno())
        offset += len(data)
        save(
            output / (name + ".progress.json"),
            {
                "bytes": offset,
                "total": size,
                "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            },
        )
    md5 = hashlib.md5()
    with part.open("rb") as source:
        for data in iter(lambda: source.read(8 * 1024 * 1024), b""):
            md5.update(data)
    if md5.hexdigest() != remote["md5Checksum"]:
        raise ValueError("checksum mismatch; file preserved for inspection")
    if part != final:
        part.replace(final)
    metadata.update(
        verified=True, verified_utc=dt.datetime.now(dt.timezone.utc).isoformat()
    )
    save(meta_path, metadata)
    print(name, "VERIFIED", size, flush=True)


# 锁定下载目录并按重试规则下载选定数据集。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=FILES, default=list(FILES))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # 锁定下载目录以防多个进程同时修改续传状态。
    with (args.output / ".apt-download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in args.datasets:
            for attempt in range(12):
                try:
                    fetch(name, args.output, args.token_file)
                    break
                except urllib.error.HTTPError as error:
                    print(name, "HTTP", error.code, "partial preserved", flush=True)
                    if error.code in (401, 403, 404):
                        return 2
                except (
                    OSError,
                    urllib.error.URLError,
                    subprocess.TimeoutExpired,
                ) as error:
                    print(name, type(error).__name__, "partial preserved", flush=True)
                time.sleep(min(5 * 2**attempt, 60))
            else:
                return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
