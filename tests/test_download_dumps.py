# 回归测试：转储下载的续传、内容校验与原子发布。
"""Transport-independent resume and verification checks; run on AutoDL."""

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location(
    "download_dumps", Path("ops/autodl/download_dumps.py")
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


# 构造带响应头的内存下载响应。
def response(body, status=200, content_range=None):
    obj = io.BytesIO(body)
    obj.status = status
    obj.headers = {"Content-Range": content_range}
    return obj


# 替换下载传输层并提供固定内容与元数据。
def setup_transport(
    monkeypatch, body=b"PGDMP-test-data", ignored_range=False, bad_checksum=False
):
    remote = dict(
        id=module.FILES["trace_e3"],
        name="trace_e3.dump",
        size=str(len(body)),
        md5Checksum="0" * 32 if bad_checksum else hashlib.md5(body).hexdigest(),
    )
    ranges = []

    # 按请求类型返回模拟元数据或文件内容。
    def request(url, token, headers=None):
        if headers is None:
            return response(json.dumps(remote).encode())
        ranges.append(headers["Range"])
        start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        return response(
            body[start : end + 1],
            200 if ignored_range else 206,
            f"bytes {start}-{end}/{len(body)}",
        )

    monkeypatch.setattr(module, "request", request)
    return body, ranges


# 验证续传完成后校验内容并原子发布。
def test_resume_then_checksum_and_atomic_publish(tmp_path, monkeypatch):
    body, ranges = setup_transport(monkeypatch)
    (tmp_path / "trace_e3.dump.part").write_bytes(body[:7])
    module.fetch("trace_e3", tmp_path, tmp_path / "private-token")
    assert ranges == [f"bytes=7-{len(body)-1}"]
    assert (tmp_path / "trace_e3.dump").read_bytes() == body
    assert not (tmp_path / "trace_e3.dump.part").exists()
    assert json.loads((tmp_path / "trace_e3.download.json").read_text())["verified"]


# 验证服务端忽略范围请求时不错误追加数据。
def test_ignored_range_does_not_append(tmp_path, monkeypatch):
    body, _ = setup_transport(monkeypatch, ignored_range=True)
    part = tmp_path / "trace_e3.dump.part"
    part.write_bytes(body[:7])
    with pytest.raises(ValueError, match="range"):
        module.fetch("trace_e3", tmp_path, tmp_path / "private-token")
    assert part.read_bytes() == body[:7]


# 验证损坏的完整临时下载不被发布。
def test_corrupt_complete_part_is_not_published(tmp_path, monkeypatch):
    setup_transport(monkeypatch, bad_checksum=True)
    with pytest.raises(ValueError, match="checksum"):
        module.fetch("trace_e3", tmp_path, tmp_path / "private-token")
    assert not (tmp_path / "trace_e3.dump").exists()
    assert (tmp_path / "trace_e3.dump.part").exists()


# 验证非数据库转储响应被拒绝。
def test_non_dump_payload_rejected(tmp_path, monkeypatch):
    setup_transport(monkeypatch, body=b"<html>download-error</html>")
    with pytest.raises(ValueError, match="PostgreSQL"):
        module.fetch("trace_e3", tmp_path, tmp_path / "private-token")
    assert not (tmp_path / "trace_e3.dump.part").exists()


# 验证远端身份变化时保留已有部分下载。
def test_changed_remote_preserves_partial(tmp_path, monkeypatch):
    setup_transport(monkeypatch)
    part = tmp_path / "trace_e3.dump.part"
    part.write_bytes(b"PGDMP")
    (tmp_path / "trace_e3.download.json").write_text(
        json.dumps({"remote": {"id": "different"}})
    )
    with pytest.raises(ValueError, match="changed"):
        module.fetch("trace_e3", tmp_path, tmp_path / "private-token")
    assert part.read_bytes() == b"PGDMP"
