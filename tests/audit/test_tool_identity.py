# 回归测试：工具进程通道的对端身份校验。
"""The production tool channel rejects unsafe or forged process identities."""

import struct
from unittest.mock import MagicMock, patch

import pytest

from tests.fixtures import fixture_environment
from env.tool_server import ToolWorker, RemoteEnvironment


# 验证正式工具进程在绑定套接字前拒绝同 UID 策略。
def test_production_worker_refuses_same_uid_before_binding(tmp_path):
    env, task = fixture_environment()
    worker = ToolWorker(env, task, tmp_path / "private")
    env.adapter.production = True
    with (
        patch("env.tool_server.sys.platform", "linux"),
        patch("env.tool_server.socket.SO_PEERCRED", 17, create=True),
        patch("env.tool_server.os.geteuid", return_value=1020),
        patch("env.tool_server.socket.socket") as socket,
    ):
        with pytest.raises(ValueError, match="distinct non-root"):
            worker.serve(tmp_path / "rpc.sock", 1020)
        socket.assert_not_called()


# 验证客户端发送任务前拒绝错误服务端身份。
def test_client_rejects_wrong_server_before_sending_task_data():
    _, task = fixture_environment()
    conn = MagicMock()
    conn.getsockopt.return_value = struct.pack("3i", 10, 1029, 1029)
    socket = MagicMock()
    socket.__enter__.return_value = conn
    with (
        patch("env.tool_server.sys.platform", "linux"),
        patch("env.tool_server.socket.SO_PEERCRED", 17, create=True),
        patch("env.tool_server.os.geteuid", return_value=1010),
        patch("env.tool_server.socket.socket", return_value=socket),
    ):
        with pytest.raises(ValueError, match="server UID mismatch"):
            RemoteEnvironment("/unused-test-path", task, expected_uid=1020)
        conn.makefile.assert_not_called()
