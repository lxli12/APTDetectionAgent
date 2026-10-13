# 回归测试：通过模拟系统调用验证角色降权和隔离启动。
"""All identity/FD/fork calls mocked. Safe on a developer Mac; stdlib unittest."""

import importlib.util
import os
from pathlib import Path
import types
import unittest
from unittest.mock import patch, Mock

spec = importlib.util.spec_from_file_location(
    "autodl_launch", Path(__file__).resolve().parents[2] / "ops/autodl/launch.py"
)
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)


# 以模拟系统调用验证角色启动与降权流程。
class LaunchTests(unittest.TestCase):
    # 准备非特权身份与受信程序的测试配置。
    def setUp(self):
        self.identity = types.SimpleNamespace(
            pw_uid=1001, pw_gid=1002, pw_name="apt-agent", pw_dir="/work/agent"
        )
        self.spec = {
            "argv": ["/trusted/python", "-I", "-m", "main"],
            "cwd": "/work/agent",
            "log": "/work/agent/worker.log",
        }

    # 验证角色环境不继承凭据或注入变量。
    def test_environment_never_inherits_secrets_or_injection(self):
        with patch.dict(
            os.environ,
            {"API_KEY": "secret", "LD_PRELOAD": "/evil", "PYTHONPATH": "/evil"},
        ):
            env = launch.make_environment(
                self.spec, self.identity, "/receipt", "sha256:abc"
            )
        self.assertNotIn("API_KEY", env)
        self.assertNotIn("LD_PRELOAD", env)
        self.assertNotIn("PYTHONPATH", env)
        self.assertEqual(env["APT_EXPECTED_FREEZE_HASH"], "sha256:abc")

    # 验证API 密钥仅进入教师角色环境。
    def test_api_keys_only_enter_teacher_environment(self):
        path = Mock()
        path.stat.return_value = types.SimpleNamespace(st_mode=0o100600)
        path.read_text.return_value = '{"DEEPSEEK_API_KEY": "fixture"}'
        with patch.object(launch, "trusted_path", return_value=path):
            self.assertEqual(
                launch.teacher_credentials(
                    {"credentials_file": "/private/keys.json"}, "teacher"
                ),
                {"DEEPSEEK_API_KEY": "fixture"},
            )
            with self.assertRaises(ValueError):
                launch.teacher_credentials(
                    {"credentials_file": "/private/keys.json"}, "agent"
                )
            path.read_text.return_value = '{"LD_PRELOAD": "/evil"}'
            with self.assertRaises(ValueError):
                launch.teacher_credentials(
                    {"credentials_file": "/private/keys.json"}, "teacher"
                )
            path.stat.return_value.st_mode = 0o100644
            with self.assertRaises(ValueError):
                launch.teacher_credentials(
                    {"credentials_file": "/private/keys.json"}, "teacher"
                )

    # 验证启动器依次执行降权、关闭描述符、访问检查和程序替换。
    def test_exact_drop_then_close_then_deny_then_exec_order(self):
        calls = []

        # 生成记录调用顺序并返回指定结果的替身函数。
        def record(name, result=None):
            # 追加操作名称以核对系统调用顺序。
            def f(*args, **kwargs):
                calls.append(name)
                return result

            return f

        from contextlib import ExitStack

        with ExitStack() as stack:
            for name in (
                "no_new_privileges",
                "assert_unprivileged",
                "close_inherited_fds",
                "assert_denied",
            ):
                stack.enter_context(
                    patch.object(launch, name, side_effect=record(name))
                )
            for name in (
                "initgroups",
                "setgid",
                "setuid",
                "umask",
                "chdir",
                "dup2",
                "close",
                "execve",
            ):
                stack.enter_context(
                    patch.object(launch.os, name, side_effect=record(name))
                )
            stack.enter_context(
                patch.object(launch.os, "open", side_effect=record("open", 9))
            )
            stack.enter_context(
                patch.object(
                    launch.os,
                    "fstat",
                    return_value=types.SimpleNamespace(st_mode=0o100600, st_uid=1001),
                )
            )
            launch.worker_exec(self.spec, self.identity, ["/private/gt"], {})
        self.assertEqual(
            calls[:8],
            [
                "no_new_privileges",
                "initgroups",
                "setgid",
                "setuid",
                "assert_unprivileged",
                "umask",
                "close_inherited_fds",
                "assert_denied",
            ],
        )
        self.assertEqual(calls[-1], "execve")

    # 验证可访问私有根目录时隔离检查失败。
    def test_accessible_private_root_fails(self):
        with patch.object(launch.os, "access", return_value=True):
            with self.assertRaises(PermissionError):
                launch.assert_denied(["/private/gt"])

    # 验证隔离检查失败时不执行目标程序。
    def test_denial_failure_never_executes(self):
        from contextlib import ExitStack

        with ExitStack() as stack:
            for name in (
                "no_new_privileges",
                "assert_unprivileged",
                "close_inherited_fds",
            ):
                stack.enter_context(patch.object(launch, name))
            for name in ("initgroups", "setgid", "setuid", "umask"):
                stack.enter_context(patch.object(launch.os, name))
            stack.enter_context(
                patch.object(launch, "assert_denied", side_effect=PermissionError)
            )
            execute = stack.enter_context(patch.object(launch.os, "execve"))
            with self.assertRaises(PermissionError):
                launch.worker_exec(self.spec, self.identity, ["/private/gt"], {})
            execute.assert_not_called()

    # 验证非 Linux 或非管理员运行不派生进程。
    def test_non_linux_or_non_root_never_forks(self):
        with (
            patch.object(launch.sys, "platform", "darwin"),
            patch.object(launch.os, "fork") as fork,
        ):
            with self.assertRaises(PermissionError):
                launch.launch({}, "agent")
            fork.assert_not_called()

    # 验证完整冻结检查先于回执签发和进程派生。
    def test_full_freeze_precedes_issue_and_fork(self):
        calls = []
        api = types.SimpleNamespace()
        api.require_test_inputs = Mock(
            side_effect=lambda *a: calls.append("verify-full") or "sha256:ok"
        )
        api.issue_public_freeze_receipt = Mock(
            side_effect=lambda *a: calls.append("issue")
        )
        c = {
            "split_role": "agent_test",
            "freeze_inventory": "/private/test-inputs.json",
            "expected_freeze_hash": "sha256:ok",
            "private_roots": {"ground_truth": "/private"},
            "roles": {
                "agent": dict(
                    self.spec, user="apt-agent", public_receipt="/public/receipt"
                )
            },
        }
        with (
            patch("storage.require_test_inputs", api.require_test_inputs),
            patch(
                "env.tool_server.issue_public_freeze_receipt",
                api.issue_public_freeze_receipt,
            ),
            patch.object(launch, "trusted_path", side_effect=lambda p, **k: Path(p)),
            patch.object(launch.sys, "platform", "linux"),
            patch.object(launch.os, "geteuid", return_value=0),
            patch.object(launch, "validate_config", return_value=self.identity),
            patch.object(
                launch.os, "fork", side_effect=lambda: calls.append("fork") or 123
            ),
            patch.object(launch.os, "waitpid", return_value=(123, 0)),
        ):
            self.assertEqual(launch.launch(c, "agent"), 0)
        self.assertEqual(calls, ["verify-full", "issue", "fork"])
        api.issue_public_freeze_receipt.assert_called_once_with(
            Path("/private/test-inputs.json"), Path("/public/receipt"), 1001
        )

    # 验证冻结检查失败时不派生进程。
    def test_failed_freeze_never_forks(self):
        with (
            patch.object(launch.sys, "platform", "linux"),
            patch.object(launch.os, "geteuid", return_value=0),
            patch.object(launch, "validate_config", return_value=self.identity),
            patch.object(
                launch, "prepare_receipt", side_effect=ValueError("invalid freeze")
            ),
            patch.object(launch.os, "fork") as fork,
        ):
            with self.assertRaises(ValueError):
                launch.launch({}, "agent")
            fork.assert_not_called()

    # 验证训练模式不要求尚未产生的 测试输入。
    def test_train_mode_does_not_require_future_stage_j(self):
        self.assertEqual(
            launch.prepare_receipt({"split_role": "agent_train"}, self.identity),
            (None, None),
        )


# 直接运行本文件时启动命令行入口。
if __name__ == "__main__":
    unittest.main()
