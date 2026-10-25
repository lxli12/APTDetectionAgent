#!/usr/bin/env python3
# 在 Linux 上以独立非特权身份启动单个调查或训练角色。
"""Linux privileged coordinator. Launch ONE isolated role, never a shell.

Install this file and apt_agent in an administrator-owned environment. Do not run
this coordinator from a runtime-writable checkout. No privilege changes on import.
"""

import argparse
import ctypes
import json
import os
from pathlib import Path
import pwd
import stat
import signal
import time
import sys
import subprocess

import yaml

from env.trace import investigation_completed, run_metadata_path
from storage import atomic_json, digest, file_hash, require_test_inputs

ROLES = {"agent", "tool", "teacher", "trainer", "evaluator"}
# 限定协调进程允许传入角色环境的变量名称。
ENV_ALLOWED = {
    # TEMP-DEVELOPMENT：原生退出定位开关，正式新实验前审查迁出。
    "APT_DEBUG_NATIVE_FAULTS",
    # TEMP-EXPERIMENT: 正式实验统一存储格式后删除此迁移开关。
    "APT_CHECKPOINT_MODE",
    "APT_RUNTIME_TIMINGS",
    "APT_DETECTOR_PREFETCH",
    "CUDA_VISIBLE_DEVICES",
    "CUBLAS_WORKSPACE_CONFIG",
    "NLTK_DATA",
    "APT_DATABASE_DSN",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_DATASETS_CACHE",
    "TORCH_HOME",
    "TORCH_EXTENSIONS_DIR",
    "TRITON_CACHE_DIR",
    "CUDA_CACHE_PATH",
    "XDG_CACHE_HOME",
    "TMPDIR",
    "WANDB_DIR",
    "WANDB_MODE",
    "APT_DATA_ROOT",
    "APT_MODEL_ROOT",
    "APT_ARTIFACT_ROOT",
    "APT_TRAJECTORY_ROOT",
    "APT_CHECKPOINT_ROOT",
    "APT_RESULT_ROOT",
    "APT_TOOL_SOCKET",
    "PGHOST",
    "PGPORT",
    "PGDATABASE",
    "PGUSER",
    "PGPASSFILE",
}


# 拒绝符号链接及非管理员控制的路径组件。
def trusted_path(value, directory=False):
    """Reject symlinks and any writable/non-root-owned component, including ACL mask."""
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("trusted paths must be absolute")
    for item in [path, *path.parents]:
        st = item.lstat()
        if stat.S_ISLNK(st.st_mode) or st.st_uid != 0 or st.st_mode & 0o022:
            raise ValueError(f"path is not administrator-controlled: {item}")
    if directory and not path.is_dir():
        raise ValueError("trusted directory missing")
    return path


# 校验角色 UID、受信路径与隔离配置。
def validate_config(c, role):
    if role not in ROLES or set(c["roles"]) != ROLES:
        raise ValueError("configure exactly agent/tool/teacher/trainer/evaluator roles")
    identities = {k: pwd.getpwnam(v["user"]) for k, v in c["roles"].items()}
    uids = [x.pw_uid for x in identities.values()]
    if (
        0 in uids
        or any(x.pw_gid == 0 for x in identities.values())
        or len(set(uids)) != len(ROLES)
    ):
        raise ValueError("all roles require distinct non-root UIDs")
    if c["split_role"] not in ("agent_train", "agent_test"):
        raise ValueError("invalid split_role")
    denied = c["private_roots"]
    if set(denied) != {"ground_truth", "upstream", "evaluator"}:
        raise ValueError(
            "audit all three private roots: ground_truth/upstream/evaluator"
        )
    for path in denied.values():
        p = Path(path)
        if not p.is_absolute() or p.is_symlink() or not p.is_dir():
            raise ValueError(
                "each private root must be an existing absolute non-symlink directory"
            )
    spec = c["roles"][role]
    argv = spec["argv"]
    if (
        not isinstance(argv, list)
        or not argv
        or not all(isinstance(x, str) and "\0" not in x for x in argv)
    ):
        raise ValueError("argv must be a nonempty string array")
    trusted_path(argv[0])
    # Python/venv often uses symlinks; specify the canonical binary in config.
    if not os.access(argv[0], os.X_OK):
        raise ValueError("executable is not executable")
    trusted_path(spec["code_root"], directory=True)
    if not Path(spec["cwd"]).is_absolute() or not Path(spec["cwd"]).is_dir():
        raise ValueError("cwd must exist")
    extra = spec.get("env", {})
    if set(extra) - ENV_ALLOWED or not all(
        isinstance(v, str) and "\0" not in v for v in extra.values()
    ):
        raise ValueError("environment contains unsupported keys/values")
    if role not in ("tool", "evaluator") and any(
        k.startswith("PG") or k == "APT_DATABASE_DSN" for k in extra
    ):
        raise ValueError("database credentials are reserved for tool/evaluator roles")
    return identities[role]


# 仅为教师角色读取明确配置的私有 API 凭据。
def teacher_credentials(spec, role):
    """Read only explicitly configured official API keys before privilege drop."""
    value = spec.get("credentials_file")
    if value is None:
        return {}
    if role != "teacher":
        raise ValueError("API credentials are restricted to the teacher role")
    path = trusted_path(value)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
        raise ValueError("credential file must be root-owned and private")
    try:
        keys = json.loads(path.read_text())
    except (ValueError, UnicodeError):
        raise ValueError("invalid credential document") from None
    allowed = {"DASHSCOPE_API_KEY", "DEEPSEEK_API_KEY"}
    if (
        not isinstance(keys, dict)
        or not keys
        or set(keys) - allowed
        or any(not isinstance(v, str) or not v or "\0" in v for v in keys.values())
    ):
        raise ValueError(
            "credential document must contain only supported nonempty API keys"
        )
    return keys


# 为目标角色构造最小运行环境和公开冻结引用。
def make_environment(spec, identity, receipt=None, freeze_hash=None):
    # Never copy os.environ (SSH agent, cloud keys, PYTHONPATH, LD_PRELOAD, etc.).
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": identity.pw_dir,
        "USER": identity.pw_name,
        "LOGNAME": identity.pw_name,
        "LANG": "C.UTF-8",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "WANDB_MODE": "offline",
    }
    env.update(spec.get("env", {}))
    if receipt:
        env["APT_PUBLIC_FREEZE_RECEIPT"] = str(receipt)
        env["APT_EXPECTED_FREEZE_HASH"] = freeze_hash
    return env


# 设置 Linux 标志，禁止子进程获得新的权限。
def no_new_privileges():
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS failed")


# 关闭继承描述符并规范化标准输入输出。
def close_inherited_fds():
    # /proc is mandatory on the target; fd inventory avoids RLIMIT_NOFILE corner cases.
    fds = [int(x) for x in os.listdir("/proc/self/fd")]
    for fd in fds:
        if fd > 2:
            try:
                os.close(fd)
            except OSError:
                pass  # scandir/listdir's own transient fd may already be closed
    null = os.open("/dev/null", os.O_RDWR)
    try:
        for fd in range(3):
            os.dup2(null, fd, inheritable=True)
    finally:
        if null > 2:
            os.close(null)


# 核验 UID、GID 和能力已切换为非特权状态。
def assert_unprivileged(identity):
    if (
        os.getresuid() != (identity.pw_uid,) * 3
        or os.getresgid() != (identity.pw_gid,) * 3
    ):
        raise PermissionError("UID/GID transition incomplete")
    fields = dict(
        line.split(":", 1)
        for line in Path("/proc/self/status").read_text().splitlines()
        if ":" in line
    )
    if any(int(fields[k].strip(), 16) for k in ("CapEff", "CapPrm", "CapAmb")):
        raise PermissionError("worker retained capabilities")
    if fields["NoNewPrivs"].strip() != "1":
        raise PermissionError("worker could regain privilege")


# 确认目标角色不能读取或遍历私有目录。
def assert_denied(paths):
    for value in paths:
        # Deny either directory listing OR search (known-file access). Parent denial
        # is sufficient; root coordinator already established that roots exist.
        if os.access(value, os.R_OK, effective_ids=True) or os.access(
            value, os.X_OK, effective_ids=True
        ):
            raise PermissionError("worker can access a private root")


# 在派生子进程中降权、核验隔离并替换为指定程序。
def worker_exec(spec, identity, denied, env, receipt=None, freeze_hash=None):
    """This function is called ONLY in the forked child; tests mock every OS change."""
    no_new_privileges()
    os.initgroups(identity.pw_name, identity.pw_gid)
    os.setgid(identity.pw_gid)
    os.setuid(identity.pw_uid)
    assert_unprivileged(identity)
    os.umask(0o077)
    close_inherited_fds()
    assert_denied(denied)
    if receipt:
        from env.tools.server import verify_public_receipt

        verify_public_receipt(receipt, freeze_hash, expected_owner_uid=0)
    os.chdir(spec["cwd"])
    # All inherited descriptors were closed. Logs are opened only after dropping UID.
    log = Path(spec["log"])
    if not log.is_absolute():
        raise ValueError("worker log must be absolute")
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != identity.pw_uid
            or info.st_mode & 0o077
        ):
            raise ValueError(
                "worker log must be a private regular file owned by this role"
            )
        os.dup2(fd, 1, inheritable=True)
        os.dup2(fd, 2, inheritable=True)
    finally:
        if fd > 2:
            os.close(fd)
    os.execve(spec["argv"][0], spec["argv"], env)


# 按系统用户身份查找对应运行角色。
def identity_role(c, identity):
    return next(
        role for role, spec in c["roles"].items() if spec["user"] == identity.pw_name
    )


# 为测试角色验证冻结资源并生成公开回执。
def prepare_receipt(c, identity):
    if c["split_role"] != "agent_test":
        return None, None
    from storage import require_test_inputs
    from env.tools.server import issue_public_freeze_receipt

    inventory = trusted_path(c["freeze_inventory"])
    receipt = Path(c["roles"][identity_role(c, identity)]["public_receipt"])
    trusted_path(receipt.parent, directory=True)
    if not any(
        Path(root).resolve() in inventory.parents
        for root in c["private_roots"].values()
    ):
        raise ValueError(
            "private freeze inventory must reside below an audited private root"
        )
    freeze_hash = require_test_inputs(inventory, c["expected_freeze_hash"])
    # API independently validates the freeze and ownership, never emits hidden paths.
    issue_public_freeze_receipt(inventory, receipt, identity.pw_uid)
    return str(receipt), freeze_hash


# TEMP-DEVELOPMENT: 退出诊断；正式实验前按 development/release-cleanup.txt 审查迁出。
def record_role_status(spec, role, pid, status=None, forwarded_signals=()):
    """Record the actual wait status, including signals lost by shell exit codes."""
    row = {"role": role, "pid": pid, "state": "running", "updated_at_unix": time.time()}
    if status is not None:
        number = os.WTERMSIG(status) if os.WIFSIGNALED(status) else None
        row.update(
            state="exited",
            exit_code=os.waitstatus_to_exitcode(status),
            signal=number,
            signal_name=signal.Signals(number).name if number else None,
            core_dumped=bool(os.WCOREDUMP(status)) if number else False,
        )
    row["supervisor_pid"] = os.getpid()
    row["forwarded_signals"] = list(forwarded_signals)
    try:
        atomic_json(Path(spec["log"]).with_suffix(".exit.json"), row)
    except OSError as exc:
        # Diagnostics must not orphan a worker or mask its original exit code.
        print(
            f"Role exit status could not be saved ({type(exc).__name__})",
            file=sys.stderr,
        )


# TEMP-DEVELOPMENT: 先转发终止信号并回收子进程，再保存真实 wait status。
def wait_for_role(spec, role, pid, signal_mask=None):
    forwarded = []
    watched = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)
    previous = {number: signal.getsignal(number) for number in watched}

    def forward(number, frame):
        actual = signal.SIGKILL if number == signal.SIGALRM else number
        delivered = True
        try:
            # 子角色有独立进程组，避免清理协调进程时连同证据记录者一起杀掉。
            os.killpg(pid, actual)
        except ProcessLookupError:
            try:
                os.kill(pid, actual)  # 子进程可能尚未完成setsid。
            except ProcessLookupError:
                delivered = False
        forwarded.append(
            {
                "signal": actual,
                "name": signal.Signals(actual).name,
                "delivered": delivered,
                "at_unix": time.time(),
            }
        )
        if number != signal.SIGALRM:
            signal.setitimer(signal.ITIMER_REAL, 30)

    try:
        for number in watched:
            signal.signal(number, forward)
        if signal_mask is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, signal_mask)
        record_role_status(spec, role, pid)
        while True:
            try:
                _, status = os.waitpid(pid, 0)
                break
            except InterruptedError:
                continue
        record_role_status(spec, role, pid, status, forwarded)
        return os.waitstatus_to_exitcode(status)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for number, handler in previous.items():
            signal.signal(number, handler)


# 由管理员协调进程创建并等待指定角色子进程。
def launch(c, role):
    if sys.platform != "linux" or os.geteuid() != 0:
        raise PermissionError("launcher requires a Linux administrator coordinator")
    identity = validate_config(c, role)
    receipt, freeze_hash = prepare_receipt(c, identity)
    spec = c["roles"][role]
    env = make_environment(spec, identity, receipt, freeze_hash)
    env.update(teacher_credentials(spec, role))
    denied = [] if role == "evaluator" else list(c["private_roots"].values())
    # TEMP-DEVELOPMENT: 关闭fork至信号处理器安装之间的退出记录空档。
    masked = signal.pthread_sigmask(
        signal.SIG_BLOCK, (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    )
    try:
        pid = os.fork()
    except BaseException:
        signal.pthread_sigmask(signal.SIG_SETMASK, masked)
        raise
    if pid == 0:
        try:
            # TEMP-DEVELOPMENT: 与父监督进程分组，保证TERM清理后仍能记录退出信号。
            os.setsid()
            signal.pthread_sigmask(signal.SIG_SETMASK, masked)
            worker_exec(spec, identity, denied, env, receipt, freeze_hash)
        except BaseException:
            # No exception details: they can contain private paths or metadata.
            os._exit(126)
        os._exit(127)
    # One overwritten status file per role, separate from research results.
    return wait_for_role(spec, role, pid, masked)


# 批计划部署：只在管理员启动器内处理角色权限和完成回执。
def execute_plan(plan_body):
    if (
        digest({k: v for k, v in plan_body.items() if k != "plan_hash"})
        != plan_body["plan_hash"]
    ):
        raise ValueError("plan content changed")
    for path, sha in plan_body["inputs"].items():
        if file_hash(path) != sha:
            raise ValueError("reviewed input changed")

    # 逐运行核验配置与冻结身份，再交给指定角色启动器。
    for row in plan_body["runs"]:
        launch = row["launch"]
        require_test_inputs(launch["freeze_inventory"], launch["expected_freeze_hash"])
        root = Path(row["root"])
        receipt = root / "completed.json"
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved["plan_hash"] != plan_body["plan_hash"]:
                raise ValueError("cannot reuse results from another plan")
            if (
                file_hash(run_metadata_path(root / "traces"))
                != saved["run_manifest_hash"]
            ):
                raise ValueError("completed run changed")
            if not investigation_completed(
                json.loads(run_metadata_path(root / "traces").read_text())
            ):
                raise ValueError("saved run did not exhaust the data stream")
            continue

        if os.geteuid() != 0:
            raise PermissionError("formal runs require the administrator UID launcher")
        identity = pwd.getpwnam(launch["roles"]["agent"]["user"])
        if identity.pw_uid == 0:
            raise ValueError("agent must use a separate non-root UID")
        root.mkdir(parents=True, exist_ok=True)
        (root / "logs").mkdir(exist_ok=True)
        run_root = root / "traces"
        if run_root.exists():
            raise ValueError(
                "incomplete run exists; inspect and explicitly resume its harness before grid recovery"
            )
        run_root.mkdir(mode=0o700)
        os.chown(run_root, identity.pw_uid, identity.pw_gid)
        (root / "config.yaml").write_text(yaml.safe_dump(row["agent"]))
        atomic_json(root / "logs/launch.json", launch)
        # launcher requires root-owned non-writable config parents and actual isolated UIDs.
        subprocess.run(row["argv"], check=True)
        manifest = run_metadata_path(root / "traces")
        data = json.loads(manifest.read_text())
        if (
            data.get("policy_hash") != row["agent"]["policy"]["policy_hash"]
            or data.get("ablations") != row["agent"]["ablations"]
            or any(
                data.get("task", {}).get(k) != v
                for k, v in row["agent"]["task"].items()
            )
        ):
            raise ValueError("completed run differs from planned policy/task/ablation")
        if not investigation_completed(data):
            raise ValueError("run did not exhaust the data stream")
        atomic_json(
            receipt,
            {
                "plan_hash": plan_body["plan_hash"],
                "run_manifest_hash": file_hash(manifest),
            },
        )


# 验证隔离解释器启动条件并执行角色启动命令。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config")
    source.add_argument("--plan-stdin", action="store_true")
    parser.add_argument("--role", choices=sorted(ROLES))
    args = parser.parse_args()
    if sys.platform != "linux" or os.geteuid() != 0:
        parser.error("Linux administrator coordinator required; no changes made")
    if not sys.flags.isolated:
        parser.error(
            "start the coordinator with python -I to exclude user site/environment injection"
        )
    trusted_path(Path(__file__).absolute())
    trusted_path(Path(sys.executable).resolve())
    if args.plan_stdin:
        if args.role:
            parser.error("--role is selected by the plan")
        execute_plan(json.load(sys.stdin))
        return 0
    if not args.role:
        parser.error("--role is required with --config")
    path = trusted_path(args.config)
    return launch(json.loads(path.read_text()), args.role)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as exc:
        print(f"Launch refused: {exc}", file=sys.stderr)
        sys.exit(1)
