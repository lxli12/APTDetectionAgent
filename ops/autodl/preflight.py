#!/usr/bin/env python3
# 只读检查服务器硬件、数据盘及运行依赖并生成报告。
"""Read-only server report. No installation, downloads, database writes or API calls."""

from pathlib import Path
import argparse
import json
import os
import platform
import shutil
import sys

from common import check_mount, config, run


# 读取 cgroup v2 配额，区分宿主资源与容器限额。
def resource_limits(root=Path("/sys/fs/cgroup")):
    """Report visible cgroup-v2 limits; host totals are not container entitlement."""
    report = {
        "host_cpu_count": os.cpu_count(),
        "cgroup_version": None,
        "cpu_quota_cores": None,
        "memory_limit_bytes": None,
    }
    if not (root / "cgroup.controllers").exists():
        report["note"] = (
            "cgroup-v2 limits unavailable; do not assume host resources are allocated"
        )
        return report
    report["cgroup_version"] = 2
    # Include visible parents: a child may say 'max' under a restricted parent.
    quotas, memory = [], []
    for directory in [root, *root.parents]:
        if (directory / "cpu.max").is_file():
            quota, period = (directory / "cpu.max").read_text().split()
            if quota != "max":
                quotas.append(int(quota) / int(period))
        if (directory / "memory.max").is_file():
            value = (directory / "memory.max").read_text().strip()
            if value != "max":
                memory.append(int(value))
    report["cpu_quota_cores"] = min(quotas) if quotas else None
    report["memory_limit_bytes"] = min(memory) if memory else None
    for name in ("memory.current", "memory.events", "cpu.stat"):
        path = root / name
        if path.is_file():
            report[name] = path.read_text().strip()
    report["note"] = (
        "visible cgroup hierarchy only; hidden ancestor limits may be tighter"
    )
    return report


# 汇总服务器挂载、资源、依赖与数据库只读状态的预检结果。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--database", action="store_true", help="also query configured PostgreSQL"
    )
    args = parser.parse_args()
    c = config(args.config)
    report = {"platform": platform.platform(), "python": sys.version, "checks": {}}
    checks = report["checks"]

    # 执行单项检查并记录成功详情或异常原因。
    def check(name, fn):
        try:
            checks[name] = {"ok": True, "detail": fn()}
        except Exception as exc:
            checks[name] = {"ok": False, "detail": str(exc)}

    # 检查数据盘剩余空间是否达到配置下限。
    def space():
        free = shutil.disk_usage(c["data_mount"]).free / 2**30
        if free < float(c.get("min_free_gib", 100)):
            raise ValueError(f"free space {free:.1f} GiB below configured minimum")
        return {"free_gib": round(free, 1), "minimum_gib": c.get("min_free_gib", 100)}

    # 执行检查命令并仅在成功时返回标准输出。
    def command(argv):
        r = run(argv)
        if r.returncode:
            raise ValueError(
                f"{argv[0]} failed (status {r.returncode}); inspect securely on server"
            )
        return r.stdout.strip()

    check("resource_limits", resource_limits)
    check("mount", lambda: check_mount(c))
    check("space", space)
    check(
        "python_version",
        lambda: command(
            [
                c.get("python", "python3"),
                "-c",
                "import sys; print(sys.version); assert sys.version_info >= (3, 10)",
            ]
        ),
    )
    check(
        "gpu",
        lambda: command(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ]
        ),
    )
    if not c.get("require_gpu", True):
        checks["gpu"]["required"] = False
    # nvcc is informative: binary PyTorch wheels do not always require a toolkit.
    check("cuda_toolkit", lambda: command(["nvcc", "--version"]))
    checks["cuda_toolkit"]["required"] = False
    check("postgres_client", lambda: command(["psql", "--version"]))
    vpython = Path(c["paths"]["venv"]) / "bin/python"
    if vpython.exists():
        check(
            "torch_runtime",
            lambda: command(
                [
                    str(vpython),
                    "-c",
                    "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); "
                    "assert torch.cuda.is_available()",
                ]
            ),
        )
    else:
        checks["torch_runtime"] = {
            "ok": False,
            "detail": "agent environment not installed",
            "required": False,
        }
    if args.database:

        # 检查 PostgreSQL 版本及当前角色的只读、非特权属性。
        def database():
            sql = "SELECT current_setting('server_version_num'), current_setting('transaction_read_only'), rolsuper, rolcreaterole, rolcreatedb FROM pg_roles WHERE rolname=current_user"
            r = command(
                [
                    "psql",
                    "-X",
                    "-w",
                    "-v",
                    "ON_ERROR_STOP=1",
                    "-At",
                    "-h",
                    c.get("pg_host", "127.0.0.1"),
                    "-p",
                    str(c.get("pg_port", 5432)),
                    "-U",
                    c.get("pg_user", "apt_tool_ro"),
                    "-d",
                    c.get("pg_database", "postgres"),
                    "-c",
                    sql,
                ]
            )
            version, readonly, superuser, create_role, create_db = r.split("|")
            if int(version) // 10000 != int(c.get("postgres_major", "17")):
                raise ValueError("PostgreSQL major differs from configured pin")
            if (readonly, superuser, create_role, create_db) != ("on", "f", "f", "f"):
                raise ValueError("tool DB session must be read-only and unprivileged")
            return {
                "server_version_num": version,
                "read_only": True,
                "note": "table grants, role inheritance and snapshot identity still require audit",
            }

        check("database", database)
    report["ok"] = all(x["ok"] for x in checks.values() if x.get("required", True))
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as exc:
        sys.exit(str(exc))
