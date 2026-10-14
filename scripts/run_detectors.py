"""按资源余量并行执行已批准矩阵；失败停止派发，保留其他在途结果。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import threading
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import yaml

from storage import (
    atomic_json,
    detector_result_root,
    refresh_result_index,
    update_run,
    load_deployment,
)
from config import load_config, resource_root
from detectors.training import execute

SCHEDULER = yaml.safe_load(
    (resource_root() / "configs/detectors/queue.yaml").read_text()
)
BASE = Path(SCHEDULER["data_root"])
ROOT = BASE / "jobs/detectors"
RELEASE = Path(__import__("apt_agent").__file__).resolve().parents[2]


def sample(path, process):
    value = {
        "time_ns": time.time_ns(),
        "pid": process.pid,
        "free_disk_bytes": shutil.disk_usage(BASE).free,
    }
    for name in ("memory.current", "memory.peak", "memory.events"):
        item = Path("/sys/fs/cgroup") / name
        if item.exists():
            value[name] = item.read_text().strip()
    gpu = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    value["gpu_device_sample"] = gpu.stdout.strip()
    with path.open("a") as handle:
        handle.write(json.dumps(value) + "\n")


# 报告汇总可能占用大量CPU内存，最多一项；不修改检测阈值或评分。
EVALUATION_LOCK = threading.Lock()


def evaluate(run):
    with EVALUATION_LOCK:
        status = run / "run.json"
        if (
            status.exists()
            and json.loads(status.read_text())
            .get("evaluation", {})
            .get("effectiveness")
            == "complete"
        ):
            return
        with (run / "logs/evaluation.log").open("w") as log:
            result = subprocess.run(
                [
                    sys.executable,
                    str(RELEASE / "ops/autodl/evaluate_prepared.py"),
                    "--base",
                    str(BASE),
                    "--runs",
                    str(run),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        (run / "logs/evaluation.exit").write_text(str(result.returncode) + "\n")
        if result.returncode:
            raise RuntimeError(f"effectiveness evaluation failed: {run}")


def parallel_capacity():
    """第二个任务需预留显存和主存；文件页缓存可回收，不当作模型驻留内存。"""
    cg = Path("/sys/fs/cgroup")
    limit = int((cg / "memory.max").read_text())
    current = int((cg / "memory.current").read_text())
    stat = dict(line.split() for line in (cg / "memory.stat").read_text().splitlines())
    reclaimable = int(stat.get("inactive_file", 0))
    free = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    return (
        limit - current + reclaimable >= SCHEDULER["parallel_ram_gib"] * 1024**3
        and float(free.strip().splitlines()[0]) >= SCHEDULER["parallel_gpu_mib"]
    )


def maintain_capacity():
    """不足时停止派发；新布局无重复模型缓存可自动删除。"""
    return False


def run_parallel(jobs, workers):
    # 按方法轮转，避免先跑完整个OCR矩阵才开始其他方法。
    groups = {}
    for job in jobs:
        groups.setdefault(job["template"], []).append(job)
    if not jobs:
        return 0
    pending = [
        group[i]
        for i in range(max(map(len, groups.values())))
        for group in groups.values()
        if i < len(group)
    ]
    active = {}
    completed = 0
    failure = None
    (ROOT / "workers").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while pending or active:
            for future, job in list(active.items()):
                if future.done():
                    try:
                        code = future.result()
                        if code:
                            failure = {"job": job, "returncode": code}
                        else:
                            completed += 1
                    except Exception as exc:
                        failure = {"job": job, "error": str(exc)}
                    del active[future]
            paused = (ROOT / "pause-request.json").exists()
            # 最近单项可新增约40GiB；启动前留60GiB，不等磁盘接近写满。
            low_disk = (
                shutil.disk_usage(BASE).free < SCHEDULER["single_disk_gib"] * 1024**3
            )
            if low_disk and not active and pending and not (paused or failure):
                try:
                    maintain_capacity()
                except Exception as exc:
                    failure = {"error": str(exc)}
                low_disk = (
                    shutil.disk_usage(BASE).free
                    < SCHEDULER["single_disk_gib"] * 1024**3
                )
            if (
                not (failure or paused or low_disk)
                and pending
                and len(active) < workers
            ):
                # 单项可启动；第二项受资源门控，最多两项共享一张GPU。
                if not active or (
                    shutil.disk_usage(BASE).free
                    >= SCHEDULER["parallel_disk_gib"] * 1024**3
                    and parallel_capacity()
                ):
                    job = pending.pop(0)
                    state = ROOT / "workers" / (Path(job["config"]).stem + ".json")
                    active[pool.submit(run_jobs, [job], state)] = job
            status = (
                "running"
                if active
                else (
                    "failed"
                    if failure
                    else (
                        "paused_for_user_review"
                        if paused
                        else (
                            "insufficient_disk"
                            if low_disk
                            else "complete" if not pending else "waiting_resources"
                        )
                    )
                )
            )
            atomic_json(
                ROOT / "status.json",
                {
                    "status": status,
                    "active_jobs": list(active.values()),
                    "completed_this_launch": completed,
                    "remaining": len(pending),
                    "workers": workers,
                    "failure": failure,
                    "inference_and_realtime": "not_measured",
                },
                indent=2,
            )
            refresh_result_index(BASE)
            if not active and (failure or paused or low_disk or not pending):
                return 1 if failure else 2 if low_disk else 0
            time.sleep(SCHEDULER["sample_seconds"])
    return 0


def main():
    global BASE, ROOT, SCHEDULER
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume", action="store_true", help="验证并继续已有计划；用户检查关口仍优先"
    )
    parser.add_argument("--workers", type=int, choices=(1, 2), default=None)
    parser.add_argument(
        "--exclude-template",
        action="append",
        default=[],
        help="暂缓需用户决定的方法；不改变原计划，不计作已完成",
    )
    parser.add_argument(
        "--config", type=Path, default=resource_root() / "configs/detectors/queue.yaml"
    )
    args = parser.parse_args()
    SCHEDULER = yaml.safe_load(args.config.read_text())
    BASE = Path(SCHEDULER["data_root"])
    ROOT = Path(SCHEDULER.get("job_root", BASE / "jobs/detectors"))
    if args.workers is None:
        args.workers = SCHEDULER["workers"]
    if args.workers not in (1, 2):
        parser.error("workers must be one or two")
    if not args.resume:
        parser.error("使用已核实的 jobs/detectors/plan.json，确认继续后指定 --resume")
    jobs = json.loads((ROOT / "plan.json").read_text())["jobs"]
    known = {job["template"] for job in jobs}
    if set(args.exclude_template) - known:
        parser.error("unknown excluded template")
    excluded = [job for job in jobs if job["template"] in args.exclude_template]
    atomic_json(
        ROOT / "deferred.json",
        {
            "templates": args.exclude_template,
            "job_count": len(excluded),
            "reason": "awaiting_method_semantics_decision" if excluded else None,
        },
        indent=2,
    )
    jobs = [job for job in jobs if job["template"] not in args.exclude_template]
    if not jobs:
        parser.error("no runnable jobs remain")
    # OS锁防止两次启动向同一结果目录写入。
    with (ROOT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_parallel(jobs, args.workers)


def run_jobs(jobs, state_path=None):
    state_path = state_path or ROOT / "status.json"
    for job in jobs:
        # 用户检查关口优先于--resume；只有收到明确继续指令才移除该文件。
        if (ROOT / "pause-request.json").exists():
            atomic_json(
                state_path,
                {"status": "paused_for_user_review", "next_job": job},
                indent=2,
            )
            return 0
        if shutil.disk_usage(BASE).free < SCHEDULER["stop_disk_gib"] * 1024**3:
            atomic_json(
                state_path,
                {"status": "insufficient_disk", "next_job": job},
            )
            return 2
        task_config = load_config(job["config"])
        run = detector_result_root(
            BASE,
            job["partition"],
            job["template"],
            job["seed"],
            task_config.experiment,
            result_root=task_config.output_root,
        )
        status = run / "run.json"
        if (
            status.exists()
            and json.loads(status.read_text()).get("status") == "prepared"
        ):
            # verify 已完整检查评分、权重和特征；不再重复读取同一产物。
            execute(task_config, "verify", "agent_train")
            evaluate(run)
            continue
        run.mkdir(parents=True, exist_ok=True)
        (run / "logs").mkdir(exist_ok=True)
        (run / "training").mkdir(exist_ok=True)
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if job["template"] == "ocrapt_local_subgraph":
            # OCR原作者源码开启确定性计算，CuBLAS要求此启动前配置。
            env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        env["PGPASSFILE"] = str(SCHEDULER["pgpass_file"])
        env["APT_DSN_" + job["partition"]] = (
            "host=127.0.0.1 port=5432 dbname="
            + job["database"]
            + " user="
            + SCHEDULER["database_user"]
        )
        env["PYTHONHASHSEED"] = str(job["seed"])
        started = time.time()
        command = [
            sys.executable,
            "-m",
            "main",
            "detector",
            "prepare",
            "--config",
            job["config"],
            "--output",
            str(run / "logs/preparation-result.json"),
        ]
        atomic_json(
            state_path,
            {"status": "running", "job": job, "run": str(run)},
        )
        previous_log = run / "logs/preparation.log"
        with previous_log.open("w") as log:
            process = subprocess.Popen(
                command, env=env, stdout=log, stderr=subprocess.STDOUT
            )
            while process.poll() is None:
                sample(run / "training/resources.jsonl", process)
                try:
                    process.wait(timeout=SCHEDULER["sample_seconds"])
                except subprocess.TimeoutExpired:
                    pass
        result = {
            "status": "prepared" if process.returncode == 0 else "failed",
            "returncode": process.returncode,
            "preparation_wall_seconds": time.time() - started,
            "release": str(RELEASE),
            "config_hash": job["config_hash"],
            "training_timing_location": "training/early-stopping.json",
            "inference_and_realtime": "not_reported_by_this_launcher",
        }
        update_run(run, **result)
        (run / "logs/preparation.exit").write_text(str(process.returncode) + "\n")
        atomic_json(state_path, {**result, "job": job, "run": str(run)})
        if process.returncode:
            return process.returncode
        load_deployment(run / "run.json")
        (run / "logs/preparation-result.json").unlink(missing_ok=True)
        evaluate(run)
    atomic_json(
        state_path,
        {
            "status": "preparation_complete",
            "jobs": len(jobs),
            "effects_and_realtime_complete": False,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
