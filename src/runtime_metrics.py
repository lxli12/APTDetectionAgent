"""采集损失、计时和资源原记录；不训练模型、不计算检测效果。"""

from __future__ import annotations

from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from math import ceil, isfinite
from pathlib import Path
from statistics import mean
import argparse
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import sys
import time

from storage import digest

# 来源：pidsmaker/utils/utils.py

# 检测器、SFT 和 RL 共用指标记录；本模块不依赖任何训练器，避免环境层反向导入 training。
# 持久化优化步诊断、运行来源与未平滑的训练曲线。


# 拒绝非有限测量值并持久化一次优化步指标。
def append_metrics(output, metrics):
    """Append one completed update, rejecting non-finite reported measurements."""
    for name, value in metrics.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise FloatingPointError(f"non-finite training metric: {name}")
    record = {"recorded_at_unix": time.time(), **metrics}
    directory = Path(output) / "metrics"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "history.jsonl").open("a") as handle:
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


# 检查损失为有限标量后返回其数值。
def finite_loss(loss):
    import torch

    if loss.numel() != 1 or not torch.isfinite(loss.detach()).all():
        raise FloatingPointError(
            "non-finite or non-scalar training loss; update aborted"
        )
    return float(loss.detach())


# Organization follows Transformers TrainerState and LLaMA-Factory loss plotting.
# Independent implementation; upstream links and differences: docs/detector-implementations.md.
# 为每次训练启动保存独立的配置与环境来源快照。
def record_run(output, config, *, stage, identity, resolved=None):
    """Save a per-invocation snapshot; never overwrite prior resume provenance."""
    from storage import atomic_json, file_hash

    # 递归去除运行配置中的凭据与敏感连接字段。
    def public(value):
        if isinstance(value, dict):
            return {
                k: public(v)
                for k, v in value.items()
                if k.lower()
                not in {"database", "password", "api_key", "token", "secret", "dsn"}
            }
        if isinstance(value, (list, tuple)):
            return [public(v) for v in value]
        return (
            value
            if value is None or isinstance(value, (str, int, float, bool))
            else str(value)
        )

    # 源码检出与 wheel 安装都记录实际文件；目录调整不沿用历史源码指纹。
    source_root = Path(__file__).resolve().parent
    root = source_root.parent if source_root.name == "src" else source_root
    source_files = list(source_root.glob("*.py"))
    for package in (
        "apt_agent",
        "env",
        "detectors",
        "preprocessing",
        "learning",
        "evaluation",
    ):
        source_files.extend((source_root / package).rglob("*.py"))
    if source_root.name == "src":
        source_files.extend((root / "scripts").rglob("*.sh"))
    sources = {str(p.relative_to(root)): file_hash(p) for p in sorted(source_files)}
    commit = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    packages = {}
    for name in (
        "torch",
        "torch-geometric",
        "transformers",
        "peft",
        "numpy",
        "matplotlib",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = Path(output) / "metadata" / (stamp + ".json")
    atomic_json(
        path,
        {
            "stage": stage,
            "seed": config["seed"],
            "config": public(config),
            "resolved": public(resolved or {}),
            "identity": public(identity),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": packages,
            "git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "source_hashes": sources,
            "recorded_at_utc": stamp,
        },
    )
    return path


# 归档恢复点之后的废弃更新并保留有效训练曲线。
def resume_metrics(output, step):
    """Keep discarded updates as diagnostics, not points in the resumed curve."""
    root = Path(output)
    path = root / "metrics/history.jsonl"
    if not path.exists():
        return
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    kept = [r for r in rows if r["step"] <= step]
    if len(kept) != len(rows):
        from storage import atomic_json

        atomic_json(
            root / "metrics" / f"discarded-{time.time_ns()}.json",
            [r for r in rows if r["step"] > step],
        )
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            "".join(json.dumps(r, allow_nan=False) + "\n" for r in kept)
        )
        os.replace(temporary, path)
    plot_metrics(root)


# 从原始测量记录绘制训练指标图。
def plot_metrics(output):
    """Render unsmoothed measurements; zero and negative RL losses are valid."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    root = Path(output)
    path = root / "metrics/history.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    directory = root / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    saved = []
    # 逐指标绘制未平滑曲线并保存独立图像。
    for metric in (
        "loss",
        "val_loss",
        "weighted_loss",
        "reward_mean",
        "learning_rate",
        "gradient_norm",
    ):
        points = [(r["step"], r[metric]) for r in rows if metric in r]
        if not points:
            for extension in ("png",):
                (directory / f"{metric}.{extension}").unlink(missing_ok=True)
            continue
        fig = Figure(figsize=(7, 4), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.plot(*zip(*points), marker="." if len(points) < 30 else None)
        epoch_axis = all(r.get("algorithm") == "detector" for r in rows)
        ax.set(
            xlabel="Completed epoch" if epoch_axis else "Optimizer step",
            ylabel=metric,
            title=f"{rows[0].get('algorithm', 'training')} — {metric}",
        )
        ax.grid(alpha=0.25)
        for extension in ("png",):
            target = directory / f"{metric}.{extension}"
            temporary = target.with_name(target.name + ".tmp")
            try:
                fig.savefig(temporary, format=extension, dpi=160)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
            saved.append(target)
        fig.clear()
    return saved


# 依据已有检测器训练证据补建遥测图表。
def main():
    """Backfill a detector plot from saved evidence, without training or moving data."""
    from storage import atomic_json, file_hash

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fit = json.loads(args.fit.read_text())
    config = json.loads(args.configuration.read_text())
    provenance = json.loads(args.provenance.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    record_run(
        args.output,
        {**config, "seed": fit["seed"]},
        stage="retrospective-detector-report",
        identity={
            "original_provenance": provenance,
            "evidence": {
                str(p): file_hash(p)
                for p in (args.fit, args.configuration, args.provenance)
            },
            "note": "Environment/source recorded here belong to report generation, not original training.",
        },
    )
    atomic_json(args.output / "fit.json", fit)
    for row in fit["epochs"]:
        append_metrics(
            args.output, {"algorithm": "detector", "step": row["epoch"] + 1, **row}
        )
    plot_metrics(args.output)


# 记录策略调用与窗口执行的时间、令牌和资源消耗。


# 累积调查过程中的实测资源计数。
class ResourceMeter:
    def __init__(self):
        self.started = time.perf_counter()
        self.last_wall = self.started
        usage = resource.getrusage(resource.RUSAGE_SELF)
        self.last_cpu = usage.ru_utime + usage.ru_stime
        self.cpu = []
        self.decisions = []
        self.windows = []
        self.window_started = self.started
        self.gpu_seconds = None
        self.gpu_allocated = None
        self.gpu_reserved = None
        self.gpu_status = "not available for this policy process"

    # 登记单次策略决策的用量与延迟。
    def decision(self, seconds, usage=None):
        usage = usage or {}
        if usage.get("gpu_seconds") is not None:
            self.gpu_seconds = (self.gpu_seconds or 0) + usage["gpu_seconds"]
            self.gpu_allocated = max(
                self.gpu_allocated or 0, usage.get("peak_gpu_allocated_bytes", 0)
            )
            self.gpu_reserved = max(
                self.gpu_reserved or 0, usage.get("peak_gpu_reserved_bytes", 0)
            )
            self.gpu_status = usage["gpu_measurement_status"]
        now = time.perf_counter()
        usage = resource.getrusage(resource.RUSAGE_SELF)
        cpu = usage.ru_utime + usage.ru_stime
        if now > self.last_wall:
            self.cpu.append(100 * (cpu - self.last_cpu) / (now - self.last_wall))
        self.last_cpu = cpu
        self.last_wall = now
        self.decisions.append(seconds)

    # 结算当前窗口的调查与检测器耗时。
    def close_window(self, at=None):
        now = time.perf_counter() if at is None else at
        if self.window_started is not None:
            self.windows.append(max(0, now - self.window_started))
        self.window_started = None

    # 汇总已采集的运行资源指标。
    def report(self):
        usage = resource.getrusage(resource.RUSAGE_SELF)
        cpu = sorted(self.cpu)

        return {
            "decision_latency_seconds": self.decisions,
            "window_latency_seconds": self.windows,
            "active_seconds": sum(self.windows),
            "active_measurement_method": "sum of complete window intervals including harness/checkpoint work; pull replay has no pause mode",
            "end_to_end_wall_seconds": time.perf_counter() - self.started,
            "cpu_utilization_mean": mean(cpu) if cpu else None,
            "cpu_utilization_p90": (
                cpu[max(0, math.ceil(0.9 * len(cpu)) - 1)] if cpu else None
            ),
            "peak_cpu_rss_bytes": int(
                usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
            ),
            "gpu_seconds": self.gpu_seconds,
            "peak_gpu_allocated_bytes": self.gpu_allocated,
            "peak_gpu_reserved_bytes": self.gpu_reserved,
            "gpu_measurement_status": self.gpu_status,
        }


# 校验检测器冷推理计时证据及硬件、并发配置绑定。


WINDOW_NS = 900_000_000_000
PHASES = ("feature_update_ms", "inference_ms", "state_update_ms", "materialization_ms")


# 计算硬件与并发配置的联合身份。
def profile_identity(hardware, concurrency):
    if (
        not isinstance(hardware, dict)
        or not hardware
        or not isinstance(concurrency, dict)
    ):
        raise ValueError("explicit hardware and concurrency profiles required")
    if (
        set(concurrency) != {"workers", "order"}
        or type(concurrency["workers"]) is not int
        or concurrency["workers"] < 1
    ):
        raise ValueError("frozen workers and ordered detector IDs required")
    if len(set(concurrency["order"])) != len(concurrency["order"]):
        raise ValueError("detector concurrency order must be unique")
    return digest({"hardware": hardware, "concurrency": concurrency})


# 核验真实窗口耗时、产物身份和实时准入要求。
def verify_timing_evidence(
    report,
    partition,
    artifact_hashes,
    hardware,
    concurrency,
    *,
    require_production=False,
):
    profile_identity(hardware, concurrency)
    if (
        not isinstance(report, dict)
        or report.get("schema_version") != 1
        or report.get("profile") != "cold_integrated"
        or report.get("cold_start") is not True
        or report.get("complete") is not True
        or report.get("partition") != partition
        or report.get("hardware_profile") != hardware
        or report.get("concurrency_profile") != concurrency
        or report.get("artifact_hashes") != artifact_hashes
        or report.get("report_hash")
        != digest({k: v for k, v in report.items() if k != "report_hash"})
    ):
        raise ValueError("matching measured cold timing evidence is required")
    windows = report.get("expected_windows", [])
    if not windows or len({tuple(w) for w in windows}) != len(windows):
        raise ValueError("full-window coverage declaration required")
    if windows != sorted(windows) or any(
        type(s) is not int or type(e) is not int or s % WINDOW_NS or e - s != WINDOW_NS
        for s, e in windows
    ):
        raise ValueError("timing coverage requires ordered aligned full 900s windows")
    # 正式准入额外要求生产来源与完整公开窗口证据。
    if require_production:
        from preprocessing.datasets import public_dataset, date_bounds

        expected = [
            [start, start + WINDOW_NS]
            for day in sorted(public_dataset(partition)["test_dates"])
            for lo, hi in [date_bounds(day)]
            for start in range(lo, hi, WINDOW_NS)
        ]
        if report.get("production_data") is not True or windows != expected:
            raise ValueError(
                "production timing must cover every official mixed-stream window"
            )
        equivalence = report.get("equivalence", [])
        if [r.get("window_start_ns") for r in equivalence] != [w[0] for w in windows]:
            raise ValueError("full cold/cache equivalence evidence required")
        for row in equivalence:
            checks = row.get("detectors", {})
            if set(checks) != set(artifact_hashes) or any(
                check.get("passed") is not True
                or type(check.get("cold_rows")) is not int
                or check["cold_rows"] < 0
                or check["cold_rows"] != check.get("cached_rows")
                for check in checks.values()
            ):
                raise ValueError("cold/cache score equivalence failed or incomplete")
    records = report.get("windows", [])
    if [[r["window_start_ns"], r["window_end_ns"]] for r in records] != windows:
        raise ValueError("timing evidence omits or duplicates expected windows")
    ids = list(concurrency["order"])
    if not ids or set(ids) != set(artifact_hashes):
        raise ValueError("all admitted detectors must be timed together")
    values = {key: [] for key in ids}
    combined = []
    # 逐窗口核对检测器集合、耗时与资源测量。
    for row in records:
        if (
            row.get("profile") != "cold_integrated"
            or row.get("warm_cached") is not False
        ):
            raise ValueError("warm cache cannot establish online capability")
        entries = row["detectors"]
        if [item["detector_id"] for item in entries] != ids:
            raise ValueError("incomplete detector timing matrix")
        total = row["all_detectors_ms"]
        if not isinstance(total, (float, int)) or not isfinite(total) or total < 0:
            raise ValueError("invalid measured wall time")
        combined.append(total)
        for item in entries:
            for key in (*PHASES, "total_ms"):
                if (
                    not isinstance(item[key], (float, int))
                    or not isfinite(item[key])
                    or item[key] < 0
                ):
                    raise ValueError(
                        "all actual cold execution phases must be measured"
                    )
            if (
                item["total_ms"] + 1e-6 < sum(item[key] for key in PHASES)
                or type(item["edge_count"]) is not int
                or item["edge_count"] < 0
            ):
                raise ValueError("timing phases or edge count inconsistent")
            rss = item.get("peak_cpu_rss_bytes")
            if type(rss) is not int or rss < 0:
                raise ValueError("valid RAM measurement missing")
            for name in ("peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes"):
                value = item.get(name)
                if (hardware.get("gpus") and value is None) or (
                    value is not None and (type(value) is not int or value < 0)
                ):
                    raise ValueError("valid GPU memory measurement missing")
            values[item["detector_id"]].append(item["total_ms"])
        if total + 1e-6 < max(item["total_ms"] for item in entries):
            raise ValueError("aggregate time excludes detector execution")
    summary = {}
    for name, times in {**values, "all_detectors": combined}.items():
        p90 = sorted(times)[ceil(0.9 * len(times)) - 1] / 1000
        rtf = sum(times) / 1000 / (len(windows) * 900)
        summary[name] = {"p90_seconds": p90, "real_time_factor": rtf}
        if p90 >= 900 or rtf >= 1:
            raise ValueError("detector cold window real-time admission failed")
    return summary


DISABLE_TQDM = True


# 记录处理阶段起点。
def log_start(_file_: str):
    log(f"======= START SUBTASK {os.path.basename(_file_)} =======")


# 输出当前处理信息。
def log(msg: str, return_line=False, pre_return_line=False, *args, **kwargs):
    if pre_return_line:
        print("")

    now = datetime.now()
    timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
    print(f"{timestamp} - {msg}", *args, **kwargs)

    if return_line:
        print("")


# 为迭代过程记录进度。
def log_tqdm(iterator, desc="", logging=True, **kwargs):
    from tqdm import tqdm

    now = datetime.now()
    timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
    if DISABLE_TQDM and logging:
        log(f"{desc}...")
    return tqdm(iterator, desc=f"{timestamp} - {desc}", disable=DISABLE_TQDM, **kwargs)


# 采集子进程和容器的原始资源记录；不把这些采样当作推理耗时。
def sample_process_resources(path, process, data_root):
    value = {
        "time_ns": time.time_ns(),
        "pid": process.pid,
        "free_disk_bytes": shutil.disk_usage(data_root).free,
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
