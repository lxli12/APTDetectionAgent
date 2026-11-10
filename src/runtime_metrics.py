"""采集损失、计时和资源原记录；不训练模型、不计算检测效果。"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
from importlib.metadata import PackageNotFoundError, version
from math import ceil, isfinite
from pathlib import Path
from statistics import mean
from threading import Lock
from zoneinfo import ZoneInfo
from weakref import WeakKeyDictionary
import json
import logging
import math
import os
import platform
import resource
import subprocess
import sys
import time

from tqdm import tqdm

from env.schemas import AGENT_WINDOW_NS as WINDOW_NS
from storage import agent_defaults, atomic_json, digest, file_hash

# 来源：pidsmaker/utils/utils.py

# 检测器、SFT 和 RL 共用指标记录；本模块不依赖任何训练器，避免环境层反向导入 training。
# 持久化优化步诊断、运行来源与未平滑的训练曲线。


# ── 训练原始记录与曲线 ──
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
# Independent implementation; source attribution: THIRD_PARTY_NOTICES.md.
# 为每次训练启动保存独立的配置与环境来源快照。
def record_run(output, config, *, stage, identity, resolved=None):
    """Save a per-invocation snapshot; never overwrite prior resume provenance."""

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

    # 记录当前源码目录和启动脚本；不依赖设计文档。
    source_root = Path(__file__).resolve().parent
    root = source_root.parent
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


# 记录策略调用与窗口执行的时间、令牌和资源消耗。


# ── Agent 决策与窗口计时 ──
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

    # 结算窗口公开后到 Agent 提交的耗时，后台推理单独计量。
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
            "active_measurement_method": "sum of Agent-visible investigation intervals including harness/checkpoint work; detector compute and publication waits are reported separately",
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


PHASES = ("feature_update_ms", "inference_ms", "state_update_ms", "materialization_ms")


# ── 计时证据身份与校验 ──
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
        from preprocessing.datasets import SourceCalendar

        calendar = SourceCalendar.for_partition(partition)
        expected = [
            list(window)
            for window in calendar.windows(
                calendar.intervals[0][0], calendar.intervals[-1][1]
            )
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


# ── 公共进度日志 ──
# 记录处理阶段起点。
def log_start(_file_: str):
    log(f"======= START SUBTASK {os.path.basename(_file_)} =======")


# 输出当前处理信息。
def log(msg: str, return_line=False, pre_return_line=False, *args, **kwargs):
    if pre_return_line:
        print("")

    now = datetime.now(ZoneInfo(agent_defaults()["progress"]["timezone"]))
    timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
    kwargs.setdefault("flush", True)
    print(f"{timestamp} - {msg}", *args, **kwargs)

    if return_line:
        print("")


# 为迭代过程记录进度。
class Progress(tqdm):
    """终端原位刷新，后台按同一进度格式输出有界频率日志。"""

    def __init__(self, iterable=None, desc="", **kwargs):
        settings = agent_defaults()["progress"]
        self.started_at = datetime.now(ZoneInfo(settings["timezone"])).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        self._last_logged_text = None
        self._last_completed_frame = None
        self.log_mode = settings["mode"] == "log" or (
            settings["mode"] == "auto" and not sys.stderr.isatty()
        )
        kwargs.setdefault(
            "mininterval",
            (
                settings["refresh_seconds"]
                if self.log_mode
                else settings["terminal_refresh_seconds"]
            ),
        )
        kwargs.setdefault("leave", True)
        kwargs.setdefault("disable", settings["mode"] == "off")
        super().__init__(iterable, desc=desc, **kwargs)

    def display(self, msg=None, pos=None):
        if self.log_mode:
            if msg == "":
                return True
            if self.total is not None and self.n >= self.total:
                completed = (self.n, self.total, self.desc, self.postfix)
                if completed == self._last_completed_frame:
                    return True
                self._last_completed_frame = completed
            text = msg if msg is not None else str(self)
            if text == self._last_logged_text:
                return True
            self._last_logged_text = text
            self.fp.write(f"{self.started_at} - {text}\n")
            self.fp.flush()
            return True
        return super().display(
            f"{self.started_at} - {str(self) if msg is None else msg}", pos
        )


def log_tqdm(iterator, desc="", logging=True, **kwargs):
    return Progress(
        iterator,
        desc=desc,
        disable=not logging
        or kwargs.pop("disable", False)
        or agent_defaults()["progress"]["mode"] == "off",
        **kwargs,
    )


@contextmanager
def embedding_progress(model_class, description, total_epochs=None):
    """只添加 Gensim 显示回调，不改变参数、优化步或随机数。"""
    original = model_class.train
    callbacks = WeakKeyDictionary()

    class Epochs:
        def __init__(self, total):
            self.progress = Progress(total=total, desc=description, unit="epoch")

        def on_train_begin(self, model):
            pass

        def on_epoch_begin(self, model):
            pass

        def on_epoch_end(self, model):
            self.progress.update(1)

        def on_train_end(self, model):
            if self.progress.n >= self.progress.total:
                self.progress.close()

    def train(model, *args, **kwargs):
        if model not in callbacks:
            callbacks[model] = Epochs(total_epochs or kwargs["epochs"])
        kwargs["callbacks"] = (*kwargs.get("callbacks", ()), callbacks[model])
        return original(model, *args, **kwargs)

    model_class.train = train
    try:
        yield
    finally:
        model_class.train = original
        for callback in callbacks.values():
            callback.progress.close()


# ── 进程和设备资源采样 ──


def release_gpu_cache(torch_module):
    """归还各可见GPU的空闲缓存；保留活动张量、模型状态和RNG。"""
    if torch_module.cuda.is_initialized():
        for device in range(torch_module.cuda.device_count()):
            with torch_module.cuda.device(device):
                torch_module.cuda.empty_cache()


# 采样指定设备的峰值显存；CPU 路径保持无 GPU 依赖。
def gpu_memory_usage(device):
    if str(device).startswith("cuda"):
        import torch

        return {
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
    return {"peak_gpu_allocated_bytes": None, "peak_gpu_reserved_bytes": None}


_timing_lock = Lock()


@contextmanager
def measured(stage, **metadata):
    start = time.perf_counter()
    try:
        yield
    finally:
        destination = os.environ.get("APT_RUNTIME_TIMINGS")
        if destination:
            row = {
                "stage": stage,
                "seconds": time.perf_counter() - start,
                "unix_time": time.time(),
                **metadata,
            }
            try:
                with _timing_lock:
                    with Path(destination).open("a") as stream:
                        stream.write(json.dumps(row, sort_keys=True) + "\n")
            except OSError:
                logging.getLogger(__name__).exception("Runtime timing output failed")


def timed(stage):
    def decorate(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            with measured(stage):
                return function(*args, **kwargs)

        return wrapper

    return decorate
