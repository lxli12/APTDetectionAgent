"""采集损失、计时和资源原记录；不训练模型、不计算检测效果。"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
from importlib.metadata import PackageNotFoundError, version
import json
import logging
import math
import os
from pathlib import Path
import platform
import resource
from statistics import mean
import sys
from threading import Event, Lock, Thread
import time
from weakref import WeakKeyDictionary
from zoneinfo import ZoneInfo

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import psutil
import torch
from tqdm import tqdm

from apt_detection_agent.utils.configuration import agent_defaults
from apt_detection_agent.utils.storage import atomic_json, digest

PHASES = ("feature_update_ms", "inference_ms", "state_update_ms", "materialization_ms")
_timing_lock = Lock()
_progress_stack = []


class Progress(tqdm):
    """终端原位刷新，后台按同一进度格式输出有界频率日志。"""

    def __init__(self, iterable=None, desc="", **kwargs):
        """按统一配置选择终端刷新或后台日志模式。"""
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
        kwargs.setdefault("leave", not _progress_stack)
        kwargs.setdefault("position", 0)
        kwargs.setdefault("ascii", False)
        total = kwargs.get("total")
        if total is None and iterable is not None:
            try:
                total = len(iterable)
            except (TypeError, AttributeError):
                pass
        if total is not None:
            kwargs.setdefault("total", total)
        kwargs.setdefault(
            "bar_format",
            (
                "{desc}: {percentage:3.0f}%|{bar:12}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]"
                if total is not None
                else "{desc}: {n_fmt} " + kwargs.get("unit", "items") + " processed [{elapsed}{postfix}]"
            ),
        )
        _progress_stack.append(self)
        kwargs.setdefault("disable", settings["mode"] == "off")
        kwargs.setdefault("dynamic_ncols", not self.log_mode)
        super().__init__(iterable, desc=f"{self.started_at} - {desc}", **kwargs)

    def display(self, msg=None, pos=None):
        """去重并限频输出进度，完成帧仅记录一次。"""
        if _progress_stack and _progress_stack[-1] is not self:
            return True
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
            self.fp.write(f"{text}\n")
            self.fp.flush()
            return True
        return super().display(msg, pos)

    def close(self):
        """结束活动行并释放嵌套显示位置，不向终端发送向上移动光标。"""
        try:
            super().close()
        finally:
            if self in _progress_stack:
                _progress_stack.remove(self)


class ResourceMeter:
    """累积策略决策、调查窗口和进程资源的实测用量。"""

    def __init__(self):
        """初始化墙钟、CPU 和可选 GPU 测量状态。"""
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

    def decision(self, seconds, usage=None):
        """记录一次决策延迟并累积 CPU 与可用 GPU 测量。"""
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

    def close_window(self, at=None):
        """结束当前调查窗口的活动计时。"""
        now = time.perf_counter() if at is None else at
        if self.window_started is not None:
            self.windows.append(max(0, now - self.window_started))
        self.window_started = None

    def report(self):
        """汇总决策延迟、活动窗口耗时和峰值资源指标。"""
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


def log(msg: str, return_line=False, pre_return_line=False, *args, **kwargs):
    """按统一时区和时间格式输出进度消息。"""
    if pre_return_line:
        print("")

    now = datetime.now(ZoneInfo(agent_defaults()["progress"]["timezone"]))
    timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
    kwargs.setdefault("flush", True)
    if _progress_stack:
        kwargs.pop("flush", None)
        tqdm.write(f"{timestamp} - {msg}", *args, **kwargs)
    else:
        print(f"{timestamp} - {msg}", *args, **kwargs)

    if return_line:
        print("")


def log_start(_file_: str):
    """输出当前处理模块的启动标记。"""
    log(f"======= START SUBTASK {os.path.basename(_file_)} =======")


def log_tqdm(iterator, desc="", logging=True, **kwargs):
    """为迭代过程创建遵循统一进度配置的包装器。"""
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
        """记录 Gensim 嵌入训练的轮次进度。"""

        def __init__(self, total):
            """创建指定轮数的训练进度条。"""
            self.progress = Progress(total=total, desc=description, unit="epoch")

        def on_train_begin(self, model):
            """保留 Gensim 训练开始回调，不修改模型状态。"""
            pass

        def on_epoch_begin(self, model):
            """保留 Gensim 轮次开始回调，不修改模型状态。"""
            pass

        def on_epoch_end(self, model):
            """完成一轮训练后更新进度。"""
            self.progress.update(1)

        def on_train_end(self, model):
            """全部轮次结束后关闭进度条。"""
            if self.progress.n >= self.progress.total:
                self.progress.close()

    def train(model, *args, **kwargs):
        """为当前模型追加显示回调，再执行原训练方法。"""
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


def append_metrics(output, metrics):
    """追加一次完整优化步的原始指标，拒绝非有限数值。"""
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


def finite_loss(loss):
    """检查损失是有限标量，并返回不携带梯度的数值。"""
    if loss.numel() != 1 or not torch.isfinite(loss.detach()).all():
        raise FloatingPointError(
            "non-finite or non-scalar training loss; update aborted"
        )
    return float(loss.detach())


def record_run(output, *, stage, resolved=None):
    """保存当前调用的简短配置与运行环境，不扫描源码。"""

    def public(value):
        """递归移除凭据字段并将配置转换为可序列化值。"""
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
    path = Path(output) / "runtime-info.json"
    atomic_json(
        path,
        {
            "stage": stage,
            "config_path": str(Path(output) / "config.yaml"),
            "resolved": public(resolved or {}),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": packages,
            "recorded_at_utc": stamp,
        },
    )
    return path


def resume_metrics(output, step):
    """保留恢复点前的指标，将丢弃更新另存为诊断记录。"""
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


def plot_metrics(output):
    """绘制原始未平滑指标，允许强化学习损失为零或负数。"""

    root = Path(output)
    path = root / "metrics/history.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    directory = root / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    saved = []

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


def profile_identity(hardware, concurrency):
    """核对硬件及检测器并发配置并计算其稳定身份。"""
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


def release_gpu_cache(torch_module):
    """归还各可见GPU的空闲缓存；保留活动张量、模型状态和RNG。"""
    if torch_module.cuda.is_initialized():
        for device in range(torch_module.cuda.device_count()):
            with torch_module.cuda.device(device):
                torch_module.cuda.empty_cache()


def gpu_memory_usage(device):
    """读取 CUDA 峰值显存用量，非 CUDA 设备返回未测量状态。"""
    if str(device).startswith("cuda"):
        return {
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
    return {"peak_gpu_allocated_bytes": None, "peak_gpu_reserved_bytes": None}


@contextmanager
def measured(stage, **metadata):
    """记录代码段耗时，按显式环境配置追加计时日志。"""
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
    """为函数构造阶段计时装饰器。"""

    def decorate(function):
        """绑定待计时函数并保留其元数据。"""

        @wraps(function)
        def wrapper(*args, **kwargs):
            """在计时上下文中执行原函数。"""
            with measured(stage):
                return function(*args, **kwargs)

        return wrapper

    return decorate


@contextmanager
def measure_resources(device="cpu"):
    """测量代码段墙钟、CPU 时间、采样峰值内存及当前进程的 CUDA 峰值。"""
    process = psutil.Process()
    stop = Event()
    result = {
        "peak_cpu_rss_bytes": 0,
        "peak_cpu_percent": 0.0,
        "rss_sampling_seconds": 0.05,
        "child_rss_available": True,
    }
    process.cpu_percent()

    def sample():
        """采样当前进程及其子进程的总驻留内存，保留最高值。"""
        while True:
            rss = process.memory_info().rss
            try:
                children = process.children(recursive=True)
            except (psutil.Error, PermissionError):
                children = []
                result["child_rss_available"] = False
            for child in children:
                try:
                    rss += child.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
                except (psutil.AccessDenied, PermissionError):
                    result["child_rss_available"] = False
            result["peak_cpu_rss_bytes"] = max(result["peak_cpu_rss_bytes"], rss)
            result["peak_cpu_percent"] = max(
                result["peak_cpu_percent"], process.cpu_percent()
            )
            if stop.wait(result["rss_sampling_seconds"]):
                return

    cuda = str(device).startswith("cuda")
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started, cpu_started = time.perf_counter(), time.process_time()
    sampler = Thread(target=sample, daemon=True)
    sampler.start()
    try:
        yield result
    finally:
        if cuda:
            torch.cuda.synchronize(device)
        result.update(
            wall_seconds=time.perf_counter() - started,
            cpu_seconds=time.process_time() - cpu_started,
        )
        stop.set()
        sampler.join()
        result.update(gpu_memory_usage(device))
