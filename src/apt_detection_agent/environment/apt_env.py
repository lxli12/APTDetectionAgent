"""装配调查环境，推进时间并约束数据可见性。"""

from __future__ import annotations

from apt_detection_agent.environment.tools.interface import detail_arguments

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
from collections import ChainMap
import logging
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
import time

import yaml

from apt_detection_agent.agent.memory.records import evidence_view
from apt_detection_agent.agent.memory.triggers import TriggerIndex
from apt_detection_agent.detectors.artifacts import iter_visible_rows, load_deployment
from apt_detection_agent.detectors.configuration import load_config
from apt_detection_agent.detectors.service import FrozenDetectorRegistry, load_backends, load_public_registry
from apt_detection_agent.environment.event_store import DetectorWindowStore
from apt_detection_agent.environment.tools.feedback import ContractError, FeedbackText, PublicValidationError, is_contract_error, public_validation_error, action_feedback, reused_fragment_feedback
from apt_detection_agent.environment.tools.interface import PreparedToolCall, ToolCall, ToolResult, parse_page_token, resolve_detail
from apt_detection_agent.environment.tools.registry import default_registry, invalid_cursor, restore_page_arguments
from apt_detection_agent.environment.windows import EpisodeTask, SourceCalendar, Visibility, task_inputs, verify_timing_evidence
from apt_detection_agent.preprocessing.dataset import DatasetAdapter, public_platform
from apt_detection_agent.preprocessing.events import source_relations
from apt_detection_agent.utils.configuration import TRAIN_PARTITIONS, MethodPaths, agent_root, WINDOW_NS, load_yaml, resource_root, ResumeStateMismatch
from apt_detection_agent.utils.storage import atomic_json, canonical, digest, read_json, utc_time


def build_environment(config, task=None, *, detector_gpu=None):
    """从分区公开配置装配 Parquet 回放、冻结检测器与调查工具。"""

    task = EpisodeTask.model_validate(config["task"]) if task is None else task
    execution, templates, artifacts, descriptors = execution_resources(config, task)
    source = config["dataset"]
    adapter = DatasetAdapter(task.partition, source["date_intervals_ns"], source["relations"], source["snapshot_id"])
    try:
        manager = FrozenDetectorRegistry(
            task.partition,
            artifacts,
            templates,
            runtime_descriptors=descriptors,
            registry_path=config["detector_registry"],
            profile=execution["profile"],
            hardware_profile=execution["hardware_profile"],
            concurrency_profile=execution["concurrency_profile"],
            timing_evidence=execution["timing_evidence"],
            direct_inference=execution.get("direct_inference", False),
            cache_root=execution.get("cache_root"),
            backends=(load_backends(descriptors, adapter, gpu=detector_gpu) if execution["profile"] == "cold_integrated" else None),
        )
        env = APTStreamEnv(
            adapter, manager, registry=default_registry(task.tool_limits, task.partition), prefetch=execution.get("detector_prefetch", True)
        )
        if task.resource_hashes.get("tool_registry") != env.registry.hash:
            raise ValueError("task must pin the actual tool registry hash")
        expected = task.resource_hashes.get("detector_registry")
        if expected != manager.hash:
            raise ValueError("task must pin the actual detector registry hash")
        return env, task
    except BaseException:
        adapter.close()
        raise


def prepare_agent_environment(
    settings, job, *, start_window=1, window_count=None, reuse_detectors_from=None, detector_gpu=None, detector_python=None
):
    """解析冻结运行资源并生成可执行的任务与环境配置。"""
    if reuse_detectors_from:
        if detector_gpu is not None or detector_python is not None:
            raise ValueError("cached investigations do not launch detectors; omit --detector-gpu and --detector-python")
        return prepare_cached_investigation(settings, reuse_detectors_from, window_count, start_window)
    partition = settings["partition"]
    artifacts, descriptors, templates = {}, {}, {}
    runtime = load_yaml(resource_root() / "configs/execution.yaml")["detector_inference"]
    if detector_gpu is not None:
        runtime["devices"] = {name: f"cuda:{detector_gpu}" for name in runtime["devices"]}
    if detector_python is not None:
        # 保留虚拟环境入口，不能沿符号链接解析到不含项目依赖的基础解释器。
        runtime["python"] = str(Path(detector_python).absolute())
    configuration = load_config(settings["detector_configuration"], settings["prepare_path"])
    specifications = {spec.template_id: spec for spec in configuration.detectors if spec.enabled}
    selected = settings["detectors"]
    if not isinstance(selected, list) or not selected or len(set(selected)) != len(selected) or set(selected) - specifications.keys():
        raise ValueError("detectors must list unique enabled registry IDs")
    for detector_id in selected:
        path = Path(
            settings["detector_artifacts"].get(detector_id, configuration.paths(partition, detector_id).artifacts / "deployment.json")
        )
        artifact, _ = load_deployment(path)
        if artifact["partition"] != partition or artifact["template_id"] != detector_id:
            raise ValueError("detector identity differs from requested run")
        artifacts[detector_id] = str(path)
        descriptors[detector_id] = copy.deepcopy(artifact["runtime_backend"])
        if descriptors[detector_id]["kind"] == "native":
            # 部署产物提供模型资源，本次准备从统一配置读取实际推理资源。
            descriptors[detector_id].update(
                {key: value for key, value in runtime.items() if key not in {"devices", "workers", "python"}},
                device=runtime["devices"][detector_id],
                python=runtime["python"] or descriptors[detector_id]["python"],
            )
            descriptors[detector_id]["log_path"] = str(
                MethodPaths(agent_root(partition, settings["exp_name"]), detector_id).logs / "agent-inference.log"
            )
        templates[detector_id] = specifications[detector_id].public_metadata()
    intervals = list(SourceCalendar.for_partition(partition).intervals)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True
    ).strip()
    execution = {
        "profile": "cold_integrated",
        "detector_prefetch": settings.get("detector_prefetch", True),
        "direct_inference": True,
        "timing_evidence": None,
        "hardware_profile": {
            "gpu": gpu,
            "platform": platform.platform(),
            "memory_limit_bytes": next(
                (
                    path.read_text().strip()
                    for path in (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
                    if path.is_file()
                ),
                None,
            ),
        },
        "concurrency_profile": {"workers": runtime["workers"], "order": list(artifacts)},
    }
    source = configuration.partitions[partition]
    task = EpisodeTask(
        run_id=settings["run_id"],
        partition=partition,
        host=partition,
        platform=public_platform(partition),
        split_role="agent_train" if partition in TRAIN_PARTITIONS else "agent_test",
        start_ns=min(a for a, b in intervals),
        end_ns=max(b for a, b in intervals),
        budgets=settings["budgets"],
        tool_limits=settings["tool_limits"],
        tool_execution=settings["tool_execution"],
        resource_hashes={},
        start_window=start_window,
        window_count=window_count,
    )
    task.resource_hashes.update(
        detector_registry=digest(templates),
        tool_registry=default_registry(task.tool_limits, task.partition).hash,
    )
    job.mkdir(parents=True, exist_ok=True)
    atomic_json(job / "detectors.json", {"templates": templates, "registry_hash": digest(templates)}, indent=2)
    env = {
        "task": task.model_dump(),
        "execution": execution,
        "detector_registry": str(job / "detectors.json"),
        "detector_artifacts": artifacts,
        "detector_backends": descriptors,
        "dataset": {"date_intervals_ns": intervals, "relations": source_relations(partition), "snapshot_id": source.snapshot_id},
    }
    agent = {
        "model_name": settings["model_profile"],
        "task": task.model_dump(),
        "environment": env,
        **{
            k: settings[k]
            for k in ("data_root", "exp_name", "prepare_path", "evaluation", "policy", "context", "memory", "ablations", "filter_agent", "reviewer_agent")
            if k in settings
        },
    }
    destination = MethodPaths(agent_root(partition, settings["exp_name"]), "agent").results / "config.yaml"
    if destination.exists() and task_inputs(yaml.safe_load(destination.read_text())) != task_inputs(agent):
        raise ValueError("experiment already contains a different Agent configuration")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(agent, allow_unicode=True, sort_keys=False))
    return task


def prepare_cached_investigation(settings, source_run, window_count, start_window=1):
    """复用既有检测器线索，从指定窗口开始建立空记忆调查。"""
    source_run = Path(source_run).resolve()
    previous = load_yaml(MethodPaths(source_run, "agent").results / "config.yaml")
    if (previous["task"]["partition"], previous["prepare_path"]) != (settings["partition"], settings["prepare_path"]):
        raise ValueError("source investigation uses a different dataset or prepare_path")
    cache_root = previous["environment"]["execution"].get("cache_root") or str(source_run / "runtime/environment/windows")
    latest = read_json(Path(cache_root) / "latest.json")["sequence"]
    cache_start = read_json(Path(cache_root) / "identity.json")["task"].get("start_window", 1)
    if start_window < cache_start or start_window + (window_count or 1) - 1 > latest:
        raise ValueError("requested windows exceed the saved detector clues")
    task = EpisodeTask.model_validate(
        {
            **previous["task"],
            "resource_hashes": {**previous["task"]["resource_hashes"], "tool_registry": default_registry(previous["task"]["tool_limits"], previous["task"]["partition"]).hash},
            "run_id": settings["run_id"],
            "episode_id": f"{source_run}#windows/{start_window}+{window_count or 'all'}",
            "start_window": start_window,
            "window_count": window_count,
            "budgets": settings["budgets"],
        }
    )
    environment = cached_environment(previous["environment"], task.model_dump(), cache_root)
    destination = MethodPaths(agent_root(task.partition, settings["exp_name"]), "agent").results / "config.yaml"
    if destination.resolve().is_relative_to(source_run):
        raise ValueError("continuation must use a new experiment directory")
    config = {
        "model_name": settings["model_profile"],
        "task": task.model_dump(),
        "environment": environment,
        "task_family_id": previous.get("task_family_id") or str(source_run.resolve()),
        "evaluation": previous["evaluation"],
        **{name: settings[name] for name in ("data_root", "exp_name", "prepare_path", "policy", "context", "memory", "ablations", "filter_agent", "reviewer_agent")},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    return task


def cached_environment(environment, task, cache_root):
    """复用同一份只读窗口线索，当前调查仍受自己的可见时间边界约束。"""
    result = copy.deepcopy(environment)
    result["task"] = task
    result["execution"].update(
        profile="warm_cached",
        direct_inference=False,
        timing_evidence=None,
        cache_root=str(Path(cache_root).resolve()),
        detector_prefetch=False,
    )
    return result


def execution_resources(config, task):
    """在打开数据源前核对冻结检测器产物和运行资源配置。"""

    execution = dict(config["execution"])
    cached = execution.get("cache_root")
    diagnostic = execution.get("direct_inference", False)
    if type(diagnostic) is not bool:
        raise ValueError("direct_inference must be boolean")
    if diagnostic:
        if execution.get("profile") != "cold_integrated" or execution.get("timing_evidence") is not None:
            raise ValueError("direct inference requires real inference and no prior timing evidence")
    if set(execution) - {"direct_inference", "detector_prefetch", "cache_root"} != {
        "profile",
        "hardware_profile",
        "concurrency_profile",
        "timing_evidence",
    }:
        raise ValueError("execution must explicitly freeze profile, hardware, concurrency and timing evidence")
    if execution["profile"] not in {"cold_integrated", "warm_cached"}:
        raise ValueError("invalid execution profile")

    templates = load_public_registry(config["detector_registry"], task.resource_hashes.get("detector_registry"))
    admitted = {key for key, meta in templates.items() if task.partition in meta["supported_partitions"]}
    if not admitted or set(config["detector_artifacts"]) != admitted:
        raise ValueError("every admitted partition detector must be deployed")
    artifacts = {}
    for key, path in config["detector_artifacts"].items():
        body, _ = load_deployment(path)
        if Path(body["deployment_manifest"]).resolve() != Path(path).resolve():
            raise ValueError("detector run points to a different deployment")
        artifacts[key] = body
    if any(a.get("production_data") is not True or a.get("partition") != task.partition for a in artifacts.values()):
        raise ValueError("production factory requires real partition-local deployments")
    descriptors = config.get("detector_backends") or {key: artifact["runtime_backend"] for key, artifact in artifacts.items()}
    timing = None
    if not diagnostic and not cached:
        timing = read_json(execution["timing_evidence"])
        verify_timing_evidence(
            timing,
            task.partition,
            {k: digest(v) for k, v in artifacts.items()},
            execution["hardware_profile"],
            execution["concurrency_profile"],
        )
        expected = set(SourceCalendar.for_partition(task.partition).windows(task.start_ns, task.end_ns))
        if not expected <= {tuple(w) for w in timing["expected_windows"]}:
            raise ValueError("cold measurement evidence does not cover every episode window")
    execution["timing_evidence"] = timing
    return execution, templates, artifacts, descriptors


def data_preflight(env, task):
    """扫描任务来源范围，核对事件顺序、端点及检测器输入关联。"""

    if not env.adapter.production:
        raise ValueError("production preflight rejects fixture data")
    adapter = env.adapter
    previous, count = None, 0
    nodes, source_ids = set(), set()
    while True:
        rows = adapter.scan(task.start_ns, task.end_ns, previous, 10000)
        if not rows:
            break
        for edge in rows:
            key = (edge.event_ns, edge.edge_id)
            if previous is not None and key <= previous or edge.edge_id in source_ids:
                raise ValueError("unstable or duplicate source edge lineage")
            if not task.start_ns <= edge.event_ns < task.end_ns:
                raise ValueError("edge outside declared public run interval")
            for node in (edge.src_uuid, edge.dst_uuid):
                if node not in nodes:
                    adapter.node(node, Visibility(edge.event_ns + 1))
                    nodes.add(node)
            source_ids.add(edge.edge_id)
            previous = key
            count += 1
    if not count:
        raise ValueError("declared partition has no loadable edges")
    for name, artifact in env.detectors.artifacts.items():
        if artifact.get("artifact_kind") == "runtime_resources":
            if artifact["partition"] != task.partition:
                raise ValueError("detector artifact scope mismatch")
            continue
        for row in iter_visible_rows(artifact, task.end_ns):
            if (
                not set(row["node_uuids"]) <= nodes
                or not set(row["required_edge_ids"]) <= source_ids
                or row["available_ns"] < row["event_ns"]
            ):
                raise ValueError("detector lineage or availability is invalid")
    if not env.detectors.artifacts:
        raise ValueError("prepared detector artifacts are required")
    return {
        "ok": True,
        "production_data": True,
        "partition": task.partition,
        "source_edges": count,
        "source_nodes": len(nodes),
        "source_snapshot_id": adapter.snapshot_id,
        "tool_registry_hash": env.registry.hash,
        "detector_registry_hash": env.detectors.hash,
        "checks": {"ordered_edges": True, "endpoints_visible": True, "detector_lineage": True},
        "hidden_gt_coverage_checked": False,
    }


class TimeGatedReplayEngine:
    """按完整十五分钟窗口读取事件并推进公开可见边界。"""

    def __init__(self, adapter, task):
        """绑定公开源日历和任务范围，初始化事件回放游标。"""
        page_size = task.tool_execution.replay_events_per_read
        if type(page_size) is not int or page_size <= 0:
            raise ValueError("source page size must be positive")
        self.adapter, self.task = adapter, task
        self.page_size = page_size
        intervals = getattr(adapter, "date_intervals", None)
        if adapter.production and not intervals:
            raise ValueError("production replay requires selected source dates")
        self.calendar = SourceCalendar(intervals or [(task.start_ns, task.end_ns)])
        if adapter.production and self.calendar.identity != SourceCalendar.for_partition(task.partition).identity:
            raise ValueError("replay source dates differ from the official test split")
        self.windows = self.calendar.windows(task.start_ns, task.end_ns)
        if not self.windows:
            raise ValueError("episode contains no selected source windows")
        # 只定位首条可回放事件；不发布其内容，也不把无记录前缀交给策略。
        for lo, hi in self.calendar.intervals:
            start, end = max(lo, task.start_ns), min(hi, task.end_ns)
            if start >= end:
                continue
            first = adapter.scan(start, end, limit=1)
            if first:
                origin = first[0].event_ns // WINDOW_NS * WINDOW_NS
                self.windows = self.calendar.windows(origin, task.end_ns)
                break
        else:
            raise ValueError("episode contains no replayable events")
        start_window = getattr(task, "start_window", 1)
        if start_window + (getattr(task, "window_count", None) or 1) - 1 > len(self.windows):
            raise ValueError(f"requested window range exceeds {len(self.windows)} replay windows")
        self.history_start = self.windows[start_window - 1][0]
        self.window_start = self.window_end = self.history_start
        self.visible = Visibility(self.window_start)
        self.nodes = set()
        self.node_count = 0
        self.edge_count = 0
        self.batch = []
        self.done = False
        self.sequence = start_window - 1

    def advance(self):
        """读完并验证当前完整窗口后提交时间边界和事件清单。"""
        if self.done:
            return None
        if self.sequence >= len(self.windows):
            self.done = True
            return None
        start, end = self.windows[self.sequence]
        skipped = self.calendar.gaps(self.window_end, start)
        batch = list(self.adapter.iter_scan(start, end, self.page_size))
        visible = Visibility(end)
        new_nodes = {n for e in batch for n in (e.src_uuid, e.dst_uuid)} - self.nodes

        types = Counter(self.adapter.node_attributes(n).node_type for n in new_nodes)
        self.window_start, self.window_end = start, end
        self.visible = visible
        self.batch = batch
        self.nodes.update(new_nodes)
        self.node_count = len(self.nodes)
        self.new_node_ids = sorted(new_nodes)
        self.edge_count += len(batch)
        self.sequence += 1
        return {
            "window_start": start,
            "window_end": end,
            "visible_until_exclusive": end,
            "release_sequence": self.sequence,
            "skipped_intervals": skipped,
            "new_nodes": len(new_nodes),
            "new_edges": len(batch),
            "edge_type_counts": dict(Counter(e.relation for e in batch)),
            "node_type_counts": dict(types),
        }

    def snapshot(self):
        """只保存游标和计数；当前事件可从不可变数据源重新读取。"""
        return {
            "calendar_hash": self.calendar.identity,
            "sequence": self.sequence,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "visible": vars(self.visible),
            "done": self.done,
            "node_count": self.node_count,
            "edge_count": self.edge_count,
        }

    def restore(self, state):
        """恢复窗口游标及计数，并从固定数据源重建当前窗口事件。"""
        sequence = state["sequence"]
        expected = self.windows[sequence - 1] if sequence else (self.windows[0][0], self.windows[0][0])
        if state["calendar_hash"] != self.calendar.identity or expected != (state["window_start"], state["window_end"]):
            raise ResumeStateMismatch("invalid replay checkpoint frontier")
        self.sequence = sequence
        self.window_start, self.window_end = expected
        self.visible = Visibility(self.window_end)
        self.done, self.edge_count = state["done"], state["edge_count"]
        self.node_count = state["node_count"]
        self.batch = []
        if sequence:
            self.batch = list(self.adapter.iter_scan(self.window_start, self.window_end, self.page_size))


class WindowPipeline:
    """独占 detector 状态，最多计算调用方请求的下一个窗口。"""

    def __init__(self, env):
        """初始化独立检测窗口执行器，并恢复已提交的窗口状态。"""
        self.env = env
        self.runtime = env._detector_runtime
        self.replay = TimeGatedReplayEngine(env.adapter, env.task)
        root = env._storage_root
        if root is None:
            self.temporary = TemporaryDirectory(prefix="apt-windows-")
            root = self.temporary.name
        self.cache_only = self.runtime.cache_root is not None
        if self.cache_only:
            root = self.runtime.cache_root
            identity = read_json(Path(root) / "identity.json")
        else:
            identity = self.identity(env.task, self.runtime)
        self.rebase_counts = self.cache_only and env.task.start_window != identity["task"].get("start_window", 1)
        self.store = DetectorWindowStore(root, identity, history_start=self.replay.history_start if self.rebase_counts else None)
        if self.cache_only:
            last = env.task.start_window + env.task.window_count - 1 if env.task.window_count else len(self.replay.windows)
            if env.task.start_window < identity["task"].get("start_window", 1) or last > (self.store.latest or {}).get("sequence", 0):
                raise ValueError("requested range exceeds detector cache; specify an available --start-window and --window-count")
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="detector-window")
        self.future = None
        self.requested = None
        self.stopped = False
        if self.cache_only:
            self.runtime.reset()
        else:
            saved = self.store.restore()
            if saved:
                self.runtime.restore(saved["detector"])
                self.replay.restore(saved["replay"])
                for index in range(env.task.start_window, self.store.latest["sequence"] + 1):
                    self.replay.nodes.update(self.store.window(index)["new_node_ids"])
            else:
                self.runtime.reset()

    @staticmethod
    def identity(task, runtime):
        """组合任务范围和检测器配置，确定窗口存储身份。"""
        return {"task": task_inputs(task.model_dump()), "resource_paths": runtime.resource_paths, "execution_settings": runtime.execution_settings}

    def advance(self, sequence):
        """按序请求一个尚未提交的窗口，避免重复预计算。"""
        if sequence > len(self.replay.windows):
            return
        if self.requested == sequence:
            return
        if self.future is not None:
            self.future.result()
        self.requested = sequence
        self.future = self.pool.submit(self._prepare, sequence)

    def take(self, sequence):
        """等待目标窗口完成，返回该窗口独立的公开回放与评分视图。"""
        if sequence > len(self.replay.windows):
            return None
        self.advance(sequence)
        wait_started_at = utc_time(time.time_ns())
        wait_started = time.perf_counter()
        window, view, discovery, preparation = self.future.result()
        preparation_wait_ms = (time.perf_counter() - wait_started) * 1000 if self.requested == sequence else 0.0
        wait_completed_at = utc_time(time.time_ns())
        manifest = self.replay.advance() if self.rebase_counts else window["manifest"]
        replay = copy.copy(self.replay)
        replay.nodes = set()
        if sequence != self.replay.sequence:
            replay.restore(window["replay"])
        telemetry = {**window["telemetry"], "discovery": discovery, "preparation_wait_ms": preparation_wait_ms,
                     "preparation_wait_started_at_utc": wait_started_at, "preparation_wait_completed_at_utc": wait_completed_at}
        if preparation is not None:
            telemetry = {**telemetry, "preparation": preparation}
        if self.cache_only:
            cache_seconds = preparation["cache_read_seconds"]
            telemetry = {
                **telemetry,
                "profile": "warm_cached",
                "warm_cached": True,
                "direct_inference": False,
                "all_detectors_ms": 0.0,
                "source_read_ms": 0.0,
                "detectors": [],
                "cache_read_ms": cache_seconds * 1000,
                "cache_source": str(self.store.root),
                "preparation": preparation,
            }
        return manifest, replay, view, telemetry

    def close(self):
        """等待后台任务结束并关闭窗口存储。"""
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
        self.stopped = True
        self.store.close()

    def _prepare(self, sequence):
        """后台准备独立评分视图，只在 take 取走后向调查公开。"""
        preparation = None
        if not self.cache_only and sequence > (self.store.latest or {}).get("sequence", 0):
            preparation = self._compute()
        started_at = utc_time(time.time_ns())
        began = time.perf_counter()
        window = self.store.window(sequence)
        manifest = window["manifest"]
        view = copy.copy(self.runtime)
        view.end = manifest["window_end"]
        view.rows = window["scores"]
        view.score_store = self.store
        view.backends = {}
        cache_read_seconds = time.perf_counter() - began
        discovery = view.prepare_discovery(manifest["window_start"], view.end, self.store.history_start)
        elapsed = time.perf_counter() - began
        if preparation is None:
            preparation = {"started_at_utc": started_at, "total_seconds": 0.0}
        preparation.update(completed_at_utc=utc_time(time.time_ns()), cache_read_seconds=cache_read_seconds,
                           candidate_cache_seconds=elapsed - cache_read_seconds, total_seconds=preparation["total_seconds"] + elapsed)
        return window, view, discovery, preparation

    def _compute(self):
        """读取下一窗口并完成四路评分，再原子保存结果与恢复状态。"""
        began = time.perf_counter()
        started_at = utc_time(time.time_ns())
        manifest = self.replay.advance()
        if manifest is None:
            return
        source_ms = (time.perf_counter() - began) * 1000
        telemetry = self.runtime.advance_window(self.replay.window_start, self.replay.window_end, self.replay.batch)
        detectors_finished = time.perf_counter()
        telemetry["source_read_ms"] = source_ms
        window = {
            "manifest": manifest,
            "replay": self.replay.snapshot(),
            "new_node_ids": self.replay.new_node_ids,
            "scores": self.runtime.rows,
            "telemetry": telemetry,
            "input_edge_ids": [edge.edge_id for edge in self.replay.batch],
        }
        self.store.commit(self.replay.sequence, window, {"replay": self.replay.snapshot(), "detector": self.runtime.snapshot()})
        completed = time.perf_counter()
        return {"started_at_utc": started_at, "completed_at_utc": utc_time(time.time_ns()),
                "source_read_seconds": source_ms / 1000, "detector_seconds": detectors_finished - began - source_ms / 1000,
                "publication_seconds": completed - detectors_finished, "total_seconds": completed - began}


class APTStreamEnv:
    """协调时间门控、四路检测器、调查工具、预算和可恢复状态。"""


    def __init__(self, adapter, detectors, registry=None, *, prefetch=True):
        """注入回放、检测器与工具依赖，初始化环境状态容器。"""
        if type(prefetch) is not bool:
            raise ValueError("detector_prefetch must be boolean")
        self.prefetch = prefetch
        self._storage_root = None
        self.pending_advance = False
        self._custom_registry = registry
        self.adapter, self.detectors = adapter, detectors
        self._detector_runtime = detectors
        self.registry = registry or default_registry()
        self.memory_reader = None
        self.ablations = {}

    def configure_investigation(self, ablations, memory_reader=None):
        """按消融配置绑定调查工具与记忆读取接口。"""
        self.ablations = dict(ablations)
        self.registry = self.registry.for_investigation(ablations)
        self.memory_reader = memory_reader

    def configure_storage(self, root):
        """设置窗口结果和恢复状态的存储位置。"""
        self._storage_root = Path(root)

    def reset(self, task):
        """绑定任务并重置调查状态，打开首个窗口。"""
        self._stop_prefetch()
        self.detectors = self._detector_runtime
        if task.partition != self.adapter.partition or task.partition != self.detectors.partition:
            raise ValueError("partition mismatch")
        self.registry = self._custom_registry or default_registry(task.tool_limits, task.partition)
        if self._custom_registry and self._custom_registry.hash != default_registry(task.tool_limits, task.partition).hash:
            raise ValueError("tool registry differs from frozen task limits")
        if self.adapter.production and task.resource_hashes.get("tool_registry") != self.registry.hash:
            raise ValueError("production task must pin tool registry hash")
        if self.adapter.production:
            if task.platform != public_platform(task.partition):
                raise ValueError("task platform differs from official public dataset")
        self.task = task
        self.replay = TimeGatedReplayEngine(self.adapter, task)
        self.detectors.reset()
        self.detector_window_timings = []
        self.observed_nodes, self.observed_edges = set(), set()
        self.evidence, self.anomalies = {}, {}
        self.calls = self.decisions = self.input_tokens = self.output_bytes = self.invalid_streak = 0
        self.successful = self.failed = self.empty_queries = self.successful_queries = 0
        self.categories = {k: 0 for k in ["detector", "provenance", "memory_read", "control"]}
        self.page_keys = {}
        self.page_queries = {}
        self.presented_pages = {}
        self.overview_groups = {}
        self.version = 0
        self.done = False
        self.reason = None
        self.last_result = None
        self.exhaustion = {"token": False}
        self.pending_advance = False
        self.manifest = None
        self.window_started_monotonic = time.perf_counter()
        self.previous_window_finished_monotonic = self.window_started_monotonic
        self._window_pipeline = WindowPipeline(self)
        self._advance_window()
        return self.observe()

    def observe(self):
        """返回当前公开窗口、处理状态和剩余预算。"""
        return {
            "disabled_components": [name for name, disabled in self.ablations.items() if disabled],
            "available_tools": [name for name, spec in self.registry.specs.items()],
            "catalog": self.detectors.capabilities(),
            "schema": {
                "node_types": ["subject", "file", "netflow"],
                # 公开适配器实际返回的字段及其证据含义，供策略确定查询范围。
                "node_attributes": {
                    "subject": ["path", "cmd"],
                    "file": ["path"],
                    "netflow": ["src_addr", "src_port", "dst_addr", "dst_port"],
                },
                "event_fields": {
                    "edge_id": "Stable event identifier",
                    "src_uuid": "Source entity identifier",
                    "dst_uuid": "Destination entity identifier",
                    "relation": "Recorded audit operation",
                    "event_ns": "Event timestamp in nanoseconds",
                    "source_row_key": "Source table row identifier",
                },
                "evidence_scope": "Entity attributes and timestamped audit operations within the released time prefix",
                "unavailable_observations": ["file_contents", "network_payload", "external_reputation"],
                "relations": list(getattr(self.adapter, "relations", ())),
                "os": [self.task.platform] if self.task.platform else [],
            },
            "tool_limits": self.task.tool_limits,
            "history_start_ns": self.replay.history_start,
            "run_id": self.task.run_id,
            "partition": self.task.partition,
            "visible_until_exclusive": self.replay.visible.event_ns,
            "window": self.manifest,
            "detector_overview": (self.detector_window_timings[-1].get("discovery", {}) if self.detector_window_timings else {}),
            "detector_processing": (self.detector_window_timings[-1].get("processing", {}) if self.detector_window_timings else {}),
            "done": self.done,
            "termination_reason": self.reason,
            "last_result": self.last_result.model_dump() if self.last_result else None,
        }

    def step(self, call, *, memory_committed=False, annotations=None):
        """执行一次工具动作，提交结果与用量，失败时恢复事务状态。"""
        if self.done:
            raise ValueError("run has ended")
        if isinstance(call, PreparedToolCall):
            call, raw = call.action, call.requested_action
        else:
            raw = call.model_dump() if hasattr(call, "model_dump") else call
            try:
                call = ToolCall.model_validate(raw)
                call = self.validate(call, raw).action
            except Exception as exc:
                if is_contract_error(exc):
                    return self.reject(raw, public_validation_error(exc))
                raise
        call_id = None
        before = self.version
        started = time.perf_counter()
        name = call.tool_name
        category = self.registry.specs[name].category if name in self.registry.specs else "provenance"
        # 先验证推进请求，窗口只由驱动器在 Agent 提交后开放。
        changes_window = False
        executed = False
        execution_phase = "preparation"
        try:
            changes_window = name == "advance_time"
            pending_before = self.pending_advance
            manifest_before = copy.deepcopy(self.manifest)
            done_before, reason_before = self.done, self.reason
            execution_phase = "execution"
            self.calls += 1
            call_id = f"CALL-{self.calls:06}"
            self.categories[category] += 1
            executed = True
            payload, page, new_evidence, new_anomalies = self.registry.execute(self, call, call_id)
            execution_phase = "result"
            if annotations:
                payload.update(annotations)
            self.registry.validate_result(name, payload)
            nodes = set(payload.get("node_uuids", []))
            edges = set(payload.get("edge_ids", []))
            for field in ("records",):
                for card in payload.get(field, []):
                    nodes.update(n["node_uuid"] for n in card.get("entities", []))
                    edges.update(e["event_id"] for e in card.get("events", []))
            for c in new_evidence + new_anomalies:
                nodes.update(c.node_uuids)
                edges.update(c.edge_ids)
            result = ToolResult(
                call_id=call_id,
                tool_name=name,
                status="ok",
                visible_until_exclusive=self.replay.visible.event_ns,
                state_version_before=before,
                state_version_after=before + 1,
                payload=payload,
                page=page,
                evidence_card_ids=[c.record_id for c in new_evidence],
                anomaly_card_ids=[c.record_id for c in new_anomalies],
                usage={"nodes": len(nodes), "edges": len(edges)},
            )
            self.observed_nodes |= nodes
            self.observed_edges |= edges
            for c in new_evidence:
                self.evidence.setdefault(c.record_id, c)
            for c in new_anomalies:
                self.anomalies.setdefault(c.record_id, c)
            self.successful += 1
            self.invalid_streak = 0
            self.version += 1
            if category in ("provenance", "detector") and not page.get("reused"):
                self.successful_queries += 1
                if not nodes and not edges and not payload.get("distribution") and not payload.get("overview"):
                    self.empty_queries += 1
        except Exception as exc:
            if execution_phase == "result" or not is_contract_error(exc):
                logging.getLogger("apt_detection_agent.environment").exception("Tool %s failed during %s", name, execution_phase)
            if changes_window and executed:
                self.pending_advance = pending_before
                self.manifest = manifest_before
                self.done, self.reason = done_before, reason_before
            if execution_phase == "result":
                status, error = "tool_error", "RUNTIME_ERROR: tool returned a result outside its output contract, inspect the tool implementation before retrying."
            elif isinstance(exc, FileNotFoundError):
                status, error = "not_ready", "UNAVAILABLE: required tool resource is not ready; Choose an available tool or wait for the required resource."
            elif is_contract_error(exc):
                status, error = "invalid", public_validation_error(exc)
            elif name == "advance_time":
                status, error = "tool_error", "RUNTIME_ERROR: window processing failed, inspect the runtime failure before continuing."
            else:
                status, error = "tool_error", "RUNTIME_ERROR: tool execution failed, this failure does not establish that the supplied arguments are invalid."
            result = ToolResult(
                call_id=call_id,
                tool_name=name,
                status=status,
                visible_until_exclusive=self.replay.visible.event_ns,
                state_version_before=before,
                state_version_after=before,
                error=error,
            )
            self.failed += 1
            self.invalid_streak += 1
        selection_feedback = (result.payload.get("selection") or {}).get("feedback") or {}
        success_feedback = FeedbackText("RESULT_REUSED", selection_feedback["message"]) if selection_feedback.get("code") == "RESULT_REUSED" else "OK: tool execution completed."
        if result.page.get("reused") and result.page.get("overview_read"):
            success_feedback = FeedbackText("RESULT_REUSED", "The same process overview and its first distribution page were already displayed. Use the original group's read_detail action for members, or change the query scope. Distribution reference: " + canonical(result.page["overview_read"]))
        elif result.page.get("reused") and result.page.get("unit") == "fragment_characters":
            success_feedback = reused_fragment_feedback(result.page)
        elif result.page.get("reused"):
            next_read = result.page.get("next_read")
            message = "This frozen timeline page was already displayed. No new events were read. "
            message += (
                "To continue, submit exactly " + canonical(next_read) + ". Replace the whole arguments object with the page_token-only arguments."
                if next_read else "There is no next page. Use an exact read of the original evidence or change the query scope to investigate another question."
            )
            success_feedback = FeedbackText("RESULT_REUSED", message)
        result.feedback = action_feedback(
            error if result.status != "ok" else success_feedback,
            raw,
            result.visible_until_exclusive,
            tool_executed=executed,
            memory_committed=memory_committed,
        )
        size = len(canonical(result.payload if result.status == "ok" else {"error": result.error}).encode())
        self.output_bytes += size
        result.usage["output_bytes"] = size
        result.usage["latency_ms"] = (time.perf_counter() - started) * 1000
        self.last_result = result
        return self.observe()

    def open_next_window(self):
        """Agent 提交当前调查后才打开下一窗，后台完成位置不直接对外发布。"""
        if not self.pending_advance:
            return self.observe()
        self.pending_advance = False
        self._advance_window()
        if self.manifest is None:
            self.stop("stream_exhausted")
        return self.observe()

    def snapshot(self, *, include_components=True):
        """序列化环境状态，可选择包含回放及检测器组件状态。"""
        state = {
            "released_unique_nodes": self.replay.node_count,
            "released_unique_edges": self.replay.edge_count,
            "last_result": self.last_result.model_dump() if self.last_result else None,
            "page_keys": dict(self.page_keys),
            "page_queries": copy.deepcopy(self.page_queries),
            "task": self.task.model_dump(),
            "detector_window_timings": self.detector_window_timings,
            "observed_nodes": sorted(self.observed_nodes),
            "observed_edges": sorted(self.observed_edges),
            "evidence": {k: v.model_dump() for k, v in self.evidence.items()},
            "anomalies": {k: v.model_dump() for k, v in self.anomalies.items()},
            "counters": {
                k: getattr(self, k)
                for k in [
                    "calls",
                    "decisions",
                    "input_tokens",
                    "output_bytes",
                    "invalid_streak",
                    "successful",
                    "failed",
                    "empty_queries",
                    "successful_queries",
                    "version",
                    "done",
                    "reason",
                    "categories",
                    "exhaustion",
                    "manifest",
                ]
            },
        }
        if include_components:
            state["replay"] = self.replay.snapshot()
            state["detector_store"] = str(self._window_pipeline.store.root)
            state["pending_advance"] = self.pending_advance
        return state

    def close(self):
        """停止窗口预计算并关闭检测器与数据连接。"""
        try:
            self._stop_prefetch()
        finally:
            for backend in self._detector_runtime.backends.values():
                if hasattr(backend, "close"):
                    backend.close()
            self.adapter.close()

    @property
    def visible_until(self):
        """返回当前完整窗口的右开可见边界。"""
        return self.replay.visible.event_ns

    @property
    def production_data(self):
        """报告数据适配器是否连接正式公开数据源。"""
        return self.adapter.production

    def node(self, node_id):
        """读取当前时间边界内可见的节点。"""
        return self.adapter.node(node_id, self.replay.visible)

    def edge(self, edge_id):
        """读取当前时间边界内可见的事件。"""
        return self.adapter.edge(edge_id, self.replay.visible)

    def match_triggers(self, records):
        """将新记录与当前调查触发条件匹配。"""
        index = TriggerIndex(records)
        matches = index.match(self.replay.batch, self.visible_until)
        for hits in matches.values():
            for hit in hits:
                if hit["wake_reason"] == "entity_activity":
                    self.observed_edges.update(hit["matched_observation_refs"])
        return {"records": index.records, "matches": matches}

    def record_input_tokens(self, count):
        """累计记录模型输入用量，不以累计用量停止调查。"""
        self.input_tokens += count

    def invocation(self, input_tokens=0):
        """登记一次策略决策及输入用量，不限制累计调用次数。"""
        if self.done:
            raise ValueError("run has ended")
        self.decisions += 1
        self.record_input_tokens(input_tokens)

    def stop(self, reason, kind=None):
        """保存环境终止原因与终止类型。"""
        self.done = True
        self.reason = reason
        if kind:
            self.exhaustion[kind] = True

    def reject(self, intended=None, error="INVALID_ARGUMENT: invalid decision; Submit one call matching the supplied tool schema."):
        """记录未执行的决策拒绝，不扣工具预算或伪造调用编号。"""
        self.invalid_streak += 1
        feedback = action_feedback(error, intended, self.replay.visible.event_ns)
        name = intended.get("tool_name") if isinstance(intended, dict) else None
        self.last_result = ToolResult(
            call_id=None,
            tool_name=name if isinstance(name, str) else None,
            status="invalid",
            visible_until_exclusive=self.replay.visible.event_ns,
            state_version_before=self.version,
            state_version_after=self.version,
            error=feedback["message"],
            feedback=feedback,
        )
        return self.observe()

    def validate(self, call, requested_action=None):
        """校验工具名称、参数及当前执行条件。"""
        if call.tool_name == "read_detail" and requested_action is not None:
            self.registry.validators["read_detail"].validate(requested_action["arguments"])
        else:
            self.registry.validate(call)
        if call.tool_name == "read_detail" and "ref" in call.arguments:
            args = resolve_detail(call.arguments)
            args = restore_page_arguments(args, self.page_queries, "read_detail")
            if "event_ids" in args:
                args["time_range"] = {"start": self.replay.history_start, "end": self.visible_until}
                args.update(self.task.tool_limits["read_audit_events"])
            call = call.model_copy(update={"arguments": args})
        a = call.arguments
        if a.get("page_token") and (call.tool_name != "read_memory" or a.get("operation") == "evidence"):
            self._page_token(a, tool_name=call.tool_name)
        now = self.replay.visible.event_ns
        if "event_ids" in a and not set(a["event_ids"]) <= self.observed_edges:
            record_id = a["event_ids"][0]
            if call.tool_name == "read_detail" and requested_action is not None:
                if record_id in self.evidence or record_id in self.anomalies:
                    fix = canonical({"ref": {"kind": "record", "id": record_id}})
                    raise PublicValidationError(FeedbackText("INVALID_REFERENCE", f'"ref.id" identifies a record; Call "read_detail" with {fix}.', "action.arguments.ref.kind"))
                raise PublicValidationError(FeedbackText("INVALID_REFERENCE", '"ref.id" is not a displayed event; Use an event_id returned in original evidence with "ref.kind":"event".', "action.arguments.ref.id"))
            raise ContractError("event_not_observed")
        if "record_ids" in a and not set(a["record_ids"]) <= (self.evidence.keys() | self.anomalies.keys()):
            record_id = a["record_ids"][0]
            ref = (requested_action or {}).get("arguments", {}).get("ref", {})
            if ref.get("kind") == "record" and record_id in self.observed_edges:
                fix = canonical({"ref": {"kind": "event", "id": record_id}})
                raise PublicValidationError(FeedbackText("INVALID_REFERENCE", f'"ref.id" identifies an event; Call "read_detail" with {fix}.', "action.arguments.ref.kind"))
            raise PublicValidationError(FeedbackText("INVALID_REFERENCE", '"ref.id" does not identify a retrieved ANOM or EV record; Copy a returned record ID or use the supplied "next_read" action.', "action.arguments.ref.id"))
        tr = a.get("time_range")
        if tr and (tr["start"] >= tr["end"] or tr["end"] > now or tr["start"] < self.replay.history_start):
            raise PublicValidationError(FeedbackText("INVALID_ARGUMENT", '"time" must have "start" before "end" within the released interval; Correct only the bounds, or use "time":"current" for the current window.', "action.arguments.time"))
        if "node_uuid" in a and a["node_uuid"] not in self.observed_nodes:
            raise ContractError("node_not_observed")
        if call.tool_name == "query_entity_events" and "node_uuid" in a:
            node_type = self.adapter.node_attributes(a["node_uuid"]).node_type
            operation = a.get("operation")
            expected = {"process_overview": ("subject", "process (subject)"), "file_lineage": ("file", "file"), "flow_peers": ("netflow", "netflow")}.get(operation)
            if expected is not None and node_type != expected[0]:
                rec = {"subject": '"process_overview"', "file": '"file_lineage"', "netflow": '"flow_peers"'}.get(node_type, '"timeline"')
                raise ContractError(
                    f'INVALID_ARGUMENT: {operation} requires a {expected[1]}, but "{a["node_uuid"]}" has node_type="{node_type}"; '
                    f'Use {rec} (or "timeline") for this node instead.'
                )

        return PreparedToolCall(call, call.model_dump() if requested_action is None else requested_action)

    def execute_query(self, call, call_id, executor):
        """使用分页查询冻结的可见边界执行工具，结束后恢复当前窗口边界。"""
        self._query_tool = call.tool_name
        self.query_visible = self.replay.visible
        self.query_sequence = self.replay.sequence
        if call.arguments.get("page_token") and (call.tool_name != "read_memory" or call.arguments.get("operation") == "evidence"):
            identity, _ = parse_page_token(call.arguments["page_token"])
            descriptor = self.page_queries[identity]
            self.query_visible = Visibility(descriptor["visible_until"])
            self.query_sequence = descriptor["sequence"]
        try:
            return executor(self, call, call_id)
        finally:
            self.query_visible = self.replay.visible
            self.query_sequence = self.replay.sequence

    def present_result(self, result, action, limit):
        """生成受长度限制的证据展示页，保留完整原始记录。"""
        if type(limit) is not int or limit < 1:
            raise ValueError("presentation limit must be a positive integer")
        shown = copy.deepcopy(result)
        result_field = "scores" if "scores" in shown.get("payload", {}) else "records"
        records = shown.get("payload", {}).get(result_field, [])
        name = action["tool_name"]
        arguments = action["arguments"]
        page = shown.get("page", {})
        if (name == "read_memory" and arguments.get("operation") != "evidence") or (name == "read_detail" and "fragment_ref" in arguments):
            return shown  # 记忆页由其控制器持有的冻结结果处理。

        display_receipt = {}

        def project(env, call, call_id):
            """裁剪当前展示页并为剩余证据生成继续读取游标。"""
            if page.get("result_ref") in env.overview_groups:
                distribution = shown.get("payload", {}).get("distribution")
                count = len(distribution) if distribution is not None else len(records[0]["observation"]["neighbors"]) if records else 0
                if count > limit:
                    if distribution is not None:
                        shown["payload"]["distribution"] = distribution[:limit]
                    else:
                        records[0] = evidence_view(records[0], 0, limit)
                    end = page["start"] - 1 + limit
                    source = env.overview_groups[page["result_ref"]]
                    env.query_visible = Visibility(source["visible_until"])
                    env.query_sequence = source["sequence"]
                    cursor = env._page_token({"result_ref": page["result_ref"]}, end, "read_detail")
                    page.update(end=end, truncated=True, next_page_token=cursor, continuation_tool="read_detail",
                                next_read={"tool_name": "read_detail", "arguments": detail_arguments({"page_token": cursor})})
                return shown
            if getattr(env, "tool_route", None) and shown.get("payload", {}).get("selection"):
                return env.tool_route.present(env, shown, limit, action)
            if name == "read_memory" and arguments.get("operation") == "evidence":
                if len(records) > limit:
                    offset = env._page_token(arguments)
                    shown["payload"]["records"] = records[:limit]
                    page.update(end=offset + limit, next_page_token=env._page_token(arguments, offset + limit), truncated=True)
            elif name == "query_detector" and len(records) > limit:
                offset = env._page_token(arguments)
                shown["payload"][result_field] = records[:limit]
                page.update(end=offset + limit, next_page_token=env._page_token(arguments, offset + limit), truncated=True)
            else:
                for index, record in enumerate(records):
                    if record.get("kind") != "evidence":
                        continue
                    # observation 是已返回的当前页，不从数据源补读，统计画像保持原统计覆盖。
                    offset = env._page_token(arguments) if name == "read_detail" and record["record_id"] in arguments.get("record_ids", ()) else 0
                    original = env.evidence[record["record_id"]].model_dump() if name == "read_detail" else record
                    displayed = record["observation"]
                    displayed_members = displayed.get("neighbors", displayed.get("events") or displayed.get("entities", []))
                    if len(displayed_members) <= limit:
                        continue
                    view = evidence_view(original, offset, limit)
                    member_page = view["page"]
                    if member_page["next_offset"] is not None:
                        member_page["next_page_token"] = env._page_token(
                            {"record_ids": [record["record_id"]]}, member_page["next_offset"], "read_detail"
                        )
                        member_page["continuation_tool"] = "read_detail"
                    view.pop("coverage", None)
                    records[index] = view
                    if name == "read_detail" and arguments.get("record_ids") == [record["record_id"]] and page.get("start"):
                        cursor = member_page.get("next_page_token")
                        page.update(end=offset + limit, truncated=bool(cursor), next_page_token=cursor)
                    elif len(records) == 1 and page.get("start") and page.get("unit") == member_page["unit"]:
                        end = page["start"] + limit - 1
                        cursor = env._page_token(arguments, end, name)
                        if member_page["unit"] == "events" and name in {"query_entity_events", "read_audit_events"}:
                            event = view["observation"]["events"][-1]
                            display_receipt["event_cursor"] = (parse_page_token(cursor)[0], str(end), (event["event_ns"], event["event_id"]))
                        page.update(end=end, next_page_token=cursor, truncated=True)
            return shown

        preview = copy.copy(self)
        preview.page_queries = ChainMap({}, self.page_queries)
        preview.page_keys = ChainMap({}, self.page_keys)
        result = preview.execute_query(ToolCall(**action), "context_projection", project)
        result["_display_receipt"] = {**display_receipt, "query_pages": preview.page_queries.maps[0], "page_keys": preview.page_keys.maps[0]}
        return result

    def record_display(self, receipt):
        """提交续读位置并读取调查记忆的已交付覆盖。"""
        self.page_queries.update(receipt.get("query_pages", {}))
        self.page_keys.update(receipt.get("page_keys", {}))
        if receipt.get("event_cursor"):
            identity, end, boundary = receipt["event_cursor"]
            self.page_queries[identity].setdefault("cursors", {})[end] = boundary
        navigation = receipt.get("page_navigation")
        if navigation and navigation[0] in self.page_queries:
            self.page_queries[navigation[0]]["last_displayed_page"] = navigation[1]
        self.presented_pages = receipt.get("presented_pages", {})

    def _advance_window(self):
        """接收完整检测窗口并更新当前调查视图及计时。"""
        started = time.perf_counter()
        prepared = self._window_pipeline.take(self.replay.sequence + 1)
        self.previous_window_finished_monotonic = started
        if prepared is None:
            self.manifest = None
            self.replay.done = True
            return
        self.manifest, self.replay, self.detectors, telemetry = prepared
        self.window_started_monotonic = time.perf_counter()
        self.detector_window_timings.append({**telemetry, "publication_wait_ms": (self.window_started_monotonic - started) * 1000})
        discovery = telemetry.get("discovery") or {}
        limit = self.task.tool_limits["read_detail"]["record_members_per_page"]
        for row in discovery.get("cross_detector_overlaps", [])[:limit]:
            if isinstance(row, dict) and isinstance(row.get("node_uuid"), str):
                self.observed_nodes.add(row["node_uuid"])
        for key, entry in discovery.items():
            if key != "cross_detector_overlaps" and isinstance(entry, dict):
                first = (entry.get("first_candidate") or {}).get("first_node_uuid")
                if isinstance(first, str):
                    self.observed_nodes.add(first)
        if self.prefetch and (self.task.window_count is None or self.replay.sequence < self.task.start_window + self.task.window_count - 1):
            self._window_pipeline.advance(self.replay.sequence + 1)

    def _stop_prefetch(self):
        """关闭窗口预计算并释放后台资源。"""
        pipeline = getattr(self, "_window_pipeline", None)
        if pipeline is not None:
            try:
                pipeline.close()
            except BaseException:
                if getattr(pipeline, "stopped", False) is True:
                    self._window_pipeline = None
                raise
            else:
                self._window_pipeline = None

    def _page_token(self, args, offset=None, tool_name=None):
        """使用短查询编号复用冻结参数，保留工具与已发放偏移约束。"""
        query = {k: v for k, v in args.items() if k != "page_token"}
        if args.get("page_token"):
            descriptor = None
            try:
                identity, position = parse_page_token(args["page_token"])
                descriptor = self.page_queries[identity]
                if (
                    descriptor["arguments"] != query
                    or descriptor["tool_name"] != (tool_name or getattr(self, "_query_tool", None))
                    or position not in descriptor.get("issued_offsets", [])
                ):
                    raise ValueError()
            except (ValueError, KeyError, TypeError, AttributeError):
                raise invalid_cursor(descriptor) from None
            if offset is None:
                return position
        elif offset is None:
            return 0
        else:
            descriptor = {
                "run_id": self.task.run_id,
                "tool_name": tool_name or self._query_tool,
                "arguments": query,
                "visible_until": self.query_visible.event_ns,
                "sequence": self.query_sequence,
            }
            if descriptor["tool_name"] == "read_memory" and query.get("operation") == "evidence":
                descriptor["evidence_count"] = len(self.evidence)
            key = canonical(descriptor)
            identity = self.page_keys.get(key)
            if identity is None:
                identity = f"Q{len(self.page_queries) + 1:06d}"
                self.page_keys[key] = identity
                self.page_queries[identity] = descriptor
        descriptor = {**self.page_queries[identity], "issued_offsets": list(self.page_queries[identity].get("issued_offsets", []))}
        self.page_queries[identity] = descriptor
        if offset not in descriptor.setdefault("issued_offsets", []):
            descriptor["issued_offsets"].append(offset)
        return f"{identity}:{offset}"
