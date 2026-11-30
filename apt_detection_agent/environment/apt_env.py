"""装配调查环境，推进时间并约束数据可见性。"""

from __future__ import annotations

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

from apt_detection_agent.agent.memory.records import (
    AnomalyCard,
    EvidenceCard,
    evidence_view,
)
from apt_detection_agent.agent.memory.triggers import TriggerIndex
from apt_detection_agent.detectors.artifacts import (
    iter_visible_rows,
    load_deployment,
)
from apt_detection_agent.detectors.configuration import load_config
from apt_detection_agent.detectors.inference import validate_reference
from apt_detection_agent.detectors.service import (
    FrozenDetectorRegistry,
    load_backends,
    load_public_registry,
)
from apt_detection_agent.environment.event_store import DetectorWindowStore
from apt_detection_agent.environment.tools.feedback import (
    ContractError,
    PublicValidationError,
    is_contract_error,
    public_validation_error,
    rejection_feedback,
)
from apt_detection_agent.environment.tools.interface import (
    ToolCall,
    ToolResult,
    parse_page_token,
)
from apt_detection_agent.environment.tools.registry import default_registry
from apt_detection_agent.environment.windows import (
    EpisodeTask,
    SourceCalendar,
    Visibility,
    task_inputs,
    verify_timing_evidence,
)
from apt_detection_agent.preprocessing.dataset import DatasetAdapter, public_platform
from apt_detection_agent.preprocessing.events import source_relations
from apt_detection_agent.utils.configuration import (
    TRAIN_PARTITIONS,
    MethodPaths,
    agent_root,
    WINDOW_NS,
    load_yaml,
    resource_root,
)
from apt_detection_agent.utils.storage import atomic_json, canonical, digest, read_json


class BudgetExceeded(ValueError):
    """声明的执行预算不足，当前工具结果不能提交。"""


def build_environment(config, task=None):
    """从分区公开配置装配 Parquet 回放、冻结检测器与调查工具。"""

    task = EpisodeTask.model_validate(config["task"]) if task is None else task
    execution, templates, artifacts, descriptors = execution_resources(config, task)
    source = config["dataset"]
    adapter = DatasetAdapter(
        task.partition,
        source["date_intervals_ns"],
        source["relations"],
        source["snapshot_id"],
    )
    try:
        manager = FrozenDetectorRegistry(
            task.partition,
            artifacts,
            templates,
            runtime_descriptors=descriptors,
            profile=execution["profile"],
            hardware_profile=execution["hardware_profile"],
            concurrency_profile=execution["concurrency_profile"],
            timing_evidence=execution["timing_evidence"],
            direct_inference=execution.get("direct_inference", False),
            cache_root=execution.get("cache_root"),
            backends=(
                load_backends(descriptors, adapter)
                if execution["profile"] == "cold_integrated"
                else None
            ),
        )
        profile_path = config.get("normal_profiles")
        profiles = read_json(profile_path) if profile_path else {}
        env = APTStreamEnv(
            adapter,
            manager,
            profiles,
            registry=default_registry(task.tool_limits),
            prefetch=execution.get("detector_prefetch", True),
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
    settings,
    job,
    *,
    source_run=None,
    start_window=1,
    window_count=None,
    reuse_detectors_from=None,
):
    """解析冻结运行资源并生成可执行的任务与环境配置。"""
    if source_run or reuse_detectors_from:
        return prepare_agent_branch(
            settings,
            source_run or reuse_detectors_from,
            start_window,
            window_count,
            restore_investigation=bool(source_run),
        )
    if start_window != 1:
        raise ValueError("--from-window after 1 requires --source-run")
    partition = settings["partition"]
    artifacts, descriptors, templates = {}, {}, {}
    runtime = load_yaml(resource_root() / "configs/execution.yaml")[
        "detector_inference"
    ]
    configuration = load_config(
        settings["detector_configuration"], settings["prepare_path"]
    )
    specifications = {
        spec.template_id: spec for spec in configuration.detectors if spec.enabled
    }
    selected = settings["detectors"]
    if (
        not isinstance(selected, list)
        or not selected
        or len(set(selected)) != len(selected)
        or set(selected) - specifications.keys()
    ):
        raise ValueError("detectors must list unique enabled registry IDs")
    for detector_id in selected:
        path = Path(
            settings["detector_artifacts"].get(
                detector_id,
                configuration.paths(partition, detector_id).artifacts
                / "deployment.json",
            )
        )
        artifact, _ = load_deployment(path)
        if artifact["partition"] != partition or artifact["template_id"] != detector_id:
            raise ValueError("detector identity differs from requested run")
        artifacts[detector_id] = str(path)
        descriptors[detector_id] = copy.deepcopy(artifact["runtime_backend"])
        if descriptors[detector_id]["kind"] == "native":
            # 部署产物提供模型资源，本次准备从统一配置读取实际推理资源。
            descriptors[detector_id].update(
                {
                    key: value
                    for key, value in runtime.items()
                    if key not in {"devices", "workers", "python"}
                },
                device=runtime["devices"][detector_id],
                python=runtime["python"] or descriptors[detector_id]["python"],
            )
            descriptors[detector_id]["log_path"] = str(
                MethodPaths(
                    agent_root(partition, settings["exp_name"]), detector_id
                ).logs
                / "agent-inference.log"
            )
        templates[detector_id] = specifications[detector_id].public_metadata()
    intervals = list(SourceCalendar.for_partition(partition).intervals)
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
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
                    for path in (
                        Path("/sys/fs/cgroup/memory.max"),
                        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
                    )
                    if path.is_file()
                ),
                None,
            ),
        },
        "concurrency_profile": {
            "workers": runtime["workers"],
            "order": list(artifacts),
        },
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
        tool_registry=default_registry(task.tool_limits).hash,
        execution_profile=digest({**execution, "backend_descriptors": descriptors}),
    )
    if settings["normal_profiles"]:
        normal = validate_reference(read_json(settings["normal_profiles"]), partition)
        task.resource_hashes["normal_profiles"] = normal["profile_hash"]
    job.mkdir(parents=True, exist_ok=True)
    atomic_json(
        job / "detectors.json",
        {
            "templates": templates,
            "registry_hash": digest(templates),
        },
        indent=2,
    )
    env = {
        "task": task.model_dump(),
        "execution": execution,
        "detector_registry": str(job / "detectors.json"),
        "detector_artifacts": artifacts,
        "detector_backends": descriptors,
        "normal_profiles": settings["normal_profiles"],
        "dataset": {
            "date_intervals_ns": intervals,
            "relations": source_relations(partition),
            "snapshot_id": source.snapshot_id,
        },
    }
    agent = {
        "model_name": settings["model_profile"],
        "task": task.model_dump(),
        "environment": env,
        **{
            k: settings[k]
            for k in (
                "data_root",
                "exp_name",
                "prepare_path",
                "evaluation",
                "policy",
                "context",
                "memory",
                "ablations",
            )
            if k in settings
        },
    }
    destination = (
        MethodPaths(agent_root(partition, settings["exp_name"]), "agent").results
        / "config.yaml"
    )
    if destination.exists() and task_inputs(
        yaml.safe_load(destination.read_text())
    ) != task_inputs(agent):
        raise ValueError("experiment already contains a different Agent configuration")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(agent, allow_unicode=True, sort_keys=False))
    return task


def prepare_agent_branch(
    settings, source_run, start_window, window_count, *, restore_investigation=True
):
    """选择任意模型复用既有线索；从第 x 窗开始跑 n 窗，x=10、n=1 只跑第 10 窗。"""
    source_run = Path(source_run).resolve()
    previous = load_yaml(MethodPaths(source_run, "agent").results / "config.yaml")
    if (previous["task"]["partition"], previous["prepare_path"]) != (
        settings["partition"],
        settings["prepare_path"],
    ):
        raise ValueError(
            "source investigation uses a different dataset or prepare_path"
        )
    source_checkpoint = None
    if restore_investigation:
        source_checkpoint = (
            MethodPaths(source_run, "agent").runtime
            / "checkpoints"
            / f"win-{start_window:06d}.json"
        )
        state = read_json(source_checkpoint)
        cache_root = state["environment"]["detector_store"]
    else:
        if start_window != 1:
            raise ValueError("cache-only new investigations start at window 1")
        cache_root = previous["environment"]["execution"].get("cache_root") or str(
            source_run / "runtime/environment/windows"
        )
    latest = read_json(Path(cache_root) / "latest.json")["sequence"]
    if window_count is not None and start_window + window_count - 1 > latest:
        raise ValueError("requested windows exceed the saved detector clues")
    task = EpisodeTask.model_validate(
        {
            **previous["task"],
            "run_id": settings["run_id"],
            "episode_id": f"{source_checkpoint or source_run}#windows/{start_window}+{window_count or 'all'}",
            "start_window": start_window,
            "window_count": window_count,
            "budgets": settings["budgets"],
        }
    )
    environment = cached_environment(
        previous["environment"], task.model_dump(), cache_root
    )
    destination = (
        MethodPaths(agent_root(task.partition, settings["exp_name"]), "agent").results
        / "config.yaml"
    )
    if destination.resolve().is_relative_to(source_run):
        raise ValueError("continuation must use a new experiment directory")
    config = {
        "model_name": settings["model_profile"],
        "task": task.model_dump(),
        "environment": environment,
        "source_checkpoint": str(source_checkpoint) if source_checkpoint else None,
        "task_family_id": previous.get("task_family_id") or str(source_run.resolve()),
        "evaluation": previous["evaluation"],
        **{
            name: settings[name]
            for name in (
                "data_root",
                "exp_name",
                "prepare_path",
                "policy",
                "context",
                "memory",
                "ablations",
            )
        },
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
        if (
            execution.get("profile") != "cold_integrated"
            or execution.get("timing_evidence") is not None
        ):
            raise ValueError(
                "direct inference requires real inference and no prior timing evidence"
            )
    if set(execution) - {"direct_inference", "detector_prefetch", "cache_root"} != {
        "profile",
        "hardware_profile",
        "concurrency_profile",
        "timing_evidence",
    }:
        raise ValueError(
            "execution must explicitly freeze profile, hardware, concurrency and timing evidence"
        )
    if execution["profile"] not in {"cold_integrated", "warm_cached"}:
        raise ValueError("invalid execution profile")

    templates = load_public_registry(
        config["detector_registry"], task.resource_hashes.get("detector_registry")
    )
    admitted = {
        key
        for key, meta in templates.items()
        if task.partition in meta["supported_partitions"]
    }
    if not admitted or set(config["detector_artifacts"]) != admitted:
        raise ValueError("every admitted partition detector must be deployed")
    artifacts = {}
    for key, path in config["detector_artifacts"].items():
        body, _ = load_deployment(path)
        if Path(body["deployment_manifest"]).resolve() != Path(path).resolve():
            raise ValueError("detector run points to a different deployment")
        artifacts[key] = body
    if any(
        a.get("production_data") is not True or a.get("partition") != task.partition
        for a in artifacts.values()
    ):
        raise ValueError("production factory requires real partition-local deployments")
    descriptors = config.get("detector_backends") or {
        key: artifact["runtime_backend"] for key, artifact in artifacts.items()
    }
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
        expected = set(
            SourceCalendar.for_partition(task.partition).windows(
                task.start_ns, task.end_ns
            )
        )
        if not expected <= {tuple(w) for w in timing["expected_windows"]}:
            raise ValueError(
                "cold measurement evidence does not cover every episode window"
            )
    identity = {
        **execution,
        "timing_evidence": digest(timing) if timing is not None else None,
        "backend_descriptors": descriptors,
    }
    if not cached and task.resource_hashes.get("execution_profile") != digest(identity):
        raise ValueError(
            "task must pin the actual execution profile and timing evidence"
        )
    execution["timing_evidence"] = timing
    return execution, templates, artifacts, descriptors


def data_preflight(env, task, universe_output=None):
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
    if universe_output is not None:
        atomic_json(universe_output, sorted(nodes))
    return {
        "ok": True,
        "production_data": True,
        "partition": task.partition,
        "source_edges": count,
        "source_nodes": len(nodes),
        "source_snapshot_id": adapter.snapshot_id,
        "tool_registry_hash": env.registry.hash,
        "detector_registry_hash": env.detectors.hash,
        "checks": {
            "ordered_edges": True,
            "endpoints_visible": True,
            "detector_lineage": True,
        },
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
        if (
            adapter.production
            and self.calendar.identity
            != SourceCalendar.for_partition(task.partition).identity
        ):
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
        self.window_start = self.window_end = self.windows[0][0]
        self.visible = Visibility(self.window_start)
        self.nodes = set()
        self.node_count = 0
        self.edge_count = 0
        self.batch = []
        self.done = False
        self.sequence = 0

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
        expected = (
            self.windows[sequence - 1]
            if sequence
            else (self.windows[0][0], self.windows[0][0])
        )
        if state["calendar_hash"] != self.calendar.identity or expected != (
            state["window_start"],
            state["window_end"],
        ):
            raise ValueError("invalid replay checkpoint frontier")
        self.sequence = sequence
        self.window_start, self.window_end = expected
        self.visible = Visibility(self.window_end)
        self.done, self.edge_count = state["done"], state["edge_count"]
        self.node_count = state["node_count"]
        self.batch = []
        if sequence:
            self.batch = list(
                self.adapter.iter_scan(
                    self.window_start, self.window_end, self.page_size
                )
            )


class WindowPipeline:
    """独占 detector 状态，最多计算调用方请求的下一个窗口。"""

    def __init__(self, env, store_root=None):
        """初始化独立检测窗口执行器，并恢复已提交的窗口状态。"""
        self.env = env
        self.runtime = env._detector_runtime
        self.replay = TimeGatedReplayEngine(env.adapter, env.task)
        root = store_root or env._storage_root
        if root is None:
            self.temporary = TemporaryDirectory(prefix="apt-windows-")
            root = self.temporary.name
        self.cache_only = self.runtime.cache_root is not None
        if self.cache_only:
            root = self.runtime.cache_root
            identity = read_json(Path(root) / "identity.json")
        else:
            identity = self.identity(env.task, self.runtime)
        self.store = DetectorWindowStore(root, identity)
        self.pool = (
            None
            if self.cache_only
            else ThreadPoolExecutor(max_workers=1, thread_name_prefix="detector-window")
        )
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
                for index in range(1, self.store.latest["sequence"] + 1):
                    self.replay.nodes.update(self.store.window(index)["new_node_ids"])
            else:
                self.runtime.reset()

    @staticmethod
    def identity(task, runtime):
        """组合任务范围和检测器配置，确定窗口存储身份。"""
        return {
            "task": task_inputs(task.model_dump()),
            "registry": runtime.hash,
            "profile": runtime.profile_hash,
        }

    def advance(self, sequence):
        """按序请求一个尚未提交的窗口，避免重复预计算。"""
        if self.cache_only:
            return
        if sequence > len(self.replay.windows) or (
            self.store.latest and sequence <= self.store.latest["sequence"]
        ):
            return
        if self.requested == sequence:
            return
        if self.future is not None:
            self.future.result()
        self.requested = sequence
        self.future = self.pool.submit(self._compute)

    def take(self, sequence):
        """等待目标窗口完成，返回该窗口独立的公开回放与评分视图。"""
        if sequence > len(self.replay.windows):
            return None
        self.advance(sequence)
        if self.requested == sequence:
            self.future.result()
        began = time.perf_counter()
        window = self.store.window(sequence)
        replay = copy.copy(self.replay)
        replay.nodes = set()
        if sequence != self.replay.sequence:
            replay.restore(window["replay"])
        view = copy.copy(self.runtime)
        view.end = replay.window_end
        view.rows = window["scores"]
        view.score_store = self.store
        view.backends = {}
        telemetry = window["telemetry"]
        if self.cache_only:
            telemetry = {
                **telemetry,
                "profile": "warm_cached",
                "warm_cached": True,
                "direct_inference": False,
                "all_detectors_ms": 0.0,
                "detectors": [],
                "cache_read_ms": (time.perf_counter() - began) * 1000,
                "cache_source": str(self.store.root),
            }
        return window["manifest"], replay, view, telemetry

    def close(self):
        """等待后台任务结束并关闭窗口存储。"""
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
        self.stopped = True
        self.store.close()

    def _compute(self):
        """读取下一窗口并完成四路评分，再原子保存结果与恢复状态。"""
        began = time.perf_counter()
        manifest = self.replay.advance()
        if manifest is None:
            return
        source_ms = (time.perf_counter() - began) * 1000
        telemetry = self.runtime.advance_window(
            self.replay.window_start, self.replay.window_end, self.replay.batch
        )
        telemetry["source_read_ms"] = source_ms
        window = {
            "manifest": manifest,
            "replay": self.replay.snapshot(),
            "new_node_ids": self.replay.new_node_ids,
            "scores": self.runtime.rows,
            "telemetry": telemetry,
            "input_edge_ids": [edge.edge_id for edge in self.replay.batch],
        }
        self.store.commit(
            self.replay.sequence,
            window,
            {"replay": self.replay.snapshot(), "detector": self.runtime.snapshot()},
        )


class APTStreamEnv:
    """协调时间门控、四路检测器、调查工具、预算和可恢复状态。"""

    def __init__(
        self,
        adapter,
        detectors,
        profiles=None,
        registry=None,
        *,
        prefetch=True,
    ):
        """注入回放、检测器与工具依赖，初始化环境状态容器。"""
        if type(prefetch) is not bool:
            raise ValueError("detector_prefetch must be boolean")
        self.prefetch = prefetch
        self._storage_root = None
        self.pending_advance = False
        self._custom_registry = registry
        self.adapter, self.detectors = adapter, detectors
        self._detector_runtime = detectors
        self.profiles = profiles or {}
        if self.profiles:
            validate_reference(self.profiles, adapter.partition)
            if adapter.production and not self.profiles["source"].get(
                "production_data"
            ):
                raise ValueError("production baseline cannot use fixture profiles")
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

    def reset(self, task, *, defer_window=False):
        """绑定任务并重置调查状态，可延迟打开首个窗口。"""
        self._stop_prefetch()
        self.detectors = self._detector_runtime
        if (
            task.partition != self.adapter.partition
            or task.partition != self.detectors.partition
        ):
            raise ValueError("partition mismatch")
        if self.adapter.production and self.profiles:
            if (
                task.resource_hashes.get("normal_profiles")
                != self.profiles["profile_hash"]
            ):
                raise ValueError("task must pin normal profile content hash")
            source = self.profiles["source"]
            if source["snapshot_id"] != self.adapter.snapshot_id:
                raise ValueError("normal reference snapshot differs from runtime")
        self.registry = self._custom_registry or default_registry(task.tool_limits)
        if (
            self._custom_registry
            and self._custom_registry.hash != default_registry(task.tool_limits).hash
        ):
            raise ValueError("tool registry differs from frozen task limits")
        if (
            self.adapter.production
            and task.resource_hashes.get("tool_registry") != self.registry.hash
        ):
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
        self.calls = self.decisions = self.input_tokens = self.output_bytes = (
            self.invalid_streak
        ) = 0
        self.successful = self.failed = self.empty_queries = self.successful_queries = 0
        self.categories = {
            k: 0 for k in ["detector", "provenance", "memory_read", "control"]
        }
        self.page_keys = {}
        self.page_queries = {}
        self.version = 0
        self.done = False
        self.reason = None
        self.last_result = None
        self.exhaustion = {k: False for k in ["decision", "tool", "token", "evidence"]}
        self.pending_advance = False
        self.budget_baseline = {}
        self.manifest = None
        self.window_started_monotonic = time.perf_counter()
        self.previous_window_finished_monotonic = self.window_started_monotonic
        if not defer_window:
            self._window_pipeline = WindowPipeline(self)
            self._advance_window()
        return self.observe()

    def observe(self):
        """返回当前公开窗口、处理状态和剩余预算。"""
        return {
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
                "relations": list(getattr(self.adapter, "relations", ())),
                "os": [self.task.platform] if self.task.platform else [],
            },
            "tool_limits": self.task.tool_limits,
            "history_start_ns": self.replay.windows[0][0],
            "run_id": self.task.run_id,
            "partition": self.task.partition,
            "visible_until_exclusive": self.replay.visible.event_ns,
            "window": self.manifest,
            "detector_processing": (
                self.detector_window_timings[-1].get("processing", {})
                if self.detector_window_timings
                else {}
            ),
            "remaining_budget": self.remaining(),
            "done": self.done,
            "termination_reason": self.reason,
            "last_result": self.last_result.model_dump() if self.last_result else None,
        }

    def step(self, call, forced_error=None, *, memory_committed=False):
        """执行一次工具动作，提交结果与用量，失败时恢复事务状态。"""
        if self.done:
            raise ValueError("run has ended")
        raw = call.model_dump() if hasattr(call, "model_dump") else call
        self.calls += 1
        call_id = f"CALL-{self.calls:06}"
        try:
            call = ToolCall.model_validate(raw)
        except Exception:
            forced_error = forced_error or "invalid tool call schema"
            call = ToolCall(
                tool_name=(
                    raw.get("tool_name", "invalid")
                    if isinstance(raw, dict)
                    else "invalid"
                ),
                arguments={},
            )
        before = self.version
        started = time.perf_counter()
        name = call.tool_name
        category = (
            self.registry.specs[name].category
            if name in self.registry.specs
            else "provenance"
        )
        self.categories[category] += 1
        # 先验证推进请求，窗口只由驱动器在 Agent 提交后开放。
        changes_window = False
        executed = False
        execution_phase = "request"
        try:
            if forced_error:
                raise PublicValidationError(forced_error)
            self.validate(call)
            execution_phase = "preparation"
            changes_window = name == "advance_time"
            pending_before = self.pending_advance
            manifest_before = copy.deepcopy(self.manifest)
            done_before, reason_before = self.done, self.reason
            execution_phase = "execution"
            executed = True
            payload, page, new_evidence, new_anomalies = self.registry.execute(
                self, call, call_id
            )
            execution_phase = "result"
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
            if (
                len(self.observed_nodes | nodes) - self.budget_baseline.get("nodes", 0)
                > self.task.budgets.retrieved_node_limit
            ):
                raise BudgetExceeded("retrieved_node_limit")
            if (
                len(self.observed_edges | edges) - self.budget_baseline.get("edges", 0)
                > self.task.budgets.retrieved_edge_limit
            ):
                raise BudgetExceeded("retrieved_edge_limit")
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
            size = len(canonical(result.payload).encode())
            if size > self.remaining()["tool_output_bytes"]:
                raise BudgetExceeded("tool_output_byte_limit")
            self.observed_nodes |= nodes
            self.observed_edges |= edges
            for c in new_evidence:
                self.evidence.setdefault(c.record_id, c)
            for c in new_anomalies:
                self.anomalies.setdefault(c.record_id, c)
            self.successful += 1
            self.invalid_streak = 0
            self.version += 1
            if category in ("provenance", "detector"):
                self.successful_queries += 1
                if not nodes and not edges:
                    self.empty_queries += 1
        except Exception as exc:
            if execution_phase != "request" or not is_contract_error(exc):
                logging.getLogger("apt_detection_agent.environment").exception(
                    "Tool %s failed during %s", name, execution_phase
                )
            if changes_window and executed:
                self.pending_advance = pending_before
                self.manifest = manifest_before
                self.done, self.reason = done_before, reason_before
            if isinstance(exc, BudgetExceeded):
                status, error = "budget_exceeded", str(exc)
            elif execution_phase == "result":
                status, error = "tool_error", "tool returned an invalid result"
            elif isinstance(exc, FileNotFoundError):
                status, error = "not_ready", "not_ready"
            elif is_contract_error(exc):
                status, error = "invalid", public_validation_error(exc)
            elif name == "advance_time" and not forced_error:
                status, error = "tool_error", "window processing failed"
            else:
                status, error = "tool_error", "tool execution failed"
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
            if status == "budget_exceeded":
                self.stop(error, "evidence")
        result.feedback = rejection_feedback(
            result.error or "ok", raw, result.visible_until_exclusive
        )
        result.feedback.update(
            tool_executed=executed,
            memory_committed=memory_committed,
        )
        size = len(
            canonical(
                result.payload if result.status == "ok" else {"error": result.error}
            ).encode()
        )
        self.output_bytes += size
        result.usage["output_bytes"] = size
        result.usage["latency_ms"] = (time.perf_counter() - started) * 1000
        self.last_result = result
        self._end_limits()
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
            "budget_baseline": self.budget_baseline,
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

    def restore(self, state, retry_execution_error=False):
        """恢复已提交的调查状态，按显式选项重试执行故障。"""
        self._stop_prefetch()
        if task_inputs(state["task"]) != task_inputs(self.task.model_dump()):
            raise ValueError("resume task mismatch")
        self.detectors = self._detector_runtime
        self.replay = TimeGatedReplayEngine(self.adapter, self.task)
        source_root = Path(state["detector_store"])
        # 同一运行和独立续跑都引用已提交线索；不复制源缓存。
        self._window_pipeline = WindowPipeline(self, store_root=source_root)
        sequence = state["replay"]["sequence"]
        prepared = self._window_pipeline.take(sequence)
        if prepared is not None:
            self.manifest, self.replay, self.detectors, restored_timing = prepared
        self.pending_advance = state["pending_advance"]
        self.budget_baseline = state["budget_baseline"]
        if self.prefetch and not state["counters"]["done"]:
            self._window_pipeline.advance(sequence + 1)
        self.detector_window_timings = copy.deepcopy(state["detector_window_timings"])
        self.restored_window_timing = restored_timing if prepared is not None else None
        self.last_result = (
            ToolResult.model_validate(state["last_result"])
            if state.get("last_result")
            else None
        )
        self.page_keys = dict(state["page_keys"])
        self.page_queries = copy.deepcopy(state["page_queries"])
        self.observed_nodes = set(state["observed_nodes"])
        self.observed_edges = set(state["observed_edges"])
        self.evidence = {
            k: EvidenceCard.model_validate(v) for k, v in state["evidence"].items()
        }

        self.anomalies = {
            k: AnomalyCard.model_validate(v) for k, v in state["anomalies"].items()
        }
        for k, v in state["counters"].items():
            setattr(self, k, v)
        # 显式恢复可重试策略或工具故障；保留成本和回滚后的窗口，其他终止原因不变。
        if (
            retry_execution_error
            and self.done
            and self.reason in {"policy_error", "tool_error"}
        ):
            self.done, self.reason = False, None

    def start_from_snapshot(self, state, task):
        """从指定窗口开始前的调查状态续跑，线索始终通过当前可见边界查询。"""
        state = copy.deepcopy(state)
        state["task"] = task.model_dump()
        state["counters"]["done"] = False
        state["counters"]["reason"] = None
        state["replay"]["done"] = False
        self.task = task
        self.restore(state)
        # 分支只统计本次缓存读取，不能继承源运行的真实推理耗时。
        self.detector_window_timings = [self.restored_window_timing]
        self.budget_baseline = {
            name: getattr(self, name)
            for name in ("calls", "decisions", "input_tokens", "output_bytes")
        }
        self.budget_baseline.update(
            nodes=len(self.observed_nodes), edges=len(self.observed_edges)
        )
        self.exhaustion = {name: False for name in self.exhaustion}
        self.invalid_streak = 0
        return self.observe()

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
        return {"records": index.records, "matches": matches}

    def remaining(self):
        """计算各项调用与调查预算的剩余额度。"""
        b = self.task.budgets
        return {
            "policy_decisions": b.policy_decision_limit
            - (self.decisions - self.budget_baseline.get("decisions", 0)),
            "total_tool_calls": b.tool_call_limit
            - (self.calls - self.budget_baseline.get("calls", 0)),
            "input_tokens": b.total_input_token_limit
            - (self.input_tokens - self.budget_baseline.get("input_tokens", 0)),
            "tool_output_bytes": b.tool_output_byte_limit
            - (self.output_bytes - self.budget_baseline.get("output_bytes", 0)),
            "unique_nodes": b.retrieved_node_limit
            - (len(self.observed_nodes) - self.budget_baseline.get("nodes", 0)),
            "unique_edges": b.retrieved_edge_limit
            - (len(self.observed_edges) - self.budget_baseline.get("edges", 0)),
        }

    def record_input_tokens(self, count):
        """将策略输入用量计入环境总预算。"""
        self.input_tokens += count
        if self.remaining()["input_tokens"] <= 0:
            self.stop("total_input_token_limit", "token")
            return False
        return True

    def invocation(self, input_tokens=0):
        """扣减一次策略决策及对应输入用量。"""
        if self.done:
            raise ValueError("run has ended")
        if self.remaining()["policy_decisions"] <= 0:
            self.stop("policy_decision_limit", "decision")
            return False
        self.decisions += 1
        return self.record_input_tokens(input_tokens)

    def stop(self, reason, kind=None):
        """保存环境终止原因与终止类型。"""
        self.done = True
        self.reason = reason
        if kind:
            self.exhaustion[kind] = True

    def reject(self, intended=None, error="invalid decision"):
        """将非法决策转换为可回传的失败步骤。"""
        if intended is not None:
            if isinstance(intended, list):
                self.calls += max(0, len(intended) - 1)
            self.step(intended, forced_error=error)
            self.last_result.feedback = rejection_feedback(
                error, intended, self.replay.visible.event_ns
            )
            return self.observe()
        self.invalid_streak += 1
        self._end_limits()
        self.last_result = ToolResult(
            call_id=f"CALL-{self.calls:06}",
            tool_name="unparsed",
            status="invalid",
            visible_until_exclusive=self.replay.visible.event_ns,
            state_version_before=self.version,
            state_version_after=self.version,
            error=error,
            feedback=rejection_feedback(error, intended, self.replay.visible.event_ns),
        )
        return self.observe()

    def validate(self, call):
        """校验工具名称、参数及当前执行条件。"""
        self.registry.validate(call)
        a = call.arguments
        if a.get("page_token") and call.tool_name != "read_memory":
            self._page_token(a, tool_name=call.tool_name)
        now = self.replay.visible.event_ns
        if "event_ids" in a and not set(a["event_ids"]) <= self.observed_edges:
            raise ContractError("event_not_observed")
        if "record_ids" in a and not set(a["record_ids"]) <= (
            self.evidence.keys() | self.anomalies.keys()
        ):
            raise PublicValidationError(
                "unknown_retrieval_record: use existing record IDs and the returned page token"
            )
        tr = a.get("time_range")
        if tr and (
            tr["start"] >= tr["end"]
            or tr["end"] > now
            or tr["start"] < self.task.start_ns
        ):
            raise ContractError("invalid_visible_time_range")
        if "node_uuid" in a and a["node_uuid"] not in self.observed_nodes:
            raise ContractError("node_not_observed")

    def execute_query(self, call, call_id, executor):
        """使用分页查询冻结的可见边界执行工具，结束后恢复当前窗口边界。"""
        self._query_tool = call.tool_name
        self.query_visible = self.replay.visible
        self.query_sequence = self.replay.sequence
        if call.arguments.get("page_token") and call.tool_name != "read_memory":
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
        self.validate(ToolCall(**action))
        shown = copy.deepcopy(result)
        result_field = "scores" if "scores" in shown.get("payload", {}) else "records"
        records = shown.get("payload", {}).get(result_field, [])
        name = action["tool_name"]
        arguments = action["arguments"]
        page = shown.get("page", {})
        if name == "read_memory":
            return shown  # 记忆页由其控制器持有的冻结结果处理。

        def project(env, call, call_id):
            """裁剪当前展示页并为剩余证据生成继续读取游标。"""
            if name == "query_detector" and len(records) > limit:
                offset = env._page_token(arguments)
                shown["payload"][result_field] = records[:limit]
                page.update(
                    end=offset + limit,
                    next_page_token=env._page_token(arguments, offset + limit),
                    truncated=True,
                )
            else:
                for index, record in enumerate(records):
                    if record.get("kind") != "evidence":
                        continue
                    # observation 是已返回的当前页，不从数据源补读，统计画像保持原统计覆盖。
                    offset = env._page_token(arguments) if name == "read_records" else 0
                    original = (
                        env.evidence[record["record_id"]].model_dump()
                        if name == "read_records"
                        else record
                    )
                    observation = original["observation"]
                    members = observation.get(
                        "neighbors",
                        observation.get("events") or observation.get("entities", []),
                    )
                    if len(members[offset:]) <= limit:
                        continue
                    view = evidence_view(original, offset, limit)
                    member_page = view["page"]
                    if member_page["next_offset"] is not None:
                        member_page["next_page_token"] = env._page_token(
                            {"record_ids": [record["record_id"]]},
                            member_page["next_offset"],
                            "read_records",
                        )
                        member_page["continuation_tool"] = "read_records"
                    view.pop("coverage", None)
                    records[index] = view
                    if (
                        len(records) == 1
                        and name != "read_records"
                        and page.get("start")
                    ):
                        page["end"] = page["start"] + limit - 1
            return shown

        preview = copy.copy(self)
        preview.page_queries = ChainMap({}, self.page_queries)
        preview.page_keys = ChainMap({}, self.page_keys)
        result = preview.execute_query(
            ToolCall(**action), "context_projection", project
        )
        result["_display_receipt"] = {
            "query_pages": preview.page_queries.maps[0],
            "page_keys": preview.page_keys.maps[0],
        }
        return result

    def record_display(self, receipt):
        """实际交付后提交候选结果页的续读位置。"""
        self.page_queries.update(receipt.get("query_pages", {}))
        self.page_keys.update(receipt.get("page_keys", {}))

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
        self.detector_window_timings.append(
            {
                **telemetry,
                "publication_wait_ms": (self.window_started_monotonic - started) * 1000,
            }
        )
        if self.prefetch:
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

    def _end_limits(self):
        """检查预算终止条件并记录达到的限制。"""
        if self.remaining()["policy_decisions"] <= 0:
            self.stop("policy_decision_limit", "decision")
        if self.remaining()["total_tool_calls"] <= 0:
            self.stop("tool_call_limit", "tool")
        if self.remaining()["tool_output_bytes"] <= 0:
            self.stop("tool_output_byte_limit", "evidence")
        if len(self.observed_nodes) >= self.task.budgets.retrieved_node_limit:
            self.stop("retrieved_node_limit", "evidence")
        if len(self.observed_edges) >= self.task.budgets.retrieved_edge_limit:
            self.stop("retrieved_edge_limit", "evidence")

    def _page_token(self, args, offset=None, tool_name=None):
        """使用短查询编号复用冻结参数，保留工具与已发放偏移约束。"""
        query = {k: v for k, v in args.items() if k != "page_token"}
        if args.get("page_token"):
            try:
                identity, position = parse_page_token(args["page_token"])
                descriptor = self.page_queries[identity]
                if (
                    descriptor["arguments"] != query
                    or descriptor["tool_name"]
                    != (tool_name or getattr(self, "_query_tool", None))
                    or position not in descriptor.get("issued_offsets", [])
                ):
                    raise ValueError()
            except (ValueError, KeyError, TypeError, AttributeError):
                raise ContractError("invalid_page_token") from None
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
            key = canonical(descriptor)
            identity = self.page_keys.get(key)
            if identity is None:
                identity = f"Q{len(self.page_queries) + 1:06d}"
                self.page_keys[key] = identity
                self.page_queries[identity] = descriptor
        descriptor = {
            **self.page_queries[identity],
            "issued_offsets": list(
                self.page_queries[identity].get("issued_offsets", [])
            ),
        }
        self.page_queries[identity] = descriptor
        if offset not in descriptor.setdefault("issued_offsets", []):
            descriptor["issued_offsets"].append(offset)
        return f"{identity}:{offset}"
