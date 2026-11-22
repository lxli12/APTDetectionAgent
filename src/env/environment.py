"""装配调查环境，推进时间并约束数据可见性。"""

# 模块关系：准备公开资源 → 时间门控回放 → 检测计算与窗口发布 → 工具查询／预算 → 快照恢复；续页只复用首次查询的公开边界。

from __future__ import annotations

from detectors.artifacts import verify_prepared_artifact

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import base64
import copy
import json
import logging
import os
import platform
import subprocess
import time

import jsonschema
import yaml

from apt_agent.memory.triggers import TriggerIndex
from config import DetectorSpec
from detectors.artifacts import iter_visible_rows
from detectors.inference import validate_reference
from env.event_store import DetectorWindowStore
from env.schemas import (
    AGENT_WINDOW_NS,
    AnomalyCard,
    EpisodeTask,
    EvidenceCard,
    ToolCall,
    ToolResult,
    task_inputs,
)
from env.tools.feedback import (
    ContractError,
    PublicValidationError,
    is_contract_error,
    public_validation_error,
    rejection_feedback,
)
from env.tools.registry import default_registry
from env.tools.server import RemoteEnvironment, verify_public_receipt
from preprocessing.datasets import (
    DatasetAdapter,
    SourceCalendar,
    Visibility,
    public_platform,
    source_TRAIN,
    source_relations,
)
from runtime_metrics import verify_timing_evidence
from storage import atomic_json, canonical, digest, read_json


# 类型职责：环境内部的预算终止信号，与参数错误及工具工程故障区分。
class BudgetExceeded(ValueError):
    """A declared execution limit prevented committing the tool result."""


# 从显式公开配置构造调查环境并验证冻结运行资源。


# ── 环境装配与资源预检 ──
# 用途：校验公开配置并装配数据适配器、检测器和知识服务。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       task：一次调查任务，包含数据边界、身份、工具限制与总预算；默认 None。
# 返回：(env, task)。
def build_environment(config, task=None):
    """Build the real environment from explicit public, partition-local config.

    A DSN is resolved from an environment variable and is never serialized into
    a task, trace or manifest. Complete upstream checkout/GT is not required.
    """

    # 本地工具运行才需要神经图模型；远程 Agent 与 CLI 不加载 core 依赖。
    from detectors.service import FrozenDetectorRegistry, load_backends

    task = EpisodeTask.model_validate(config["task"]) if task is None else task
    if task.split_role == "agent_test":
        receipt = (
            config.get("public_freeze_receipt")
            or task.public_freeze_receipt
            or os.environ.get("APT_PUBLIC_FREEZE_RECEIPT")
        )
        if not receipt:
            raise ValueError(
                "test runtime requires a coordinator-owned public freeze receipt"
            )
        verify_public_receipt(receipt, task.frozen_config_hash)
    execution, templates, artifacts, descriptors = execution_resources(config, task)
    database = config.get("database", config)
    dsn = os.environ[database["dsn_env"]]
    intervals = database.get("date_intervals_ns", database.get("date_intervals"))
    adapter = DatasetAdapter(
        dsn,
        task.partition,
        intervals,
        database["relations"],
        database["snapshot_id"],
        database["dump_hash"],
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
            training_diagnostic=execution.get("training_diagnostic", False),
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


# 用途：在建立数据库连接前验证部署资源身份。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       task：一次调查任务，包含数据边界、身份、工具限制与总预算。
# 返回：(execution, templates, artifacts, descriptors)。
def execution_resources(config, task):
    """Validate all pinned deployment inputs before opening a database connection."""

    execution = dict(config["execution"])
    diagnostic = execution.get("training_diagnostic", False)
    if type(diagnostic) is not bool:
        raise ValueError("training_diagnostic must be boolean")
    if diagnostic:

        if task.split_role != "agent_train" or task.partition not in source_TRAIN:
            raise ValueError("training diagnostic is restricted to Agent-Train")
        if (
            execution.get("profile") != "cold_integrated"
            or execution.get("timing_evidence") is not None
        ):
            raise ValueError(
                "training diagnostic requires real inference and no prior timing evidence"
            )
    if set(execution) - {"training_diagnostic", "detector_prefetch"} != {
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
    from detectors.service import load_public_registry

    templates = load_public_registry(
        config["detector_registry"], task.resource_hashes.get("detector_registry")
    )
    admitted = {
        key
        for key, meta in templates.items()
        if task.partition in meta.get("supported_partitions", [task.partition])
    }
    if not admitted or set(config["detector_artifacts"]) != admitted:
        raise ValueError("every admitted partition detector must be deployed")
    artifacts = {}
    for key, path in config["detector_artifacts"].items():
        body = read_json(path)
        if Path(path).name == "run.json":
            # 直接引用训练产物，无须复制 score_artifact 或建立链接。
            deployment = body.get("deployment")
            if not deployment:
                raise FileNotFoundError("detector run has no completed deployment")
            body = deployment["artifact"]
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
    if not diagnostic:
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
                "cold qualification evidence does not cover every episode window"
            )
    identity = {
        **execution,
        "timing_evidence": digest(timing) if timing is not None else None,
        "backend_descriptors": descriptors,
    }
    if task.resource_hashes.get("execution_profile") != digest(identity):
        raise ValueError(
            "task must pin the actual execution profile and timing evidence"
        )
    execution["timing_evidence"] = timing
    return execution, templates, artifacts, descriptors


# 预检公开源事件的时间前缀、节点端点与检测器来源关联。


# 用途：遍历源事件并生成不含真实标签的完整性检查报告。
# 输入：env：实现 Environment 合同的当前调查环境。
#       task：一次调查任务，包含数据边界、身份、工具限制与总预算。
#       universe_output：独立评价节点全集的输出位置；默认 None。
# 返回：字典（ok, production_data, partition, source_edges, source_nodes,
# postgres_snapshot_id, postgres_dump_hash, tool_registry_hash, detector_registry_hash…。
def data_preflight(env, task, universe_output=None):
    """Exhaustive source-prefix/endpoint validation; run on the server data disk.

    Hidden GT-to-graph coverage is a separate evaluator-only check. This report
    deliberately contains no malicious UUIDs, attack counts, or attack windows.
    """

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
            verify_prepared_artifact(artifact)
            continue
        identity = artifact["rows"] if "rows" in artifact else artifact["shards"]
        if artifact["partition"] != task.partition or artifact["score_hash"] != digest(
            identity
        ):
            raise ValueError("detector artifact identity mismatch")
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
        Path(universe_output).chmod(0o600)
    return {
        "ok": True,
        "production_data": True,
        "partition": task.partition,
        "source_edges": count,
        "source_nodes": len(nodes),
        "postgres_snapshot_id": adapter.snapshot_id,
        "postgres_dump_hash": adapter.dump_hash,
        "tool_registry_hash": env.registry.hash,
        "detector_registry_hash": env.detectors.hash,
        "checks": {
            "ordered_edges": True,
            "endpoints_visible": True,
            "detector_lineage": True,
        },
        "hidden_gt_coverage_checked": False,
    }


# 按 UTC 十五分钟窗口原子释放事件，维持严格右开可见边界。


# ── 数据时间与可见前缀 ──
# 管理事件游标、完整窗口释放和公共回放时钟。
# 类型职责：按固定窗口读取源事件并推进检测器，完成后才更新可见上界。
class TimeGatedReplayEngine:
    # 用途：初始化 TimeGatedReplayEngine 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：adapter：受数据时间边界约束的源事件适配器。
    #       task：一次调查任务，包含数据边界、身份、工具限制与总预算。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, adapter, task):
        page_size = task.tool_execution.replay_events_per_read
        if type(page_size) is not int or page_size <= 0:
            raise ValueError("database page size must be positive")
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
                origin = first[0].event_ns // AGENT_WINDOW_NS * AGENT_WINDOW_NS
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

    # 用途：读取下一固定窗口并完成该窗口检测计算，随后更新公开可见上界。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：新窗口清单；到达允许数据末尾时返回 None。
    # 状态：更新实例字段 done, window_start, window_end, visible, batch, node_count,
    # new_node_ids, edge_count, sequence。
    def advance(self):
        if self.done:
            return None
        if self.sequence >= len(self.windows):
            self.done = True
            return None
        start, end = self.windows[self.sequence]
        skipped = self.calendar.gaps(self.window_end, start)
        after, batch, seen = None, [], set()
        # 读完当前完整窗口的全部内部页后再对外释放。
        while True:
            rows = self.adapter.scan(start, end, after, self.page_size)
            if not rows:
                break
            for edge in rows:
                key = edge.event_ns, edge.edge_id
                if (
                    not start <= edge.event_ns < end
                    or after is not None
                    and key <= after
                    or edge.edge_id in seen
                ):
                    raise ValueError("source violates ordered half-open window lineage")
                after = key
                seen.add(edge.edge_id)
                batch.append(edge)
            if len(rows) < self.page_size:
                break
        visible = Visibility(end)
        new_nodes = {n for e in batch for n in (e.src_uuid, e.dst_uuid)} - self.nodes
        # Validate the complete window before committing the public frontier.
        types = Counter(self.adapter.node(n, visible).node_type for n in new_nodes)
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

    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：字典（calendar_hash, sequence, window_start, window_end, visible, done,
    # node_count, edge_count）。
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

    # 用途：从调用方提供的快照还原状态，并执行本实现的身份或一致性检查。
    # 输入：state：已捕获的运行状态或待恢复快照。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 sequence, window_start, window_end, visible, done, edge_count,
    # node_count, batch。
    def restore(self, state):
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
        after = None
        while sequence:
            rows = self.adapter.scan(
                self.window_start, self.window_end, after, self.page_size
            )
            if not rows:
                break
            self.batch.extend(rows)
            after = rows[-1].event_ns, rows[-1].edge_id
            if len(rows) < self.page_size:
                break


# 实现时间门控的 APT 调查环境、工具执行、预算扣减与快照恢复。


# ── 交互状态、预算与工具执行事务 ──
# 协调事件回放、检测器、证据检索和调查预算。
# 类型职责：公开窗口内的工具与预算执行环境；推进、查询、快照和恢复统一入口。
class APTStreamEnv:
    # 用途：初始化 APTStreamEnv 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：adapter：受数据时间边界约束的源事件适配器。
    #       detectors：启用的检测器标识集合。
    #       profiles：方法／测量配置集合；默认 None。
    #       registry：当前工具或检测器注册表；默认 None。
    #       prefetch：是否预计算下一窗口；完成不等于已向 Agent 公开；默认 True。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(
        self,
        adapter,
        detectors,
        profiles=None,
        registry=None,
        *,
        prefetch=True,
    ):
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

    # 用途：注入消融开关及记忆读取回调，决定实际可用工具和调查行为。
    # 输入：ablations：控制记忆、历史、压缩和检测器的消融开关。
    #       memory_reader：读取调查记忆的回调；禁用记忆时不可提供可调用入口；默认 None。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 ablations, registry, memory_reader。
    def configure_investigation(self, ablations, memory_reader=None):
        self.ablations = dict(ablations)
        self.registry = self.registry.for_investigation(ablations)
        self.memory_reader = memory_reader

    # 用途：累计真实模型输入 token；达到总预算时停止后续调用。
    # 输入：count：本次实际输入 token 数或待累计数量。
    # 返回：False；或 True。
    # 状态：更新实例字段 input_tokens。
    def record_input_tokens(self, count):
        self.input_tokens += count
        if self.input_tokens >= self.task.budgets.total_input_token_limit:
            self.stop("total_input_token_limit", "token")
            return False
        return True

    # 用途：绑定新任务并初始化回放、证据与预算状态。
    # 输入：task：一次调查任务，包含数据边界、身份、工具限制与总预算。
    #       defer_window：初始化时是否延迟开放第一个窗口，供恢复使用；默认 False。
    # 返回：self.observe()。
    # 状态：更新实例字段 detectors, registry, task, replay, detector_window_timings,
    # observed_nodes, observed_edges, evidence, anomalies, calls 等。
    def reset(self, task, *, defer_window=False):
        self._stop_prefetch()
        self.detectors = self._detector_runtime
        if (
            task.partition != self.adapter.partition
            or task.partition != self.detectors.partition
        ):
            raise ValueError("partition mismatch")
        if task.split_role == "agent_test":

            verify_public_receipt(
                task.public_freeze_receipt
                or os.environ.get("APT_PUBLIC_FREEZE_RECEIPT"),
                task.frozen_config_hash,
            )
        if self.adapter.production and self.profiles:
            if (
                task.resource_hashes.get("normal_profiles")
                != self.profiles["profile_hash"]
            ):
                raise ValueError("task must pin normal profile content hash")
            source = self.profiles["source"]
            if (
                source["snapshot_id"] != self.adapter.snapshot_id
                or source["dump_hash"] != self.adapter.dump_hash
            ):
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
        self.manifest = None
        self.window_started_monotonic = time.perf_counter()
        self.previous_window_finished_monotonic = self.window_started_monotonic
        if not defer_window:
            self._window_pipeline = WindowPipeline(self)
            self._advance_window()
        return self.observe()

    # 用途：设置检测状态与快照的持久化位置，不创建新的实验身份。
    # 输入：root：所属组件的根目录或产物存储对象。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 _storage_root。
    def configure_storage(self, root):
        self._storage_root = Path(root)

    # 用途：读取下一个数据窗口并完成检测计算后发布环境观察。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None。
    # 状态：更新实例字段 previous_window_finished_monotonic, manifest, replay, detectors,
    # window_started_monotonic。
    def _advance_window(self):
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

    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self.observe()。
    # 状态：更新实例字段 pending_advance。
    def open_next_window(self):
        """Agent 提交当前调查后才打开下一窗，后台完成位置不直接对外发布。"""
        if not self.pending_advance:
            return self.observe()
        self.pending_advance = False
        self._advance_window()
        if self.manifest is None:
            self.stop("stream_exhausted")
        return self.observe()

    # 用途：停止并回收后台预计算工作，避免结束后继续持有资源。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 _window_pipeline。
    def _stop_prefetch(self):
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

    # 用途：构造当前允许向策略公开的环境观测。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：字典（available_tools, catalog, schema, tool_limits, history_start_ns, run_id,
    # partition, visible_until_exclusive, window, detector_processing, remain…。
    def observe(self):
        return {
            "available_tools": [name for name, spec in self.registry.specs.items()],
            "catalog": self.detectors.catalog(),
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
                    "source_row_key": "Source database row identifier",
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

    # 用途：计算当前各项调查预算的剩余额度。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：字典（policy_decisions, total_tool_calls, input_tokens, tool_output_bytes,
    # unique_nodes, unique_edges）。
    def remaining(self):
        b = self.task.budgets
        return {
            "policy_decisions": b.policy_decision_limit - self.decisions,
            "total_tool_calls": b.tool_call_limit - self.calls,
            "input_tokens": b.total_input_token_limit - self.input_tokens,
            "tool_output_bytes": b.tool_output_byte_limit - self.output_bytes,
            "unique_nodes": b.retrieved_node_limit - len(self.observed_nodes),
            "unique_edges": b.retrieved_edge_limit - len(self.observed_edges),
        }

    # 用途：标记调查结束并保存终止原因。
    # 输入：reason：状态转换、拒绝或停止的原因。
    #       kind：当前记录／资源／阶段的类别标识；默认 None。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 done, reason。
    def stop(self, reason, kind=None):
        self.done = True
        self.reason = reason
        if kind:
            self.exhaustion[kind] = True

    # 用途：记录一次策略调用并检查调用预算。
    # 输入：input_tokens：模型实际消耗的输入 token 数；默认 0。
    # 返回：False；或 True。
    # 状态：更新实例字段 decisions, input_tokens。
    def invocation(self, input_tokens=0):
        if self.done:
            raise ValueError("run has ended")
        if self.decisions >= self.task.budgets.policy_decision_limit:
            self.stop("policy_decision_limit", "decision")
            return False
        self.decisions += 1
        self.input_tokens += input_tokens
        if self.input_tokens >= self.task.budgets.total_input_token_limit:
            self.stop("total_input_token_limit", "token")
            return False
        return True

    # 用途：记录无效动作并返回统一的拒绝结果。
    # 输入：intended：模型试图执行但被拒绝的原始动作；默认 None。
    #       error：待分类或向调用方传播的异常；默认 'invalid decision'。
    # 返回：self.observe()。
    # 状态：更新实例字段 calls, invalid_streak, last_result。
    def reject(self, intended=None, error="invalid decision"):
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

    # 用途：检查是否达到调查终止条件或资源上限。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def _end_limits(self):
        if self.decisions >= self.task.budgets.policy_decision_limit:
            self.stop("policy_decision_limit", "decision")
        if self.calls >= self.task.budgets.tool_call_limit:
            self.stop("tool_call_limit", "tool")
        if self.output_bytes >= self.task.budgets.tool_output_byte_limit:
            self.stop("tool_output_byte_limit", "evidence")
        if len(self.observed_nodes) >= self.task.budgets.retrieved_node_limit:
            self.stop("retrieved_node_limit", "evidence")
        if len(self.observed_edges) >= self.task.budgets.retrieved_edge_limit:
            self.stop("retrieved_edge_limit", "evidence")

    # 用途：游标绑定原查询的工具、参数、可见边界和排序，不随窗口推进改变。
    # 输入：args：当前函数或工具操作的入参集合。
    #       offset：底层分页容量或页起点；不是模型自由填写的控制字段；默认 None。
    #       tool_name：真实注册的工具入口名称；默认 None。
    # 返回：data['offset']；或 0；或 base64.urlsafe_b64encode(canonical({'identity':
    # identity, 'offset': offset, 'arguments': query}).encode()).decode()。
    def _page_token(self, args, offset=None, tool_name=None):
        query = {k: v for k, v in args.items() if k != "page_token"}
        if args.get("page_token"):
            try:
                data = json.loads(base64.urlsafe_b64decode(args["page_token"]))
                descriptor = self.page_queries[data["identity"]]
                if (
                    data["arguments"] != query
                    or descriptor["arguments"] != query
                    or descriptor["tool_name"]
                    != (tool_name or getattr(self, "_query_tool", None))
                    or type(data["offset"]) is not int
                    or data["offset"] not in descriptor.get("issued_offsets", [])
                ):
                    raise ValueError()
            except (ValueError, KeyError, TypeError):
                raise ContractError("invalid_page_token") from None
            identity = data["identity"]
            if offset is None:
                return data["offset"]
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
            identity = digest(descriptor)
            self.page_queries.setdefault(identity, descriptor)
        descriptor = self.page_queries[identity]
        if offset not in descriptor.setdefault("issued_offsets", []):
            descriptor["issued_offsets"].append(offset)
        return base64.urlsafe_b64encode(
            canonical(
                {
                    "identity": identity,
                    "offset": offset,
                    "arguments": query,
                }
            ).encode()
        ).decode()

    # 用途：对分页请求临时切换到首次查询的可见时间和序号，执行后恢复环境查询边界。
    # 输入：call：工具名与参数组成的调用对象。
    #       call_id：本次工具调用的审计标识。
    #       executor：当前同名工具的执行回调。
    # 返回：执行器的四元组结果；finally 保证执行失败也恢复当前查询边界。
    # 状态：更新实例字段 _query_tool, query_visible, query_sequence。
    def execute_query(self, call, call_id, executor):
        self._query_tool = call.tool_name
        self.query_visible = self.replay.visible
        self.query_sequence = self.replay.sequence
        if call.arguments.get("page_token") and call.tool_name != "read_memory":
            self._page_token(call.arguments)
            data = json.loads(base64.urlsafe_b64decode(call.arguments["page_token"]))
            descriptor = self.page_queries[data["identity"]]
            self.query_visible = Visibility(descriptor["visible_until"])
            self.query_sequence = descriptor["sequence"]
        try:
            return executor(self, call, call_id)
        finally:
            self.query_visible = self.replay.visible
            self.query_sequence = self.replay.sequence

    # 输入：已执行结果、原动作和展示条数上限；返回展示副本及可用续页，不再次执行工具。
    # 原 ToolResult 和证据产物不改写；取证页缩小后通过 read_records 读取本卡余下成员。
    def present_result(self, result, action, limit):
        from env.schemas import evidence_view

        if type(limit) is not int or limit < 1:
            raise ValueError("presentation limit must be a positive integer")
        self.validate(ToolCall(**action))
        shown = copy.deepcopy(result)
        records = shown.get("payload", {}).get("records", [])
        name = action["tool_name"]
        arguments = action["arguments"]
        page = shown.get("page", {})
        if name == "read_memory":
            return shown  # 记忆页由其控制器持有的冻结结果处理。

        def project(env, call, call_id):
            if name == "query_detector" and len(records) > limit:
                offset = env._page_token(arguments)
                shown["payload"]["records"] = records[:limit]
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

        return self.execute_query(ToolCall(**action), "context_projection", project)

    # 用途：校验工具、记录引用、时间边界、冻结续页和参数约束，不执行请求。
    # 输入：call：工具名与参数组成的调用对象。
    # 返回：成功返回 None；失败抛出可定位的合同错误。
    def validate(self, call):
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

    # 用途：执行单次工具动作并更新预算、结果与终止状态。
    # 输入：call：工具名与参数组成的调用对象。
    #       forced_error：调用方已确定的拒绝原因；默认 None。
    #       memory_committed：当前调用对应的记忆事务是否已经由 Agent 成功提交；默认 False。
    # 返回：self.observe()。
    # 状态：更新实例字段 calls, observed_nodes, observed_edges, successful, invalid_streak,
    # version, successful_queries, empty_queries, pending_advance, manifest 等。
    def step(self, call, forced_error=None, *, memory_committed=False):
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
            jsonschema.validate(payload, self.registry.specs[name].output_schema)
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
                len(self.observed_nodes | nodes)
                > self.task.budgets.retrieved_node_limit
            ):
                raise BudgetExceeded("retrieved_node_limit")
            if (
                len(self.observed_edges | edges)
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
            if self.output_bytes + size > self.task.budgets.tool_output_byte_limit:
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
                logging.getLogger("apt_agent.environment").exception(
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

    # 用途：导出任务、回放、检测器和证据状态。
    # 输入：include_components：状态返回时是否带可恢复的内部组件；默认 True。
    # 返回：state。
    def snapshot(self, *, include_components=True):
        state = {
            "released_unique_nodes": self.replay.node_count,
            "released_unique_edges": self.replay.edge_count,
            "last_result": self.last_result.model_dump() if self.last_result else None,
            "page_keys": [[list(k), list(v)] for k, v in self.page_keys.items()],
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

    # 用途：校验资源身份并恢复完整环境快照。
    # 输入：state：已捕获的运行状态或待恢复快照。
    #       retry_execution_error：是否允许恢复已记录的执行故障状态；默认 False。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 detectors, replay, _window_pipeline, manifest, pending_advance,
    # detector_window_timings, last_result, page_keys, page_queries, observed_nodes 等。
    def restore(self, state, retry_execution_error=False):
        self._stop_prefetch()
        if task_inputs(state["task"]) != task_inputs(self.task.model_dump()):
            raise ValueError("resume task mismatch")
        self.detectors = self._detector_runtime
        self.replay = TimeGatedReplayEngine(self.adapter, self.task)
        source_root = Path(state["detector_store"])
        # 同一运行直接续用已提交窗口；独立后续任务由 start_from_snapshot 显式 fork。
        self._window_pipeline = WindowPipeline(self, store_root=source_root)
        sequence = state["replay"]["sequence"]
        prepared = self._window_pipeline.take(sequence)
        if prepared is not None:
            self.manifest, self.replay, self.detectors, _ = prepared
        self.pending_advance = state["pending_advance"]
        if self.prefetch and not state["counters"]["done"]:
            self._window_pipeline.advance(sequence + 1)
        self.detector_window_timings = copy.deepcopy(state["detector_window_timings"])
        self.last_result = (
            ToolResult.model_validate(state["last_result"])
            if state.get("last_result")
            else None
        )
        self.page_keys = {tuple(k): tuple(v) for k, v in state["page_keys"]}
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

    # 用途：从已验证的公开快照启动后续调查任务。
    # 输入：state：已捕获的运行状态或待恢复快照。
    #       task：一次调查任务，包含数据边界、身份、工具限制与总预算。
    #       verified_state_ref：经过验证的环境状态引用；默认 None。
    # 返回：self.observe()。
    # 状态：更新实例字段 _continuation_directory, _storage_root, task。
    def start_from_snapshot(self, state, task, *, verified_state_ref=None):
        if not task.source_checkpoint_hash:
            raise ValueError("task does not authorize warm start")
        # 工具进程已验证私有状态引用，策略侧只持有该引用。
        if verified_state_ref is not None:
            if verified_state_ref != task.initial_environment_ref:
                raise ValueError("initial environment state hash mismatch")
        elif digest(state) != task.initial_environment_ref:
            raise ValueError("initial environment state hash mismatch")
        old = state["task"]
        if any(
            old[k] != getattr(task, k)
            for k in (
                "host",
                "platform",
                "interval_ns",
                "seed",
            )
        ):
            raise ValueError("warm start changes replay protocol")
        if any(state["counters"]["exhaustion"].values()):
            raise ValueError("cannot continue an exhausted budget")
        if (
            old["partition"] != task.partition
            or old["split_role"] != task.split_role
            or old["resource_hashes"] != task.resource_hashes
            or old["budgets"] != task.budgets.model_dump()
            or old["tool_limits"] != task.tool_limits
            or old["tool_execution"] != task.tool_execution.model_dump()
        ):
            raise ValueError("warm start changes frozen resources")
        if (
            state["replay"]["visible"]["event_ns"]
            != task.initial_visible_until_exclusive
            or state["replay"]["window_end"] > task.end_ns
            or old["start_ns"] != task.start_ns
        ):
            raise ValueError("warm start violates public time bounds")
        state = copy.deepcopy(state)
        state["task"] = task.model_dump()
        state["counters"]["done"] = False
        state["counters"]["reason"] = None
        state["replay"]["done"] = False
        # 后续任务使用独立存储，不能写回来源运行的 detector 状态。

        self._stop_prefetch()
        source_root = Path(state["detector_store"])
        destination = self._storage_root
        if destination is None:
            self._continuation_directory = TemporaryDirectory(
                prefix="apt-continuation-"
            )
            destination = Path(self._continuation_directory.name) / "detector"
        if (
            destination.resolve() == source_root.resolve()
            or (destination / "latest.json").exists()
        ):
            destination = destination / digest(task.model_dump())[7:]
        identity = WindowPipeline.identity(task, self._detector_runtime)
        source_identity = read_json(source_root / "identity.json")
        source = DetectorWindowStore(source_root, source_identity)
        resume_window = state["replay"]["sequence"] + int(state["pending_advance"])
        if source.latest["sequence"] > resume_window + 1:
            raise ValueError("continuation requires the current detector frontier")
        try:
            source.fork(destination, identity).close()
        finally:
            source.close()
        self._storage_root = destination
        state["detector_store"] = str(destination)
        self.task = task
        self.restore(state)
        return self.observe()

    # 用途：释放数据适配器持有的资源。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self.replay.visible.event_ns。
    @property
    def visible_until(self):
        return self.replay.visible.event_ns

    # 用途：报告当前数据适配器是否属于真实生产数据，测试夹具不能伪装成正式数据。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self.adapter.production。
    @property
    def production_data(self):
        return self.adapter.production

    # 用途：读取指定已可见实体的类型与属性；不可见对象不能穿透时间门控。
    # 输入：node_id：目标实体记录或 node: 前缀的实体标识。
    # 返回：self.adapter.node(node_id, self.replay.visible)。
    def node(self, node_id):
        return self.adapter.node(node_id, self.replay.visible)

    # 用途：按事件标识读取已经公开的事件，不存在或不可见时按适配器合同处理。
    # 输入：edge_id：目标事件记录或 edge: 前缀的事件标识。
    # 返回：self.adapter.edge(edge_id, self.replay.visible)。
    def edge(self, edge_id):
        return self.adapter.edge(edge_id, self.replay.visible)

    # 用途：将新窗口事件交给触发匹配，返回实际命中与触发状态。
    # 输入：records：当前操作的记录序列；是否为图事件或轨迹事件由所属模块决定。
    # 返回：字典（records, matches）。
    def match_triggers(self, records):

        index = TriggerIndex(records)
        matches = index.match(self.replay.batch, self.visible_until)
        return {"records": index.records, "matches": matches}

    # 用途：释放当前对象持有的连接、文件或模型资源，供正常结束和异常清理复用。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def close(self):
        try:
            self._stop_prefetch()
        finally:
            for backend in self._detector_runtime.backends.values():
                if hasattr(backend, "close"):
                    backend.close()
            self.adapter.close()


# ── 本地或远程环境入口 ──
# 用途：根据配置创建本地或隔离工具环境。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       task：一次调查任务，包含数据边界、身份、工具限制与总预算。
# 返回：RemoteEnvironment(config['worker_socket'], task,
# expected_uid=config['worker_uid'],
# timeout_seconds=config.get('worker_timeout_seconds', 300))；或 env。
def create_environment(config, task):
    if config.get("worker_socket"):

        return RemoteEnvironment(
            config["worker_socket"],
            task,
            expected_uid=config["worker_uid"],
            timeout_seconds=config.get("worker_timeout_seconds", 300),
        )

    env, _ = build_environment(config, task)
    return env


# ── 正式运行配置准备 ──
# 用途：为公开命令准备数据、检测器和环境配置。
# 输入：settings：本次已解析并冻结的运行设置。
#       job：一个展开后的独立准备／运行任务。
#       tool_uid：隔离执行身份或允许连接的本地用户 UID。
# 返回：task。
def prepare_agent_environment(settings, job, tool_uid):
    partition = settings["partition"]
    if partition not in source_TRAIN:
        raise ValueError("this entry is for Agent-Train only")
    root = Path(settings["data_root"])
    artifacts, descriptors, templates = {}, {}, {}
    configuration = yaml.safe_load(Path(settings["detector_configuration"]).read_text())
    specifications = {
        spec.template_id: spec
        for spec in map(DetectorSpec.model_validate, configuration["detectors"])
        if spec.enabled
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
        path = (
            root
            / "result/detectors"
            / partition
            / detector_id
            / f"seed-{settings['detector_seed']}"
            / settings["detector_run"]
            / "run.json"
        )
        body = json.loads(path.read_text())
        artifact = body["deployment"]["artifact"]
        if (
            artifact["partition"] != partition
            or artifact["seed"] != settings["detector_seed"]
            or artifact["template_id"] != detector_id
        ):
            raise ValueError("detector identity differs from requested run")
        artifacts[detector_id] = str(path)
        descriptors[detector_id] = copy.deepcopy(artifact["runtime_backend"])
        if descriptors[detector_id]["kind"] == "native":
            descriptors[detector_id]["log_path"] = str(
                job / "tool/logs" / f"{detector_id}.log"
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
        "training_diagnostic": True,
        "timing_evidence": None,
        "hardware_profile": {
            "gpu": gpu,
            "platform": platform.platform(),
            "memory_limit_bytes": Path("/sys/fs/cgroup/memory.max").read_text().strip(),
        },
        "concurrency_profile": {
            "workers": settings["detector_workers"],
            "order": list(artifacts),
        },
    }
    source = configuration["partitions"][partition]
    task = EpisodeTask(
        run_id=settings["run_id"],
        partition=partition,
        host=partition,
        platform=public_platform(partition),
        split_role="agent_train",
        seed=settings["seed"],
        start_ns=min(a for a, b in intervals),
        end_ns=max(b for a, b in intervals),
        budgets=settings["budgets"],
        tool_limits=settings["tool_limits"],
        tool_execution=settings["tool_execution"],
        resource_hashes={},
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
        "database": {
            "dsn_env": "APT_DATABASE_DSN",
            "date_intervals_ns": intervals,
            "relations": source_relations(partition),
            "snapshot_id": source["snapshot_id"],
            "dump_hash": source["dump_hash"],
        },
    }
    atomic_json(job / "environment.json", env, indent=2)
    agent = {
        "task": task.model_dump(),
        "environment": {
            "worker_socket": str(job / "tool.sock"),
            "worker_uid": tool_uid,
            "worker_timeout_seconds": settings["tool_timeout_seconds"],
        },
        **{
            k: settings[k]
            for k in (
                "policy",
                "context",
                "artifacts",
                "memory",
                "ablations",
            )
            if k in settings
        },
    }
    (job / "agent.yaml").write_text(
        yaml.safe_dump(agent, allow_unicode=True, sort_keys=False)
    )
    return task


# 类型职责：独占 detector 状态，最多计算调用方请求的下一个窗口。
class WindowPipeline:
    """独占 detector 状态，最多计算调用方请求的下一个窗口。"""

    # 用途：初始化 WindowPipeline 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：env：实现 Environment 合同的当前调查环境。
    #       store_root：所属组件的根目录或产物存储对象；默认 None。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, env, store_root=None):

        self.env = env
        self.runtime = env._detector_runtime
        self.replay = TimeGatedReplayEngine(env.adapter, env.task)
        root = store_root or env._storage_root
        if root is None:
            self.temporary = TemporaryDirectory(prefix="apt-windows-")
            root = self.temporary.name
        identity = self.identity(env.task, self.runtime)
        self.store = DetectorWindowStore(root, identity)
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="detector-window"
        )
        self.future = None
        self.requested = None
        self.stopped = False
        saved = self.store.restore()
        if saved:
            self.runtime.restore(saved["detector"])
            self.replay.restore(saved["replay"])
            for index in range(1, self.store.latest["sequence"] + 1):
                self.replay.nodes.update(self.store.window(index)["new_node_ids"])
        else:
            self.runtime.reset()

    # 用途：返回当前工作对象的来源或状态身份，供缓存和恢复一致性比较。
    # 输入：task：一次调查任务，包含数据边界、身份、工具限制与总预算。
    #       runtime：执行布局与进程通信配置。
    # 返回：字典（task, registry, profile）。
    @staticmethod
    def identity(task, runtime):
        return {
            "task": task_inputs(task.model_dump()),
            "registry": runtime.hash,
            "profile": runtime.profile_hash,
        }

    # 用途：执行后台窗口计算，保存结果与恢复所需状态供主流程领取。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None。
    def _compute(self):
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

    # 用途：推进一个允许的数据窗口，并返回该组件已完成的窗口结果。
    # 输入：sequence：检查点承诺的事件序号或当前编码序号。
    # 返回：None。
    # 状态：更新实例字段 requested, future。
    def advance(self, sequence):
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

    # 用途：领取预计算结果并传播后台异常，主流程决定何时公开。
    # 输入：sequence：检查点承诺的事件序号或当前编码序号。
    # 返回：None；或 (window['manifest'], replay, view, window['telemetry'])。
    def take(self, sequence):
        if sequence > len(self.replay.windows):
            return None
        self.advance(sequence)
        if self.requested == sequence:
            self.future.result()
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
        return window["manifest"], replay, view, window["telemetry"]

    # 用途：释放当前对象持有的连接、文件或模型资源，供正常结束和异常清理复用。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 stopped。
    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.stopped = True
        self.store.close()
