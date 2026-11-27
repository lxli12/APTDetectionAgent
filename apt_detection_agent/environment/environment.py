"""装配调查环境，推进时间并约束数据可见性。"""


from __future__ import annotations

from storage import project_paths
from apt_detection_agent.detectors.artifacts import verify_prepared_artifact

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

from apt_detection_agent.agent.memory.triggers import TriggerIndex
from config import DetectorSpec
from apt_detection_agent.detectors.artifacts import iter_visible_rows
from apt_detection_agent.detectors.inference import validate_reference
from apt_detection_agent.environment.event_store import DetectorWindowStore
from apt_detection_agent.environment.schemas import (
    AGENT_WINDOW_NS,
    AnomalyCard,
    EpisodeTask,
    EvidenceCard,
    ToolCall,
    ToolResult,
    task_inputs,
)
from apt_detection_agent.environment.tools.feedback import (
    ContractError,
    PublicValidationError,
    is_contract_error,
    public_validation_error,
    rejection_feedback,
)
from apt_detection_agent.environment.tools.registry import configure_investigation, default_registry
from apt_detection_agent.environment.tools.server import RemoteEnvironment, verify_public_receipt
from apt_detection_agent.preprocessing.datasets import (
    DatasetAdapter,
    SourceCalendar,
    Visibility,
    public_platform,
    source_TRAIN,
    source_relations,
)
from runtime_metrics import verify_timing_evidence
from storage import atomic_json, canonical, digest, read_json, load_yaml


class BudgetExceeded(ValueError):
    """A declared execution limit prevented committing the tool result."""


# 从显式公开配置构造调查环境并验证冻结运行资源。


# ── 环境装配与资源预检 ──
def build_environment(config, task=None):
    """Build the real environment from explicit public, partition-local config.

    A DSN is resolved from an environment variable and is never serialized into
    a task, trace or manifest. Complete upstream checkout/GT is not required.
    """

    # 本地工具运行才需要神经图模型；远程 Agent 与 CLI 不加载 core 依赖。
    from apt_detection_agent.detectors.service import FrozenDetectorRegistry, load_backends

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
    database = config.get("database", {})
    intervals = database.get("date_intervals_ns", database.get("date_intervals"))
    adapter = DatasetAdapter(
        task.partition,
        intervals,
        database.get("relations") or config.get("relations"),
        database.get("snapshot_id") or config.get("snapshot_id"),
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
    from apt_detection_agent.detectors.service import load_public_registry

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


# 快照标识只说明所选数据库快照；路径统一从 configs/paths.yaml 读取。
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


# 按 UTC 十五分钟窗口原子释放事件，维持严格右开可见边界。


# ── 数据时间与可见前缀 ──
# 管理事件游标、完整窗口释放和公共回放时钟。
class TimeGatedReplayEngine:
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
class APTStreamEnv:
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

    def configure_investigation(self, ablations, memory_reader=None):
        configure_investigation(self, ablations, memory_reader)

    def record_input_tokens(self, count):
        self.input_tokens += count
        if self.input_tokens >= self.task.budgets.total_input_token_limit:
            self.stop("total_input_token_limit", "token")
            return False
        return True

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
        self.manifest = None
        self.window_started_monotonic = time.perf_counter()
        self.previous_window_finished_monotonic = self.window_started_monotonic
        if not defer_window:
            self._window_pipeline = WindowPipeline(self)
            self._advance_window()
        return self.observe()

    def configure_storage(self, root):
        self._storage_root = Path(root)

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

    def open_next_window(self):
        """Agent 提交当前调查后才打开下一窗，后台完成位置不直接对外发布。"""
        if not self.pending_advance:
            return self.observe()
        self.pending_advance = False
        self._advance_window()
        if self.manifest is None:
            self.stop("stream_exhausted")
        return self.observe()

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

    def stop(self, reason, kind=None):
        self.done = True
        self.reason = reason
        if kind:
            self.exhaustion[kind] = True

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

    # 原 ToolResult 和证据产物不改写；取证页缩小后通过 read_records 读取本卡余下成员。
    def present_result(self, result, action, limit):
        from apt_detection_agent.environment.schemas import evidence_view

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

    @property
    def visible_until(self):
        return self.replay.visible.event_ns

    @property
    def production_data(self):
        return self.adapter.production

    def node(self, node_id):
        return self.adapter.node(node_id, self.replay.visible)

    def edge(self, edge_id):
        return self.adapter.edge(edge_id, self.replay.visible)

    def match_triggers(self, records):

        index = TriggerIndex(records)
        matches = index.match(self.replay.batch, self.visible_until)
        return {"records": index.records, "matches": matches}

    def close(self):
        try:
            self._stop_prefetch()
        finally:
            for backend in self._detector_runtime.backends.values():
                if hasattr(backend, "close"):
                    backend.close()
            self.adapter.close()


# ── 本地或远程环境入口 ──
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
def prepare_agent_environment(settings, job, tool_uid):
    partition = settings["partition"]
    if partition not in source_TRAIN:
        raise ValueError("this entry is for Agent-Train only")
    root = project_paths()["result"]["detectors"]
    artifacts, descriptors, templates = {}, {}, {}
    configuration = load_yaml(Path(settings["detector_configuration"]))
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
            / partition
            / detector_id
            / settings["detector_run"]
            / "run.json"
        )
        body = json.loads(path.read_text())
        artifact = body["deployment"]["artifact"]
        if (
            artifact["partition"] != partition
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
            "date_intervals_ns": intervals,
            "relations": source_relations(partition),
            "snapshot_id": source["snapshot_id"],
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


class WindowPipeline:
    """独占 detector 状态，最多计算调用方请求的下一个窗口。"""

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

    @staticmethod
    def identity(task, runtime):
        return {
            "task": task_inputs(task.model_dump()),
            "registry": runtime.hash,
            "profile": runtime.profile_hash,
        }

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

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.stopped = True
        self.store.close()
