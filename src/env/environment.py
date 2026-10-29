"""装配调查环境，推进时间并约束数据可见性。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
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

from config import CANDIDATE_METADATA, CORE
from env.tools.feedback import (
    ContractError,
    public_validation_error,
    is_contract_error,
    PublicValidationError,
)
from env.knowledge import verify_artifact
from env.schemas import (
    AGENT_WINDOW_NS,
    Edge,
    EpisodeTask,
    EvidenceCard,
    KnowledgeCard,
    ToolCall,
    ToolResult,
)
from env.tools.registry import default_registry
from preprocessing.datasets import (
    Visibility,
    public_platform,
    source_TRAIN,
    source_relations,
)
from preprocessing.calendar import SourceCalendar
from storage import atomic_json, canonical, digest, read_json

# 从显式公开配置构造调查环境并验证冻结运行资源。


# ── 环境装配与资源预检 ──
# 校验公开配置并装配数据适配器、检测器和知识服务。
def build_environment(config, task=None):
    """Build the real environment from explicit public, partition-local config.

    A DSN is resolved from an environment variable and is never serialized into
    a task, trace or manifest. Complete upstream checkout/GT is not required.
    """
    from preprocessing.datasets import DatasetAdapter
    from detectors.service import FrozenDetectorRegistry
    from env.tools.server import verify_public_receipt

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
        from detectors.service import load_backends

        manager = FrozenDetectorRegistry(
            task.partition,
            artifacts,
            templates,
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
        profile_path = config.get("normal_profiles", config.get("profiles"))
        profiles = read_json(profile_path) if profile_path else {}
        from env.knowledge import FrozenAttackKnowledgeService

        knowledge = FrozenAttackKnowledgeService(
            config["knowledge_artifact_dir"],
            task.resource_hashes.get("knowledge_manifest_hash"),
        )
        env = APTStreamEnv(
            adapter,
            manager,
            profiles,
            registry=default_registry(task.tool_limits),
            knowledge_service=knowledge,
        )
        # TEMP-EXPERIMENT: 正式实验前移除精确旧合同迁移入口。
        from env.runtime_compat import registry_matches

        if not registry_matches(task, env.registry.hash):
            raise ValueError("task must pin the actual tool registry hash")
        expected = task.resource_hashes.get("detector_registry")
        if expected != manager.hash:
            raise ValueError("task must pin the actual detector registry hash")
        return env, task
    except BaseException:
        adapter.close()
        raise


# 在建立数据库连接前验证部署资源身份。
def execution_resources(config, task):
    """Validate all pinned deployment inputs before opening a database connection."""
    from detectors.service import load_public_registry
    from runtime_metrics import verify_timing_evidence

    execution = dict(config["execution"])
    diagnostic = execution.get("training_diagnostic", False)
    if type(diagnostic) is not bool:
        raise ValueError("training_diagnostic must be boolean")
    if diagnostic:
        from preprocessing.datasets import source_TRAIN

        if task.split_role != "agent_train" or task.partition not in source_TRAIN:
            raise ValueError("training diagnostic is restricted to Agent-Train")
        if (
            execution.get("profile") != "cold_integrated"
            or execution.get("timing_evidence") is not None
        ):
            raise ValueError(
                "training diagnostic requires real inference and no prior timing evidence"
            )
    if set(execution) - {"training_diagnostic"} != {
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
    descriptors = {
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


# 遍历源事件并生成不含真实标签的完整性检查报告。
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
        from detectors.artifacts import iter_visible_rows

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
class TimeGatedReplayEngine:
    def __init__(self, adapter, task, page_size=10000):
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
        self.window_start = task.start_ns
        self.window_end = task.start_ns
        self.visible = Visibility(task.start_ns)
        self.nodes, self.edges = set(), set()
        self.batch = []
        self.done = False
        self.sequence = 0

    # 只释放选定日期的完整窗口；有效日期内的空窗口仍推进。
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
                    or edge.edge_id in self.edges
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
        self.edges.update(seen)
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

    # 保存回放位置与已释放窗口状态。
    def snapshot(self):
        return {
            "calendar_hash": self.calendar.identity,
            "batch": [e.model_dump() for e in self.batch],
            "window_start": self.window_start,
            "window_end": self.window_end,
            "visible": vars(self.visible),
            "nodes": sorted(self.nodes),
            "edges": sorted(self.edges),
            "done": self.done,
            "sequence": self.sequence,
        }

    # 从快照恢复回放边界和游标。
    def restore(self, state):
        start, end, sequence = (
            state["window_start"],
            state["window_end"],
            state["sequence"],
        )
        if (
            type(sequence) is not int
            or sequence < 0
            or sequence > len(self.windows)
            or (start, end)
            != (
                self.windows[sequence - 1]
                if sequence
                else (self.task.start_ns, self.task.start_ns)
            )
            # TEMP-EXPERIMENT: 正式新实验前删除旧检查点缺省分支；现有续跑仍校验有效窗口序号。
            or state.get("calendar_hash", self.calendar.identity)
            != self.calendar.identity
            or not self.task.start_ns <= start <= end <= self.task.end_ns
            or start != (end - AGENT_WINDOW_NS if sequence else end)
            or state["visible"] != {"event_ns": end}
        ):
            raise ValueError("invalid checkpoint window frontier")
        batch = [Edge.model_validate(e) for e in state["batch"]]
        if any(not start <= e.event_ns < end for e in batch):
            raise ValueError("checkpoint contains an edge outside the released window")
        edges, nodes = set(state["edges"]), set(state["nodes"])
        if any(
            e.edge_id not in edges or not {e.src_uuid, e.dst_uuid} <= nodes
            for e in batch
        ):
            raise ValueError("checkpoint batch lineage missing from released graph")
        self.window_start, self.window_end, self.sequence = start, end, sequence
        self.visible = Visibility(end)
        self.nodes, self.edges, self.batch = nodes, edges, batch
        self.done = state["done"]


# 实现时间门控的 APT 调查环境、工具执行、预算扣减与快照恢复。


# ── 交互状态、预算与工具执行事务 ──
# 协调事件回放、检测器、证据检索和调查预算。
class APTStreamEnv:
    def __init__(
        self, adapter, detectors, profiles=None, registry=None, knowledge_service=None
    ):
        self.knowledge_service = knowledge_service
        self.async_checkpoints = False
        self._custom_registry = registry
        self.adapter, self.detectors = adapter, detectors
        self.profiles = profiles or {}
        if self.profiles and (adapter.production or "schema_version" in self.profiles):
            from detectors.inference import validate_reference

            validate_reference(self.profiles, adapter.partition)
            if adapter.production and not self.profiles["source"].get(
                "production_data"
            ):
                raise ValueError("production baseline cannot use fixture profiles")
            artifact = detectors.artifacts.get("statistical_profile")
            if (
                artifact
                and artifact.get("profile_hash") != self.profiles["profile_hash"]
            ):
                raise ValueError("statistical scorer and normal reference differ")
        self.registry = registry or default_registry()
        self.memory_reader = None
        self.ablations = {}

    # 绑定新任务并初始化回放、证据与预算状态。
    def reset(self, task):
        self._stop_prefetch()
        if (
            task.partition != self.adapter.partition
            or task.partition != self.detectors.partition
        ):
            raise ValueError("partition mismatch")
        if task.split_role == "agent_test":
            from env.tools.server import verify_public_receipt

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
        if self.knowledge_service:
            knowledge_limits = self.knowledge_service.config
            if (
                task.tool_limits["search_attack_knowledge"]["top_k"]
                > knowledge_limits["max_top_k"]
                or task.tool_limits["expand_attack_relations"]["limit"]
                > knowledge_limits["max_relation_limit"]
            ):
                raise ValueError("tool contract exceeds deployed knowledge limits")
        self.registry = self._custom_registry or default_registry(task.tool_limits)
        if (
            self._custom_registry
            and self._custom_registry.hash != default_registry(task.tool_limits).hash
        ):
            raise ValueError("tool registry differs from frozen task limits")
        # TEMP-EXPERIMENT: 正式实验前移除精确旧合同迁移入口。
        from env.runtime_compat import registry_matches

        if self.adapter.production and not registry_matches(task, self.registry.hash):
            raise ValueError("production task must pin tool registry hash")
        expected = task.resource_hashes.get("knowledge_manifest_hash")
        if (
            self.knowledge_service is not None
            and expected != self.knowledge_service.manifest_hash
        ):
            raise ValueError("task must pin knowledge manifest hash")
        if self.adapter.production and self.knowledge_service is None:
            raise FileNotFoundError("frozen knowledge artifact required")
        if self.adapter.production:
            from preprocessing.datasets import public_platform

            if task.platform != public_platform(task.partition):
                raise ValueError("task platform differs from official public dataset")
        self.task = task
        self.replay = TimeGatedReplayEngine(self.adapter, task)
        self.detectors.reset()
        self.detector_window_timings = []
        self.observed_nodes, self.observed_edges = set(), set()
        self.evidence, self.anomalies, self.knowledge = {}, {}, {}
        self.calls = self.decisions = self.input_tokens = self.output_bytes = (
            self.invalid_streak
        ) = 0
        # 旧快照兼容字段；不再参与调度或更新。
        self.last_background_decision = (
            0  # Historical checkpoint field; no scheduling effect.
        )
        self.successful = self.failed = self.empty_queries = self.successful_queries = 0
        self.categories = {
            k: 0
            for k in ["detector", "provenance", "knowledge", "memory_read", "control"]
        }
        self.page_keys = {}
        self.version = 0
        self.done = False
        self.reason = None
        self.last_result = None
        self.exhaustion = {k: False for k in ["decision", "tool", "token", "evidence"]}
        self._advance_window()
        return self.observe()

    # 释放下一完整时间窗并同步后台检测器。
    def _advance_window(self):

        started = time.perf_counter()
        self.previous_window_finished_monotonic = started
        pipeline = getattr(self, "_window_pipeline", None)
        if pipeline is not None:
            prepared = pipeline.take()
            if prepared is None:
                self.manifest = self.replay.advance()
                return
            self.manifest, self.replay, self.detectors, telemetry = prepared
            self.detector_window_timings.append(telemetry)
            self.window_started_monotonic = started
            pipeline.advance()
            return
        self.manifest = self.replay.advance()
        source_read_seconds = time.perf_counter() - started
        if self.manifest is not None:
            telemetry = self.detectors.advance_window(
                self.replay.window_start, self.replay.window_end, self.replay.batch
            )
            telemetry["source_read_ms"] = source_read_seconds * 1000
            ready = time.perf_counter()
            self.window_started_monotonic = (
                ready if telemetry["warm_cached"] else started
            )
            self.detector_window_timings.append(telemetry)

    def enable_prefetch(self):
        if getattr(self, "_window_pipeline", None) is None and not self.done:
            from env.pipeline import WindowPipeline

            self._window_pipeline = WindowPipeline(self)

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

    # 构造当前允许向策略公开的环境观测。
    def observe(self):
        return {
            "available_tools": [
                name
                for name, spec in self.registry.specs.items()
                if not (spec.category == "knowledge" and self.knowledge_service is None)
                and not (
                    name == "scan_statistical_anomalies"
                    and "statistical_profile" not in self.detectors.artifacts
                )
            ],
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
            "knowledge_manifest_hash": self.task.resource_hashes.get(
                "knowledge_manifest_hash"
            ),
            "tool_limits": self.task.tool_limits,
            "short_horizon_ns": self.task.short_horizon_ns,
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

    # 计算当前各项调查预算的剩余额度。
    def remaining(self):
        b = self.task.budgets
        return {
            "policy_decisions": b.max_policy_decisions - self.decisions,
            "total_tool_calls": b.max_total_tool_calls - self.calls,
            "input_tokens": b.max_input_tokens - self.input_tokens,
            "tool_output_bytes": b.max_tool_output_bytes - self.output_bytes,
            "unique_nodes": b.max_unique_nodes_retrieved - len(self.observed_nodes),
            "unique_edges": b.max_unique_edges_retrieved - len(self.observed_edges),
        }

    # 标记调查结束并保存终止原因。
    def stop(self, reason, kind=None):
        self.done = True
        self.reason = reason
        if kind:
            self.exhaustion[kind] = True

    # 记录一次策略调用并检查调用预算。
    def invocation(self, input_tokens=0):
        if self.done:
            raise ValueError("run has ended")
        if self.decisions >= self.task.budgets.max_policy_decisions:
            self.stop("decision_budget", "decision")
            return False
        self.decisions += 1
        self.input_tokens += input_tokens
        if self.input_tokens >= self.task.budgets.max_input_tokens:
            self.stop("token_budget", "token")
            return False
        return True

    # 记录无效动作并返回统一的拒绝结果。
    def reject(self, intended=None, error="invalid decision"):
        if intended is not None:
            if isinstance(intended, list):
                self.calls += max(0, len(intended) - 1)
            return self.step(intended, forced_error=error)
        self.invalid_streak += 1
        self._end_limits()
        self.last_result = ToolResult(
            call_id=f"CALL-{self.calls:06}",
            tool_name="unparsed",
            tool_version="2",
            status="invalid",
            visible_until_exclusive=self.replay.visible.event_ns,
            state_version_before=self.version,
            state_version_after=self.version,
            error=error,
        )
        return self.observe()

    def record_memory_commit(self, operation_count):
        """Account for a coordinator-owned transaction, without advancing data."""
        if self.done or type(operation_count) is not int or operation_count < 1:
            raise ValueError("invalid memory transaction receipt")
        self.calls += 1
        self.categories["control"] += 1
        before = self.version
        self.version += 1
        self.successful += 1
        self.invalid_streak = 0
        self.last_result = ToolResult(
            call_id=f"CALL-{self.calls:06}",
            tool_name="memory_commit",
            tool_version="1",
            status="ok",
            visible_until_exclusive=self.visible_until,
            state_version_before=before,
            state_version_after=self.version,
            payload={"committed_operations": operation_count},
        )
        size = len(canonical(self.last_result.payload).encode())
        self.last_result.usage = {"output_bytes": size, "nodes": 0, "edges": 0}
        self.output_bytes += size
        self._end_limits()
        return self.observe()

    # 检查是否达到调查终止条件或资源上限。
    def _end_limits(self):
        if self.decisions >= self.task.budgets.max_policy_decisions:
            self.stop("decision_budget", "decision")
        if self.calls >= self.task.budgets.max_total_tool_calls:
            self.stop("tool_budget", "tool")
        if self.output_bytes >= self.task.budgets.max_tool_output_bytes:
            self.stop("output_budget", "evidence")
        if (
            len(self.observed_nodes) >= self.task.budgets.max_unique_nodes_retrieved
            or len(self.observed_edges) >= self.task.budgets.max_unique_edges_retrieved
        ):
            self.stop("evidence_budget", "evidence")

    # 校验并解析与查询条件绑定的分页游标。
    def _cursor(self, args, offset=None):
        identity = digest(
            {
                "run": self.task.run_id,
                "args": {k: v for k, v in args.items() if k != "cursor"},
                "visible": vars(self.replay.visible),
                "sequence": self.replay.sequence,
            }
        )
        if offset is not None:
            return base64.urlsafe_b64encode(
                canonical({"identity": identity, "offset": offset}).encode()
            ).decode()
        if not args.get("cursor"):
            return 0
        try:
            data = json.loads(base64.urlsafe_b64decode(args["cursor"]))
        except Exception:
            raise ContractError("invalid_cursor") from None
        if (
            not isinstance(data, dict)
            or data.get("identity") != identity
            or type(data.get("offset")) is not int
            or data["offset"] < 0
        ):
            raise ContractError("invalid_cursor")
        return data["offset"]

    # 在执行前校验工具参数、时间范围和可见性。
    def validate(self, call):
        self.registry.validate(call)
        a = call.arguments
        now = self.replay.visible.event_ns
        # 校验显式目标引用是否属于当前可见调查上下文。
        if "target_refs" in a:
            targets = set(a["target_refs"])
            if not targets or len(targets) != len(a["target_refs"]):
                raise ContractError("invalid_target_refs")
            identity_field = next(
                (
                    key
                    for key in ("seed_uuid", "node_uuid", "case_id", "attack_id")
                    if key in a
                ),
                None,
            )
            id_list_field = next(
                (
                    key
                    for key in ("evidence_ids", "anomaly_ids", "knowledge_ids")
                    if key in a
                ),
                None,
            )
            if identity_field and targets != {a[identity_field]}:
                raise ContractError("target_refs_differ_from_tool_target")
            elif id_list_field and targets != set(a[id_list_field]):
                raise ContractError("target_refs_mismatch")
            elif (
                identity_field is None
                and id_list_field is None
                and not targets <= self.observed_nodes
            ):
                raise ContractError("target_node_not_observed")
        if call.tool_name == "search_attack_knowledge" and self.knowledge_service:
            relations = {
                r.lower().removeprefix("event_")
                for r in getattr(self.adapter, "relations", ())
            }
            primitives = self.knowledge_service.mapping["primitives"]
            supported = {
                name
                for name, item in primitives.items()
                if relations
                & {r.lower().removeprefix("event_") for r in item["relations"]}
            }
            if not set(a.get("observable_types", [])) <= supported:
                raise ContractError("observable_not_supported_by_environment_schema")
        tr = a.get("time_range")
        if tr and (
            tr["start"] >= tr["end"]
            or tr["end"] > now
            or tr["start"] < self.task.start_ns
        ):
            raise ContractError("invalid_visible_time_range")
        for key in ("seed_uuid", "node_uuid"):
            if key in a and a[key] not in self.observed_nodes:
                raise ContractError("seed_not_observed")

    # 执行单次工具动作并更新预算、结果与终止状态。
    def step(self, call, forced_error=None):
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
        # Advance changes private detector/replay state. Snapshot these
        # so a rejected oversized output cannot invisibly change state.
        changes_window = False
        prepared = False
        executed = False
        execution_phase = "request"
        try:
            if forced_error:
                raise PublicValidationError(forced_error)
            self.validate(call)
            execution_phase = "preparation"
            changes_window = name == "advance_time"
            replay_before = self.replay.snapshot() if changes_window else None
            detectors_before = self.detectors.snapshot() if changes_window else None
            timings_before = copy.deepcopy(self.detector_window_timings)
            clocks_before = (
                self.window_started_monotonic,
                self.previous_window_finished_monotonic,
            )
            page_keys_before = copy.deepcopy(self.page_keys)
            manifest_before = copy.deepcopy(self.manifest)
            done_before, reason_before = self.done, self.reason
            prepared = True
            execution_phase = "execution"
            executed = True
            payload, page, new_evidence, new_anomalies = self.registry.execute(
                self, call, call_id
            )
            execution_phase = "result"
            new_knowledge = [
                KnowledgeCard.model_validate(c)
                for c in payload.get("knowledge_cards", [])
            ]
            for card in new_knowledge:
                prior = self.knowledge.get(card.knowledge_id)
                if prior and {
                    k: v
                    for k, v in prior.model_dump().items()
                    if k != "produced_by_call_id"
                } != {
                    k: v
                    for k, v in card.model_dump().items()
                    if k != "produced_by_call_id"
                }:
                    raise ValueError("immutable knowledge identity changed")
            new_knowledge = [
                self.knowledge.get(c.knowledge_id, c) for c in new_knowledge
            ]
            if "knowledge_cards" in payload:
                payload["knowledge_cards"] = [c.model_dump() for c in new_knowledge]
            jsonschema.validate(payload, self.registry.specs[name].output_schema)
            nodes = set(payload.get("node_uuids", []))
            edges = set(payload.get("edge_ids", []))
            for c in new_evidence + new_anomalies:
                nodes.update(c.node_uuids)
                edges.update(c.edge_ids)
            if (
                len(self.observed_nodes | nodes)
                > self.task.budgets.max_unique_nodes_retrieved
                or len(self.observed_edges | edges)
                > self.task.budgets.max_unique_edges_retrieved
            ):
                raise OverflowError("evidence budget exceeded")
            result = ToolResult(
                call_id=call_id,
                tool_name=name,
                tool_version=self.registry.specs[name].version,
                status="ok",
                visible_until_exclusive=self.replay.visible.event_ns,
                state_version_before=before,
                state_version_after=before + 1,
                payload=payload,
                page=page,
                evidence_card_ids=[c.evidence_id for c in new_evidence],
                knowledge_card_ids=[c.knowledge_id for c in new_knowledge],
                artifact_refs=(
                    [self.knowledge_service.manifest_hash]
                    if self.registry.specs[name].category == "knowledge"
                    and self.knowledge_service
                    else []
                ),
                anomaly_card_ids=[c.anomaly_id for c in new_anomalies],
                usage={"nodes": len(nodes), "edges": len(edges)},
            )
            size = len(canonical(result.payload).encode())
            if self.output_bytes + size > self.task.budgets.max_tool_output_bytes:
                raise OverflowError("output budget exceeded")
            self.observed_nodes |= nodes
            self.observed_edges |= edges
            for c in new_evidence:
                self.evidence.setdefault(c.evidence_id, c)
            for c in new_anomalies:
                self.anomalies.setdefault(c.anomaly_id, c)
            for c in new_knowledge:
                self.knowledge.setdefault(c.knowledge_id, c)
            self.successful += 1
            self.invalid_streak = 0
            self.version += 1
            if category in ("provenance", "detector", "knowledge"):
                self.successful_queries += 1
                if (
                    not nodes
                    and not edges
                    and not new_knowledge
                    and name not in ("describe_detector",)
                ):
                    self.empty_queries += 1
        except Exception as exc:
            if execution_phase != "request" or not is_contract_error(exc):
                logging.getLogger("apt_agent.environment").exception(
                    "Tool %s failed during %s", name, execution_phase
                )
            if changes_window and executed:
                try:
                    self._stop_prefetch()
                except Exception as cleanup:
                    logging.getLogger("apt_agent.environment").exception(
                        "Window producer cleanup failed"
                    )
                    if getattr(self, "_window_pipeline", None) is not None:
                        self.stop("runtime_error")
                        raise exc from cleanup
                try:
                    self.replay.restore(replay_before)
                    self.detectors.restore(detectors_before)
                except Exception as rollback:
                    logging.getLogger("apt_agent.environment").exception(
                        "Window rollback failed"
                    )
                    self.stop("runtime_error")
                    raise exc from rollback
            if prepared:
                self.detector_window_timings = timings_before
                (
                    self.window_started_monotonic,
                    self.previous_window_finished_monotonic,
                ) = clocks_before
                self.page_keys = page_keys_before
                self.manifest = manifest_before
                self.done, self.reason = done_before, reason_before
            if isinstance(exc, OverflowError):
                status, error = "budget_exceeded", "budget_exceeded"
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
                tool_version=(
                    self.registry.specs[name].version
                    if name in self.registry.specs
                    else "2"
                ),
                status=status,
                visible_until_exclusive=self.replay.visible.event_ns,
                state_version_before=before,
                state_version_after=before,
                error=error,
            )
            self.failed += 1
            self.invalid_streak += 1
            if status == "budget_exceeded":
                self.stop("evidence_budget", "evidence")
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

    # 导出任务、回放、检测器和证据状态。
    def snapshot(self, *, include_components=True):
        state = {
            "released_unique_nodes": len(self.replay.nodes),
            "released_unique_edges": len(self.replay.edges),
            "last_result": self.last_result.model_dump() if self.last_result else None,
            "page_keys": [[list(k), list(v)] for k, v in self.page_keys.items()],
            "task": self.task.model_dump(),
            "detector_window_timings": self.detector_window_timings,
            "observed_nodes": sorted(self.observed_nodes),
            "observed_edges": sorted(self.observed_edges),
            "knowledge": {k: v.model_dump() for k, v in self.knowledge.items()},
            "evidence": {k: v.model_dump() for k, v in self.evidence.items()},
            "anomalies": {k: v.model_dump() for k, v in self.anomalies.items()},
            "counters": {
                k: getattr(self, k)
                for k in [
                    "last_background_decision",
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
            state["detector_runtime"] = self.detectors.snapshot()
        return state

    # 校验资源身份并恢复完整环境快照。
    def restore(self, state, retry_policy_error=False):
        self._stop_prefetch()
        if state["task"] != self.task.model_dump():
            raise ValueError("resume task mismatch")
        self.replay.restore(state["replay"])
        self.detectors.restore(state["detector_runtime"])
        self.detector_window_timings = copy.deepcopy(state["detector_window_timings"])
        self.last_result = (
            ToolResult.model_validate(state["last_result"])
            if state.get("last_result")
            else None
        )
        self.page_keys = {tuple(k): tuple(v) for k, v in state.get("page_keys", [])}
        self.observed_nodes = set(state["observed_nodes"])
        self.observed_edges = set(state["observed_edges"])
        self.knowledge = {
            k: KnowledgeCard.model_validate(v) for k, v in state["knowledge"].items()
        }
        self.evidence = {
            k: EvidenceCard.model_validate(v) for k, v in state["evidence"].items()
        }
        from env.schemas import AnomalyCard

        self.anomalies = {
            k: AnomalyCard.model_validate(v) for k, v in state["anomalies"].items()
        }
        for k, v in state["counters"].items():
            setattr(self, k, v)
        # 显式恢复仅解除策略服务故障；预算、工具故障和流终点不被绕过。
        if retry_policy_error and self.done and self.reason == "policy_error":
            self.done, self.reason = False, None
        # TEMP-EXPERIMENT: 正式新实验前删除；精确匹配本次已修复的摘要故障。
        if retry_policy_error and self.done and self.reason == "runtime_error":
            from env.runtime_compat import recover_case_digest_error

            if recover_case_digest_error(self.task, state["counters"]):
                self.done, self.reason = False, None
        # TEMP-EXPERIMENT: 用户授权修复后恢复这一个已审计的日期枚举故障。
        if retry_policy_error and self.done and self.reason == "tool_error":
            from env.runtime_compat import recover_calendar_error

            if recover_calendar_error(self.task, self.registry.hash, state["counters"]):
                self.done, self.reason = False, None

    # 从已验证的公开快照启动后续调查任务。
    def start_from_snapshot(self, state, task, *, verified_state_ref=None):
        if not task.source_checkpoint_hash:
            raise ValueError("task does not authorize warm start")
        # The worker supplies this only after validating the v3 manifest and blocks.
        if verified_state_ref is not None:
            if verified_state_ref != task.initial_environment_ref:
                raise ValueError("initial environment state hash mismatch")
        elif digest(state) != task.initial_environment_ref:
            from env.tools.server import worker_state_digest

            if worker_state_digest(state) != task.initial_environment_ref:
                raise ValueError("initial environment state hash mismatch")
        old = state["task"]
        if any(
            old[k] != getattr(task, k)
            for k in (
                "host",
                "platform",
                "interval_ns",
                "short_horizon_ns",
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
        self.reset(task)
        self.restore(state)
        return self.observe()

    # 释放数据适配器持有的资源。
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
        from apt_agent.memory.triggers import TriggerIndex

        index = TriggerIndex(records)
        matches = index.match(self.replay.batch, self.visible_until, self.node)
        return {"records": index.records, "matches": matches}

    def close(self):
        """释放本地数据连接；检查点由 Agent 在执行阶段保存。"""
        try:
            self._stop_prefetch()
        finally:
            try:
                writer = getattr(self, "checkpoint_writer", None)
                if writer is not None:
                    writer.close()
            finally:
                self.adapter.close()


# ── 本地或远程环境入口 ──
# 根据配置创建本地或隔离工具环境。
def create_environment(config, task):
    if config.get("worker_socket"):
        from env.tools.server import RemoteEnvironment

        return RemoteEnvironment(
            config["worker_socket"],
            task,
            expected_uid=config["worker_uid"],
            timeout_seconds=config.get("worker_timeout_seconds", 300),
        )

    env, _ = build_environment(config, task)
    return env


# ── 正式运行配置准备 ──
# 为公开命令准备数据、检测器和环境配置。
def prepare_agent_environment(settings, job, knowledge, tool_uid):
    partition = settings["partition"]
    if partition not in source_TRAIN:
        raise ValueError("this entry is for Agent-Train only")
    root = Path(settings["data_root"])
    artifacts, descriptors, templates = {}, {}, {}
    metadata = {**CORE, **CANDIDATE_METADATA}
    for method, template in settings["detectors"].items():
        path = (
            root
            / "result/detectors"
            / partition
            / method
            / f"seed-{settings['detector_seed']}"
            / settings["detector_run"]
            / "run.json"
        )
        body = json.loads(path.read_text())
        artifact = body["deployment"]["artifact"]
        if (
            artifact["partition"] != partition
            or artifact["seed"] != settings["detector_seed"]
            or artifact["template_id"] != template
        ):
            raise ValueError("detector identity differs from requested run")
        artifacts[template] = str(path)
        descriptors[template] = artifact["runtime_backend"]
        templates[template] = metadata[template]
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
    source = yaml.safe_load(Path(settings["detector_configuration"]).read_text())[
        "partitions"
    ][partition]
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
        resource_hashes={},
    )
    task.resource_hashes.update(
        detector_registry=digest(templates),
        tool_registry=default_registry(task.tool_limits).hash,
        knowledge_manifest_hash=digest(verify_artifact(knowledge)),
        execution_profile=digest({**execution, "backend_descriptors": descriptors}),
    )
    job.mkdir(parents=True, exist_ok=True)
    atomic_json(
        job / "detectors.json",
        {
            "schema_version": 1,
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
        "knowledge_artifact_dir": str(knowledge),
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
                "context_budget",
                "context_limits",
                "memory_lifecycle",
                "artifacts",
                "components",
            )
            if k in settings
        },
    }
    (job / "agent.yaml").write_text(
        yaml.safe_dump(agent, allow_unicode=True, sort_keys=False)
    )
    return task
