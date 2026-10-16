"""装配调查环境，推进时间并约束数据可见性。"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import base64
import copy
import json
import os
import time

import jsonschema

from env.schemas import (
    AGENT_WINDOW_NS,
    Edge,
    EvidenceCard,
    KnowledgeCard,
    ToolCall,
    ToolResult,
)
from env.tools import default_registry, public_validation_error
from preprocessing.datasets import Visibility
from storage import atomic_json, canonical, digest

# 从显式公开配置构造调查环境并验证冻结运行资源。


# 读取指定路径的 JSON 配置。
def read_json(path):
    return json.loads(Path(path).read_text())


# 校验公开配置并装配数据适配器、检测器和知识服务。
def build_environment(config, task=None):
    """Build the real environment from explicit public, partition-local config.

    A DSN is resolved from an environment variable and is never serialized into
    a task, trace or manifest. Complete upstream checkout/GT is not required.
    """
    from env.schemas import EpisodeTask
    from preprocessing.datasets import DatasetAdapter
    from detectors.service import FrozenDetectorRegistry
    from env.tool_server import verify_public_receipt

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
        expected = task.resource_hashes.get("tool_registry")
        if expected != env.registry.hash:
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
    from storage import digest
    from env.schemas import AGENT_WINDOW_NS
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
        expected = {
            (start, start + AGENT_WINDOW_NS)
            for start in range(task.start_ns, task.end_ns, AGENT_WINDOW_NS)
        }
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
        from storage import iter_visible_rows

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


# 管理事件游标、完整窗口释放和公共回放时钟。
class TimeGatedReplayEngine:
    def __init__(self, adapter, task, page_size=10000):
        if type(page_size) is not int or page_size <= 0:
            raise ValueError("database page size must be positive")
        self.adapter, self.task = adapter, task
        self.page_size = page_size
        self.window_start = task.start_ns
        self.window_end = task.start_ns
        self.visible = Visibility(task.start_ns)
        self.nodes, self.edges = set(), set()
        self.batch = []
        self.done = False
        self.sequence = 0

    # 加载并释放下一完整窗口，空窗口也推进时钟。
    def advance(self):
        if self.done:
            return None
        if self.window_end >= self.task.end_ns:
            self.done = True
            return None
        start, end = self.window_end, self.window_end + AGENT_WINDOW_NS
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
            "new_nodes": len(new_nodes),
            "new_edges": len(batch),
            "edge_type_counts": dict(Counter(e.relation for e in batch)),
            "node_type_counts": dict(types),
        }

    # 保存回放位置与已释放窗口状态。
    def snapshot(self):
        return {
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
            or end != self.task.start_ns + sequence * AGENT_WINDOW_NS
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


# 协调事件回放、检测器、证据检索和调查预算。
class APTStreamEnv:
    def __init__(
        self, adapter, detectors, profiles=None, registry=None, knowledge_service=None
    ):
        self.knowledge_service = knowledge_service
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

    # 绑定新任务并初始化回放、证据与预算状态。
    def reset(self, task):
        if (
            task.partition != self.adapter.partition
            or task.partition != self.detectors.partition
        ):
            raise ValueError("partition mismatch")
        if task.split_role == "agent_test":
            from env.tool_server import verify_public_receipt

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
        self.last_background_decision = 0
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

    # 构造当前允许向策略公开的环境观测。
    def observe(self):
        return {
            "catalog": self.detectors.catalog(),
            "schema": {
                "node_types": ["subject", "file", "netflow"],
                "relations": list(getattr(self.adapter, "relations", ())),
                "os": [self.task.platform] if self.task.platform else [],
            },
            "knowledge_manifest_hash": self.task.resource_hashes.get(
                "knowledge_manifest_hash"
            ),
            "tool_limits": self.task.tool_limits,
            "short_horizon_ns": self.task.short_horizon_ns,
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
            "background_due": bool(self.detectors.catalog())
            # 观测描述下一次决策；invocation 随后才增加计数。
            and self.decisions + 1 - self.last_background_decision
            >= self.task.background_interval_decisions,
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

    # 检查是否达到调查终止条件或资源上限。
    def _end_limits(self):
        if self.invalid_streak >= self.task.budgets.max_consecutive_invalid:
            self.stop("protocol_invalid_limit")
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
            raise ValueError("invalid cursor") from None
        if (
            data.get("identity") != identity
            or not isinstance(data.get("offset"), int)
            or data["offset"] < 0
        ):
            raise ValueError("cursor scope mismatch")
        return data["offset"]

    # 在执行前校验工具参数、时间范围和可见性。
    def validate(self, call):
        self.registry.validate(call)
        if (
            self.detectors.catalog()
            and self.decisions - self.last_background_decision
            >= self.task.background_interval_decisions
            and call.tool_name not in ("sample_background", "fetch_case_digest")
        ):
            raise ValueError("reserved background monitoring slot is due")
        a = call.arguments
        now = self.replay.visible.event_ns
        if "basis_refs" in a and a["basis_refs"] != call.basis_refs:
            raise ValueError("argument basis differs from action basis")
        # 校验显式目标引用是否属于当前可见调查上下文。
        if "target_refs" in a:
            targets = set(a["target_refs"])
            if not targets or len(targets) != len(a["target_refs"]):
                raise ValueError("target refs must be unique and nonempty")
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
                raise ValueError("target refs differ from tool target")
            elif id_list_field and targets != set(a[id_list_field]):
                raise ValueError("target refs differ from retrieval IDs")
            elif (
                identity_field is None
                and id_list_field is None
                and not targets <= self.observed_nodes
            ):
                raise ValueError("target node not observed")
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
                raise ValueError("observable not supported by partition schema")
        tr = a.get("time_range")
        if tr and (
            tr["start"] >= tr["end"]
            or tr["end"] > now
            or tr["start"] < self.task.start_ns
        ):
            raise ValueError("invalid visible time range")
        for key in ("seed_uuid", "node_uuid"):
            if key in a and a[key] not in self.observed_nodes:
                raise ValueError("seed not observed")
        if (
            call.tool_name == "query_detector"
            and a["target_scope"] != self.task.partition
        ):
            raise ValueError("cross-partition scope")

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
        changes_window = name == "advance_time" and not forced_error
        replay_before = self.replay.snapshot() if changes_window else None
        detectors_before = self.detectors.snapshot() if changes_window else None
        timings_before = copy.deepcopy(self.detector_window_timings)
        clocks_before = (
            self.window_started_monotonic,
            self.previous_window_finished_monotonic,
        )
        page_keys_before = copy.deepcopy(self.page_keys)
        manifest_before = copy.deepcopy(self.manifest)
        done_before = self.done
        reason_before = self.reason
        try:
            if forced_error:
                raise ValueError(forced_error)
            self.validate(call)
            payload, page, new_evidence, new_anomalies = self._execute(call, call_id)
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
            if name == "sample_background":
                self.last_background_decision = self.decisions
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
            if changes_window:
                self.replay.restore(replay_before)
                self.detectors.restore(detectors_before)
            self.detector_window_timings = timings_before
            self.window_started_monotonic, self.previous_window_finished_monotonic = (
                clocks_before
            )
            self.page_keys = page_keys_before
            self.manifest = manifest_before
            self.done = done_before
            self.reason = reason_before
            if isinstance(exc, OverflowError):
                status, error = "budget_exceeded", "budget_exceeded"
            elif isinstance(exc, FileNotFoundError):
                status, error = "not_ready", "not_ready"
            elif name == "advance_time" and not forced_error:
                status, error = "tool_error", "window processing failed"
            elif isinstance(exc, (ValueError, KeyError, jsonschema.ValidationError)):
                status, error = "invalid", public_validation_error(exc)
            else:
                status, error = "tool_error", "tool execution failed"
            result = ToolResult(
                call_id=call_id,
                tool_name=name,
                tool_version="2",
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

    # 分派具体工具逻辑并组织证据或知识返回值。
    def _execute(self, call, call_id):
        a = call.arguments
        name = call.tool_name
        visible = self.replay.visible
        page = {"cursor": None, "truncated": False}
        if name == "advance_time":
            self._advance_window()
            if self.manifest is None:
                self.stop("stream_exhausted")
            return (
                {
                    "window": self.manifest,
                    "detector_processing": (
                        self.detector_window_timings[-1].get("processing", {})
                        if self.manifest
                        else {}
                    ),
                },
                page,
                [],
                [],
            )
        if name == "describe_detector":
            return (
                {
                    "capability": next(
                        t
                        for t in self.detectors.capabilities()
                        if t["template_id"] == a["template_id"]
                    )
                },
                page,
                [],
                [],
            )
        # 知识请求通过独立服务返回，保持知识与原始证据分离。
        if self.registry.specs[name].category == "knowledge":
            if self.knowledge_service is None:
                raise FileNotFoundError("frozen knowledge service unavailable")
            if (
                name == "search_attack_knowledge"
                and not set(a.get("evidence_refs", [])) <= self.evidence.keys()
            ):
                raise ValueError("unknown knowledge evidence basis")
            response = self.knowledge_service.execute(name, a, call_id)
            return (
                {
                    "knowledge_cards": response["knowledge_cards"],
                    "relations": response.get("relations", []),
                    "relations_truncated": response.get("relations_truncated", False),
                },
                response["page"],
                [],
                [],
            )
        if name == "fetch_knowledge":
            return (
                {
                    "knowledge_cards": [
                        self.knowledge[k].model_dump() for k in a["knowledge_ids"]
                    ]
                },
                page,
                [],
                [],
            )
        # 仅获取已存在且允许引用的调查卡片。
        if name.startswith("fetch_"):
            if name == "fetch_evidence":
                cards = [self.evidence[x] for x in a["evidence_ids"]]
            elif name == "fetch_anomalies":
                cards = [self.anomalies[x] for x in a["anomaly_ids"]]
            else:
                if self.memory_reader is None:
                    raise ValueError("memory reader unavailable")
                return {"case": self.memory_reader(a["case_id"])}, page, [], []
            return (
                {
                    "cards": [c.model_dump() for c in cards],
                    "node_uuids": sorted({n for c in cards for n in c.node_uuids}),
                    "edge_ids": sorted({e for c in cards for e in c.edge_ids}),
                },
                page,
                [],
                [],
            )
        # 从后台已释放评分生成异常线索，查询不触发模型运行。
        if name in ("query_detector", "scan_statistical_anomalies"):
            if name == "scan_statistical_anomalies":
                if a["profile_id"] != "statistical_profile":
                    raise ValueError("unknown profile")
                a = {**a, "detector_id": "statistical_profile"}
            tr = a["time_range"]
            offset = self._cursor(a)
            cards = self.detectors.query(
                a["detector_id"],
                tr["start"],
                tr["end"],
                visible,
                self.replay.edges,
                call_id,
                self.anomalies,
            )
            if a.get("entity_types"):
                cards = [
                    c
                    for c in cards
                    if any(
                        self.adapter.node(n, visible).node_type in a["entity_types"]
                        for n in c.node_uuids
                    )
                ]
            if a.get("target_refs"):
                cards = [c for c in cards if set(c.node_uuids) & set(a["target_refs"])]
            selected = cards[offset : offset + a["top_k"]]
            if offset + len(selected) < len(cards):
                page = {
                    "cursor": self._cursor(a, offset + len(selected)),
                    "truncated": True,
                }
            selected = [self.anomalies.get(c.anomaly_id, c) for c in selected]
            processing = (
                self.detector_window_timings[-1]
                .get("processing", {})
                .get(a["detector_id"], {})
            )
            return (
                {
                    "anomalies": [c.model_dump() for c in selected],
                    "processing": processing,
                },
                page,
                [],
                selected,
            )
        # 按工具类型分派统计比较、节点搜索和原始事件查询。
        if name == "compare_baseline":
            if a["reference_scope"] != self.task.partition:
                raise ValueError("cross-partition baseline")
            from detectors.inference import compare_reference

            node = self.adapter.node(a["node_uuid"], visible)
            interval = self.profiles.get("interval_ns", self.task.interval_ns)
            end = a.get("time_range", {}).get("end", visible.event_ns)
            start = a.get("time_range", {}).get(
                "start", max(self.task.start_ns, end - interval)
            )
            limit = a.get("limit", self.task.tool_limits[name]["limit"])
            found = self.adapter.query(
                visible,
                start,
                end,
                {node.node_uuid},
                direction="forward",
                limit=limit + 1,
            )
            rows = found[:limit]
            truncated = len(found) > limit
            if truncated:
                page = {"cursor": None, "truncated": True}
            coverage = {
                "start_ns": start,
                "end_ns": end,
                "direction": "outgoing",
                "current_sampling": "trailing interval visible prefix",
                "reference_sampling": "fixed interval active entity windows",
                "returned_edges": len(rows),
                "edge_limit": limit,
                "truncated": truncated,
                "partial_window": end - start < interval,
            }
            payload = {
                **compare_reference(rows, self.profiles, a["feature_set"], coverage),
                "node_uuids": sorted({node.node_uuid} | {e.dst_uuid for e in rows}),
                "edge_ids": [e.edge_id for e in rows],
                "edges": [e.model_dump() for e in rows],
            }
        elif name == "search_observed_entities":
            tr = a["time_range"]
            nodes = []
            for uuid in sorted(set(a.get("target_refs", self.observed_nodes))):
                node = self.adapter.node(uuid, visible)
                if str(node.attributes.get(a["attribute_name"])) == a[
                    "attribute_value"
                ] and self.adapter.query(
                    visible, tr["start"], tr["end"], {uuid}, limit=1
                ):
                    nodes.append(node)
            offset = self._cursor(a)
            more = offset + a["limit"] < len(nodes)
            nodes = nodes[offset : offset + a["limit"]]
            if more:
                page = {
                    "cursor": self._cursor(a, offset + len(nodes)),
                    "truncated": True,
                }
            rows = []
            payload = {
                "nodes": [n.model_dump() for n in nodes],
                "node_uuids": [n.node_uuid for n in nodes],
                "edge_ids": [],
            }
        else:
            tr = a["time_range"]
            offset = self._cursor(a)
            limit = a.get(
                "edge_limit",
                a.get(
                    "limit",
                    a.get("sample_size", self.task.tool_limits[name].get("limit")),
                ),
            )
            seed = a.get("seed_uuid", a.get("node_uuid"))
            # Keyset pagination, bounded database reads even on very large graphs.
            after = None
            if offset:
                if not isinstance(offset, int):
                    raise ValueError("invalid cursor")
                # Cursor stores bounded page index; reconstruct from prior page cache.
                key = (
                    name,
                    digest({k: v for k, v in a.items() if k != "cursor"}),
                    self.replay.sequence,
                    offset,
                )
                if not hasattr(self, "page_keys") or key not in self.page_keys:
                    raise ValueError("unknown cursor")
                after = self.page_keys[key]
            rows = self.adapter.query(
                visible,
                tr["start"],
                tr["end"],
                {seed} if seed else None,
                a.get("direction", "both"),
                a.get("relation_types", ()),
                after,
                limit + 1,
            )
            more = len(rows) > limit
            rows = rows[:limit]
            scanned_rows = rows
            if name == "sample_background" and a.get("node_types"):
                rows = [
                    e
                    for e in rows
                    if any(
                        self.adapter.node(n, visible).node_type in a["node_types"]
                        for n in (e.src_uuid, e.dst_uuid)
                    )
                ]
            nodes = sorted(
                {n for e in rows for n in (e.src_uuid, e.dst_uuid)}
                | ({seed} if seed else set())
            )
            if name == "trace_provenance" and len(nodes) > a["node_limit"]:
                kept = []
                seen = {seed}
                for e in rows:
                    if len(seen | {e.src_uuid, e.dst_uuid}) > a["node_limit"]:
                        more = True
                        break
                    kept.append(e)
                    seen |= {e.src_uuid, e.dst_uuid}
                rows = kept
                nodes = sorted(seen)
            # Filtered background pages may be empty while later pages match.
            # Move past scanned rows, not only matches; provenance node limits
            # must instead resume after the last edge actually returned.
            cursor_rows = scanned_rows if name == "sample_background" else rows
            if more:
                page = {"cursor": None, "truncated": True}
            if more and cursor_rows:
                next_offset = offset + len(cursor_rows)
                if not hasattr(self, "page_keys"):
                    self.page_keys = {}
                key = (
                    name,
                    digest({k: v for k, v in a.items() if k != "cursor"}),
                    self.replay.sequence,
                    next_offset,
                )
                self.page_keys[key] = (
                    cursor_rows[-1].event_ns,
                    cursor_rows[-1].edge_id,
                )
                page = {"cursor": self._cursor(a, next_offset), "truncated": True}
            payload = {
                "nodes": [self.adapter.node(n, visible).model_dump() for n in nodes],
                "edges": [e.model_dump() for e in rows],
                "node_uuids": nodes,
                "edge_ids": [e.edge_id for e in rows],
            }
        event_times = [e.event_ns for e in rows]
        body = {
            "visible_until_exclusive": visible.event_ns,
            "tool": name,
            "args": {k: v for k, v in a.items() if k != "cursor"},
            "payload": payload,
            "page": {"truncated": page["truncated"]},
        }
        card_id = "EV-" + digest(body)[7:27]
        card = self.evidence.get(card_id) or EvidenceCard(
            evidence_id=card_id,
            query_id="QRY-" + digest(body)[7:27],
            produced_by_call_id=call_id,
            basis_refs=call.basis_refs,
            event_time_min=min(event_times, default=None),
            event_time_max=max(event_times, default=None),
            visible_until_exclusive=visible.event_ns,
            source=name,
            node_uuids=payload["node_uuids"],
            edge_ids=payload["edge_ids"],
            observation=payload,
            raw_refs=payload["node_uuids"] + payload["edge_ids"],
            coverage=page,
            data_quality="truncated" if page["truncated"] else "complete",
        )
        return {"evidence": [card.model_dump()]}, page, [card], []

    # 导出任务、回放、检测器和证据状态。
    def snapshot(self):
        return {
            "released_unique_nodes": len(self.replay.nodes),
            "released_unique_edges": len(self.replay.edges),
            "last_result": self.last_result.model_dump() if self.last_result else None,
            "page_keys": [[list(k), list(v)] for k, v in self.page_keys.items()],
            "task": self.task.model_dump(),
            "replay": self.replay.snapshot(),
            "detector_runtime": self.detectors.snapshot(),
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

    # 校验资源身份并恢复完整环境快照。
    def restore(self, state, retry_policy_error=False):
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

    # 从已验证的公开快照启动后续调查任务。
    def start_from_snapshot(self, state, task):
        if not task.source_checkpoint_hash:
            raise ValueError("task does not authorize warm start")
        if digest(state) != task.initial_environment_ref:
            raise ValueError("initial environment state hash mismatch")
        old = state["task"]
        if any(
            old[k] != getattr(task, k)
            for k in (
                "host",
                "platform",
                "interval_ns",
                "short_horizon_ns",
                "background_interval_decisions",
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
    def close(self):
        result = self.snapshot()
        self.adapter.close()
        return result


def create_environment(config, task):
    if config.get("worker_socket"):
        from env.tool_server import RemoteEnvironment

        return RemoteEnvironment(
            config["worker_socket"],
            task,
            expected_uid=config["worker_uid"],
            timeout_seconds=config.get("worker_timeout_seconds", 300),
        )

    env, _ = build_environment(config, task)
    return env
