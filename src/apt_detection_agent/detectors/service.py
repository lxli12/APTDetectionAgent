"""按时间推进已部署检测器，发布当前可见评分。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from importlib import import_module
import json
import math
from pathlib import Path
import re
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict
import torch

from apt_detection_agent.agent.memory.records import AnomalyCard
from apt_detection_agent.detectors.artifacts import iter_visible_rows, detector_resource_paths
from apt_detection_agent.detectors.inference import score_is_anomalous
from apt_detection_agent.detectors.interface import Detector
from apt_detection_agent.environment.windows import verify_timing_evidence
from apt_detection_agent.utils.configuration import TEST_PARTITIONS, TRAIN_PARTITIONS, WINDOW_NS, ResumeStateMismatch
from apt_detection_agent.utils.runtime import measured, validate_profile, release_gpu_cache
from apt_detection_agent.utils.storage import digest


class PublicMetadata(BaseModel):
    """限制公开方法能力字段，排除标签与私有评估信息。"""

    model_config = ConfigDict(extra="forbid")
    granularity: Literal["edge", "node", "local_subgraph", "entity_window"]
    anomaly_view: str
    feature_view: str
    description: str = ""
    supported_partitions: list[str]


class FrozenDetectorRegistry:
    """按固定并行计划推进全部冻结检测器，Agent 查询只读取已发布评分。"""

    def __init__(
        self,
        partition,
        artifacts,
        templates,
        *,
        runtime_descriptors=None,
        profile="warm_cached",
        hardware_profile=None,
        concurrency_profile=None,
        timing_evidence=None,
        backends=None,
        measurement_mode=False,
        direct_inference=False,
        cache_root=None,
        registry_path=None,
    ):
        """装配方法能力、冻结产物和推理后端，核对运行身份及计时资格。"""
        if profile not in {"warm_cached", "cold_integrated"}:
            raise ValueError("explicit detector execution profile required")
        self.cache_root = Path(cache_root).resolve() if cache_root else None
        self.partition = partition
        self.templates = dict(templates)
        self.artifacts = deepcopy(artifacts)
        self.hash = digest(self.templates)
        self.profile = profile
        self.hardware_profile = deepcopy(hardware_profile or {"fixture": True})
        self.concurrency_profile = deepcopy(concurrency_profile or {"workers": max(1, len(artifacts)), "order": sorted(artifacts)})
        validate_profile(self.hardware_profile, self.concurrency_profile)
        if set(self.concurrency_profile["order"]) != set(artifacts):
            raise ValueError("fixed concurrency must include every deployed detector")
        self.backends = dict(backends or {})
        self.runtime_descriptors = runtime_descriptors or {k: a.get("runtime_backend") for k, a in artifacts.items()}
        self.resource_paths = {
            "registry": str(registry_path) if registry_path is not None else None,
            "deployments": {key: str(artifact["deployment_manifest"]) for key, artifact in artifacts.items() if artifact.get("deployment_manifest")},
            "detectors": {key: detector_resource_paths(descriptor) for key, descriptor in self.runtime_descriptors.items() if descriptor is not None},
        }
        self.execution_settings = {"hardware": self.hardware_profile, "concurrency": self.concurrency_profile}
        self.measurement_mode = measurement_mode
        self.direct_inference = direct_inference
        if direct_inference:
            if profile != "cold_integrated" or measurement_mode:
                raise ValueError("direct inference requires a native backend")
        self.artifact_hashes = {key: digest(value) for key, value in artifacts.items()}
        for key, artifact in self.artifacts.items():
            if key not in self.templates or artifact["partition"] != partition:
                raise ValueError("artifact scope mismatch")
            if artifact.get("artifact_kind") == "runtime_resources":
                if profile != "cold_integrated" and self.cache_root is None:
                    raise ValueError("runtime-only resources require window inference")
        if (
            any(a.get("production_data") is True for a in artifacts.values())
            and not measurement_mode
            and not direct_inference
            and self.cache_root is None
        ):
            verify_timing_evidence(
                timing_evidence, partition, self.artifact_hashes, self.hardware_profile, self.concurrency_profile, require_production=True
            )
        if measurement_mode and profile != "cold_integrated":
            raise ValueError("measurement must execute cold inference")
        if profile == "cold_integrated" and set(self.backends) != set(artifacts):
            raise ValueError("cold-integrated requires every frozen native backend")
        for key, backend in self.backends.items():
            if self.artifacts[key].get("production_data") is True and backend.resource_paths != self.resource_paths["detectors"][key]:
                raise ValueError("backend resource paths differ from frozen deployment")
        self.reset()

    def reset(self):
        """清空已发布窗口并恢复各后端初始状态。"""
        self.end = None
        self.failed = False
        self._query_boundary, self._query_candidates = None, {}
        self.windows = []
        self.rows = {k: [] for k in self.artifacts}
        for stream in getattr(self, "_score_streams", {}).values():
            stream.close()
        self._score_streams = {}
        self._score_pending = {}
        for backend in self.backends.values():
            backend.reset()

    def snapshot(self):
        """保存已提交窗口和后端状态，拒绝记录失败的半完成窗口。"""
        if self.failed:
            raise RuntimeError("cannot checkpoint an uncommitted detector window")
        return {
            "resource_paths": self.resource_paths,
            "execution_settings": self.execution_settings,
            "end": self.end,
            "backends": {key: value.snapshot() for key, value in self.backends.items()},
        }

    def restore(self, state):
        """按资源路径和执行原值恢复，旧快照沿用冻结配置而不比较旧哈希。"""
        if "resource_paths" in state and state["resource_paths"] != self.resource_paths:
            raise ResumeStateMismatch("detector checkpoint resource paths differ")
        if "execution_settings" in state and state["execution_settings"] != self.execution_settings:
            raise ResumeStateMismatch("detector checkpoint execution settings differ")
        self.reset()
        self.end = state["end"]
        for key, backend in self.backends.items():
            backend.restore(state["backends"][key])

    def capabilities(self):
        """返回 Agent 可见的方法能力与部署就绪状态。"""
        allowed = {
            "description",
            "granularity",
            "anomaly_view",
            "supported_os",
            "supported_node_types",
            "supported_relation_types",
            "cost_class",
            "feature_view",
        }
        return [
            {"detector_id": key, "template_id": key, **{k: v for k, v in meta.items() if k in allowed}, "ready": key in self.artifacts}
            for key, meta in self.templates.items()
        ]

    def advance_window(self, start_ns, end_ns, edges):
        """并行完成当前窗口的全部方法推理，验证结果后统一发布。"""
        if end_ns - start_ns != WINDOW_NS or start_ns % WINDOW_NS or self.end is not None and start_ns < self.end:
            raise ValueError("detector requires ordered complete UTC 900s windows")
        if self.failed:
            raise RuntimeError("restore or reset detector state after a failed window")
        edges = tuple(edges)
        if any(not start_ns <= edge.event_ns < end_ns for edge in edges):
            raise ValueError("detector input contains an event outside this window")

        self.failed = True
        began = time.perf_counter_ns()
        ids = self.concurrency_profile["order"]
        if self.profile == "cold_integrated":
            with ThreadPoolExecutor(max_workers=self.concurrency_profile["workers"]) as pool:
                results = list(pool.map(lambda key: measure_window(self.backends[key], key, start_ns, end_ns, edges), ids))
        else:
            results = [(self._window_scores(key, start_ns, end_ns), {"detector_id": key, "edge_count": len(edges)}) for key in ids]
        inputs = [e.edge_id for e in edges]
        input_ref = digest(inputs)
        published = {}
        for key, (rows, _) in zip(ids, results):
            compact = []
            for original in rows:
                row = dict(original)
                event = row.get("score_event_time", row["event_ns"])
                if not start_ns <= event < end_ns or row.get("event_time_max", event) >= end_ns or not math.isfinite(row["score"]):
                    raise ValueError("detector output violates current window")
                row.pop("required_edge_ids", None)
                row.update(required_input_ref=input_ref, available_ns=end_ns)
                compact.append(row)
            published[key] = compact
        self.rows = published
        self.end = end_ns
        self.failed = False
        telemetry = {
            "profile": self.profile,
            "warm_cached": self.profile == "warm_cached",
            "window_start_ns": start_ns,
            "window_end_ns": end_ns,
            "hardware_profile": self.hardware_profile,
            "concurrency_profile": self.concurrency_profile,
            "all_detectors_ms": (time.perf_counter_ns() - began) / 1e6,
            "detectors": [item for _, item in results],
            "processing": {
                key: {
                    "execution": "completed",
                    "input_state": "complete",
                    "pending_events": 0,
                    "new_score_rows": len(self.rows[key]),
                    **({"input_coverage": info["input_coverage"]} if "input_coverage" in info else {}),
                }
                for key, (_, info) in zip(ids, results)
            },
        }
        self.windows = [telemetry]
        release_gpu_cache(torch)
        return telemetry

    def entity_scores(self, detector_id, start, end, visible, node_uuids):
        """读取指定实体的已发布评分，保留正常分数与真实评分粒度。"""
        rows = (
            self.score_store.rows(detector_id, start, end, visible.event_ns, node_uuids)
            if getattr(self, "score_store", None)
            else self.rows[detector_id]
        )
        artifact = self.artifacts[detector_id]
        result = []
        wanted = set(node_uuids)
        for row in rows:
            event = row.get("score_event_time", row["event_ns"])
            if start <= event < end and row["available_ns"] <= visible.event_ns and wanted.intersection(row["node_uuids"]):
                threshold = row.get("threshold", artifact["threshold"])
                if isinstance(threshold, dict):
                    threshold = threshold[row["node_type"]]
                result.append(
                    {
                        "detector_id": detector_id,
                        "granularity": self.templates[detector_id]["granularity"],
                        "event_ns": event,
                        "event_time_min": row.get("event_time_min", event),
                        "event_time_max": row.get("event_time_max", event),
                        "node_uuids": sorted(wanted.intersection(row["node_uuids"])),
                        "scored_node_count": len(row["node_uuids"]),
                        "score": row["score"],
                        "threshold": threshold,
                        "is_anomalous": score_is_anomalous(row, artifact["threshold"]),
                    }
                )
        return sorted(result, key=lambda row: (-row["score"], row["event_ns"]))

    def query(
        self, detector_id, start, end, visible, call_id, *, limit=None, include_total=False, offset=0, entity_types=None, node_type=None
    ):
        """从已发布评分中筛选时间范围和异常结果，再按分数生成告警卡。"""
        if self.measurement_mode:
            raise PermissionError("measurement worker cannot serve Agent queries")
        boundary = visible.event_ns
        if self.end is None or boundary > self.end or start >= end or end > boundary:
            raise ValueError("query outside completed detector prefix")
        if detector_id not in self.artifacts:
            raise FileNotFoundError("detector not deployed")
        meta = self.templates[detector_id]
        artifact = self.artifacts[detector_id]
        cache_key = (detector_id, start, end, boundary, tuple(entity_types or ()))
        if getattr(self, "_query_boundary", None) != self.end:
            self._query_boundary, self._query_candidates = self.end, {}
        if cache_key not in self._query_candidates:
            whole = self._query_candidates.get((detector_id, start, end, boundary, ()))
            if entity_types and whole is not None:
                self._query_candidates[cache_key] = [
                    item for item in whole if any(node_type(n) in entity_types for n in item[2]["node_uuids"])
                ]
            else:
                rows = (
                    self.score_store.rows(detector_id, start, end, boundary)
                    if getattr(self, "score_store", None) is not None
                    else self.rows[detector_id]
                )
                self._query_candidates[cache_key] = self._rank_candidates(detector_id, rows, start, end, boundary, entity_types, node_type)
        candidates = self._query_candidates[cache_key]
        with measured("detector.query_rank_materialize"):
            ranked = candidates[offset : offset + limit] if limit is not None else candidates[offset:]
            cards = []
            for _, anomaly_id, row in ranked:
                event = row.get("score_event_time", row["event_ns"])
                actual_max = row.get("event_time_max", event)
                cards.append(
                    AnomalyCard(
                        record_id=anomaly_id,
                        produced_by_call_id=call_id,
                        detector_id=detector_id,
                        template_id=detector_id,
                        granularity=meta["granularity"],
                        anomaly_view=meta["anomaly_view"],
                        event_time_min=row.get("event_time_min", event),
                        event_time_max=actual_max,
                        visible_until_exclusive=boundary,
                        raw_score=row["score"],
                        calibrated_percentile=row["percentile"],
                        threshold=(
                            row["threshold"]
                            if "threshold" in row
                            else (
                                artifact["threshold"][row["node_type"]]
                                if isinstance(artifact["threshold"], dict)
                                else artifact["threshold"]
                            )
                        ),
                        node_uuids=row["node_uuids"],
                        edge_ids=row["edge_ids"],
                        raw_refs=row["node_uuids"] + row["edge_ids"],
                        observation=row.get("observation", "Observed deviation from the environment's normal reference."),
                        artifact_hash=self.artifact_hashes[detector_id],
                    )
                )
        return (cards, len(candidates)) if include_total else cards

    def prepare_discovery(self, start, end, history_start):
        """为独立窗口视图建立整窗索引，汇总首条定位及跨检测器重合实体。"""
        self._query_boundary = end
        self._query_candidates = {}
        overview = {}
        node_hits = {}
        for key, rows in self.rows.items():
            if history_start is not None:
                rows = (row for row in rows if row.get("event_time_min", row["event_ns"]) >= history_start)
            ranked = self._rank_candidates(key, rows, start, end, end)
            self._query_candidates[key, start, end, end, ()] = ranked
            entry = {"anomaly_count": len(ranked)}
            if ranked:
                _, record_id, row = ranked[0]
                entry["first_candidate"] = {"record_id": record_id, "score": row["score"], "first_node_uuid": next(iter(row["node_uuids"]), None)}
                for _, _, item in ranked:
                    for node in item["node_uuids"]:
                        node_hits.setdefault(node, set()).add(key)
            overview[key] = entry
        overlaps = [
            {"node_uuid": node, "detectors": sorted(detectors)}
            for node, detectors in node_hits.items()
            if len(detectors) >= 2
        ]
        overlaps.sort(key=lambda item: (-len(item["detectors"]), item["node_uuid"]))
        overview["cross_detector_overlaps"] = overlaps
        return overview

    def _rank_candidates(self, detector_id, rows, start, end, boundary, entity_types=None, node_type=None):
        """沿用检测器原生异常标志、可见时间和分数排序生成候选。"""
        candidates = []
        for row in rows:
            event = row.get("score_event_time", row["event_ns"])
            if not start <= event < end or row["available_ns"] > boundary:
                continue
            if not score_is_anomalous(row, self.artifacts[detector_id]["threshold"]):
                continue
            if entity_types and not any(node_type(n) in entity_types for n in row["node_uuids"]):
                continue
            anomaly_id = "ANOM-" + digest({"detector": detector_id, "artifact": self.artifact_hashes[detector_id], "row": row})[7:27]
            candidates.append((-row["score"], anomaly_id, row))
        return sorted(candidates, key=lambda x: x[:2])

    def _window_scores(self, key, start, end):
        """顺序消费评分流，跨窗口保留游标，不重新扫描历史分片。"""
        if key not in self._score_streams:
            stream = iter_visible_rows(self.artifacts[key], 2**63 - 1)
            self._score_streams[key] = stream
            self._score_pending[key] = next(stream, None)
        stream = self._score_streams[key]
        row = self._score_pending[key]
        result = []
        while row is not None and row["available_ns"] <= end:
            if start <= row.get("score_event_time", row["event_ns"]) < end:
                result.append(row)
            row = next(stream, None)
        self._score_pending[key] = row
        return result


def load_public_registry(path, expected_hash):
    """读取并验证冻结的公开方法注册表与实验分区。"""

    body = json.loads(Path(path).read_text())
    templates = body["templates"]
    if not isinstance(templates, dict) or not templates:
        raise ValueError("nonempty frozen registry required")

    for key, value in templates.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]+", key):
            raise ValueError("invalid public template identity")
        metadata = PublicMetadata.model_validate(value)
        if not metadata.supported_partitions or not set(metadata.supported_partitions) <= set(TRAIN_PARTITIONS) | set(TEST_PARTITIONS):
            raise ValueError("invalid public partitions")
    if digest(templates) != body["registry_hash"] or body["registry_hash"] != expected_hash:
        raise ValueError("public admission registry differs from frozen task")
    return templates


def load_backends(descriptors, dataset, *, gpu=None):
    """装载冻结后端，执行设备覆盖不改产物及恢复身份。"""

    worker_type = import_module("apt_detection_agent.detectors.native").DetectorWorker
    result = {}
    try:
        for detector_id, descriptor in descriptors.items():
            backend = worker_type(descriptor, dataset, device=f"cuda:{gpu}") if gpu is not None else worker_type(descriptor, dataset)
            result[detector_id] = backend
    except BaseException:
        for backend in result.values():
            backend.close()
        raise
    return result


def measure_window(backend: Detector, detector_id: str, start: int, end: int, edges):
    """执行一个冻结后端窗口并附加方法身份和耗时。"""
    result = backend.advance_window(start, end, edges)
    return result.rows, {"detector_id": detector_id, **result.metrics}
