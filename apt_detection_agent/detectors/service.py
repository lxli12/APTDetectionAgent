"""按时间推进已部署检测器，发布当前可见评分。"""

from __future__ import annotations
from apt_detection_agent.utils.configuration import SEED
from apt_detection_agent.detectors.artifacts import verify_prepared_artifact
from apt_detection_agent.detectors.models.ocr_subgraphs import score_window_subgraphs
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from itertools import groupby
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import Literal
import heapq
import json
import math
import re
import time
from gensim.models import FastText
from pydantic import BaseModel, ConfigDict
import torch
from apt_detection_agent.detectors.artifacts import iter_visible_rows, load_deployment
from apt_detection_agent.detectors.inference import (
    score_is_anomalous,
    load_reconstruction_model,
    reconstruction_rows,
    reconstruction_scores,
)
from apt_detection_agent.detectors.native import FrozenNativeBackend
from apt_detection_agent.detectors.interface import Detector, BatchedDetector
from apt_detection_agent.agent.memory.records import AnomalyCard
from apt_detection_agent.preprocessing.graphs import NativeGraphBuffer
from apt_detection_agent.environment.windows import Visibility
from apt_detection_agent.preprocessing.dataset import (
    source_TEST as TEST,
    source_TRAIN,
    source_TRAIN as TRAIN,
)
from apt_detection_agent.detectors.features.ocr_apt import ocr_features
from apt_detection_agent.detectors.features.nodlink import nodlink_features
from apt_detection_agent.environment.windows import verify_timing_evidence
from apt_detection_agent.utils.configuration import WINDOW_NS
from apt_detection_agent.utils.runtime import (
    gpu_memory_usage,
    release_gpu_cache,
    measured,
    profile_identity,
)
from apt_detection_agent.utils.storage import digest, file_hash

# features）。


# 基于已释放原始事件执行冻结核心模型的因果流式推理。


# ── 原生节点映射 ──
# 将可见节点 UUID 解析为核心模型所需的原始索引与属性。


# ── Velox 与 ORTHRUS 流式后端 ──
# 管理冻结核心模型、原生图状态及流式推理阶段。


# 统一推进冻结检测器时钟并提供可见窗口内的异常查询。

# 声明内置核心检测器的公开粒度、异常视角与上游配置。


# ── 检测器注册与窗口调用 ──
# 管理检测器产物、执行配置与已释放评分。
class FrozenDetectorRegistry:
    """Background frozen detector clock; Agent queries never execute a model."""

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
        qualification_mode=False,
        training_diagnostic=False,
    ):

        if profile not in {"warm_cached", "cold_integrated"}:
            raise ValueError("explicit detector execution profile required")
        self.partition = partition
        self.templates = dict(templates)
        self.artifacts = deepcopy(artifacts)
        self.hash = digest(self.templates)
        self.profile = profile
        self.hardware_profile = deepcopy(hardware_profile or {"fixture": True})
        self.concurrency_profile = deepcopy(
            concurrency_profile
            or {"workers": max(1, len(artifacts)), "order": sorted(artifacts)}
        )
        self.profile_hash = profile_identity(
            self.hardware_profile, self.concurrency_profile
        )
        if set(self.concurrency_profile["order"]) != set(artifacts):
            raise ValueError("fixed concurrency must include every deployed detector")
        self.backends = dict(backends or {})
        self.runtime_descriptors = runtime_descriptors or {
            k: a.get("runtime_backend") for k, a in artifacts.items()
        }
        self.qualification_mode = qualification_mode
        self.training_diagnostic = training_diagnostic
        if training_diagnostic:

            if (
                partition not in source_TRAIN
                or profile != "cold_integrated"
                or qualification_mode
            ):
                raise ValueError(
                    "training diagnostic requires an Agent-Train native backend"
                )
        self.artifact_hashes = {key: digest(value) for key, value in artifacts.items()}
        for key, artifact in self.artifacts.items():
            if key not in self.templates or artifact["partition"] != partition:
                raise ValueError("artifact scope mismatch")
            if artifact.get("artifact_kind") == "runtime_resources":
                if profile != "cold_integrated":
                    raise ValueError("runtime-only resources require window inference")
                verify_prepared_artifact(artifact)
            elif artifact["score_hash"] != digest(
                artifact.get("rows", artifact.get("shards"))
            ):
                raise ValueError("score checksum mismatch")
            if artifact.get("production_data") is True:

                if not artifact.get("deployment_manifest"):
                    raise FileNotFoundError(
                        "production artifact lacks verified deployment"
                    )
                if training_diagnostic:
                    # 此次执行真实推理，不读取历史评分；权重、标定和特征由原生后端逐项校验。
                    run = json.loads(Path(artifact["deployment_manifest"]).read_text())
                    deployment = run["deployment"]
                    if (
                        digest(
                            {
                                k: v
                                for k, v in deployment.items()
                                if k != "deployment_hash"
                            }
                        )
                        != deployment["deployment_hash"]
                    ):
                        raise ValueError("deployment identity changed")
                    if digest(deployment["identity"]) != deployment["job_key"]:
                        raise ValueError("deployment job identity changed")
                    prepared = deployment["artifact"]
                else:
                    prepared, _ = load_deployment(artifact["deployment_manifest"])
                if prepared != artifact:
                    raise ValueError("deployed artifact differs from runtime input")
        if (
            any(a.get("production_data") is True for a in artifacts.values())
            and not qualification_mode
            and not training_diagnostic
        ):
            verify_timing_evidence(
                timing_evidence,
                partition,
                self.artifact_hashes,
                self.hardware_profile,
                self.concurrency_profile,
                require_production=True,
            )
        if qualification_mode and profile != "cold_integrated":
            raise ValueError("qualification must execute cold inference")
        if profile == "cold_integrated" and set(self.backends) != set(artifacts):
            raise ValueError("cold-integrated requires every frozen native backend")
        for key, backend in self.backends.items():
            if self.artifacts[key].get("production_data") is True and getattr(
                backend, "descriptor_hash", None
            ) != digest(self.runtime_descriptors[key]):
                raise ValueError("backend differs from frozen deployment descriptor")
        self.reset()

    def reset(self):
        self.end = None
        self.failed = False
        self.windows = []
        self.rows = {k: [] for k in self.artifacts}
        for backend in self.backends.values():
            backend.reset()

    def snapshot(self):
        if self.failed:
            raise RuntimeError("cannot checkpoint an uncommitted detector window")
        return {
            "registry_hash": self.hash,
            "profile_hash": self.profile_hash,
            "end": self.end,
            "backends": {key: value.snapshot() for key, value in self.backends.items()},
        }

    def restore(self, state):
        if (
            state["registry_hash"] != self.hash
            or state["profile_hash"] != self.profile_hash
        ):
            raise ValueError("detector checkpoint identity differs")
        self.reset()
        self.end = state["end"]
        for key, backend in self.backends.items():
            backend.restore(state["backends"][key])

    def capabilities(self):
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
            {
                "detector_id": key,
                "template_id": key,
                **{k: v for k, v in meta.items() if k in allowed},
                "ready": key in self.artifacts,
            }
            for key, meta in self.templates.items()
        ]

    catalog = capabilities

    def advance_window(self, start_ns, end_ns, edges):

        if (
            end_ns - start_ns != WINDOW_NS
            or start_ns % WINDOW_NS
            or self.end is not None
            and start_ns < self.end
        ):
            raise ValueError("detector requires ordered complete UTC 900s windows")
        if self.failed:
            raise RuntimeError("restore or reset detector state after a failed window")
        edges = tuple(edges)
        if any(not start_ns <= edge.event_ns < end_ns for edge in edges):
            raise ValueError("detector input contains an event outside this window")
        # A failure leaves backend state uncommitted; only reset/restore may resume it.
        self.failed = True
        began = time.perf_counter_ns()
        ids = self.concurrency_profile["order"]
        if self.profile == "cold_integrated":
            with ThreadPoolExecutor(
                max_workers=self.concurrency_profile["workers"]
            ) as pool:
                results = list(
                    pool.map(
                        lambda key: measure_window(
                            self.backends[key], key, start_ns, end_ns, edges
                        ),
                        ids,
                    )
                )
        else:
            results = [
                (
                    list(
                        r
                        for r in iter_visible_rows(self.artifacts[key], end_ns)
                        if start_ns <= r.get("score_event_time", r["event_ns"]) < end_ns
                    ),
                    {"detector_id": key, "edge_count": len(edges)},
                )
                for key in ids
            ]
        inputs = [e.edge_id for e in edges]
        input_ref = digest(inputs)
        published = {}
        for key, (rows, _) in zip(ids, results):
            compact = []
            for original in rows:
                row = dict(original)
                event = row.get("score_event_time", row["event_ns"])
                if (
                    not start_ns <= event < end_ns
                    or row.get("event_time_max", event) >= end_ns
                    or not math.isfinite(row["score"])
                ):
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
                    **(
                        {"input_coverage": info["input_coverage"]}
                        if "input_coverage" in info
                        else {}
                    ),
                }
                for key, (_, info) in zip(ids, results)
            },
        }
        self.windows = [telemetry]
        release_gpu_cache(torch)
        return telemetry

    def query(
        self,
        detector_id,
        start,
        end,
        visible,
        call_id,
        *,
        limit=None,
        include_total=False,
    ):
        if self.qualification_mode:
            raise PermissionError("qualification worker cannot serve Agent queries")
        boundary = visible.event_ns
        if self.end is None or boundary > self.end or start >= end or end > boundary:
            raise ValueError("query outside completed detector prefix")
        if detector_id not in self.artifacts:
            raise FileNotFoundError("detector not deployed")
        meta = self.templates[detector_id]
        artifact = self.artifacts[detector_id]
        rows = (
            self.score_store.rows(detector_id, start, end, boundary)
            if getattr(self, "score_store", None) is not None
            else self.rows[detector_id]
        )
        candidates = []
        for row in rows:
            event = row.get("score_event_time", row["event_ns"])
            if not start <= event < end or row["available_ns"] > boundary:
                continue
            if not score_is_anomalous(row, artifact["threshold"]):
                continue
            anomaly_id = (
                "ANOM-"
                + digest(
                    {
                        "detector": detector_id,
                        "artifact": self.artifact_hashes[detector_id],
                        "row": row,
                    }
                )[7:27]
            )
            candidates.append((-row["score"], anomaly_id, row))
        with measured("detector.query_rank_materialize"):
            ranked = (
                heapq.nsmallest(limit, candidates, key=lambda x: x[:2])
                if limit is not None
                else sorted(candidates, key=lambda x: x[:2])
            )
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
                        observation=row.get(
                            "observation",
                            "Observed deviation from the environment's normal reference.",
                        ),
                        artifact_hash=self.artifact_hashes[detector_id],
                    )
                )
        return (cards, len(candidates)) if include_total else cards


# 声明候选检测器的公开能力描述。


# ── 公开能力注册表 ──
# 只读取不含标签的冻结准入注册表。
# 约束公开注册表中允许出现的检测器元数据。
class PublicMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")
    granularity: Literal["edge", "node", "local_subgraph", "entity_window"]
    anomaly_view: str
    feature_view: str
    description: str = ""
    supported_partitions: list[str]


def load_public_registry(path, expected_hash):
    """Read only a frozen, GT-free admission projection, never its private report."""

    body = json.loads(Path(path).read_text())
    templates = body["templates"]
    if not isinstance(templates, dict) or not templates:
        raise ValueError("nonempty frozen registry required")

    for key, value in templates.items():

        if not re.fullmatch(r"[a-z][a-z0-9_]+", key):
            raise ValueError("invalid public template identity")
        metadata = PublicMetadata.model_validate(value)
        if not metadata.supported_partitions or not set(
            metadata.supported_partitions
        ) <= set(TRAIN) | set(TEST):
            raise ValueError("invalid public partitions")
    if (
        digest(templates) != body["registry_hash"]
        or body["registry_hash"] != expected_hash
    ):
        raise ValueError("public admission registry differs from frozen task")
    return templates


# 调度冻结后端的窗口推理，并分别记录各执行阶段耗时。


# ── 单窗口执行与原始计时 ──
# (time.perf_counter_ns() - began) / 1000000.0, **backend.metrics})；或 (rows, telemetry)。
def measure_window(backend: Detector, detector_id: str, start: int, end: int, edges):
    result = backend.advance_window(start, end, edges)
    return result.rows, {"detector_id": detector_id, **result.metrics}


# ── 统计流式后端 ──
# 按原生统计间隔运行冻结统计模型。


# OCR采样与VAE使用PyTorch随机流；后端独立保存，回滚不改变下一次评分。
_RECONSTRUCTION_RNG_LOCK = Lock()


# ── OCR-APT 与 NODLINK 流式后端 ──
class FrozenReconstructionBackend(BatchedDetector):
    """从已释放事件构图、生成特征并执行冻结 OCR-APT/NODLINK 模型。"""

    uses_precomputed_scores = False
    update_order = "score_before_update"

    def __init__(self, descriptor, dataset):

        self.descriptor = deepcopy(descriptor)
        self.identity = digest(descriptor)
        self.dataset = dataset
        self.interval = descriptor["window_ns"]
        for name, entry in descriptor["resources"].items():
            if name == "text":
                for filename, checksum in entry["files"].items():
                    if file_hash(Path(entry["path"]) / filename) != checksum:
                        raise ValueError("frozen text entry changed")
            elif file_hash(entry["path"]) != entry["hash"]:
                raise ValueError("frozen model/calibration changed")
        calibration = json.loads(
            Path(descriptor["resources"]["calibration"]["path"]).read_text()
        )
        self.calibration = calibration["sorted_benign_scores"]
        self.threshold = calibration["threshold"]
        # 构造模型也会消耗随机数；不污染其他检测器的随机流。
        with _RECONSTRUCTION_RNG_LOCK, torch.random.fork_rng():
            torch.manual_seed(SEED)
            self.model = load_reconstruction_model(descriptor)
        self.device = (
            self.model.device
            if descriptor["template_id"] == "ocr_apt"
            else next(self.model.parameters()).device
        )
        self.reference = None
        if descriptor["template_id"] == "nodlink":

            root = Path(descriptor["resources"]["text"]["path"])
            self.reference = {
                "model": FastText.load(str(root / "fasttext.pkl")),
                "manifest_hash": file_hash(root / "text.json"),
            }
        self.graph_buffer = None
        if descriptor.get("graph_mode") == "pidsmaker":

            self.graph_buffer = NativeGraphBuffer(
                SimpleNamespace(
                    time_window_size=self.interval / 60_000_000_000, fuse_edge=True
                ),
                descriptor["test_dates"],
            )
        self.reset()

    def reset(self):

        self.end = None
        if self.graph_buffer is not None:
            self.graph_buffer.reset()
        self.cpu_rng = torch.Generator().manual_seed(SEED).get_state()
        self.cuda_rng = (
            torch.Generator(device=self.device).manual_seed(SEED).get_state()
            if str(self.device).startswith("cuda")
            else None
        )

    def snapshot(self):
        return {
            "identity": self.identity,
            "end": self.end,
            "completed_windows": (
                self.graph_buffer.completed if self.graph_buffer else 0
            ),
            "cpu_rng": self.cpu_rng.tolist(),
            "cuda_rng": self.cuda_rng.tolist() if self.cuda_rng is not None else None,
        }

    def restore(self, state):

        if state["identity"] != self.identity:
            raise ValueError("reconstruction snapshot identity differs")
        self.end = state["end"]
        if self.graph_buffer is not None:
            self.graph_buffer.completed = state["completed_windows"]
        self.cpu_rng = torch.tensor(state["cpu_rng"], dtype=torch.uint8)
        self.cuda_rng = (
            torch.tensor(state["cuda_rng"], dtype=torch.uint8)
            if state["cuda_rng"] is not None
            else None
        )

    def synchronize(self):
        if str(self.device).startswith("cuda"):

            torch.cuda.synchronize(self.device)

    def memory_usage(self):
        return gpu_memory_usage(self.device)

    # self.interval, (bucket + 1) * self.interval, rows, (bucket + 1) * self.interval,
    # [e.edge_id for e in rows])。
    def native_batches(self, start, end, edges):
        if (
            start % self.interval
            or end % self.interval
            or end <= start
            or (self.end is not None and start < self.end)
        ):
            raise ValueError("ordered complete feature windows required")
        edges = tuple(edges)
        if any(not start <= e.event_ns < end for e in edges):
            raise ValueError("future/outside-window event")
        if list(edges) != sorted(edges, key=lambda e: (e.event_ns, e.edge_id)):
            raise ValueError("unordered reconstruction input")
        if len({e.edge_id for e in edges}) != len(edges):
            raise ValueError("duplicate reconstruction input")
        if self.graph_buffer is not None:
            for selected, raw in self.graph_buffer.advance(start, end, edges):
                yield (
                    start,
                    end,
                    tuple(selected),
                    end,
                    [e.edge_id for e in raw],
                )
        else:

            for bucket, rows in groupby(
                edges, key=lambda e: e.event_ns // self.interval
            ):
                rows = tuple(rows)
                yield (
                    bucket * self.interval,
                    (bucket + 1) * self.interval,
                    rows,
                    (bucket + 1) * self.interval,
                    [e.edge_id for e in rows],
                )
        self.end = end

    def feature_update(self, batch):

        start, end, edges, release_end, required = batch
        nodes = [
            self.dataset.node(uuid, Visibility(release_end)).model_dump()
            for uuid in sorted({n for e in edges for n in (e.src_uuid, e.dst_uuid)})
        ]
        view = {
            "partition": self.descriptor["partition"],
            "split": "test",
            "start_ns": start,
            "end_ns": end,
            "available_ns": release_end,
            "input_edge_ids": required,
            "source_snapshot_hash": self.descriptor["source_snapshot_hash"],
            "frozen_config_hash": self.descriptor.get("frozen_config_hash"),
            "relation_vocabulary": self.descriptor["relation_vocabulary"],
            "nodes": nodes,
            "edges": [e.model_dump() for e in edges],
        }
        if self.reference is None:
            data, metadata = ocr_features(view, self.descriptor["time_bounds"])
            return data, metadata, view["edges"]
        return nodlink_features(view, self.reference)

    def infer(self, features):

        devices = [torch.device(self.device)] if self.cuda_rng is not None else []
        with _RECONSTRUCTION_RNG_LOCK, torch.random.fork_rng(devices=devices):
            torch.set_rng_state(self.cpu_rng)
            if self.cuda_rng is not None:
                torch.cuda.set_rng_state(self.cuda_rng, self.device)
            scores = reconstruction_scores(
                self.descriptor["template_id"], self.model, features[0]
            )
            self.cpu_rng = torch.get_rng_state()
            if self.cuda_rng is not None:
                self.cuda_rng = torch.cuda.get_rng_state(self.device)
        return scores

    def update_state(self, features, scores):
        # 本方法每个完整窗口独立构图；不在测试流上拟合或改变冻结模型。
        pass

    # self.descriptor['subgraphs'], self.descriptor['seed'], self.threshold,
    # self.calibration)；或 rows。
    def materialize_rows(self, features, scores):

        rows = reconstruction_rows(scores, features[1], self.calibration)
        if self.descriptor["template_id"] == "ocr_apt":
            return score_window_subgraphs(
                rows,
                features[1],
                features[2],
                self.descriptor["subgraphs"],
                SEED,
                self.threshold,
                self.calibration,
            )
        return rows


# ── 后端装配 ──
def load_backends(descriptors, dataset):
    """Tool-process loader: frozen resources only, never imports offline fit paths."""

    result = {}
    for detector_id, descriptor in descriptors.items():
        if descriptor["kind"] == "native":
            backend = FrozenNativeBackend(descriptor, dataset)
            backend.descriptor_hash = digest(descriptor)
            result[detector_id] = backend
            continue
        if descriptor.get("update_order") != "score_before_update":
            raise ValueError("frozen score-before-update descriptor required")
        if descriptor["kind"] == "reconstruction":
            backend = FrozenReconstructionBackend(descriptor, dataset)
        else:
            raise ValueError(
                "native cold backend is not implemented/admitted for this descriptor"
            )
        backend.descriptor_hash = digest(descriptor)
        result[detector_id] = backend
    return result
