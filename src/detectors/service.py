"""按时间推进已部署检测器，发布当前可见评分。"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
import heapq
import hashlib
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Lock
import base64
import io
import json
import logging
import platform
import re
import resource
import time

from config import CANDIDATE_METADATA, CORE, STATISTICAL_METADATA
from detectors.artifacts import compact_score_rows
from detectors.inference import core_score_rows
from env.schemas import AnomalyCard
from env.performance import timed, measured
from preprocessing.datasets import NativeGraphBuffer
from runtime_metrics import gpu_memory_usage
from storage import canonical, digest, file_hash, load_tensor_artifact


class _TemporalColumn:
    """按原始全局边编号读取分块历史，不分配整列拼接张量。"""

    def __init__(self, history, field):
        import torch

        self.history, self.field = history, field
        sample = getattr(history.graphs[0], field)
        self.dtype = sample.dtype
        for graph in history.graphs[1:]:
            value = getattr(graph, field)
            if value.device != sample.device or value.shape[1:] != sample.shape[1:]:
                raise ValueError("temporal history column shape/device differs")
            self.dtype = torch.promote_types(self.dtype, value.dtype)

    def __getitem__(self, index):
        import torch

        history = self.history
        sample = getattr(history.graphs[0], self.field)
        indices = torch.as_tensor(index, dtype=torch.long, device="cpu")
        shape = indices.shape
        indices = indices.reshape(-1)
        indices = torch.where(indices < 0, indices + history.length, indices)
        if ((indices < 0) | (indices >= history.length)).any():
            raise IndexError("temporal edge index out of range")
        result = torch.empty(
            (indices.numel(), *sample.shape[1:]),
            dtype=self.dtype,
            device=sample.device,
        )
        chunks = torch.bucketize(indices, history.ends, right=True)
        for chunk in chunks.unique().tolist():
            positions = (chunks == chunk).nonzero(as_tuple=True)[0]
            offset = 0 if chunk == 0 else int(history.ends[chunk - 1])
            values = getattr(history.graphs[chunk], self.field)
            result[positions.to(result.device)] = values[
                (indices[positions] - offset).to(values.device)
            ].to(dtype=self.dtype)
        return result.reshape((*shape, *sample.shape[1:]))


class _TemporalHistory:
    """保留全部原始图及其顺序，提供TGN实际使用的逐边字段。"""

    def __init__(self, graphs):
        import torch

        self.graphs = tuple(graphs)
        if not self.graphs:
            raise ValueError("temporal history is empty")
        self.ends = torch.tensor([len(g.src) for g in self.graphs]).cumsum(0)
        self.length = int(self.ends[-1])
        for field in ("src", "dst", "msg", "t", "edge_type"):
            setattr(self, field, _TemporalColumn(self, field))


def _tgn_graph(history, raw, reindexer, device, capacity, loader_cfg, state):
    from itertools import chain
    from preprocessing.graph_data import compute_tgn_graphs

    full = _TemporalHistory([*history, raw])
    prefix = history if not state else ()
    current = []

    # 生成器沿原顺序逐图克隆；原准备函数只调用一次，避免重复输出阶段日志。
    # 只保留最后一张评分派生图，完整原始历史与邻居更新顺序均不变。
    def graphs():
        for graph in chain(prefix, (raw,)):
            current[:] = [graph.clone()]
            yield current[0]

    compute_tgn_graphs(
        [[], [], [graphs()]],
        full,
        reindexer,
        device,
        capacity,
        loader_cfg,
        raw.x_src.shape[1],
        raw.node_type_src.shape[1],
        state=state,
    )
    return [[], [], [current]]


# 基于已释放原始事件执行冻结核心模型的因果流式推理。


# ── 原生节点映射 ──
# 将可见节点 UUID 解析为核心模型所需的原始索引与属性。
class CoreNodeResolver:
    def __init__(self, dataset):
        self.dataset = dataset

    # 查询当前可见节点的原始索引、类型并补齐模型属性字段。
    def __call__(self, uuid, boundary):
        from preprocessing.datasets import Visibility

        index, kind, attributes = self.dataset.node_record(uuid, Visibility(boundary))
        attrs = {**attributes, "type": kind}
        attrs["cmd_line"] = attrs.get("cmd", "")
        attrs["remote_ip"] = attrs.get("dst_addr", "")
        attrs["remote_port"] = attrs.get("dst_port", "")
        return int(index), kind, attrs


# ── Velox 与 ORTHRUS 流式后端 ──
# 管理冻结核心模型、原生图状态及流式推理阶段。
class FrozenCoreBackend:
    uses_precomputed_scores = False
    update_order = "score_before_update"

    def __init__(self, descriptor, node_resolver):
        from config import as_config

        for name in (
            "weights",
            "word2vec",
            "configuration",
            "calibration",
            "normal_history",
        ):
            item = descriptor[name]
            if file_hash(item["path"]) != item["hash"]:
                raise ValueError("frozen core inference resource changed")
        for path, sha in descriptor.get("word2vec_auxiliary", {}).items():
            if file_hash(path) != sha:
                raise ValueError("frozen word2vec sidecar changed")
        self.cfg = as_config(
            json.loads(Path(descriptor["configuration"]["path"]).read_text())
        )
        self.calibration = json.loads(
            Path(descriptor["calibration"]["path"]).read_text()
        )
        if (
            self.calibration["split"] != "validation"
            or self.cfg.featurization.training_split != "train"
        ):
            raise ValueError("frozen normal feature/calibration boundary required")
        # Preserve the native core contract; unreviewed memory/GRU variants fail closed.
        if (
            self.cfg.training.encoder.tgn.use_memory
            or self.cfg.training.encoder.tgn.use_time_order_encoding
            or "time_encoding" in self.cfg.batching.edge_features
        ):
            raise ValueError(
                "only the frozen published core inference profile is supported"
            )
        self.descriptor = deepcopy(descriptor)
        self.identity = digest(descriptor)
        self.node_resolver = node_resolver
        self.model = None
        self.word2vec = None
        self.device = descriptor.get("device", "cpu")
        self.capacity = descriptor["max_nodes"]

        self.normal_history = load_tensor_artifact(
            descriptor["normal_history"]["path"], map_location="cpu", weights_only=False
        )
        # TemporalDataLoader adds batch-local n_id to frozen normal batches.
        # It is not an edge feature and must not be concatenated with raw input;
        # compute_tgn_graphs rebuilds neighbor IDs from the original src/dst.
        for graph in self.normal_history:
            if "n_id" in graph:
                del graph.n_id
        self.graph_buffer = NativeGraphBuffer(
            self.cfg.construction, self.cfg.dataset.test_dates
        )
        self.reset()

    # 重置模型时序状态和事件缓冲。
    def reset(self):
        self.neighbor_state = {}
        self._checkpoint_graphs = {}
        self.history = list(self.normal_history)
        self.graph_buffer.reset()
        self.batch_index = 0
        self.seen_ids = []
        self.window_edges = []
        if self.model is not None:
            self.model.reset_state()

    # 等待设备计算结束以准确计时。
    def synchronize(self):
        if str(self.device).startswith("cuda"):
            import torch

            torch.cuda.synchronize(self.device)

    # 读取后端当前的设备内存使用量。
    def memory_usage(self):
        return gpu_memory_usage(self.device)

    # 导出可恢复的后端缓冲与模型状态。
    # TEMP-EXPERIMENT: 正式实验前删除或移出主实现；现有中断续跑保留（development/release-cleanup.txt）。
    def snapshot(self):
        import torch

        stream = io.BytesIO()
        # Weights are immutable, only native feature history/state belongs to a run.
        torch.save(
            {
                "history": self.history[len(self.normal_history) :],
                "seen_ids": self.seen_ids,
                "buffer": self.graph_buffer.__dict__,
                "batch_index": self.batch_index,
            },
            stream,
        )
        return {
            "identity": self.identity,
            "state": base64.b64encode(stream.getvalue()).decode(),
        }

    # 从快照恢复后端状态并校验资源身份。
    def restore(self, state):

        if state["identity"] != self.identity:
            raise ValueError("core state identity differs")
        if state.get("format") == "native_chunks_v3":
            from env.checkpoint_store import BinaryState

            def decode(blob):
                if not isinstance(blob, BinaryState):
                    raise ValueError("native checkpoint requires verified binary state")
                return load_tensor_artifact(
                    io.BytesIO(blob.data), map_location="cpu", weights_only=False
                )

            saved = decode(state["control"])
            saved["history"] = [decode(blob) for blob in state["history"]]
            saved["seen_ids"] = state["seen_ids"]
        else:
            # TEMP-EXPERIMENT: 正式实验前删除或移出主实现；现有中断续跑保留（development/release-cleanup.txt）。
            saved = load_tensor_artifact(
                io.BytesIO(base64.b64decode(state["state"])),
                map_location="cpu",
                weights_only=False,
            )
        # Rebuild native neighbor state once from the checkpoint's raw prefix.
        self.neighbor_state = {}
        self.history = list(self.normal_history) + saved["history"]
        self.graph_buffer.__dict__.update(saved["buffer"])
        self.batch_index = saved["batch_index"]
        self.seen_ids = saved["seen_ids"]
        self._checkpoint_graphs = {}
        if self.model is not None:
            self.model.reset_state()

    def checkpoint_snapshot(self):
        """Freeze append-only raw graphs once; preserve every original state field.

        Native feature construction reads clones of history, not these raw graphs.
        Tensor version counters invalidate a cached block if a graph is modified.
        Immutable weights and rebuildable neighbor_state remain excluded, as in v2.
        """
        import torch
        from env.checkpoint_store import BinaryState

        def encode(value):
            stream = io.BytesIO()
            torch.save(value, stream)
            return BinaryState(stream.getvalue())

        cache = getattr(self, "_checkpoint_graphs", {})
        history, current = [], {}
        for graph in self.history[len(self.normal_history) :]:
            signature = tuple(
                (
                    k,
                    id(v),
                    getattr(v, "_version", None),
                    repr(v) if not torch.is_tensor(v) else None,
                )
                for k, v in sorted(graph.items())
            )
            cached = cache.get(id(graph))
            if cached is None or cached[0] is not graph or cached[1] != signature:
                cached = (graph, signature, encode(graph))
            current[id(graph)] = cached
            history.append(cached[2])
        self._checkpoint_graphs = current
        return {
            "identity": self.identity,
            "format": "native_chunks_v3",
            "history": history,
            "seen_ids": list(self.seen_ids),
            "control": encode(
                {"buffer": self.graph_buffer.__dict__, "batch_index": self.batch_index}
            ),
        }

    # 把新释放事件交给原生图缓冲并返回完成批次。
    def native_batches(self, start, end, edges):
        self.boundary = end
        size = self.cfg.batching.intra_graph_batching.edges.intra_graph_batch_size
        for selected, raw in self.graph_buffer.advance(start, end, edges):
            self.window_edges = raw
            self.graph_event_max = max(e.event_ns for e in raw)
            self.seen_ids.extend(e.edge_id for e in raw)
            self.required = sorted(
                set(
                    self.seen_ids
                    if "tgn" in self.cfg.training.encoder.used_methods
                    else [e.edge_id for e in raw]
                )
            )
            for pos in range(0, len(selected), size):
                yield selected[pos : pos + size]
                self.batch_index += 1

    # 构造节点标签对应的冻结词向量特征。
    def _embedding(self, kind, attrs):
        import numpy as np
        from preprocessing.features.text import tokenize_label
        from preprocessing.features.text import cal_word_weight

        if self.word2vec is None:
            from gensim.models import Word2Vec

            self.word2vec = Word2Vec.load(self.descriptor["word2vec"]["path"])
        names = self.cfg.construction.node_label_features[kind].split(",")
        label = " ".join(str(attrs[name.strip()]) for name in names)
        tokens = tokenize_label(label, kind)
        zero = np.zeros(self.cfg.featurization.emb_dim)
        if not tokens:
            return zero
        vectors = [
            self.word2vec.wv[word] if word in self.word2vec.wv else zero
            for word in tokens
        ]
        vector = np.mean(
            [
                w * v
                for w, v in zip(
                    cal_word_weight(
                        len(tokens), self.cfg.featurization.word2vec.decline_rate
                    ),
                    vectors,
                )
            ],
            axis=0,
        )
        return vector / (np.linalg.norm(vector) + 1e-12)

    # 更新当前原生批次的节点与事件特征。
    def feature_update(self, batch):
        if not batch:
            return None
        import torch
        from preprocessing.datasets import get_node_map, get_rel2id
        from preprocessing.features.pipeline import gen_relation_onehot
        from preprocessing.graph_data import (
            CollatableTemporalData,
            extract_msg_from_data,
            GraphReindexer,
            run_reindexing_preprocessing,
        )

        types = gen_relation_onehot(get_node_map())
        relations = gen_relation_onehot(get_rel2id(self.cfg))
        nodes = {}
        for uuid in sorted(
            {n for edge in batch for n in (edge.src_uuid, edge.dst_uuid)}
        ):
            index, kind, attrs = self.node_resolver(uuid, self.boundary)
            if index < 0 or index >= self.capacity:
                raise ValueError("source index exceeds frozen model capacity")
            nodes[uuid] = (index, kind, torch.as_tensor(self._embedding(kind, attrs)))
        src = []
        dst = []
        msg = []
        for edge in batch:
            a, ak, av = nodes[edge.src_uuid]
            b, bk, bv = nodes[edge.dst_uuid]
            src.append(a)
            dst.append(b)
            msg.append(
                torch.cat([types[ak], av, relations[edge.relation], types[bk], bv])
            )
        raw = CollatableTemporalData(
            src=torch.tensor(src),
            dst=torch.tensor(dst),
            t=torch.tensor([e.event_ns for e in batch]),
            msg=torch.vstack(msg).float(),
            y=torch.zeros(len(batch), dtype=torch.long),
        )
        extract_msg_from_data([raw], self.cfg)
        use_tgn = "tgn" in self.cfg.training.encoder.used_methods
        reindexer = GraphReindexer(
            device=self.device,
            num_nodes=self.capacity,
            fix_buggy_graph_reindexer=self.cfg.batching.fix_buggy_graph_reindexer,
        )
        if use_tgn:
            datasets = _tgn_graph(
                self.history,
                raw,
                reindexer,
                self.device,
                self.capacity,
                self.cfg.batching.intra_graph_batching.tgn_last_neighbor,
                self.neighbor_state,
            )
        else:
            datasets = [[], [], [[raw.clone()]]]
        datasets = run_reindexing_preprocessing(
            datasets, reindexer, self.device, self.cfg
        )
        return {"graph": datasets[2][0][-1].to(self.device), "raw": raw, "edges": batch}

    # 对当前批次执行冻结模型前向评分。
    def infer(self, features):
        if features is None:
            return []
        import torch

        if self.model is None:
            from detectors.models.temporal import build_model

            self.model = build_model(
                features["graph"], self.device, self.cfg, self.capacity
            )
            self.model.load_state_dict(
                load_tensor_artifact(
                    self.descriptor["weights"]["path"],
                    map_location=self.device,
                    weights_only=True,
                )
            )
            self.model.eval()
            self.model.reset_state()
        with torch.no_grad():
            result = self.model(features["graph"], inference=True, validation=False)[
                "loss"
            ]
        if not torch.isfinite(result).all() or len(result) != len(features["edges"]):
            raise ValueError("native score alignment invalid")
        return result.detach().cpu().tolist()

    # 推进推理后的原生时序模型状态。
    def update_state(self, features, scores):
        if features is not None:
            # Prefix neighbor history advances only after scoring this native batch.
            self.history.append(features["raw"].to("cpu"))

    # 将当前推理结果转换为带源事件关联的评分行。
    def materialize_rows(self, features, scores):
        if features is None:
            return []
        return core_score_rows(
            features["edges"],
            scores,
            self.calibration["sorted_benign_scores"],
            self.descriptor["template_id"],
            self.required,
            self.graph_event_max,
            self.boundary,
            self.batch_index,
        )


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
        templates=None,
        *,
        profile="warm_cached",
        hardware_profile=None,
        concurrency_profile=None,
        timing_evidence=None,
        backends=None,
        qualification_mode=False,
        training_diagnostic=False,
    ):
        from runtime_metrics import verify_timing_evidence, profile_identity

        if profile not in {"warm_cached", "cold_integrated"}:
            raise ValueError("explicit detector execution profile required")
        self.partition = partition
        self.templates = dict(CORE if templates is None else templates)
        if (
            "statistical_profile" in artifacts
            and "statistical_profile" not in self.templates
        ):
            self.templates["statistical_profile"] = STATISTICAL_METADATA
        self.artifacts = deepcopy(artifacts)
        self.hash = digest(self.templates)
        self.profile = profile
        self.hardware_profile = deepcopy(hardware_profile or {"fixture": True})
        self.concurrency_profile = deepcopy(
            concurrency_profile or {"workers": 1, "order": sorted(artifacts)}
        )
        self.profile_hash = profile_identity(
            self.hardware_profile, self.concurrency_profile
        )
        if set(self.concurrency_profile["order"]) != set(artifacts):
            raise ValueError("fixed concurrency must include every deployed detector")
        self.backends = dict(backends or {})
        self.qualification_mode = qualification_mode
        self.training_diagnostic = training_diagnostic
        if training_diagnostic:
            from preprocessing.datasets import source_TRAIN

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
            if artifact["score_hash"] != digest(
                artifact.get("rows", artifact.get("shards"))
            ):
                raise ValueError("score checksum mismatch")
            if artifact.get("production_data") is True:
                from detectors.artifacts import load_deployment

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
            ) != digest(self.artifacts[key].get("runtime_backend")):
                raise ValueError("backend differs from frozen deployment descriptor")
        self.reset()

    # 清空释放窗口、评分与后端运行状态。
    def reset(self):
        self.end = None
        self.windows = []
        self.released_edges = set()
        self._query_index = {}
        self._published_snapshot = None
        self.rows = {k: [] for k in self.artifacts}
        self.completed_inputs = {k: set() for k in self.artifacts}
        for backend in self.backends.values():
            backend.reset()

    # 导出评分时共享每批输入事件列表，避免每一评分行重复展开整批事件。
    def snapshot(self, *, binary=False):
        if getattr(self, "_published_snapshot", None) is not None:
            state = self._published_snapshot
            return state.result() if isinstance(state, Future) else state
        required_sets = {}
        rows = {
            key: list(compact_score_rows(values, required_sets))
            for key, values in self.rows.items()
        }
        return deepcopy(
            {
                "registry_hash": self.hash,
                "profile_hash": self.profile_hash,
                "profile": self.profile,
                "training_diagnostic": self.training_diagnostic,
                "artifact_hashes": self.artifact_hashes,
                "end": self.end,
                "windows": self.windows,
                "released_edges": sorted(self.released_edges),
                "score_row_format": 2,
                "rows": rows,
                "required_edge_sets": required_sets,
                "completed_inputs": {
                    k: sorted(v) for k, v in self.completed_inputs.items()
                },
                "backends": {
                    key: (
                        value.checkpoint_snapshot()
                        if binary and hasattr(value, "checkpoint_snapshot")
                        else value.snapshot()
                    )
                    for key, value in self.backends.items()
                },
            }
        )

    # 核对冻结身份并恢复注册表及各后端状态。
    def restore(self, state):

        if any(
            state[key] != value
            for key, value in {
                "registry_hash": self.hash,
                "profile_hash": self.profile_hash,
                "profile": self.profile,
                "artifact_hashes": self.artifact_hashes,
            }.items()
        ):
            raise ValueError("detector snapshot resource/profile identity differs")
        if set(state["backends"]) != set(self.backends):
            raise ValueError("detector backend state incomplete")
        # 在修改运行状态前检查引用，旧版逐行事件列表仍可直接恢复。
        rows = deepcopy(state["rows"])
        if state.get("score_row_format", 1) == 2:
            required_sets = deepcopy(state["required_edge_sets"])
            if any(digest(values) != key for key, values in required_sets.items()):
                raise ValueError("detector score input identity mismatch")
            for values in rows.values():
                for row in values:
                    if "required_input_ref" in row:
                        reference = row.pop("required_input_ref")
                        if reference not in required_sets or "required_edge_ids" in row:
                            raise ValueError("detector score input reference invalid")
                        row["required_edge_ids"] = required_sets[reference]
        elif state.get("score_row_format", 1) != 1:
            raise ValueError("unsupported detector score snapshot format")
        for key, backend in self.backends.items():
            backend.restore(deepcopy(state["backends"][key]))
        self.end = state["end"]
        self.windows = deepcopy(state["windows"])
        self.rows = rows
        self._query_index = {}
        self._published_snapshot = None
        self.completed_inputs = {
            k: set(v) for k, v in state["completed_inputs"].items()
        }
        self.released_edges = set(state["released_edges"])

    # 返回允许向策略公开的检测器能力列表。
    def capabilities(self):
        allowed = {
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

    # 推进所有检测器并释放当前窗口可见的评分。
    def advance_window(self, start_ns, end_ns, edges, *, rollback_state=None):
        from runtime_metrics import WINDOW_NS
        from detectors.artifacts import iter_visible_rows, score_release_end

        if (
            end_ns - start_ns != WINDOW_NS
            or start_ns % WINDOW_NS
            or self.end is not None
            and start_ns < self.end
        ):
            raise ValueError("detector requires ordered complete UTC 900s windows")
        edges = tuple(edges)
        if list(edges) != sorted(edges, key=lambda e: (e.event_ns, e.edge_id)) or any(
            not start_ns <= e.event_ns < end_ns for e in edges
        ):
            raise ValueError("detector input violates half-open stable event order")
        if len({e.edge_id for e in edges}) != len(edges) or self.released_edges & {
            e.edge_id for e in edges
        }:
            raise ValueError("source edge released more than once")
        began = time.perf_counter_ns()
        with measured("detector.rollback_snapshot"):
            before = rollback_state if rollback_state is not None else self.snapshot()
        new_released = self.released_edges | {e.edge_id for e in edges}
        try:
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
                results = []
                for key in ids:
                    # Replay only exposes the newly ready prefix. No cold phase timings are claimed.
                    rows = [
                        r
                        for r in iter_visible_rows(self.artifacts[key], end_ns)
                        if (self.end is None or score_release_end(r) > start_ns)
                        and score_release_end(r) <= end_ns
                    ]
                    results.append(
                        (
                            rows,
                            {
                                "detector_id": key,
                                "edge_count": len(edges),
                                "cached_rows_loaded": len(rows),
                            },
                        )
                    )
            with measured("detector.validate_merge_scores"):
                for key, (rows, _) in zip(ids, results):
                    # No candidate row means no duplicate lookup is needed.
                    # Preserve snapshot/rollback and telemetry for waiting windows.
                    known = (
                        {digest(r) for r in compact_score_rows(self.rows[key])}
                        if rows
                        else set()
                    )
                    validated_input = None
                    for row, compact in zip(rows, compact_score_rows(rows)):
                        event = row.get("score_event_time", row["event_ns"])
                        actual_max = row.get("event_time_max", event)
                        if (
                            event >= end_ns
                            or actual_max >= end_ns
                            or row["available_ns"] > end_ns
                        ):
                            raise ValueError(
                                "detector row requires future/unreleased input"
                            )
                        # Native rows share one immutable scorer-input list per batch.
                        # Check and accumulate that list once, not once per scored node.
                        required = row["required_edge_ids"]
                        if required is not validated_input:
                            if not set(required) <= new_released:
                                raise ValueError(
                                    "detector row requires future/unreleased input"
                                )
                            self.completed_inputs[key].update(required)
                            validated_input = required
                        # Native graphs may span Agent windows. Validate first
                        # availability, not whether the scored event is newly seen.
                        if (
                            self.profile == "cold_integrated"
                            and score_release_end(row) != end_ns
                        ):
                            raise ValueError(
                                "native inference returned a score outside its release window"
                            )
                        row_key = digest(compact)
                        if row_key not in known:
                            self.rows[key].append(row)
                            known.add(row_key)
            telemetry = {
                "profile": self.profile,
                "warm_cached": self.profile == "warm_cached",
                "window_start_ns": start_ns,
                "window_end_ns": end_ns,
                "hardware_profile": self.hardware_profile,
                "concurrency_profile": self.concurrency_profile,
                "all_detectors_ms": (time.perf_counter_ns() - began) / 1e6,
                "detectors": [t for _, t in results],
                "processing": {
                    key: {
                        "execution": "completed",
                        "input_state": (
                            "waiting_input"
                            if new_released - self.completed_inputs[key]
                            else "complete"
                        ),
                        "pending_events": len(
                            new_released - self.completed_inputs[key]
                        ),
                        "new_score_rows": len(rows),
                    }
                    for key, (rows, _) in zip(ids, results)
                },
            }
            self._query_index = {}
            self.end = end_ns
            self.released_edges = new_released
            self.windows.append(telemetry)
            return telemetry
        except BaseException as original:
            logging.getLogger("apt_agent.detectors").exception("Detector window failed")
            try:
                self.restore(before)
            except BaseException as rollback:
                logging.getLogger("apt_agent.detectors").exception(
                    "Detector rollback failed"
                )
                raise original from rollback
            raise

    # 从已释放评分中筛选并分页返回异常卡。
    @timed("detector.query_total")
    def query(
        self,
        detector_id,
        start,
        end,
        visible,
        released_edges,
        call_id,
        *,
        target_refs=None,
        limit=None,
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
        indexes = getattr(self, "_query_index", None)
        if indexes is None:
            indexes = self._query_index = {}
        cached = indexes.get(detector_id)
        rows = self.rows[detector_id]
        with measured("detector.query_index"):
            if cached is None or cached[0] != len(rows):
                ordered = sorted(
                    rows, key=lambda r: r.get("score_event_time", r["event_ns"])
                )
                times = [r.get("score_event_time", r["event_ns"]) for r in ordered]
                cached = indexes[detector_id] = (len(rows), times, ordered)
        _, times, ordered = cached
        # The released frontier is immutable throughout this synchronous query.
        released = (
            released_edges
            if isinstance(released_edges, (set, frozenset))
            else set(released_edges)
        )
        validated = {}
        encoded_inputs = {}
        targets = set(target_refs or ())
        candidates = []
        with measured("detector.query_filter_hash"):
            for row in ordered[bisect_left(times, start) : bisect_left(times, end)]:
                event = row.get("score_event_time", row["event_ns"])
                actual_max = row.get("event_time_max", event)
                if (
                    event >= boundary
                    or actual_max >= boundary
                    or row["available_ns"] > boundary
                ):
                    continue
                if targets and not targets.intersection(row["node_uuids"]):
                    continue
                required = row["required_edge_ids"]
                identity = id(required)
                if identity not in validated:
                    validated[identity] = set(required) <= released
                if not validated[identity]:
                    continue
                # Preserve the exact legacy canonical hash without serializing the
                # same potentially huge native input list once per scored node.
                if identity not in encoded_inputs:
                    encoded_inputs[identity] = canonical(required).encode()
                prefix = canonical(
                    {"detector": detector_id, "artifact": artifact["score_hash"]}
                )[:-1]
                hasher = hashlib.sha256((prefix + ',"row":{').encode())
                for index, key in enumerate(sorted(row)):
                    if index:
                        hasher.update(b",")
                    hasher.update((canonical(key) + ":").encode())
                    hasher.update(
                        encoded_inputs[identity]
                        if key == "required_edge_ids"
                        else canonical(row[key]).encode()
                    )
                hasher.update(b"}}")
                anomaly_id = "ANOM-" + hasher.hexdigest()[:20]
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
                        anomaly_id=anomaly_id,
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
                        threshold=artifact["threshold"],
                        node_uuids=row["node_uuids"],
                        edge_ids=row["edge_ids"],
                        raw_refs=row["node_uuids"] + row["edge_ids"],
                        observation="Observed deviation from the environment's normal reference.",
                        artifact_hash=artifact["score_hash"],
                    )
                )
        return cards


# 声明候选检测器的公开能力描述。


# ── 公开能力注册表 ──
# 只读取不含标签的冻结准入注册表。
def load_public_registry(path, expected_hash):
    """Read only a frozen, GT-free admission projection, never its private report."""

    body = json.loads(Path(path).read_text())
    if set(body) != {"schema_version", "templates", "registry_hash"} or body[
        "schema_version"
    ] not in (1, 2):
        raise ValueError("invalid public registry schema")
    templates = body["templates"]
    allowed = {
        **CORE,
        **CANDIDATE_METADATA,
        "statistical_profile": STATISTICAL_METADATA,
    }
    if not isinstance(templates, dict) or not templates:
        raise ValueError("nonempty frozen registry required")
    if body["schema_version"] == 1:
        if any(k not in allowed or v != allowed[k] for k, v in templates.items()):
            raise ValueError("unregistered detector metadata or private fields")
    else:
        from pydantic import BaseModel, ConfigDict
        from typing import Literal
        from preprocessing.datasets import (
            source_TRAIN as TRAIN,
            source_TEST as TEST,
        )

        # 约束公开注册表中允许出现的检测器元数据。
        class PublicMetadata(BaseModel):
            model_config = ConfigDict(extra="forbid")
            granularity: Literal["edge", "node", "local_subgraph", "entity_window"]
            anomaly_view: str
            feature_view: str
            supported_partitions: list[str]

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
# 测量窗口内特征更新、推理、状态更新和评分生成耗时。
def measure_window(backend, detector_id, start, end, edges):
    if getattr(backend, "uses_precomputed_scores", True):
        raise ValueError("cold execution requires a native frozen inference backend")
    if backend.update_order != "score_before_update":
        raise ValueError("unsupported/unfrozen detector update order")
    backend.synchronize()
    began = time.perf_counter_ns()
    phases = {
        name: 0.0
        for name in (
            "feature_update_ms",
            "inference_ms",
            "state_update_ms",
            "materialization_ms",
        )
    }
    rows = []
    # Native batches retain event/short-batch clocks inside the agent's full window.
    # 逐个处理已完整释放的原生批次并记录各阶段耗时。
    for batch in backend.native_batches(start, end, edges):
        results = {}
        for key, function in (
            ("feature_update_ms", lambda: backend.feature_update(batch)),
            ("inference_ms", lambda: backend.infer(results["feature_update_ms"])),
            (
                "state_update_ms",
                lambda: backend.update_state(
                    results["feature_update_ms"], results["inference_ms"]
                ),
            ),
            (
                "materialization_ms",
                lambda: backend.materialize_rows(
                    results["feature_update_ms"], results["inference_ms"]
                ),
            ),
        ):
            backend.synchronize()
            t = time.perf_counter_ns()
            results[key] = function()
            backend.synchronize()
            phases[key] += (time.perf_counter_ns() - t) / 1e6
        rows.extend(results["materialization_ms"])
    # Empty windows still execute the backend's empty native batch and publish state.
    backend.synchronize()
    total = (time.perf_counter_ns() - began) / 1e6
    telemetry = {
        "detector_id": detector_id,
        **phases,
        "total_ms": total,
        "edge_count": len(edges),
        "peak_cpu_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if platform.system() == "Darwin" else 1024),
        **backend.memory_usage(),
    }
    return rows, telemetry


# ── 统计流式后端 ──
# 按原生统计间隔运行冻结统计模型。
class FrozenStatisticalBackend:
    """Real frozen statistical inference, at its own native interval, without fitting."""

    uses_precomputed_scores = False
    update_order = "score_before_update"

    def __init__(self, profile, sorted_benign_scores, threshold):
        if (
            profile.get("fit_split") != "train"
            or not sorted_benign_scores
            or sorted_benign_scores != sorted(sorted_benign_scores)
        ):
            raise ValueError("frozen train profile and validation calibration required")
        if 900_000_000_000 % profile["interval_ns"]:
            raise ValueError("native interval must divide the agent window")
        self.profile = deepcopy(profile)
        self.calibration = list(sorted_benign_scores)
        self.threshold = threshold
        self.identity = digest(
            {
                "profile": profile,
                "calibration": sorted_benign_scores,
                "threshold": threshold,
            }
        )
        self.reset()

    # 清空此前已出现的源节点集合。
    def reset(self):
        self.seen = set()

    # 导出冻结资源身份与已出现节点集合。
    def snapshot(self):
        return {"identity": self.identity, "seen": sorted(self.seen)}

    # 从快照恢复统计后端状态。
    def restore(self, state):
        if state["identity"] != self.identity:
            raise ValueError("statistical state identity differs")
        self.seen = set(state["seen"])

    # 提供无需设备同步的统计后端统一接口。
    def synchronize(self):
        pass

    # 返回统计后端的设备内存计量结果。
    def memory_usage(self):
        return {"peak_gpu_allocated_bytes": None, "peak_gpu_reserved_bytes": None}

    # 按冻结原生间隔分组当前已释放事件，空输入也返回一个批次。
    def native_batches(self, start, end, edges):
        interval = self.profile["interval_ns"]
        group = []
        last = None
        for edge in edges:
            bucket = edge.event_ns // interval
            if last is not None and bucket != last:
                yield group
                group = []
            group.append(edge)
            last = bucket
        yield group

    # 将当前批次事件固定为元组，交给统计评分步骤。
    def feature_update(self, batch):
        return tuple(batch)

    # 使用冻结参考计算当前窗口异常分数。
    def infer(self, features):
        from detectors.inference import StatisticalProfile

        scorer = StatisticalProfile(
            self.profile["partition"], self.profile["interval_ns"]
        )
        scorer.profile = self.profile
        # Score-before-update: local seen copy, then commit only in update_state.
        return scorer.score(features, seen=set(self.seen))

    # 评分完成后登记当前批次中已出现的源节点。
    def update_state(self, features, scores):
        self.seen.update(edge.src_uuid for edge in features)

    # 把统计推理结果整理为公共评分行。
    def materialize_rows(self, features, scores):
        if not features:
            return []
        interval = self.profile["interval_ns"]
        start = features[0].event_ns // interval * interval
        if any(not start <= edge.event_ns < start + interval for edge in features):
            raise ValueError("native statistics batch crosses its frozen interval")
        required = [edge.edge_id for edge in features]
        rows = deepcopy(scores)
        for row in rows:
            row.update(
                available_ns=start + interval,
                window_start_ns=start,
                required_edge_ids=required,
                percentile=bisect_right(self.calibration, row["score"])
                / len(self.calibration),
            )
        return rows


# OCR采样与VAE使用PyTorch随机流；后端独立保存，回滚不改变下一次评分。
_RECONSTRUCTION_RNG_LOCK = Lock()


# ── OCR-APT 与 NODLINK 流式后端 ──
class FrozenReconstructionBackend:
    """从已释放事件构图、生成特征并执行冻结 OCR-APT/NODLINK 模型。"""

    uses_precomputed_scores = False
    update_order = "score_before_update"

    def __init__(self, descriptor, dataset):
        import torch
        from detectors.inference import load_reconstruction_model

        if descriptor.get("version") != 1:
            raise ValueError("unsupported reconstruction runtime version")
        expected = {
            "ocrapt_local_subgraph": "ocr_relation_degree_v1",
            "nodlink_process_reconstruction": "pidsmaker_fasttext_v1",
        }
        if expected.get(descriptor["template_id"]) != descriptor["implementation"]:
            raise ValueError("reconstruction preprocessing/model mismatch")
        self.descriptor = deepcopy(descriptor)
        self.identity = digest(descriptor)
        self.dataset = dataset
        self.interval = descriptor["window_ns"]
        if (
            not isinstance(self.interval, int)
            or self.interval <= 0
            or 900_000_000_000 % self.interval
        ):
            raise ValueError("feature interval must divide the agent window")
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
        if not self.calibration or self.calibration != sorted(self.calibration):
            raise ValueError("invalid validation calibration")
        # 构造模型也会消耗随机数；不污染其他检测器的随机流。
        with _RECONSTRUCTION_RNG_LOCK, torch.random.fork_rng():
            torch.manual_seed(descriptor["seed"])
            self.model = load_reconstruction_model(descriptor)
        self.device = (
            self.model.device
            if descriptor["template_id"] == "ocrapt_local_subgraph"
            else next(self.model.parameters()).device
        )
        self.reference = None
        if descriptor["template_id"] == "nodlink_process_reconstruction":
            from gensim.models import FastText

            root = Path(descriptor["resources"]["text"]["path"])
            self.reference = {
                "model": FastText.load(str(root / "fasttext.pkl")),
                "manifest_hash": file_hash(root / "text.json"),
            }
        self.graph_buffer = None
        if descriptor.get("graph_mode") == "pidsmaker":
            from types import SimpleNamespace

            self.graph_buffer = NativeGraphBuffer(
                SimpleNamespace(
                    time_window_size=self.interval / 60_000_000_000, fuse_edge=True
                ),
                descriptor["test_dates"],
            )
        self.reset()

    # 为新任务重置模型和可见数据状态。
    def reset(self):
        import torch

        self.end = None
        if self.graph_buffer is not None:
            self.graph_buffer.reset()
        self.cpu_rng = (
            torch.Generator().manual_seed(self.descriptor["seed"]).get_state()
        )
        self.cuda_rng = (
            torch.Generator(device=self.device)
            .manual_seed(self.descriptor["seed"])
            .get_state()
            if str(self.device).startswith("cuda")
            else None
        )

    # 保存可恢复的运行状态。
    def snapshot(self):
        return {
            "identity": self.identity,
            "end": self.end,
            "buffer": (
                {
                    **self.graph_buffer.__dict__,
                    "pending": [e.model_dump() for e in self.graph_buffer.pending],
                }
                if self.graph_buffer is not None
                else None
            ),
            "cpu_rng": self.cpu_rng.tolist(),
            "cuda_rng": self.cuda_rng.tolist() if self.cuda_rng is not None else None,
        }

    # 从已保存状态恢复模型或环境。
    def restore(self, state):
        import torch

        if state["identity"] != self.identity:
            raise ValueError("reconstruction snapshot identity differs")
        self.end = state["end"]
        if self.graph_buffer is not None:
            from env.schemas import Edge

            saved = deepcopy(state["buffer"])
            saved["pending"] = [Edge.model_validate(e) for e in saved["pending"]]
            saved["day"] = tuple(saved["day"]) if saved["day"] else None
            saved["days"] = [tuple(day) for day in saved["days"]]
            self.graph_buffer.__dict__.update(saved)
        self.cpu_rng = torch.tensor(state["cpu_rng"], dtype=torch.uint8)
        self.cuda_rng = (
            torch.tensor(state["cuda_rng"], dtype=torch.uint8)
            if state["cuda_rng"] is not None
            else None
        )

    # 等待设备计算完成以形成可靠时间边界。
    def synchronize(self):
        if str(self.device).startswith("cuda"):
            import torch

            torch.cuda.synchronize(self.device)

    # 报告模型状态的内存用量。
    def memory_usage(self):
        return gpu_memory_usage(self.device)

    # 按照原生模型边界读取事件批次。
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
                    min(e.event_ns for e in raw),
                    max(e.event_ns for e in raw) + 1,
                    tuple(selected),
                    end,
                    [e.edge_id for e in raw],
                )
        else:
            from itertools import groupby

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

    # 更新下一批所需的特征状态。
    def feature_update(self, batch):
        from preprocessing.datasets import Visibility
        from preprocessing.features.ocr_apt import ocr_features
        from preprocessing.features.text import nodlink_features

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
            return ocr_features(view)
        return nodlink_features(view, self.reference)

    # 执行当前批次的真实模型评分。
    def infer(self, features):
        import torch
        from detectors.inference import reconstruction_scores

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

    # 将当前事件写入后续推理状态。
    def update_state(self, features, scores):
        # 本方法每个完整窗口独立构图；不在测试流上拟合或改变冻结模型。
        pass

    def materialize_rows(self, features, scores):
        from detectors.inference import reconstruction_rows

        return reconstruction_rows(scores, features[1], self.calibration)


# ── 后端装配 ──
# 仅从部署资源加载冻结后端，不执行拟合流程。
def load_backends(descriptors, dataset):
    """Tool-process loader: frozen resources only, never imports offline fit paths."""

    result = {}
    for detector_id, descriptor in descriptors.items():
        if descriptor.get("update_order") != "score_before_update":
            raise ValueError("frozen score-before-update descriptor required")
        if descriptor["kind"] == "core":
            backend = FrozenCoreBackend(descriptor, CoreNodeResolver(dataset))
        elif descriptor["kind"] == "reconstruction":
            backend = FrozenReconstructionBackend(descriptor, dataset)
        elif descriptor["kind"] == "statistical":
            backend = FrozenStatisticalBackend(
                descriptor["profile"],
                descriptor["sorted_benign_scores"],
                descriptor["threshold"],
            )
        else:
            raise ValueError(
                "native cold backend is not implemented/admitted for this descriptor"
            )
        backend.descriptor_hash = digest(descriptor)
        result[detector_id] = backend
    return result
