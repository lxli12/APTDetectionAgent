"""按时间推进已部署检测器，发布当前可见评分。"""

# 模块关系：加载冻结后端 → 分窗口更新特征和推理 → 标准评分行与状态快照 → 按事件时间及可用时间查询异常卡；不在工具进程训练模型。

from __future__ import annotations

from detectors.artifacts import verify_prepared_artifact

from baseline.ocr_apt.subgraphs import score_window_subgraphs

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from itertools import groupby
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from typing import Literal
import heapq
import io
import json
import math
import platform
import re
import resource
import time

from gensim.models import FastText, Word2Vec
from pydantic import BaseModel, ConfigDict
import numpy as np
import torch

from config import CORE, as_config
from detectors.artifacts import iter_visible_rows, load_deployment
from detectors.inference import (
    core_score_rows,
    score_is_anomalous,
    load_reconstruction_model,
    reconstruction_rows,
    reconstruction_scores,
)
from detectors.models.temporal import build_model
from detectors.native import FrozenNativeBackend
from env.event_store import BinaryState
from env.schemas import AnomalyCard
from preprocessing.datasets import (
    NativeGraphBuffer,
    Visibility,
    get_node_map,
    get_rel2id,
    source_TEST as TEST,
    source_TRAIN,
    source_TRAIN as TRAIN,
)
from preprocessing.features.ocr_apt import ocr_features
from preprocessing.features.pipeline import gen_relation_onehot
from preprocessing.features.text import (
    cal_word_weight,
    nodlink_features,
    tokenize_label,
)
from preprocessing.graph_data import (
    CollatableTemporalData,
    GraphReindexer,
    LastNeighborLoader,
    compute_tgn_graphs,
    extract_msg_from_data,
    run_reindexing_preprocessing,
)
from runtime_metrics import (
    WINDOW_NS,
    gpu_memory_usage,
    release_gpu_cache,
    measured,
    profile_identity,
    verify_timing_evidence,
)
from storage import digest, file_hash, load_tensor_artifact


# 类型职责：用稳定事件编号查找仍被邻居槽位引用的特征。
class _NeighborColumn:
    """用稳定事件编号查找仍被邻居槽位引用的特征。"""

    # 用途：初始化 _NeighborColumn 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：ids：待读取的内部整数索引集合。
    #       values：待转换、校验或计算的输入值。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, ids, values):
        self.ids, self.values = ids, values

    # 用途：按输入键／索引读取 _NeighborColumn 的对应成员，保留输入索引顺序。
    # 输入：ids：待读取的内部整数索引集合。
    # 返回：self.values[torch.searchsorted(self.ids, ids.cpu())]。
    def __getitem__(self, ids):

        return self.values[torch.searchsorted(self.ids, ids.cpu())]


# 输入：raw：尚未规范化的记录或原始图表示。
#       reindexer：局部节点重编号器。
#       device：计算设备或是否强制使用 CPU。
#       capacity：缓存或内部节点索引的容量。
#       loader_cfg：时序采样与图批处理配置。
#       state：已捕获的运行状态或待恢复快照。
# 返回：[[], [], [[current]]]。
def _tgn_graph(raw, reindexer, device, capacity, loader_cfg, state):
    """沿用原生邻居更新顺序，仅保留有效槽位引用的边特征。"""

    fields = ("src", "dst", "msg", "t", "edge_type")
    offset = state["neighbor_loader"].cur_e_id if state else 0
    saved = state.get("features", {})
    ids = torch.cat(
        [
            saved.get("ids", torch.empty(0, dtype=torch.long)),
            torch.arange(offset, offset + len(raw.src)),
        ]
    )
    values = {
        k: (
            torch.cat([saved[k], getattr(raw, k).cpu()])
            if k in saved
            else getattr(raw, k).cpu()
        )
        for k in fields
    }
    full = SimpleNamespace(**{k: _NeighborColumn(ids, v) for k, v in values.items()})
    current = raw.clone()
    compute_tgn_graphs(
        [[], [], [[current]]],
        full,
        reindexer,
        device,
        capacity,
        loader_cfg,
        raw.x_src.shape[1],
        raw.node_type_src.shape[1],
        state=state,
    )
    retained = state["neighbor_loader"].e_id.cpu().unique()
    retained = retained[retained >= 0]
    positions = torch.searchsorted(ids, retained)
    state["features"] = {
        "ids": retained,
        **{k: v[positions].clone() for k, v in values.items()},
    }
    return [[], [], [[current]]]


# 用途：只捕获有效邻居槽位、边特征及节点缓存，供时序状态恢复。
# 输入：state：已捕获的运行状态或待恢复快照。
# 返回：None；或 字典（neighbors, e_id, cur_e_id, node_feat_cache, node_type_cache,
# features）。
def _neighbor_snapshot(state):
    if not state:
        return None
    loader = state["neighbor_loader"]
    return {
        "neighbors": loader.neighbors.masked_fill(loader.e_id < 0, 0).cpu(),
        "e_id": loader.e_id.cpu(),
        "cur_e_id": loader.cur_e_id,
        "node_feat_cache": state["node_feat_cache"].cpu(),
        "node_type_cache": state["node_type_cache"].cpu(),
        "features": state["features"],
    }


# 用途：把保存的有效邻居和特征缓存重建到指定设备。
# 输入：saved：已捕获的运行状态或待恢复快照。
#       capacity：缓存或内部节点索引的容量。
#       config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       device：计算设备或是否强制使用 CPU。
# 返回：字典；或 字典（neighbor_loader, assoc, node_feat_cache, node_type_cache, features）。
def _restore_neighbors(saved, capacity, config, device):

    if saved is None:
        return {}
    loader = LastNeighborLoader(
        capacity, config.tgn_neighbor_size, directed=config.directed, device=device
    )
    loader.neighbors = saved["neighbors"].to(device).clone()
    loader.e_id = saved["e_id"].to(device).clone()
    loader.cur_e_id = saved["cur_e_id"]
    return {
        "neighbor_loader": loader,
        "assoc": torch.empty(capacity, dtype=torch.long, device=device),
        "node_feat_cache": saved["node_feat_cache"].to(device).clone(),
        "node_type_cache": saved["node_type_cache"].to(device).clone(),
        "features": saved["features"],
    }


# 基于已释放原始事件执行冻结核心模型的因果流式推理。


# ── 原生节点映射 ──
# 将可见节点 UUID 解析为核心模型所需的原始索引与属性。
# 类型职责：按公开边界解析节点原整数索引、类型及属性，供时序后端构造张量。
class CoreNodeResolver:
    # 用途：初始化 CoreNodeResolver 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：dataset：数据分区标识；不能与其他分区的资源混用。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, dataset):
        self.dataset = dataset

    # 用途：查询当前可见节点的原始索引、类型并补齐模型属性字段。
    # 输入：uuid：目标实体记录或 node: 前缀的实体标识。
    #       boundary：当前允许公开数据的 UTC 纳秒上界，右端不含。
    # 返回：(int(index), kind, attrs)。
    def __call__(self, uuid, boundary):

        index, kind, attributes = self.dataset.node_record(uuid, Visibility(boundary))
        attrs = {**attributes, "type": kind}
        attrs["cmd_line"] = attrs.get("cmd", "")
        attrs["remote_ip"] = attrs.get("dst_addr", "")
        attrs["remote_port"] = attrs.get("dst_port", "")
        return int(index), kind, attrs


# ── Velox 与 ORTHRUS 流式后端 ──
# 管理冻结核心模型、原生图状态及流式推理阶段。
# 类型职责：内置时序核心的冻结推理适配器；保存有效邻居状态，不在线更新训练权重。
class FrozenCoreBackend:
    uses_precomputed_scores = False
    update_order = "score_before_update"

    # 用途：初始化 FrozenCoreBackend 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：descriptor：冻结的推理资源和运行参数描述。
    #       node_resolver：按实体标识和公开边界解析节点属性的回调。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, descriptor, node_resolver):

        for name in (
            "weights",
            "word2vec",
            "configuration",
            "calibration",
            "initial_neighbors",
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

        self.graph_buffer = NativeGraphBuffer(
            self.cfg.construction, self.cfg.dataset.test_dates
        )
        self.reset()

    # 用途：重置模型时序状态和事件缓冲。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 neighbor_state, batch_index, window_edges。
    def reset(self):
        saved = load_tensor_artifact(
            self.descriptor["initial_neighbors"]["path"],
            map_location="cpu",
            weights_only=False,
        )
        self.neighbor_state = _restore_neighbors(
            saved,
            self.capacity,
            self.cfg.batching.intra_graph_batching.tgn_last_neighbor,
            self.device,
        )
        self.graph_buffer.reset()
        self.batch_index = 0
        self.window_edges = []
        if self.model is not None:
            self.model.reset_state()

    # 用途：等待设备计算结束以准确计时。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def synchronize(self):
        if str(self.device).startswith("cuda"):

            torch.cuda.synchronize(self.device)

    # 用途：读取后端当前的设备内存使用量。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：gpu_memory_usage(self.device)。
    def memory_usage(self):
        return gpu_memory_usage(self.device)

    # 输入：state：已捕获的运行状态或待恢复快照。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 batch_index, neighbor_state。
    def restore(self, state):
        """恢复窗口末的有效邻居，不重放累计原始图。"""
        if state["identity"] != self.identity:
            raise ValueError("detector checkpoint identity differs")
        self.batch_index = state["batch_index"]
        saved = (
            None
            if state["neighbors"] is None
            else load_tensor_artifact(
                io.BytesIO(state["neighbors"].data),
                map_location="cpu",
                weights_only=False,
            )
        )
        self.neighbor_state = _restore_neighbors(
            saved,
            self.capacity,
            self.cfg.batching.intra_graph_batching.tgn_last_neighbor,
            self.device,
        )
        if self.model is not None:
            self.model.reset_state()
        self.graph_buffer.completed = state["completed_windows"]

    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：字典（identity, neighbors, batch_index, completed_windows）。
    def snapshot(self):
        """冻结权重独立引用；仅序列化后续计算会读取的邻居状态。"""

        blob = None
        if self.neighbor_state:
            stream = io.BytesIO()
            torch.save(_neighbor_snapshot(self.neighbor_state), stream)
            blob = BinaryState(stream.getvalue())
        return {
            "identity": self.identity,
            "neighbors": blob,
            "batch_index": self.batch_index,
            "completed_windows": self.graph_buffer.completed,
        }

    # 用途：把新释放事件交给原生图缓冲并返回完成批次。
    # 输入：start：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    #       end：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    #       edges：当前图窗口的事件边集合。
    # 返回：迭代产出：selected[pos:pos + size]。
    # 状态：更新实例字段 boundary, window_edges, graph_event_max, required, batch_index。
    def native_batches(self, start, end, edges):
        self.boundary = end
        size = self.cfg.batching.intra_graph_batching.edges.intra_graph_batch_size
        for selected, raw in self.graph_buffer.advance(start, end, edges):
            self.window_edges = raw
            self.graph_event_max = max(e.event_ns for e in raw)
            self.required = [e.edge_id for e in raw]
            for pos in range(0, len(selected), size):
                yield selected[pos : pos + size]
                self.batch_index += 1

    # 用途：构造节点标签对应的冻结词向量特征。
    # 输入：kind：当前记录／资源／阶段的类别标识。
    #       attrs：已观察实体的具体属性映射。
    # 返回：zero；或 vector / (np.linalg.norm(vector) + 1e-12)。
    # 状态：更新实例字段 word2vec。
    def _embedding(self, kind, attrs):

        if self.word2vec is None:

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

    # 用途：更新当前原生批次的节点与事件特征。
    # 输入：batch：原生模型计算批次；与工具返回页大小分开。
    # 返回：None；或 字典（graph, raw, edges）。
    def feature_update(self, batch):
        if not batch:
            return None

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

    # 用途：对当前批次执行冻结模型前向评分。
    # 输入：features：当前模型或预处理阶段使用的图／特征对象。
    # 返回：[]；或 result.detach().cpu().tolist()。
    # 状态：更新实例字段 model。
    def infer(self, features):
        if features is None:
            return []

        if self.model is None:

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

    # 用途：推进推理后的原生时序模型状态。
    # 输入：features：当前模型或预处理阶段使用的图／特征对象；本实现不读取此参数，保留统一回调／协议签名。
    #       scores：检测器输出的异常分数；不是恶意标签或置信概率；本实现不读取此参数，保留统一回调／协议签名。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def update_state(self, features, scores):
        # 邻居已在构图阶段按原生顺序更新；失败时由窗口恢复边界重新计算。
        pass

    # 用途：将当前推理结果转换为带源事件关联的评分行。
    # 输入：features：当前模型或预处理阶段使用的图／特征对象。
    #       scores：检测器输出的异常分数；不是恶意标签或置信概率。
    # 返回：[]；或 core_score_rows(features['edges'], scores,
    # self.calibration['sorted_benign_scores'], self.descriptor['template_id'],
    # self.required, self.graph_even…。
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
# 类型职责：加载冻结检测资源并按公开范围查询评分，统一管理后端状态与身份。
class FrozenDetectorRegistry:
    """Background frozen detector clock; Agent queries never execute a model."""

    # 用途：初始化 FrozenDetectorRegistry 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：partition：数据分区标识；不能与其他分区的资源混用。
    #       artifacts：已经发布的评分或模型资源集合。
    #       templates：检测器公开目录及其模板定义；默认 None。
    #       runtime_descriptors：检测器到冻结推理描述的映射；默认 None。
    #       profile：方法配置、执行配置或正常统计参照，按当前组件区分；默认 'warm_cached'。
    #       hardware_profile：实际测量的硬件与并发执行配置；默认 None。
    #       concurrency_profile：实际测量的硬件与并发执行配置；默认 None。
    #       timing_evidence：已核验的耗时测量证据；默认 None。
    #       backends：检测器标识到推理后端的映射；默认 None。
    #       qualification_mode：是否处于训练诊断或独立准入核验模式；默认 False。
    #       training_diagnostic：是否处于训练诊断或独立准入核验模式；默认 False。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(
        self,
        partition,
        artifacts,
        templates=None,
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
        self.templates = dict(CORE if templates is None else templates)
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

    # 用途：清空释放窗口、评分与后端运行状态。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 end, windows, rows。
    def reset(self):
        self.end = None
        self.windows = []
        self.rows = {k: [] for k in self.artifacts}
        for backend in self.backends.values():
            backend.reset()

    # 用途：捕获恢复所需的当前状态，交给调用方持久化，不推进数据窗口。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：字典（registry_hash, profile_hash, end, backends）。
    def snapshot(self):
        return {
            "registry_hash": self.hash,
            "profile_hash": self.profile_hash,
            "end": self.end,
            "backends": {key: value.snapshot() for key, value in self.backends.items()},
        }

    # 用途：从调用方提供的快照还原状态，并执行本实现的身份或一致性检查。
    # 输入：state：已捕获的运行状态或待恢复快照。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 end。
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

    # 用途：返回当前组件实际公开的能力元数据，供装配和上下文目录使用。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：按推导式筛选／映射后的列表。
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

    # 用途：推进所有检测器并释放当前窗口可见的评分。
    # 输入：start_ns：窗口或任务左端，UTC 整数纳秒。
    #       end_ns：窗口或任务右端，UTC 整数纳秒且不包含该时刻。
    #       edges：当前图窗口的事件边集合。
    # 返回：telemetry。
    # 状态：更新实例字段 rows, end, windows。
    def advance_window(self, start_ns, end_ns, edges):

        if (
            end_ns - start_ns != WINDOW_NS
            or start_ns % WINDOW_NS
            or self.end is not None
            and start_ns < self.end
        ):
            raise ValueError("detector requires ordered complete UTC 900s windows")
        edges = tuple(edges)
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
        self.rows = {}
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
            self.rows[key] = compact
        self.end = end_ns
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

    # 用途：按查询范围、公开上界和续页位置返回当前可读结果。
    # 输入：detector_id：当前检测器或算法实现标识。
    #       start：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    #       end：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    #       visible：携带公开时间上界的 Visibility 对象。
    #       call_id：本次工具调用的审计标识。
    #       limit：本次读取／处理的数量限制；其具体单位由当前函数定义；默认 None。
    # 返回：cards。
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
# 类型职责：以声明字段保存 PublicMetadata 配置／状态；字段含义见下方逐项说明。
class PublicMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # 字段：granularity — 评分对象粒度：边、节点、局部子图或实体窗口。
    granularity: Literal["edge", "node", "local_subgraph", "entity_window"]
    # 字段：anomaly_view — 检测方法的异常视角描述。
    anomaly_view: str
    # 字段：feature_view — 当前检测器采用的特征视角。
    feature_view: str
    # 字段：description — 显示标签或阶段说明。
    description: str = ""
    # 字段：supported_partitions — 该方法声明支持的数据分区。
    supported_partitions: list[str]


# 用途：加载冻结且不含攻击标签的检测器准入目录，并核对预期哈希。
# 输入：path：待读取、写入或核验的路径。
#       expected_hash：调用方声明的预期内容身份。
# 返回：templates。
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
# 用途：测量窗口内特征更新、推理、状态更新和评分生成耗时。
# 输入：backend：实际执行特征更新、推理和快照的检测后端。
#       detector_id：当前检测器或算法实现标识。
#       start：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
#       end：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
#       edges：当前图窗口的事件边集合。
# 返回：(rows, {'detector_id': detector_id, 'edge_count': len(edges), 'total_ms':
# (time.perf_counter_ns() - began) / 1000000.0, **backend.metrics})；或 (rows, telemetry)。
def measure_window(backend, detector_id, start, end, edges):
    if isinstance(backend, FrozenNativeBackend):
        began = time.perf_counter_ns()
        rows = backend.advance_window(start, end, edges)
        return rows, {
            "detector_id": detector_id,
            "edge_count": len(edges),
            "total_ms": (time.perf_counter_ns() - began) / 1e6,
            **backend.metrics,
        }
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
    for batch_index, batch in enumerate(backend.native_batches(start, end, edges)):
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
            with measured(
                "detector." + key, detector_id=detector_id, batch=batch_index
            ):
                t = time.perf_counter_ns()
                results[key] = function()
                backend.synchronize()
                phases[key] += (time.perf_counter_ns() - t) / 1e6
        rows.extend(results["materialization_ms"])
    # 空窗口仍提交进度，不为需要非空图的模型伪造输入。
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


# OCR采样与VAE使用PyTorch随机流；后端独立保存，回滚不改变下一次评分。
_RECONSTRUCTION_RNG_LOCK = Lock()


# ── OCR-APT 与 NODLINK 流式后端 ──
# 类型职责：从已释放事件构图、生成特征并执行冻结 OCR-APT/NODLINK 模型。
class FrozenReconstructionBackend:
    """从已释放事件构图、生成特征并执行冻结 OCR-APT/NODLINK 模型。"""

    uses_precomputed_scores = False
    update_order = "score_before_update"

    # 用途：初始化 FrozenReconstructionBackend 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：descriptor：冻结的推理资源和运行参数描述。
    #       dataset：数据分区标识；不能与其他分区的资源混用。
    # 返回：None；依赖引用与初始状态保存在实例上。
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
            torch.manual_seed(descriptor["seed"])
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

    # 用途：为新任务重置模型和可见数据状态。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 end, cpu_rng, cuda_rng。
    def reset(self):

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

    # 用途：保存可恢复的运行状态。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：字典（identity, end, completed_windows, cpu_rng, cuda_rng）。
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

    # 用途：从已保存状态恢复模型或环境。
    # 输入：state：已捕获的运行状态或待恢复快照。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 end, cpu_rng, cuda_rng。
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

    # 用途：等待设备计算完成以形成可靠时间边界。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def synchronize(self):
        if str(self.device).startswith("cuda"):

            torch.cuda.synchronize(self.device)

    # 用途：报告模型状态的内存用量。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：gpu_memory_usage(self.device)。
    def memory_usage(self):
        return gpu_memory_usage(self.device)

    # 用途：按照原生模型边界读取事件批次。
    # 输入：start：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    #       end：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    #       edges：当前图窗口的事件边集合。
    # 返回：迭代产出：(start, end, tuple(selected), end, [e.edge_id for e in raw])；或 (bucket *
    # self.interval, (bucket + 1) * self.interval, rows, (bucket + 1) * self.interval,
    # [e.edge_id for e in rows])。
    # 状态：更新实例字段 end。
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

    # 用途：更新下一批所需的特征状态。
    # 输入：batch：原生模型计算批次；与工具返回页大小分开。
    # 返回：(data, metadata, view['edges'])；或 nodlink_features(view, self.reference)。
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

    # 用途：执行当前批次的真实模型评分。
    # 输入：features：当前模型或预处理阶段使用的图／特征对象。
    # 返回：scores。
    # 状态：更新实例字段 cpu_rng, cuda_rng。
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

    # 用途：将当前事件写入后续推理状态。
    # 输入：features：当前模型或预处理阶段使用的图／特征对象；本实现不读取此参数，保留统一回调／协议签名。
    #       scores：检测器输出的异常分数；不是恶意标签或置信概率；本实现不读取此参数，保留统一回调／协议签名。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def update_state(self, features, scores):
        # 本方法每个完整窗口独立构图；不在测试流上拟合或改变冻结模型。
        pass

    # 用途：把本批模型分数转成带实体、事件依赖及可用时间的标准评分行。
    # 输入：features：当前模型或预处理阶段使用的图／特征对象。
    #       scores：检测器输出的异常分数；不是恶意标签或置信概率。
    # 返回：score_window_subgraphs(rows, features[1], features[2],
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
                self.descriptor["seed"],
                self.threshold,
                self.calibration,
            )
        return rows


# ── 后端装配 ──
# 用途：仅从部署资源加载冻结后端，不执行拟合流程。
# 输入：descriptors：冻结的推理资源和运行参数描述。
#       dataset：数据分区标识；不能与其他分区的资源混用。
# 返回：result。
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
        if descriptor["kind"] == "core":
            backend = FrozenCoreBackend(descriptor, CoreNodeResolver(dataset))
        elif descriptor["kind"] == "reconstruction":
            backend = FrozenReconstructionBackend(descriptor, dataset)
        else:
            raise ValueError(
                "native cold backend is not implemented/admitted for this descriptor"
            )
        backend.descriptor_hash = digest(descriptor)
        result[detector_id] = backend
    return result
