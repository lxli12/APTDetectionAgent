"""冻结检测器的常驻窗口执行、资源装载和状态恢复。"""

import argparse
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
from io import BytesIO
from itertools import groupby
import json
from multiprocessing import Pipe
from multiprocessing.connection import Connection
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

from gensim.models import Word2Vec
import numpy as np
import torch
from yacs.config import CfgNode

from apt_detection_agent.detectors.artifacts import detector_resource_paths
from apt_detection_agent.detectors.features import orthrus as features
from apt_detection_agent.detectors.features.nodlink import project_event, project_node
from apt_detection_agent.detectors.features.ocr_apt import ocr_features
from apt_detection_agent.detectors.features.velox import VeloxFeatures
from apt_detection_agent.detectors.features.flash import FlashFeatures
from apt_detection_agent.detectors.features.magic import MagicFeatures
from apt_detection_agent.detectors.features.provfusion import ProvFusionFeatures
from apt_detection_agent.detectors.interface import BatchedDetector, WindowResult
from apt_detection_agent.detectors.inference import load_ocr_model, ocr_score_rows, ocr_scores
from apt_detection_agent.detectors.models import orthrus as model
from apt_detection_agent.detectors.models.nodlink import NodlinkGraph, VariationalAutoencoder
from apt_detection_agent.detectors.models.velox import VeloxModel
from apt_detection_agent.detectors.models.flash import FlashModel, flash_scores
from apt_detection_agent.detectors.models.magic import MagicKNN, MagicModel
from apt_detection_agent.detectors.models.provfusion import ProvFusionModel, ProvFusionKNN, ProvFusionVoting, provfusion_scores
from apt_detection_agent.detectors.models.ocr_subgraphs import score_window_subgraphs
from apt_detection_agent.environment.event_store import BinaryState
from apt_detection_agent.preprocessing.events import Edge, NODE_TYPES
from apt_detection_agent.preprocessing.graphs import NativeGraphBuffer
from apt_detection_agent.preprocessing.runtime import require_tokenizer_resources
from apt_detection_agent.utils.configuration import MethodPaths, SEED, resource_root, cuda_process_environment, CUDA_ALLOWED_ENV, CUDA_RNG_ENV, ResumeStateMismatch
from apt_detection_agent.utils.runtime import measure_resources, log_tqdm, release_gpu_cache, capture_cuda_rng, restore_cuda_rng

def runtime_descriptor(method, root, store, options):
    """推理资源来自已训练目录，设备和等待预算由配置给出。"""
    options = {
        **options,
        "resources": MethodPaths.from_method_directory(root).detector_resources(),
        "python": options.get("python") or sys.executable,
    }
    return {
        "kind": "native",
        "method": method,
        "training_root": str(root),
        **({"graph_store": str(store)} if store is not None else {}),
        **options,
    }


class DetectorWorker:
    """通过常驻本地进程推进冻结检测器，避免逐窗重载模型。"""

    uses_precomputed_scores = False

    def __init__(self, descriptor, dataset, *, device=None):
        """在本次指定设备启动常驻进程，保留冻结描述及随机状态的原始卡号。"""
        began = time.perf_counter()
        self.descriptor = deepcopy(descriptor)
        self.resource_paths = detector_resource_paths(descriptor)
        self.dataset = dataset
        runtime_device = descriptor["device"] if device is None else device
        scope = cuda_process_environment((runtime_device,), rng_devices=(descriptor["device"],) if device is not None else None)
        parent, child = Pipe()
        self.connection = parent
        root = resource_root()
        environment = {
            **os.environ,
            **scope,
            CUDA_ALLOWED_ENV: scope["CUDA_VISIBLE_DEVICES"],
            "PYTHONPATH": os.pathsep.join(filter(None, (str(root), os.environ.get("PYTHONPATH")))),
            "PYTHONHASHSEED": str(SEED),
        }
        if descriptor.get("blas_coretype"):
            environment["OPENBLAS_CORETYPE"] = descriptor["blas_coretype"]
        log = Path(descriptor["log_path"])
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as stream:
            self.process = subprocess.Popen(
                [descriptor["python"], "-m", "apt_detection_agent.detectors.native", "--worker-fd", str(child.fileno())],
                pass_fds=(child.fileno(),),
                env=environment,
                stdout=stream,
                stderr=stream,
            )
        child.close()
        self.connection.send(descriptor)
        try:
            self.loading = self._receive(descriptor["startup_timeout_seconds"])
            self.loading["startup_seconds"] = time.perf_counter() - began
            self.loading["physical_device"] = f"cuda:{environment['CUDA_VISIBLE_DEVICES']}" if runtime_device.startswith("cuda") else runtime_device
        except BaseException:
            self.close()
            raise

    def reset(self):
        """通知模型恢复初始推理状态。"""
        self._request("reset")

    def advance_window(self, start, end, edges) -> WindowResult:
        """获取当前窗口可见节点属性，发送原始事件并返回分数和开销。"""
        began = time.perf_counter_ns()
        nodes = {
            uuid: self.dataset.node_attributes(uuid).model_dump() for uuid in sorted({n for e in edges for n in (e.src_uuid, e.dst_uuid)})
        }
        response = self._request("window", (start, end, [e.model_dump() for e in edges], nodes))
        return WindowResult(
            response["rows"], {**response["metrics"], "edge_count": len(edges), "total_ms": (time.perf_counter_ns() - began) / 1e6}
        )

    def snapshot(self):
        """取得推理状态的二进制快照，交由环境统一保存。"""
        return {"state": BinaryState(self._request("snapshot"))}

    def restore(self, state):
        """将环境保存的二进制状态恢复到常驻模型。"""
        self._request("restore", state["state"].data)

    def close(self):
        """结束常驻进程并关闭连接，超时后终止进程。"""
        if self.process.poll() is None:
            try:
                self.connection.send(("close", None))
                self.process.wait(timeout=self.descriptor["shutdown_timeout_seconds"])
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.process.terminate()
                self.process.wait()
        self.connection.close()

    def _request(self, operation, value=None):
        """发送一次状态或窗口操作，并等待其结果。"""
        self.connection.send((operation, value))
        return self._receive(self.descriptor["request_timeout_seconds"])

    def _receive(self, timeout):
        """在指定时限内接收执行结果，并向调用方传播工作进程错误。"""
        if not self.connection.poll(timeout):
            raise TimeoutError(f"Native detector {self.descriptor['method']} did not respond; pid={self.process.pid}")
        response = self.connection.recv()
        if "error" in response:
            error_type = ResumeStateMismatch if response.get("resume_mismatch") else RuntimeError
            raise error_type(response["error"])
        return response["result"]


def capture_rng():
    """记录 CPU 和当前检测器设备的随机状态，不初始化其他显卡。"""
    devices = (torch.cuda.current_device(),) if torch.cuda.is_initialized() else ()
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(), capture_cuda_rng(devices))


def restore_rng(state):
    """恢复随机状态，使随机推理在恢复后沿同一路径继续。"""
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2].cpu())
    devices = (torch.cuda.current_device(),) if torch.cuda.is_initialized() else ()
    restore_cuda_rng(state[3], devices)


def _worker(connection, descriptor):
    """装载一种冻结模型，循环处理窗口、重置与快照请求。"""
    log = Path(descriptor["log_path"])
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
        try:
            device = "cuda:0" if descriptor["device"].startswith("cuda") else descriptor["device"]
            execution_descriptor = {**descriptor, "device": device}
            if descriptor["method"] in {"velox", "orthrus", "provfusion"}:
                require_tokenizer_resources()
            torch.set_num_threads(descriptor["cpu_threads"])
            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            if device.startswith("cuda"):
                torch.cuda.set_device(torch.device(device))
            with measure_resources(device) as loading:
                constructor = {
                    "nodlink": NodlinkRuntime,
                    "orthrus": OrthrusRuntime,
                    "velox": VeloxRuntime,
                    "ocr_apt": OCRRuntime,
                    "flash": FlashRuntime,
                    "magic": MagicRuntime,
                    "provfusion": ProvFusionRuntime,
                }[descriptor["method"]]
                model = constructor(descriptor, device=device) if descriptor["method"] == "ocr_apt" else constructor(execution_descriptor)
            connection.send({"result": {**loading, "worker_pid": os.getpid()}})
            while True:
                operation, value = connection.recv()
                if operation == "close":
                    break
                try:
                    if operation == "window":
                        with measure_resources(device) as cost:
                            rows = model.advance_window(*value)
                        result = {
                            "rows": rows,
                            "metrics": {
                                "worker_pid": os.getpid(),
                                "resource_scope": "dedicated_detector_process",
                                **cost,
                                "input_coverage": model.coverage,
                            },
                        }
                    elif operation == "snapshot":
                        result = model.snapshot()
                    elif operation == "restore":
                        result = model.restore(value)
                    elif operation == "reset":
                        result = model.reset()
                    else:
                        raise ValueError("Unknown native inference operation")
                    release_gpu_cache(torch)
                    connection.send({"result": result})
                except Exception as error:
                    connection.send({"error": traceback.format_exc(), "resume_mismatch": isinstance(error, ResumeStateMismatch)})
        except Exception as error:
            connection.send({"error": traceback.format_exc(), "resume_mismatch": isinstance(error, ResumeStateMismatch)})
        finally:
            connection.close()


class OCRRuntime(BatchedDetector):
    """由当前已释放事件构图，执行冻结 OCR-APT 类型网络与子图关联。"""

    uses_precomputed_scores = False
    update_order = "score_before_update"

    def __init__(self, descriptor, *, device=None):
        """按冻结资源路径装载模型，内部 CUDA 编号只用于本次计算。"""
        self.descriptor = deepcopy(descriptor)
        self.resource_paths = detector_resource_paths(descriptor)
        self.nodes = {}
        self.interval = descriptor["window_ns"]
        calibration = json.loads(Path(descriptor["resources"]["calibration"]["path"]).read_text())
        self.calibration = calibration["sorted_benign_scores"]
        self.threshold = calibration["threshold"]
        with torch.random.fork_rng():
            torch.manual_seed(SEED)
            execution_descriptor = descriptor if device is None else {**descriptor, "device": device}
            self.model = load_ocr_model(execution_descriptor)
        self.device = self.model.device
        self.graph_buffer = None
        if descriptor.get("graph_mode") == "pidsmaker":
            self.graph_buffer = NativeGraphBuffer(
                SimpleNamespace(time_window_size=self.interval / 60000000000, fuse_edge=True), descriptor["test_dates"]
            )
        self.reset()

    def reset(self):
        """恢复图缓冲、时间进度及固定种子的随机状态。"""
        self.end = None
        if self.graph_buffer is not None:
            self.graph_buffer.reset()
        self.cpu_rng = torch.Generator().manual_seed(SEED).get_state()
        self.cuda_rng = torch.Generator(device=self.device).manual_seed(SEED).get_state() if str(self.device).startswith("cuda") else None

    def snapshot(self):
        """保存当前窗口、图缓冲进度及独立随机状态。"""
        return _serialize(
            {
                "resource_paths": self.resource_paths,
                "end": self.end,
                "completed_windows": (self.graph_buffer.completed if self.graph_buffer else 0),
                "cpu_rng": self.cpu_rng.tolist(),
                "cuda_rng": (self.cuda_rng.tolist() if self.cuda_rng is not None else None),
            }
        )

    def restore(self, state):
        """按已记录的资源路径恢复；旧快照仅恢复状态，资源仍由冻结配置指定。"""
        state = _deserialize(state)
        if "resource_paths" in state and state["resource_paths"] != self.resource_paths:
            raise ResumeStateMismatch("OCR snapshot resource paths differ")
        self.end = state["end"]
        if self.graph_buffer is not None:
            self.graph_buffer.completed = state["completed_windows"]
        self.cpu_rng = torch.tensor(state["cpu_rng"], dtype=torch.uint8)
        self.cuda_rng = torch.tensor(state["cuda_rng"], dtype=torch.uint8) if state["cuda_rng"] is not None else None

    def synchronize(self):
        """等待本后端 CUDA 操作完成以获得准确阶段耗时。"""
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize(self.device)

    def advance_window(self, start, end, edges, nodes):
        """在独立进程内处理完整窗口，并记录原始事件覆盖量。"""
        self.nodes = nodes
        self.coverage = {"input_events": len(edges)}
        return super().advance_window(start, end, [Edge.model_construct(**edge) for edge in edges]).rows

    def native_batches(self, start, end, edges):
        """按冻结构图规则生成当前完整窗口的原生批次。"""
        if start % self.interval or end % self.interval or end <= start or (self.end is not None and start < self.end):
            raise ValueError("ordered complete feature windows required")
        edges = tuple(edges)
        if any((not start <= e.event_ns < end for e in edges)):
            raise ValueError("future/outside-window event")
        if list(edges) != sorted(edges, key=lambda e: (e.event_ns, e.edge_id)):
            raise ValueError("unordered OCR input")
        if len({e.edge_id for e in edges}) != len(edges):
            raise ValueError("duplicate OCR input")
        if self.graph_buffer is not None:
            for selected, raw in self.graph_buffer.advance(start, end, edges):
                yield (start, end, tuple(selected), end, [e.edge_id for e in raw])
        else:
            for bucket, rows in groupby(edges, key=lambda e: e.event_ns // self.interval):
                rows = tuple(rows)
                yield (bucket * self.interval, (bucket + 1) * self.interval, rows, (bucket + 1) * self.interval, [e.edge_id for e in rows])
        self.end = end

    def feature_update(self, batch):
        """将可见事件和节点转换为训练词表对应的 OCR 特征。"""
        start, end, edges, release_end, required = batch
        nodes = [self.nodes[uuid] for uuid in sorted({n for e in edges for n in (e.src_uuid, e.dst_uuid)})]
        view = {
            "partition": self.descriptor["partition"],
            "split": "test",
            "start_ns": start,
            "end_ns": end,
            "available_ns": release_end,
            "input_edge_ids": required,
            "source_id": self.descriptor["source_id"],
            "relation_vocabulary": self.descriptor["relation_vocabulary"],
            "nodes": nodes,
            "edges": [e.model_dump() for e in edges],
        }
        data, metadata = ocr_features(view, self.descriptor["time_bounds"])
        return (data, metadata, view["edges"])

    def infer(self, features):
        """在独立随机状态下执行冻结网络，随后保存本后端随机进度。"""
        devices = [torch.device(self.device)] if self.cuda_rng is not None else []
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(self.cpu_rng)
            if self.cuda_rng is not None:
                torch.cuda.set_rng_state(self.cuda_rng, self.device)
            scores = ocr_scores(self.model, features[0])
            self.cpu_rng = torch.get_rng_state()
            if self.cuda_rng is not None:
                self.cuda_rng = torch.cuda.get_rng_state(self.device)
        return scores

    def update_state(self, features, scores):
        """冻结网络不更新权重、中心或半径。"""
        pass

    def materialize_rows(self, features, scores):
        """将节点分数转换为当前窗口异常子图与原始事件引用。"""
        rows = ocr_score_rows(scores, features[1], self.calibration)
        return score_window_subgraphs(rows, features[1], features[2], self.descriptor["subgraphs"], self.threshold, self.calibration)


class MagicRuntime:
    """供独立评估复用冻结 MAGIC 网络及正常 kNN 参照，不继承测试图状态。"""

    def __init__(self, descriptor):
        """一次性装载模型、训练标准化统计和完整正常参照索引。"""
        self.d = descriptor
        self.device = torch.device(descriptor["device"])
        cfg = descriptor["algorithm"]
        self.features = MagicFeatures(cfg["node_types"], cfg["relation_vocabulary"])
        self.model = MagicModel(cfg).to(self.device)
        self.model.load_state_dict(torch.load(descriptor["resources"]["weights"]["path"], map_location=self.device, weights_only=True))
        self.model.eval()
        self.detector = MagicKNN(cfg["knn"], descriptor["cpu_threads"]).load(descriptor["resources"]["state"]["path"])
        self.reset()

    def reset(self):
        """清空窗口位置，固定训练参照和网络保持只读。"""
        self.end = None
        self.coverage = {"input_events": 0, "scored_nodes": 0, "graph_edges": 0}

    @torch.no_grad()
    def advance_window(self, start, end, edges, nodes):
        """对完整可见窗口编码并执行 kNN，发布带原始事件身份的节点分数。"""
        self.end = end
        self.coverage = {"input_events": len(edges), "scored_nodes": 0, "graph_edges": 0}
        if not edges:
            return []
        observed = [Edge.model_construct(**edge) for edge in edges]
        graph, uuids = self.features.encode(observed, nodes)
        scores = self.detector.score(self.model.embed(graph.to(self.device)).cpu().numpy())
        self.coverage.update(scored_nodes=len(uuids), graph_edges=graph.num_edges)
        return _node_score_rows(
            observed,
            uuids,
            scores.tolist(),
            self.d["threshold"],
            end,
            "Frozen MAGIC embedding kNN distance relative to the benign training reference.",
            inclusive=False,
        )

    def snapshot(self):
        """仅保存窗口位置，网络和 kNN 参照不复制到续算状态。"""
        return _serialize({"end": self.end})

    def restore(self, payload):
        """恢复窗口位置，后续评分仍使用同一冻结正常参照。"""
        self.end = _deserialize(payload)["end"]


class ProvFusionRuntime:
    """冻结双 GMAE、正常近邻与三路分位，逐十五分钟窗口发布七路投票。"""

    def __init__(self, descriptor):
        """一次性装载权重、词表、近邻参照和阈值，不导入 DGL 或拟合测试数据。"""
        self.d = descriptor
        self.device = torch.device(descriptor["device"])
        cfg = descriptor["algorithm"]
        resources = descriptor["resources"]
        text = Word2Vec.load(str(Path(resources["features"]["path"]) / "feature_word2vec.model"))
        self.features = ProvFusionFeatures(CfgNode(cfg), {}, text=text)
        self.model = ProvFusionModel(cfg).to(self.device)
        self.model.load_state_dict(torch.load(resources["weights"]["path"], map_location=self.device, weights_only=True))
        self.model.eval()
        calibration = json.loads(Path(resources["calibration"]["path"]).read_text())
        with np.load(resources["state"]["path"]) as reference:
            self.structure_knn = ProvFusionKNN(reference["structure"], cfg["knn"], self.device)
            self.attribute_knn = ProvFusionKNN(reference["attribute"], cfg["knn"], self.device)
            self.voting = ProvFusionVoting(
                [reference[f"distribution_{index}"] for index in range(3)], cfg["voting"], calibration["dimension_thresholds"]
            )
        self.reset()

    def reset(self):
        """只清空窗口游标，网络及正常参照保持冻结。"""
        self.end = None
        self.coverage = {"input_events": 0, "scored_nodes": 0, "graph_edges": 0}

    @torch.no_grad()
    def advance_window(self, start, end, edges, nodes):
        """对当前公开窗口执行作者三视图评分，保留原始事件与判定边界。"""
        self.end = end
        self.coverage = {"input_events": len(edges), "scored_nodes": 0, "graph_edges": 0}
        if not edges:
            return []
        observed = [Edge.model_construct(**edge) for edge in edges]
        graph, uuids = self.features.encode(observed, nodes)
        graph = graph.to(self.device)
        scores = provfusion_scores(self.model, graph, self.structure_knn, self.attribute_knn)
        votes, flags, normalized = self.voting.predict(scores)
        rows = _node_score_rows(observed, uuids, votes.tolist(), self.d["threshold"], end, "", inclusive=True)
        for index, row in enumerate(rows):
            row["observation"] = (
                f"ProvFusion raw [structure,attribute,causal]={scores[index].tolist()}; "
                f"benign percentiles={normalized[index].tolist()}; seven votes={flags[index].astype(int).tolist()}; "
                f"anomalous when votes >= {self.d['threshold']}."
            )
        self.coverage.update(scored_nodes=len(uuids), graph_edges=graph.num_edges)
        return rows

    def snapshot(self):
        """保存窗口位置，不复制冻结词向量、网络或训练参照。"""
        return _serialize({"end": self.end})

    def restore(self, payload):
        """恢复已提交窗口位置，后续窗口仍使用相同冻结资源。"""
        self.end = _deserialize(payload)["end"]


class FlashRuntime:
    """用冻结 FLASH 词表和完整模型快照评分当前可见窗口。"""

    def __init__(self, descriptor):
        """一次性装载正常训练资源，不建立跨窗口嵌入数据库。"""
        self.d = descriptor
        self.device = torch.device(descriptor["device"])
        self.features = FlashFeatures(
            descriptor["algorithm"], NODE_TYPES, Word2Vec.load(str(Path(descriptor["resources"]["features"]["path"]) / "word2vec.model"))
        )
        self.model = FlashModel(descriptor["algorithm"], len(NODE_TYPES)).to(self.device)
        weights = torch.load(descriptor["resources"]["weights"]["path"], map_location="cpu", weights_only=True)
        self.snapshots = weights["snapshots"]
        self.reset()

    def reset(self):
        """清空窗口游标；当前窗特征不继承上一窗或未来语料。"""
        self.end = None
        self.coverage = {"input_events": 0, "scored_nodes": 0}

    @torch.no_grad()
    def advance_window(self, start, end, edges, nodes):
        """逐快照重算当前图嵌入，发布节点类型预测线索和原始事件引用。"""
        self.end = end
        self.coverage = {"input_events": len(edges), "scored_nodes": 0}
        if not edges:
            return []
        observed = [Edge.model_construct(**edge) for edge in edges]
        graph, uuids = self.features.encode(observed, nodes)
        scores = flash_scores(self.model, self.snapshots, graph.to(self.device), self.d["algorithm"]).cpu().tolist()
        self.coverage["scored_nodes"] = len(uuids)
        return _node_score_rows(
            observed,
            uuids,
            scores,
            self.d["threshold"],
            end,
            "Frozen FLASH node-type prediction across all training snapshots; score 1 means no snapshot accepted the observed type at the fixed confidence threshold.",
            inclusive=True,
        )

    def snapshot(self):
        """只保存窗口游标，冻结词向量与模型快照不重复写入检查点。"""
        return _serialize({"end": self.end})

    def restore(self, payload):
        """恢复窗口游标；当前窗口评分不依赖历史图状态。"""
        self.end = _deserialize(payload)["end"]


class VeloxRuntime:
    """用冻结 VELOX 特征和权重逐窗评分，不继承训练或未来窗口的数据。"""

    def __init__(self, descriptor):
        """装载训练词向量、网络和正常验证集阈值。"""
        self.d = descriptor
        root = Path(descriptor["training_root"])
        self.device = torch.device(descriptor["device"])
        cfg = descriptor["algorithm"]
        self.features = VeloxFeatures(
            cfg, _native_ids(descriptor["graph_store"]), descriptor["partition"], Word2Vec.load(str(root / "features/word2vec.model"))
        )
        self.model = VeloxModel(
            cfg["text"]["dimensions"] + len(self.features.node_types),
            cfg["model"]["output_dim"],
            len(self.features.relations),
            cfg["model"]["projection_factor"],
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(Path(descriptor["resources"]["weights"]["path"]), map_location=self.device, weights_only=True)
        )
        self.model.eval()
        self.initial_node_ids = self.features.node_ids.copy()
        self.reset()

    def reset(self):
        """清除窗口游标；文本缓存仅包含冻结资源的确定性计算结果。"""
        self.features.node_ids.clear()
        self.features.node_ids.update(self.initial_node_ids)
        self.end = None
        self.coverage = {"input_events": 0, "fused_events": 0}

    @torch.no_grad()
    def advance_window(self, start, end, edges, nodes):
        """只编码当前窗口可见边，并发布对应原始边的异常分数。"""
        self.end = end
        if not edges:
            self.coverage = {"input_events": 0, "fused_events": 0}
            return []
        graph, ordered = self.features.encode([Edge.model_construct(**edge) for edge in edges], nodes)
        self.coverage = {"input_events": len(edges), "fused_events": len(ordered)}
        scores = torch.cat([self.model(batch, inference=True).cpu() for batch in self.features.batches(graph, self.device)]).tolist()
        return edge_score_rows(ordered, scores, self.d["threshold"], end)

    def snapshot(self):
        """记录无跨窗神经状态模型的窗口游标。"""
        return _serialize({"end": self.end, "node_ids": self.features.node_ids})

    def restore(self, payload):
        """恢复已完成窗口的位置，后续窗口继续使用同一冻结模型。"""
        saved = _deserialize(payload)
        self.features.node_ids.clear()
        self.features.node_ids.update(saved["node_ids"])
        self.end = saved["end"]


def _node_score_rows(edges, uuids, scores, cutoff, end, observation, *, inclusive):
    """为节点方法统一保留完整原始事件引用与各自的阈值边界语义。"""
    evidence = defaultdict(list)
    for edge in edges:
        evidence[edge.src_uuid].append(edge)
        if edge.dst_uuid != edge.src_uuid:
            evidence[edge.dst_uuid].append(edge)
    return [
        {
            "node_uuids": [uuid],
            "edge_ids": [edge.edge_id for edge in evidence[uuid]],
            "event_ns": evidence[uuid][-1].event_ns,
            "score_event_time": evidence[uuid][-1].event_ns,
            "event_time_min": evidence[uuid][0].event_ns,
            "event_time_max": evidence[uuid][-1].event_ns,
            "available_ns": end,
            "score": score,
            "percentile": None,
            "is_anomalous": score >= cutoff if inclusive else score > cutoff,
            "observation": observation,
        }
        for uuid, score in zip(uuids, scores)
    ]


def edge_score_rows(edges, scores, cutoff, end):
    """统一保留边级分数的公开 UUID、事件时间及窗口发布时间。"""
    return [
        {
            "node_uuids": [edge.src_uuid, edge.dst_uuid],
            "edge_ids": [edge.edge_id],
            "event_ns": edge.event_ns,
            "score_event_time": edge.event_ns,
            "event_time_min": edge.event_ns,
            "event_time_max": edge.event_ns,
            "available_ns": end,
            "score": score,
            "percentile": None,
            "is_anomalous": score > cutoff,
        }
        for edge, score in zip(edges, scores, strict=True)
    ]


class OrthrusRuntime:
    """调用作者网络和批处理，输入只包含当前窗口及已观察邻居特征。"""

    def __init__(self, descriptor):
        """装载冻结词向量、检查点路径和公开节点编号。"""
        self.d = descriptor
        self.root = Path(descriptor["training_root"])
        self.device = torch.device(descriptor["device"])
        cfg_values = descriptor["algorithm"]
        self.cfg = CfgNode(cfg_values)
        self.cfg.dataset.name = descriptor["partition"]
        self.ids = _native_ids(descriptor["graph_store"])
        self.capacity = len(self.ids)
        self.checkpoint = Path(descriptor["resources"]["weights"]["path"])
        self.text = Word2Vec.load(str(Path(descriptor["resources"]["features"]["path"]) / "feature_word2vec.model"))
        self.feature_encoder = features.OrthrusFeatures(self.cfg, self.ids, self.text, descriptor["fuse_edges"])
        self.model = None
        self.initial = None
        self.reset()

    def reset(self):
        """恢复训练末尾邻居状态，并仅播放正常验证窗口完成预热。"""
        if self.initial is not None:
            self.restore(self.initial)
            return
        fields = self.cfg.detection.gnn_training.encoder.edge_features
        self.history = {name.strip(): torch.empty(0) for name in fields.split(",") if name.strip() in {"msg", "edge_type"}}
        self.history_ids = torch.empty(0, dtype=torch.long)
        self.end = None
        normal = features.load_data_set(self.cfg, self.cfg.edge_featurization.embed_edges._edge_embeds_dir, "train")
        validation = features.load_data_set(self.cfg, self.cfg.edge_featurization.embed_edges._edge_embeds_dir, "validation")
        self.model = model.build_model(normal[0], self.device, self.cfg, self.capacity)
        self.model = model.load_model(self.model, str(self.checkpoint))
        self.model.eval()
        full = SimpleNamespace(**{k: torch.cat([getattr(g, k) for g in normal]) for k in self.history})
        self.history = vars(full)
        self.history_ids = torch.arange(sum((len(graph.src) for graph in normal)))
        for graph in log_tqdm(validation, "ORTHRUS initialize normal validation history", unit="window"):
            self._score(graph)
        self._compact_history()
        self.initial = self.snapshot()

    def advance_window(self, start, end, edges, nodes):
        """评分当前窗口并将每个节点关联边的最大损失发布为节点分数。"""
        if not edges:
            self.end = end
            self.coverage = {"input_events": 0, "fused_events": 0}
            return []
        graph, ordered = self._features(edges, nodes)
        self.coverage = {"input_events": len(edges), "fused_events": len(ordered)}
        scores = self._score(graph)
        cutoff = self.d["threshold"]
        rows = edge_score_rows(ordered, scores, cutoff, end)
        self.end = end
        grouped = {}
        for row in rows:
            for uuid in row["node_uuids"]:
                if uuid not in grouped or row["score"] > grouped[uuid]["score"]:
                    grouped[uuid] = {**row, "node_uuids": [uuid]}
        return list(grouped.values())

    def snapshot(self):
        """保存有效邻居、引用历史特征、节点缓存和窗口位置。"""
        saved = {"end": self.end, "rng": capture_rng(), "node_ids": self.ids.copy()}
        loader = self.model.encoder.neighbor_loader
        active = (loader.e_id >= 0).any(dim=1).nonzero(as_tuple=True)[0]
        cache = self.model.graph_reindexer
        active_features = ((cache.x_src_cache != 0).any(dim=1) | (cache.x_dst_cache != 0).any(dim=1)).nonzero(as_tuple=True)[0]
        saved["node_features"] = {
            "nodes": active_features.cpu(),
            "source": cache.x_src_cache[active_features].cpu(),
            "target": cache.x_dst_cache[active_features].cpu(),
        }
        saved.update(
            history=self.history,
            history_ids=self.history_ids,
            neighbors={
                "nodes": active.cpu(),
                "neighbors": loader.neighbors[active].cpu(),
                "e_id": loader.e_id[active].cpu(),
                "cur_e_id": loader.cur_e_id,
            },
        )
        return _serialize(saved)

    def restore(self, payload):
        """恢复邻居索引及对应特征，避免将后续窗口状态带入重放。"""
        saved = _deserialize(payload)
        self.ids.clear()
        self.ids.update(saved["node_ids"])
        self._grow_nodes()
        self.end = saved["end"]
        restore_rng(saved["rng"])
        self.history, self.history_ids = (saved["history"], saved["history_ids"])
        loader = self.model.encoder.neighbor_loader
        loader.reset_state()
        active = saved["neighbors"]["nodes"].to(self.device)
        loader.neighbors[active] = saved["neighbors"]["neighbors"].to(self.device)
        loader.e_id[active] = saved["neighbors"]["e_id"].to(self.device)
        loader.cur_e_id = saved["neighbors"]["cur_e_id"]
        cache = self.model.graph_reindexer
        cache.x_src_cache.zero_()
        cache.x_dst_cache.zero_()
        active = saved["node_features"]["nodes"].to(self.device)
        cache.x_src_cache[active] = saved["node_features"]["source"].to(self.device)
        cache.x_dst_cache[active] = saved["node_features"]["target"].to(self.device)

    def _features(self, edges, nodes):
        """使用冻结文本资源编码当前窗口，生成网络需要的端点消息。"""
        for edge in edges:
            for uuid in (edge["src_uuid"], edge["dst_uuid"]):
                self.ids.setdefault(uuid, len(self.ids))
        self._grow_nodes()
        data, ordered = self.feature_encoder.encode([Edge.model_construct(**e) for e in edges], nodes)
        return (features.extract_msg_from_data([data], self.cfg)[0], ordered)

    def _grow_nodes(self):
        """仅为已观察的新节点扩展邻居和特征缓存，不修改冻结网络参数。"""
        if len(self.ids) <= self.capacity:
            return
        capacity = max(len(self.ids), self.capacity * 2)
        loader = self.model.encoder.neighbor_loader
        cache = self.model.graph_reindexer
        for owner, fields in (
            (loader, {"neighbors": 0, "e_id": -1, "_assoc": 0}),
            (cache, {"assoc": 0, "x_src_cache": 0, "x_dst_cache": 0}),
            (self.model.encoder, {"assoc": 0}),
        ):
            for field, fill in fields.items():
                value = getattr(owner, field, None)
                if value is not None:
                    padding = value.new_full((capacity - self.capacity, *value.shape[1:]), fill)
                    setattr(owner, field, torch.cat((value, padding)))
        self.capacity = capacity
        cache.num_nodes = capacity

    @torch.no_grad()
    def _score(self, graph):
        """按原批顺序评分并更新邻居，只保留仍被邻居引用的历史特征。"""
        graph = graph.to(self.device)
        loader = self.model.encoder.neighbor_loader
        offset = loader.cur_e_id
        ids = torch.arange(offset, offset + len(graph.src))
        full = {k: torch.cat((self.history[k], getattr(graph, k).cpu())) for k in self.history}
        self.history_ids = torch.cat((self.history_ids, ids))
        proxy = SimpleNamespace(**{k: _IndexedColumn(self.history_ids, v) for k, v in full.items()})
        scores = []
        for batch in model.batch_loader_factory(self.cfg, graph, self.model.graph_reindexer):
            scores.append(self.model(batch, proxy, inference=True).cpu())
        self.history = full
        self._compact_history()
        return torch.cat(scores).tolist()

    def _compact_history(self):
        """删除已不被任何有效邻居槽位引用的历史边特征。"""
        needed = self.model.encoder.neighbor_loader.e_id.cpu().flatten().unique()
        needed = needed[needed >= 0]
        locations = torch.searchsorted(self.history_ids, needed)
        self.history = {k: v[locations] for k, v in self.history.items()}
        self.history_ids = needed


class _IndexedColumn:
    """按稳定事件编号访问压缩后的邻居历史特征。"""

    def __init__(self, ids, values):
        """绑定有序事件编号及其对应的特征张量。"""
        self.ids, self.values = ids, values

    def __getitem__(self, ids):
        """定位请求的事件编号，拒绝读取未保留的历史特征。"""
        positions = torch.searchsorted(self.ids, ids.cpu())
        if not torch.equal(self.ids[positions], ids.cpu()):
            raise ValueError("Missing observed native neighbor features")
        return self.values[positions]


def _native_ids(path):
    """从只读共享图读取公开 UUID 到原始模型节点编号的映射。"""
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        return {uuid: i for i, uuid in db.execute("SELECT id,uuid FROM native_ids")}


def _serialize(value):
    """将张量及方法状态编码成可由环境保存的二进制快照。"""
    stream = BytesIO()
    torch.save(value, stream)
    return stream.getvalue()


def _deserialize(value):
    """将二进制推理快照恢复为 CPU 状态对象。"""
    return torch.load(BytesIO(value), weights_only=False, map_location="cpu")


class NodlinkRuntime:
    """保留 Sysdig 原生 VAE、10 秒更新、Taylor 和缓存图状态。"""

    def __init__(self, descriptor):
        """装载原始 Sysdig 方法的冻结权重、双文本资源和训练结束随机状态。"""
        self.d = descriptor
        root = Path(descriptor["training_root"])
        self.resources = root / "features"
        cfg = descriptor["algorithm"]
        device = torch.device(descriptor["device"])
        self.model = VariationalAutoencoder(cfg["model"]["latent_dim"], device).to(device)
        self.model.load_state_dict(torch.load(Path(descriptor["resources"]["weights"]["path"]), map_location=device, weights_only=True))
        self.model.eval()
        self.stability = json.loads((self.resources / "stability-embedding.json").read_text())
        initial_rng = torch.load(Path(descriptor["resources"]["state"]["path"]) / "inference-rng.pt", weights_only=False, map_location="cpu")
        streams = [state for state in initial_rng[3] if state is not None]
        if device.type == "cuda" and len(streams) == 1:
            slot = int(os.environ[CUDA_RNG_ENV].split(",")[0])
            initial_rng = (*initial_rng[:3], [None] * slot + streams)
        restore_rng(initial_rng)
        self.initial = None
        self.reset()

    def reset(self):
        """恢复空观察图及冻结训练资源对应的随机推理起点。"""
        if self.initial is not None:
            self.restore(self.initial)
            return
        self.graph = NodlinkGraph(self.resources, self.model, self.stability)
        self.infer = self.graph.AS.score
        self.initial = self.snapshot()

    @torch.no_grad()
    def advance_window(self, start, end, edges, nodes):
        """在环境窗口内按原短时间片更新模型，并发布每个可见 UUID 的最大加权偏离。"""
        measured = {}
        nodes = {uuid: project_node(node) for uuid, node in nodes.items()}
        aliases = defaultdict(set)
        coverage = defaultdict(int)
        self.coverage = coverage
        coverage["input_events"] = len(edges)
        included_times = []

        def observe(*args, **kwargs):
            """记录本窗口每个文本身份的最高评分，同时保留原图更新所用分数。"""
            values = self.infer(*args, **kwargs)
            for key, value in values.items():
                measured[key] = max(measured.get(key, float(value)), float(value))
            return values

        self.graph.AS.score = observe
        bucket = None

        def update():
            """将当前短时间片的累积事件交给原图评分和缓存更新流程。"""
            self.graph.update(self.d["threshold"], topK=self.d["graph_top_k"])

        try:
            for edge in edges:
                source, target = [nodes[edge[k]] for k in ("src_uuid", "dst_uuid")]

                projection, reason = project_event(source, target, edge["relation"])
                coverage[reason or "included"] += 1
                if reason:
                    continue
                current = edge["event_ns"] // self.d["update_interval_ns"]
                if bucket is not None and current != bucket:
                    update()
                key, row, pairs = projection
                included_times.append(edge["event_ns"])
                for uuid, label in pairs:
                    aliases[hashlib.md5(label.encode()).hexdigest()].add(uuid)
                self.graph.add_event(row, key, row["evt.type"])
                bucket = current
            if bucket is not None:
                update()
        finally:
            self.graph.AS.score = self.infer
        return [
            {
                "node_uuids": [uuid],
                "edge_ids": [],
                "event_ns": max(included_times),
                "score_event_time": max(included_times),
                "event_time_min": min(included_times),
                "event_time_max": max(included_times),
                "available_ns": end,
                "score": score,
                "percentile": None,
                "is_anomalous": score >= self.d["threshold"],
                "observation": "Native process reconstruction deviation; internal graph updates use the configured event-time interval.",
            }
            for key, score in measured.items()
            for uuid in sorted(aliases[key])
        ]

    def snapshot(self):
        """保存动态图、别名、缓存和随机状态；冻结模型与词表不重复写入快照。"""
        fixed = {"AS", "w2v", "c2v", "tfidf", "mean_tfidf"}
        return _serialize({"graph": {k: v for k, v in vars(self.graph).items() if k not in fixed}, "rng": capture_rng()})

    def restore(self, payload):
        """恢复动态观察图与随机采样位置，继续处理后续环境窗口。"""
        saved = _deserialize(payload)
        vars(self.graph).update(saved["graph"])
        restore_rng(saved["rng"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Frozen native detector worker")
    parser.add_argument("--worker-fd", type=int, required=True)
    arguments = parser.parse_args()
    channel = Connection(arguments.worker_fd)
    _worker(channel, channel.recv())
