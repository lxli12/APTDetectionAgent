"""冻结检测器的常驻窗口执行、资源装载和状态恢复。"""

import argparse
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
from io import BytesIO
import json
from multiprocessing import Pipe
from multiprocessing.connection import Connection
import os
from pathlib import Path
import random
import resource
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
import yaml

from apt_detection_agent.detectors.features import orthrus as features
from apt_detection_agent.detectors.features.nodlink import project_event, project_node
from apt_detection_agent.detectors.features.velox import VeloxFeatures
from apt_detection_agent.detectors.interface import WindowResult
from apt_detection_agent.detectors.models import orthrus as model
from apt_detection_agent.detectors.models.nodlink import (
    NodlinkGraph,
    VariationalAutoencoder,
)
from apt_detection_agent.detectors.models.velox import VeloxModel
from apt_detection_agent.environment.event_store import BinaryState
from apt_detection_agent.environment.windows import Visibility
from apt_detection_agent.preprocessing.events import Edge
from apt_detection_agent.preprocessing.runtime import require_tokenizer_resources
from apt_detection_agent.utils.configuration import SEED, resource_root
from apt_detection_agent.utils.runtime import (
    gpu_memory_usage,
    log_tqdm,
    release_gpu_cache,
)


def runtime_descriptor(method, root, store, options):
    """推理资源来自已训练目录，设备和等待预算由配置给出。"""
    options = {**options, "python": options.get("python") or sys.executable}
    return {
        "kind": "native",
        "method": method,
        "training_root": str(root),
        "graph_store": str(store),
        **options,
    }


class FrozenNativeBackend:
    """通过常驻本地进程推进冻结检测器，避免逐窗重载模型。"""

    uses_precomputed_scores = False

    def __init__(self, descriptor, dataset):
        """启动配置指定设备上的常驻进程，并等待冻结资源装载完成。"""
        self.descriptor = deepcopy(descriptor)
        self.dataset = dataset
        parent, child = Pipe()
        self.connection = parent
        root = resource_root()
        environment = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                filter(None, (str(root), os.environ.get("PYTHONPATH")))
            ),
            "PYTHONHASHSEED": str(SEED),
        }
        if descriptor.get("blas_coretype"):
            environment["OPENBLAS_CORETYPE"] = descriptor["blas_coretype"]
        log = Path(descriptor["log_path"])
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as stream:
            self.process = subprocess.Popen(
                [
                    descriptor["python"],
                    "-m",
                    "apt_detection_agent.detectors.native",
                    "--worker-fd",
                    str(child.fileno()),
                ],
                pass_fds=(child.fileno(),),
                env=environment,
                stdout=stream,
                stderr=stream,
            )
        child.close()
        self.connection.send(descriptor)
        try:
            self._receive(descriptor["startup_timeout_seconds"])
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
            uuid: self.dataset.node(uuid, Visibility(end)).model_dump()
            for uuid in sorted({n for e in edges for n in (e.src_uuid, e.dst_uuid)})
        }
        response = self._request(
            "window", (start, end, [e.model_dump() for e in edges], nodes)
        )
        return WindowResult(
            response["rows"],
            {
                **response["metrics"],
                "edge_count": len(edges),
                "total_ms": (time.perf_counter_ns() - began) / 1e6,
            },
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
            raise TimeoutError(
                f"Native detector {self.descriptor['method']} did not respond; pid={self.process.pid}"
            )
        response = self.connection.recv()
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["result"]


def capture_rng():
    """记录 Python、NumPy 和 PyTorch 的随机状态。"""
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all(),
    )


def restore_rng(state):
    """恢复随机状态，使随机推理在恢复后沿同一路径继续。"""
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2].cpu())
    torch.cuda.set_rng_state_all([value.cpu() for value in state[3]])


def _worker(connection, descriptor):
    """装载一种冻结模型，循环处理窗口、重置与快照请求。"""
    log = Path(descriptor["log_path"])
    log.parent.mkdir(parents=True, exist_ok=True)
    with (
        log.open("a", buffering=1) as stream,
        redirect_stdout(stream),
        redirect_stderr(stream),
    ):
        try:
            if descriptor["method"] in {"velox", "orthrus"}:
                require_tokenizer_resources()
            torch.set_num_threads(descriptor["cpu_threads"])
            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            if descriptor["device"].startswith("cuda"):
                torch.cuda.set_device(torch.device(descriptor["device"]))
            model = {
                "nodlink": NodlinkRuntime,
                "orthrus": OrthrusRuntime,
                "velox": VeloxRuntime,
            }[descriptor["method"]](descriptor)
            connection.send({"result": {"pid": os.getpid()}})
            while True:
                operation, value = connection.recv()
                if operation == "close":
                    break
                try:
                    if operation == "window":
                        rows = model.advance_window(*value)
                        result = {
                            "rows": rows,
                            "metrics": {
                                "worker_pid": os.getpid(),
                                "resource_scope": "dedicated_detector_process",
                                "peak_cpu_rss_bytes": resource.getrusage(
                                    resource.RUSAGE_SELF
                                ).ru_maxrss
                                * (1 if sys.platform == "darwin" else 1024),
                                **gpu_memory_usage(descriptor["device"]),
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
                except Exception:
                    connection.send({"error": traceback.format_exc()})
        except Exception:
            connection.send({"error": traceback.format_exc()})
        finally:
            connection.close()


class VeloxRuntime:
    """用冻结 VELOX 特征和权重逐窗评分，不继承训练或未来窗口的数据。"""

    def __init__(self, descriptor):
        """装载训练词向量、网络和正常验证集阈值。"""
        self.d = descriptor
        root = Path(descriptor["training_root"])
        self.device = torch.device(descriptor["device"])
        cfg = yaml.safe_load((root / "native-config.yaml").read_text())
        self.features = VeloxFeatures(
            cfg,
            _native_ids(descriptor["graph_store"]),
            descriptor["partition"],
            Word2Vec.load(str(root / "training/word2vec.model")),
        )
        self.model = VeloxModel(
            cfg["text"]["dimensions"] + len(self.features.node_types),
            cfg["model"]["output_dim"],
            len(self.features.relations),
            cfg["model"]["projection_factor"],
        ).to(self.device)
        self.model.load_state_dict(
            torch.load(
                root / "training/weights.pt",
                map_location=self.device,
                weights_only=True,
            )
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
        graph, ordered = self.features.encode(
            [Edge.model_validate(edge) for edge in edges], nodes
        )
        self.coverage = {"input_events": len(edges), "fused_events": len(ordered)}
        scores = torch.cat(
            [
                self.model(batch, inference=True).cpu()
                for batch in self.features.batches(graph, self.device)
            ]
        ).tolist()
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
        cfg_values = yaml.safe_load((self.root / "native-config.yaml").read_text())
        self.cfg = CfgNode(cfg_values)
        self.ids = _native_ids(descriptor["graph_store"])
        self.capacity = len(self.ids)
        selected = json.loads((self.root / "training/model-selection.json").read_text())
        self.checkpoint = Path(
            next(
                (
                    r["path"]
                    for r in selected["files"]
                    if Path(r["path"]).name == "state_dict.pkl"
                )
            )
        ).parent
        embedding = next(
            (
                r["path"]
                for r in selected["files"]
                if Path(r["path"]).name == "feature_word2vec.model"
            )
        )
        self.text = Word2Vec.load(embedding)
        self.feature_encoder = features.OrthrusFeatures(
            self.cfg, self.ids, self.text, descriptor["fuse_edges"]
        )
        self.model = None
        self.initial = None
        self.reset()

    def reset(self):
        """恢复训练末尾邻居状态，并仅播放正常验证窗口完成预热。"""
        if self.initial is not None:
            self.restore(self.initial)
            return
        fields = self.cfg.detection.gnn_training.encoder.edge_features
        self.history = {
            name.strip(): torch.empty(0)
            for name in fields.split(",")
            if name.strip() in {"msg", "edge_type"}
        }
        self.history_ids = torch.empty(0, dtype=torch.long)
        self.end = None
        normal = features.load_data_set(
            self.cfg, self.cfg.edge_featurization.embed_edges._edge_embeds_dir, "train"
        )
        validation = features.load_data_set(
            self.cfg, self.cfg.edge_featurization.embed_edges._edge_embeds_dir, "val"
        )
        self.model = model.build_model(normal[0], self.device, self.cfg, self.capacity)
        self.model = model.load_model(self.model, str(self.checkpoint))
        self.model.eval()
        full = SimpleNamespace(
            **{k: torch.cat([getattr(g, k) for g in normal]) for k in self.history}
        )
        self.history = vars(full)
        self.history_ids = torch.arange(sum((len(graph.src) for graph in normal)))
        for graph in log_tqdm(validation, "Initializing observed normal history"):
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
        active_features = (
            (cache.x_src_cache != 0).any(dim=1) | (cache.x_dst_cache != 0).any(dim=1)
        ).nonzero(as_tuple=True)[0]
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
        data, ordered = self.feature_encoder.encode(
            [Edge.model_validate(e) for e in edges], nodes
        )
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
                    padding = value.new_full(
                        (capacity - self.capacity, *value.shape[1:]), fill
                    )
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
        full = {
            k: torch.cat((self.history[k], getattr(graph, k).cpu()))
            for k in self.history
        }
        self.history_ids = torch.cat((self.history_ids, ids))
        proxy = SimpleNamespace(
            **{k: _IndexedColumn(self.history_ids, v) for k, v in full.items()}
        )
        scores = []
        for batch in model.batch_loader_factory(
            self.cfg, graph, self.model.graph_reindexer
        ):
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
        self.resources = root / "training"
        cfg = yaml.safe_load((root / "native-config.yaml").read_text())
        device = torch.device(descriptor["device"])
        self.model = VariationalAutoencoder(cfg["model"]["latent_dim"], device).to(
            device
        )
        self.model.load_state_dict(
            torch.load(
                self.resources / "weights.pt", map_location=device, weights_only=True
            )
        )
        self.model.eval()
        self.stability = json.loads(
            (self.resources / "stability-embedding.json").read_text()
        )
        restore_rng(
            torch.load(
                self.resources / "inference-rng.pt",
                weights_only=False,
                map_location="cpu",
            )
        )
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
        fixed = {
            "AS",
            "w2v",
            "c2v",
            "tfidf",
            "mean_tfidf",
        }
        return _serialize(
            {
                "graph": {k: v for k, v in vars(self.graph).items() if k not in fixed},
                "rng": capture_rng(),
            }
        )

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
