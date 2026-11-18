"""冻结原生检测器的常驻隔离推理；不运行训练、评价或完整系统调查。"""

# 模块关系：原生工作进程协议 → 时序／重构适配 → 特征和状态序列化；供在线检测复用原生算法，保持随机状态、依赖事件和时间边界。

from collections import defaultdict
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from importlib import import_module
from io import BytesIO
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
from types import SimpleNamespace
import argparse
import hashlib
import json
import os
import random
import resource
import sqlite3
import sys
import subprocess
import traceback

import networkx as nx
import scipy.sparse.linalg
import numpy as np
import torch
import yaml
from gensim.models import Word2Vec
from torch_geometric.data import TemporalData

from baseline.native_runtime import native_bare_config
from env.event_store import BinaryState
from env.schemas import Edge
from preprocessing.datasets import Visibility, fuse_window
from preprocessing.features.text import project_event
from preprocessing.runtime import offline_nltk
from runtime_metrics import gpu_memory_usage, release_gpu_cache
from storage import resource_root


# 输入：method：当前检测器或算法实现标识。
#       root：所属组件的根目录或产物存储对象。
#       source：来源对象／源实体与目标实体，具体结构由调用点决定。
#       store：所属组件的根目录或产物存储对象。
#       seed：实验随机种子。
#       options：当前组件的参数映射。
# 返回：字典（kind, method, training_root, source_root, graph_store, seed）。
def runtime_descriptor(method, root, source, store, seed, options):
    """推理资源来自已训练目录，设备和等待预算由配置给出。"""
    options = {**options, "python": options.get("python") or sys.executable}
    return {
        "kind": "native",
        "method": method,
        "training_root": str(root),
        "source_root": str(source),
        "graph_store": str(store),
        "seed": seed,
        **options,
    }


# 类型职责：在隔离进程运行原生方法；请求超时、快照和恢复通过同一协议处理。
class FrozenNativeBackend:
    uses_precomputed_scores = False

    # 用途：初始化 FrozenNativeBackend 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：descriptor：冻结的推理资源和运行参数描述。
    #       dataset：数据分区标识；不能与其他分区的资源混用。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, descriptor, dataset):
        self.descriptor = deepcopy(descriptor)
        self.dataset = dataset
        parent, child = Pipe()
        self.connection = parent
        root = resource_root()
        environment = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root))),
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
                    "detectors.native",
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

    # 用途：在规定超时内接收工作进程结果；失败或超时向调用方传播。
    # 输入：timeout：请求或进程等待上限，单位秒。
    # 返回：response['result']。
    def _receive(self, timeout):
        if not self.connection.poll(timeout):
            raise TimeoutError(
                f"Native detector {self.descriptor['method']} did not respond; pid={self.process.pid}"
            )
        response = self.connection.recv()
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["result"]

    # 用途：向原生工作进程发送一个操作并等待对应响应。
    # 输入：operation：当前接口选择的子操作。
    #       value：待转换、校验或计算的输入值；默认 None。
    # 返回：self._receive(self.descriptor['request_timeout_seconds'])。
    def _request(self, operation, value=None):
        self.connection.send((operation, value))
        return self._receive(self.descriptor["request_timeout_seconds"])

    # 用途：清空本对象的运行状态，按新任务或初始资源重新建立起点。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def reset(self):
        self._request("reset")

    # 用途：处理新释放窗口的事件并更新检测状态，返回本次计算结果或测量信息。
    # 输入：start：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    #       end：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    #       edges：当前图窗口的事件边集合。
    # 返回：response['rows']。
    # 状态：更新实例字段 metrics。
    def advance_window(self, start, end, edges):
        nodes = {
            uuid: self.dataset.node(uuid, Visibility(end)).model_dump()
            for uuid in sorted({n for e in edges for n in (e.src_uuid, e.dst_uuid)})
        }
        response = self._request(
            "window", (start, end, [e.model_dump() for e in edges], nodes)
        )
        self.metrics = response["metrics"]
        return response["rows"]

    # 用途：捕获恢复所需的当前状态，交给调用方持久化，不推进数据窗口。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：字典（state）。
    def snapshot(self):
        return {"state": BinaryState(self._request("snapshot"))}

    # 用途：从调用方提供的快照还原状态，并执行本实现的身份或一致性检查。
    # 输入：state：已捕获的运行状态或待恢复快照。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def restore(self, state):
        self._request("restore", state["state"].data)

    # 用途：释放当前对象持有的连接、文件或模型资源，供正常结束和异常清理复用。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def close(self):
        if self.process.poll() is None:
            try:
                self.connection.send(("close", None))
                self.process.wait(timeout=self.descriptor["shutdown_timeout_seconds"])
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.process.terminate()
                self.process.wait()
        self.connection.close()


# 用途：捕获 Python、NumPy、CPU 和 CUDA 随机状态，供原生推理可复现恢复。
# 输入：无显式参数；使用本模块声明的配置或进程参数。
# 返回：(random.getstate(), np.random.get_state(), torch.get_rng_state(),
# torch.cuda.get_rng_state_all())。
def _rng():
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all(),
    )


# 用途：恢复已捕获的随机状态，避免续跑重新采样改变结果。
# 输入：state：已捕获的运行状态或待恢复快照。
# 返回：None；具体状态／文件更新见下方执行步骤。
def _set_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2].cpu())
    torch.cuda.set_rng_state_all([value.cpu() for value in state[3]])


# 用途：在隔离工作进程中接收推理、快照及恢复请求，并把结果或错误发回调用方。
# 输入：connection：数据库、RPC 连接或连接配置；不得写入公开产物。
#       descriptor：冻结的推理资源和运行参数描述。
# 返回：None；具体状态／文件更新见下方执行步骤。
def _worker(connection, descriptor):
    # 上游的 config/model 等裸模块必须在独立进程中绑定。
    log = Path(descriptor["log_path"])
    log.parent.mkdir(parents=True, exist_ok=True)
    with (
        log.open("a", buffering=1) as stream,
        redirect_stdout(stream),
        redirect_stderr(stream),
    ):
        try:
            offline_nltk()
            torch.set_num_threads(descriptor["cpu_threads"])
            random.seed(descriptor["seed"])
            np.random.seed(descriptor["seed"])
            torch.manual_seed(descriptor["seed"])
            if descriptor["device"].startswith("cuda"):
                torch.cuda.set_device(torch.device(descriptor["device"]))
            original_load = torch.load

            # 用途：读取已保存状态或资源，按本组件合同恢复对象。
            # 输入：path：待读取、写入或核验的路径。
            #       args：当前函数或工具操作的入参集合。
            #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
            # 返回：original_load(path, *args, **kwargs)。
            def load(path, *args, **kwargs):
                kwargs.setdefault("weights_only", False)
                kwargs.setdefault("map_location", descriptor["device"])
                return original_load(path, *args, **kwargs)

            torch.load = load
            model = (
                NativeNodlink(descriptor)
                if descriptor["method"] == "nodlink"
                else NativeTemporal(descriptor)
            )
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
                                "peak_cpu_rss_bytes": resource.getrusage(
                                    resource.RUSAGE_SELF
                                ).ru_maxrss
                                * 1024,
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


# 类型职责：调用作者网络和批处理，输入只包含当前窗口及已观察邻居特征。
class NativeTemporal:
    """调用作者网络和批处理，输入只包含当前窗口及已观察邻居特征。"""

    # 用途：初始化 NativeTemporal 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：descriptor：冻结的推理资源和运行参数描述。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, descriptor):
        self.d = descriptor
        self.method = descriptor["method"]
        self.root = Path(descriptor["training_root"])
        self.device = torch.device(descriptor["device"])
        cfg_values = yaml.safe_load((self.root / "native-config.yaml").read_text())
        self.cfg = _config_node(cfg_values)
        self.cfg._use_cpu = self.device.type == "cpu"
        source = Path(descriptor["source_root"])
        sys.path.insert(0, str(source / "src" if self.method == "orthrus" else source))
        self.ids = _native_ids(descriptor["graph_store"])
        self.capacity = len(self.ids)
        selected = json.loads((self.root / "training/model-selection.json").read_text())
        self.checkpoint = Path(
            next(
                r["path"]
                for r in selected["files"]
                if Path(r["path"]).name == "state_dict.pkl"
            )
        ).parent
        if self.method == "orthrus":
            native_bare_config(source / "src/config.py")
            self.data_api = import_module("data_utils")
            self.factory = import_module("factory")
            self.text_api = import_module(
                "edge_featurization.embed_edges_feature_word2vec"
            )
            self.node_kinds = self.text_api.ntype2id
            self.relations = self.text_api.rel2id
            text = self.cfg.edge_featurization.embed_nodes.feature_word2vec
            self.use_cmd, self.use_port = text.use_cmd, text.use_port
            self.decline, self.use_types = text.decline_rate, text.use_node_types
        else:
            self.data_api = import_module("pidsmaker.utils.data_utils")
            self.factory = import_module("pidsmaker.factory")
            self.text_api = import_module("pidsmaker.utils.utils")
            vocab = import_module("pidsmaker.utils.dataset_utils")
            self.node_kinds, self.relations = vocab.get_node_map(), vocab.get_rel2id(
                self.cfg
            )
            text = self.cfg.featurization.feat_training
            self.label_features = import_module(
                "pidsmaker.config"
            ).get_darpa_tc_node_feats_from_cfg(self.cfg)
            self.decline, self.use_types = text.word2vec.decline_rate, False
        embedding = next(
            r["path"]
            for r in selected["files"]
            if Path(r["path"]).name in {"feature_word2vec.model", "word2vec.model"}
        )
        self.text = Word2Vec.load(embedding)
        self.vectors = {}
        self.model = None
        self.initial = None
        self.reset()

    # 用途：清空本对象的运行状态，按新任务或初始资源重新建立起点。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None。
    # 状态：更新实例字段 history, history_ids, end, model, initial, initial_rng。
    def reset(self):
        if self.initial is not None:
            self.restore(self.initial)
            return
        fields = (
            self.cfg.detection.gnn_training.encoder.edge_features
            if self.method == "orthrus"
            else ""
        )
        self.history = {
            name.strip(): torch.empty(0)
            for name in fields.split(",")
            if name.strip() in {"msg", "edge_type"}
        }
        self.history_ids = torch.empty(0, dtype=torch.long)
        self.end = None
        if self.method == "orthrus":
            # 训练检查点的邻居槽位引用正常训练事件，不能用测试图补齐。
            normal = self.data_api.load_data_set(
                self.cfg,
                self.cfg.edge_featurization.embed_edges._edge_embeds_dir,
                "train",
            )
            validation = self.data_api.load_data_set(
                self.cfg,
                self.cfg.edge_featurization.embed_edges._edge_embeds_dir,
                "val",
            )
            self.model = self.factory.build_model(
                normal[0], self.device, self.cfg, self.capacity
            )
            self.model = self.data_api.load_model(self.model, str(self.checkpoint))
            self.model.eval()
            full = SimpleNamespace(
                **{k: torch.cat([getattr(g, k) for g in normal]) for k in self.history}
            )
            self.history = vars(full)
            self.history_ids = torch.arange(sum(len(graph.src) for graph in normal))
            for graph in import_module("runtime_metrics").log_tqdm(
                validation, "Initializing observed normal history"
            ):
                self._score(graph)
            self._compact_history()
            self.initial = self.snapshot()
        else:
            self.initial_rng = _rng()

    # 用途：按实体类型与可观察属性取得或缓存原生文本向量。
    # 输入：node：目标实体记录或 node: 前缀的实体标识。
    # 返回：(kind, self.vectors[key])。
    def _vector(self, node):
        attrs = node["attributes"]
        kind = {
            "SUBJECT_PROCESS": "subject",
            "FILE_OBJECT_FILE": "file",
            "NetFlowObject": "netflow",
        }.get(node["node_type"], node["node_type"])
        if self.method == "velox":
            fields = {
                "type": kind,
                "path": str(attrs.get("path")),
                "cmd_line": str(attrs.get("cmd")),
                "local_ip": str(attrs.get("src_addr")),
                "local_port": str(attrs.get("src_port")),
                "remote_ip": str(attrs.get("dst_addr")),
                "remote_port": str(attrs.get("dst_port")),
            }
            label = " ".join(fields[k] for k in self.label_features[kind])
            if self.cfg.preprocessing.build_graphs.use_hashed_label:
                label = self.text_api.stringtomd5(label)
        elif kind == "subject":
            label = str(attrs.get("path")) + (
                " " + str(attrs.get("cmd")) if self.use_cmd else ""
            )
        elif kind == "file":
            label = str(attrs.get("path"))
        else:
            label = str(attrs.get("dst_addr")) + (
                ":" + str(attrs.get("dst_port")) if self.use_port else ""
            )
        key = kind, label
        if key not in self.vectors:
            if self.method == "orthrus":
                tokenizer = {
                    "subject": self.text_api.tokenize_subject,
                    "file": self.text_api.tokenize_file,
                    "netflow": self.text_api.tokenize_netflow,
                }[kind]
                tokens = tokenizer(kind + " " + label if self.use_types else label)
                weights = (
                    self.text_api.cal_word_weight(len(tokens), self.decline)
                    if tokens
                    else []
                )
                epsilon = 0
            else:
                tokens = self.text_api.tokenize_label(label, kind)
                weights = (
                    import_module(
                        "pidsmaker.featurization.feat_inference_methods.feat_inference_word2vec"
                    ).cal_word_weight(len(tokens), self.decline)
                    if tokens
                    else []
                )
                epsilon = 1e-12
            zero = np.zeros(self.text.vector_size)
            vector = (
                np.mean(
                    [
                        w * (self.text.wv[t] if t in self.text.wv else zero)
                        for w, t in zip(weights, tokens)
                    ],
                    axis=0,
                )
                if tokens
                else zero
            )
            norm = np.linalg.norm(vector)
            self.vectors[key] = vector / (norm + epsilon) if norm or epsilon else vector
        return kind, self.vectors[key]

    # 用途：将本批事件与节点属性转换为原生模型输入，并保留节点顺序。
    # 输入：edges：当前图窗口的事件边集合。
    #       nodes：当前图窗口的实体集合或实体映射。
    # 返回：(data, ordered)。
    def _features(self, edges, nodes):
        # NetworkX 的边遍历按端点插入顺序；与固定窗原生构图保持一致。
        graph = nx.MultiDiGraph()
        raw = fuse_window([Edge.model_validate(e) for e in edges], self.d["fuse_edges"])
        for e in raw:
            graph.add_edge(e.src_uuid, e.dst_uuid, event=e)
        ordered = [a["event"] for _, _, a in graph.edges(data=True)]
        messages = []
        node_types = sum(isinstance(k, str) for k in self.node_kinds)
        edge_types = sum(isinstance(k, str) for k in self.relations)
        for edge in ordered:
            sk, sv = self._vector(nodes[edge.src_uuid])
            tk, tv = self._vector(nodes[edge.dst_uuid])
            messages.append(
                torch.cat(
                    (
                        torch.nn.functional.one_hot(
                            torch.tensor(self.node_kinds[sk] - 1), node_types
                        ),
                        torch.from_numpy(sv),
                        torch.nn.functional.one_hot(
                            torch.tensor(self.relations[edge.relation] - 1), edge_types
                        ),
                        torch.nn.functional.one_hot(
                            torch.tensor(self.node_kinds[tk] - 1), node_types
                        ),
                        torch.from_numpy(tv),
                    )
                )
            )
        cls = (
            TemporalData
            if self.method == "orthrus"
            else self.data_api.CollatableTemporalData
        )
        data = cls(
            src=torch.tensor([self.ids[e.src_uuid] for e in ordered]),
            dst=torch.tensor([self.ids[e.dst_uuid] for e in ordered]),
            t=torch.tensor([e.event_ns for e in ordered]),
            msg=torch.stack(messages).float(),
        )
        if self.method == "velox":
            data.y = torch.zeros(len(ordered), dtype=torch.long)
        data = self.data_api.extract_msg_from_data([data], self.cfg)[0]
        return data, ordered

    # 用途：执行原生模型前向，提取与输入实体或事件顺序对应的异常分数。
    # 输入：graph：当前原生图对象。
    # 返回：torch.cat(scores).tolist()；或 按推导式筛选／映射后的列表。
    # 状态：更新实例字段 history_ids, history, model。
    @torch.no_grad()
    def _score(self, graph):
        graph = graph.to(self.device)
        if self.method == "orthrus":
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
            for batch in self.factory.batch_loader_factory(
                self.cfg, graph, self.model.graph_reindexer
            ):
                scores.append(self.model(batch, proxy, inference=True).cpu())
            self.history = full
            self._compact_history()
            return torch.cat(scores).tolist()
        if self.model is None:
            self.model = self.factory.build_model(
                graph, self.device, self.cfg, self.capacity
            )
            self.model = self.data_api.load_model(
                self.model, str(self.checkpoint), self.cfg
            )
            self.model.to_device(self.device)
            self.model.eval()
        reindexer = self.data_api.GraphReindexer(
            self.device,
            self.capacity,
            self.cfg.detection.graph_preprocessing.fix_buggy_graph_reindexer,
        )
        data = [[], [], [[graph]]]
        data = self.data_api.run_global_batching(*data, self.cfg, self.device)
        full = self.data_api.get_full_data([[[graph]]])
        data = self.data_api.run_intra_graph_batching(
            data, full, self.device, self.capacity, self.cfg, reindexer
        )
        data = self.data_api.run_reindexing_preprocessing(
            data, reindexer, self.device, self.cfg
        )
        data = self.data_api.run_inter_graph_batching(data, self.cfg)
        return [
            float(v)
            for group in data[2]
            for batch in group
            for v in self.model(
                batch.to(self.device), inference=True, validation=False
            )["loss"].cpu()
        ]

    # 用途：裁去后续原生计算不再读取的历史状态，保留仍被引用的部分。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 history, history_ids。
    def _compact_history(self):
        needed = self.model.encoder.neighbor_loader.e_id.cpu().flatten().unique()
        needed = needed[needed >= 0]
        locations = torch.searchsorted(self.history_ids, needed)
        self.history = {k: v[locations] for k, v in self.history.items()}
        self.history_ids = needed

    # 用途：处理新释放窗口的事件并更新检测状态，返回本次计算结果或测量信息。
    # 输入：start：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含；本实现不读取此参数，保留统一回调／协议签名。
    #       end：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    #       edges：当前图窗口的事件边集合。
    #       nodes：当前图窗口的实体集合或实体映射。
    # 返回：[]；或 list(grouped.values())；或 rows。
    # 状态：更新实例字段 end, coverage。
    def advance_window(self, start, end, edges, nodes):
        if not edges:
            self.end = end
            self.coverage = {"input_events": 0, "fused_events": 0}
            return []
        graph, ordered = self._features(edges, nodes)
        self.coverage = {"input_events": len(edges), "fused_events": len(ordered)}
        scores = self._score(graph)
        cutoff = self.d["threshold"]
        rows = [
            {
                "node_uuids": [e.src_uuid, e.dst_uuid],
                "edge_ids": [e.edge_id],
                "event_ns": e.event_ns,
                "score_event_time": e.event_ns,
                "event_time_min": e.event_ns,
                "event_time_max": e.event_ns,
                "available_ns": end,
                "score": value,
                "percentile": None,
                "is_anomalous": value > cutoff,
            }
            for e, value in zip(ordered, scores, strict=True)
        ]
        self.end = end
        if self.method == "orthrus":
            grouped = {}
            for row in rows:
                for uuid in row["node_uuids"]:
                    if uuid not in grouped or row["score"] > grouped[uuid]["score"]:
                        grouped[uuid] = {**row, "node_uuids": [uuid]}
            return list(grouped.values())
        return rows

    # 用途：捕获恢复所需的当前状态，交给调用方持久化，不推进数据窗口。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：_serialize(saved)。
    def snapshot(self):
        saved = {"end": self.end, "rng": _rng()}
        if self.method == "orthrus":
            loader = self.model.encoder.neighbor_loader
            active = (loader.e_id >= 0).any(dim=1).nonzero(as_tuple=True)[0]
            cache = self.model.graph_reindexer
            active_features = (
                (cache.x_src_cache != 0).any(dim=1)
                | (cache.x_dst_cache != 0).any(dim=1)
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

    # 用途：从调用方提供的快照还原状态，并执行本实现的身份或一致性检查。
    # 输入：payload：待编码、解析或提交的结构化正文。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 end, history, history_ids。
    def restore(self, payload):
        saved = _deserialize(payload)
        self.end = saved["end"]
        _set_rng(saved["rng"])
        if self.method == "orthrus":
            self.history, self.history_ids = saved["history"], saved["history_ids"]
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


# 类型职责：以稀疏原索引读取紧凑张量行，不分配完整原 ID 空间。
class _IndexedColumn:
    # 用途：初始化 _IndexedColumn 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：ids：待读取的内部整数索引集合。
    #       values：待转换、校验或计算的输入值。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, ids, values):
        self.ids, self.values = ids, values

    # 用途：按输入键／索引读取 _IndexedColumn 的对应成员，保留输入索引顺序。
    # 输入：ids：待读取的内部整数索引集合。
    # 返回：self.values[positions]。
    def __getitem__(self, ids):
        positions = torch.searchsorted(self.ids, ids.cpu())
        if not torch.equal(self.ids[positions], ids.cpu()):
            raise ValueError("Missing observed native neighbor features")
        return self.values[positions]


# 用途：将普通配置映射转换为原生实现需要的 CfgNode。
# 输入：values：待转换、校验或计算的输入值。
# 返回：CfgNode(values)。
def _config_node(values):
    from yacs.config import CfgNode

    return CfgNode(values)


# 用途：从原生 ID 索引读取 UUID 到内部整数编号的映射。
# 输入：path：待读取、写入或核验的路径。
# 返回：按推导式整理的映射。
def _native_ids(path):
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as db:
        return {uuid: i for i, uuid in db.execute("SELECT id,uuid FROM native_ids")}


# 用途：将原生张量与状态编码成二进制字节，交给外层内容寻址存储。
# 输入：value：待转换、校验或计算的输入值。
# 返回：stream.getvalue()。
def _serialize(value):
    stream = BytesIO()
    torch.save(value, stream)
    return stream.getvalue()


# 用途：把受信任的内部二进制快照在 CPU 上还原为 Python／张量对象。
# 输入：value：待转换、校验或计算的输入值。
# 返回：torch.load(BytesIO(value), weights_only=False, map_location='cpu')。
def _deserialize(value):
    return torch.load(BytesIO(value), weights_only=False, map_location="cpu")


# 类型职责：保留 Sysdig 原生 VAE、10 秒更新、Taylor 和缓存图状态。
class NativeNodlink:
    """保留 Sysdig 原生 VAE、10 秒更新、Taylor 和缓存图状态。"""

    # 用途：初始化 NativeNodlink 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：descriptor：冻结的推理资源和运行参数描述。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, descriptor):
        self.d = descriptor
        source = Path(descriptor["source_root"]) / "src/Sysdig"
        sys.path.insert(0, str(source))
        native_bare_config(source / "config.py")
        # 固定上游保留的未使用 SciPy 旧导入只需要兼容模块路径。
        sys.modules["scipy.sparse.linalg.eigen.arpack"] = scipy.sparse.linalg
        sys.path.insert(0, str(source / "real-time"))
        self.module = import_module("ProvGraph")
        original = self.module.RandomBinaryProjections
        self.module.RandomBinaryProjections = lambda name, count: original(
            name, count, rand_seed=descriptor["seed"]
        )
        os.chdir(Path(descriptor["training_root"]) / "native/Sysdig/real-time")
        self.initial = None
        _set_rng(
            torch.load(
                Path(descriptor["training_root"]) / "training/inference-rng.pt",
                weights_only=False,
            )
        )
        self.reset()

    # 用途：清空本对象的运行状态，按新任务或初始资源重新建立起点。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None。
    # 状态：更新实例字段 graph, infer, initial。
    def reset(self):
        if self.initial is not None:
            self.restore(self.initial)
            return
        graph_class = self.module.ProvGraph
        self.graph = graph_class.__new__(graph_class)
        self.graph.attack_process = set()
        graph_class.__init__(self.graph, self.d["partition"])
        self.graph.attack_node = lambda nodes: []
        self.infer = self.graph.AS.VAEInfer
        self.initial = self.snapshot()

    # 用途：处理新释放窗口的事件并更新检测状态，返回本次计算结果或测量信息。
    # 输入：start：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含；本实现不读取此参数，保留统一回调／协议签名。
    #       end：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    #       edges：当前图窗口的事件边集合。
    #       nodes：当前图窗口的实体集合或实体映射。
    # 返回：按推导式筛选／映射后的列表。
    # 状态：更新实例字段 coverage。
    @torch.no_grad()
    def advance_window(self, start, end, edges, nodes):
        measured = {}
        aliases = defaultdict(set)
        coverage = defaultdict(int)
        self.coverage = coverage
        coverage["input_events"] = len(edges)
        included_times = []

        # 用途：返回当前环境的公开状态，不触发额外模型调用。
        # 输入：args：当前函数或工具操作的入参集合。
        #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
        # 返回：values。
        def observe(*args, **kwargs):
            values = self.infer(*args, **kwargs)
            for key, value in values.items():
                measured[key] = max(measured.get(key, float(value)), float(value))
            return values

        self.graph.AS.VAEInfer = observe
        bucket = None

        # 用途：按原生更新间隔更新当前图状态和候选评分。
        # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
        # 返回：None；具体状态／文件更新见下方执行步骤。
        def update():
            self.graph.thread_lock.acquire()
            self.graph.update(self.d["threshold"], topK=self.d["graph_top_k"])

        try:
            for edge in edges:
                source, target = [nodes[edge[k]] for k in ("src_uuid", "dst_uuid")]

                # 用途：把公开实体记录映射为原生模型要求的实体类型与属性结构。
                # 输入：node：目标实体记录或 node: 前缀的实体标识。
                # 返回：字典（id, type, attributes）。
                def native(node):
                    return {
                        "id": node["node_uuid"],
                        "type": {
                            "SUBJECT_PROCESS": "subject",
                            "FILE_OBJECT_FILE": "file",
                            "NetFlowObject": "netflow",
                        }.get(node["node_type"], node["node_type"]),
                        "attributes": node["attributes"],
                    }

                projection, reason = project_event(
                    native(source), native(target), edge["relation"]
                )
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
                self.graph.graph_add_node_mgr(row, key, row["evt.type"])
                bucket = current
            if bucket is not None:
                update()
        finally:
            self.graph.AS.VAEInfer = self.infer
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

    # 用途：捕获恢复所需的当前状态，交给调用方持久化，不推进数据窗口。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：_serialize({'graph': {k: v for (k, v) in vars(self.graph).items() if k not
    # in fixed}, 'rng': _rng()})。
    def snapshot(self):
        fixed = {
            "lock",
            "thread_lock",
            "AS",
            "w2v",
            "c2v",
            "tfidf",
            "mean_tfidf",
            "attack_node",
        }
        return _serialize(
            {
                "graph": {k: v for k, v in vars(self.graph).items() if k not in fixed},
                "rng": _rng(),
            }
        )

    # 用途：从调用方提供的快照还原状态，并执行本实现的身份或一致性检查。
    # 输入：payload：待编码、解析或提交的结构化正文。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def restore(self, payload):
        saved = _deserialize(payload)
        vars(self.graph).update(saved["graph"])
        _set_rng(saved["rng"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Frozen native detector worker")
    parser.add_argument("--worker-fd", type=int, required=True)
    arguments = parser.parse_args()
    channel = Connection(arguments.worker_fd)
    _worker(channel, channel.recv())
