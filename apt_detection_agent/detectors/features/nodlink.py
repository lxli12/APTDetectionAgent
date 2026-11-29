"""NODLINK 可见事件投影、正常行为语料和冻结双 FastText 特征。

Copyright (c) 2024 PKU-OSLAB；Research-Only MIT，见 licenses/NODLINK-Research-Only-MIT.txt。
"""

from collections import defaultdict
from hashlib import md5
import json
import math
from pathlib import Path
import re
import string

from gensim.models import FastText
import networkx as nx
from nostril import nonsense
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity

from apt_detection_agent.preprocessing.graphs import NATIVE_TYPES, readonly_store
from apt_detection_agent.utils.configuration import SEED
from apt_detection_agent.utils.runtime import log, log_tqdm
from apt_detection_agent.utils.storage import atomic_json

FILE_OPERATIONS = {
    "read",
    "readv",
    "write",
    "writev",
    "fcntl",
    "rmdir",
    "rename",
    "chmod",
}
PROCESS_OPERATIONS = {"clone", "pipe", "fork", "execve"}
NETWORK_OPERATIONS = {"sendmsg", "recvmsg", "recvfrom", "send", "sendto"}


class NodlinkFeatures:
    """仅以正常训练交互拟合词向量、对象权重和进程稳定性。"""

    def __init__(self, config):
        """绑定方法自身的文本与稳定性参数。"""
        self.config = config

    def fit(self, store, output, workers):
        """依次准备行为语料、拟合两套词向量，再计算权重和进程训练向量。"""
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        log("NODLINK features: collecting normal process behaviors")
        records = training_behaviors(store)
        if not records:
            raise ValueError("NODLINK requires representable normal process behavior")
        commands, objects = [], []
        for record in records:
            nonempty = [line for line in record if sanitize_string(line)]
            if nonempty:
                commands.append(nonempty[0])
                objects.extend(nonempty[1:])
        self.words = self._fit_text(
            objects,
            output / "filepath-embedding.model",
            workers,
            min_count=self.config["text"]["object_min_count"],
        )
        self.commands = self._fit_text(
            commands,
            output / "cmdline-embedding.model",
            workers,
            min_count=self.config["text"]["command_min_count"],
        )
        self.weights = self._object_weights(records)
        vectors, names, stability_vectors = self._process_vectors(records)
        grouped = defaultdict(list)
        for name, vector in zip(names, stability_vectors, strict=True):
            grouped[name].append(vector)
        stability = {}
        for name, values in log_tqdm(
            grouped.items(), "NODLINK process stability", unit="process"
        ):
            if len(values) > self.config["stability"]["max_samples"]:
                values = np.asarray(values)[
                    np.random.choice(
                        range(len(values)), self.config["stability"]["max_samples"]
                    )
                ]
            clustering = DBSCAN(
                eps=self.config["stability"]["eps"],
                metric="cosine",
                min_samples=self.config["stability"]["min_samples"],
            ).fit(values)
            stability[name] = len(set(clustering.labels_.tolist()))
        atomic_json(output / "tfidf.json", self.weights)
        atomic_json(output / "stability-embedding.json", stability)
        return np.asarray(vectors, dtype=np.float32), names, stability

    def _fit_text(self, lines, path, workers, *, min_count):
        """使用显式词频门槛拟合 FastText，保留语料且不自动降低门槛。"""
        corpus = [sanitize_string(line) for line in lines]
        settings = self.config["text"]
        model = FastText(
            vector_size=settings["dimensions"],
            min_count=min_count,
            workers=workers,
            alpha=settings["alpha"],
            window=settings["window"],
            negative=settings["negative"],
            seed=SEED,
        )
        log(f"NODLINK {path.name}: building FastText vocabulary")
        model.build_vocab(corpus)
        log(f"NODLINK {path.name}: training FastText ({settings['epochs']} epochs)")
        model.train(
            corpus, epochs=settings["epochs"], total_examples=model.corpus_count
        )
        log(f"NODLINK {path.name}: saving FastText")
        model.save(str(path))
        return model

    def _object_weights(self, records):
        """按原码的全部行为行统计近义词对象出现的进程集合，并计算逆频率。"""
        names, vectors, frequency = [], [], defaultdict(set)
        for index, record in enumerate(
            log_tqdm(records, "NODLINK object vocabulary", unit="process")
        ):
            for line in record:
                tokens = sanitize_string(line)
                if not tokens:
                    continue
                name = "/".join(tokens)
                if name not in frequency:
                    names.append(name)
                    vectors.append(
                        np.mean(
                            [self.words.wv[token] for token in tokens], axis=0
                        ).tolist()
                    )
                frequency[name].add(index)
        log("NODLINK object weights: computing cosine similarity matrix")
        similarities = cosine_similarity(np.asarray(vectors))
        weights = {}
        for index, name in enumerate(
            log_tqdm(names, "NODLINK object weights", unit="object")
        ):
            present = set(frequency[name])
            for neighbor in np.where(
                similarities[index] > self.config["stability"]["similarity"]
            )[0]:
                present.update(frequency[names[neighbor]])
            weights[name] = math.log(len(records) / len(present), 2)
        return weights

    def _process_vectors(self, records):
        """按原码先编码命令，再聚合相邻对象的加权向量，保留记录次序。"""
        mean_weight = np.mean(list(self.weights.values()))
        vectors, names, stability_vectors = [], [], []
        for record in log_tqdm(records, "NODLINK process vectors", unit="process"):
            tokens = [value for line in record if (value := sanitize_string(line))]
            if not tokens:
                raise ValueError("NODLINK normal behavior has no usable tokens")
            names.append("/".join(tokens[0]))
            current = [
                np.mean([self.commands.wv[token] for token in tokens[0]], axis=0)
                * mean_weight
            ]
            for words in tokens[1:]:
                value = np.mean([self.words.wv[token] for token in words], axis=0)
                current.append(value * self.weights.get("/".join(words), mean_weight))
            vectors.append(np.mean(current, axis=0).tolist())
            stability_vectors.append(
                np.mean([value.tolist() for value in current], axis=0).tolist()
            )
        return vectors, names, stability_vectors


def project_event(source, target, relation):
    """将支持的实际交互投影为 Sysdig 字段，同时保留文本身份到公开 UUID 的关联。"""
    operation = relation.removeprefix("EVENT_").lower()
    if operation == "execute":
        operation = "execve"
    if operation in PROCESS_OPERATIONS:
        if source["type"] != "subject" or target["type"] != "subject":
            return None, "missing_parent_or_child_process"
        left, right = source, target
        key = "PROCESS"
    elif operation in FILE_OPERATIONS | NETWORK_OPERATIONS:
        expected = "file" if operation in FILE_OPERATIONS else "netflow"
        if source["type"] == "subject" and target["type"] == expected:
            left, right = source, target
        elif target["type"] == "subject" and source["type"] == expected:
            left, right = target, source
        else:
            return None, "unsupported_endpoint_types"
        key = "FILE" if expected == "file" else "NET"
    else:
        return None, "unsupported_native_operation"
    first, second = label(left), label(right)
    if first is None or second is None:
        return None, "missing_observed_attributes"
    if any(c in value for value in (first, second) for c in ("\n", "\r")):
        return None, "unsupported_multiline_label"
    row = {
        "evt.type": operation,
        "proc.cmdline": second if key == "PROCESS" else first,
        "proc.pcmdline": first if key == "PROCESS" else None,
        "fd.name": None if key == "PROCESS" else second,
    }
    return (key, row, ((left["id"], first), (right["id"], second))), None


def training_behaviors(store):
    """按原方法的文件、进程、网络顺序构建正常图，再读取每个进程的邻接行为。"""
    with readonly_store(store) as db:
        nodes = {
            uuid: {
                "id": uuid,
                "type": NATIVE_TYPES.get(kind, kind),
                "attributes": json.loads(attrs),
            }
            for uuid, kind, attrs in db.execute("SELECT uuid,type,attrs FROM nodes")
        }
        groups = {key: [] for key in ("FILE", "PROCESS", "NET")}
        for source, target, relation in db.execute(
            "SELECT src,dst,relation FROM edges WHERE role=1 ORDER BY ns,window_id,source_order"
        ):
            projected, reason = project_event(nodes[source], nodes[target], relation)
            if reason is None:
                key, row, _ = projected
                groups[key].append(row)
    graph, attributes = nx.DiGraph(), {}
    for key, rows in groups.items():
        node_ids, edges = set(), set()
        for row in rows:
            source = row["proc.pcmdline"] if key == "PROCESS" else row["proc.cmdline"]
            target = row["proc.cmdline"] if key == "PROCESS" else row["fd.name"]
            left, right = text_id(source), text_id(target)
            attributes.setdefault(left, {"label": source, "type": 0})
            attributes.setdefault(
                right,
                {
                    "label": target,
                    "type": 0 if key == "PROCESS" else 1 if key == "FILE" else 2,
                },
            )
            node_ids.update((left, right))
            edges.add((left, right))
        graph.add_nodes_from((node, attributes[node]) for node in sorted(node_ids))
        graph.add_edges_from(sorted(edges))
    records = []
    for node in graph:
        if graph.nodes[node]["type"] != 0 or not graph.nodes[node]["label"]:
            continue
        lines = [graph.nodes[node]["label"].strip().lower()]
        for neighbor in [*graph.successors(node), *graph.predecessors(node)]:
            attributes = graph.nodes[neighbor]
            if attributes["type"] != 0 and attributes["label"] not in ("unknown", ""):
                lines.append(attributes["label"].strip().lower())
        records.append(lines)
    return records


def label(node):
    """按真实节点类型提取命令、路径或网络端点，不将 UUID 当作模型特征。"""
    attributes = node["attributes"]
    if node["type"] == "subject":
        return observed_text(attributes.get("cmd")) or observed_text(
            attributes.get("path")
        )
    if node["type"] == "file":
        return observed_text(attributes.get("path"))
    endpoints = []
    for side in ("src", "dst"):
        address = observed_text(attributes.get(side + "_addr"))
        port = observed_text(attributes.get(side + "_port"))
        if address:
            endpoints.append(address + (":" + port if port else ""))
    return "->".join(endpoints) or None


def observed_text(value):
    """读取实际观察到的文本属性，将缺失值和空占位符视为不可用。"""
    if value is None or str(value).strip() in {"", "None", "NA", "null"}:
        return None
    return str(value)


def text_id(text):
    """按原方法的文本身份合并节点；公开 UUID 单独保留用于证据回溯。"""
    return md5(text.encode("utf8")).hexdigest()


def sanitize_string(s):
    """沿用 Sysdig 去端口、地址分段的规则，适配映射 IPv6 和短端点。"""
    s = s.strip().encode("ascii", errors="ignore").decode()
    endpoints = re.fullmatch(r"([0-9a-fA-F:.]*):[0-9]*->([0-9a-fA-F:.]*):[0-9]*", s)
    if endpoints:
        # 每端最后一个冒号分隔端口；映射 IPv6 使用其中的 IPv4 地址。
        addresses = [
            re.sub(r"^::ffff:", "", address.lower()) for address in endpoints.groups()
        ]
        return [
            part for address in addresses for part in re.split(r"[.:]", address) if part
        ]
    for i in s:
        if i in string.punctuation:
            s = s.replace(i, " ")
    split_path = s.lower().split()
    newline = []
    for item in split_path:
        if len(item) < 2 or item.isdigit():
            continue
        if len(item) <= 5 and len(item) >= 2:
            newline.append(item)
        else:
            try:
                if not nonsense(item):
                    newline.append(item)
                else:
                    newline.append("hash")
            except Exception:
                continue
    split_path = [item for item in filter(lambda x: x != "", newline)]
    return split_path


def project_node(node):
    """将公开节点属性一次转换为原始 Sysdig 投影所需的类型和身份。"""
    return {
        "id": node["node_uuid"],
        "type": NATIVE_TYPES.get(node["node_type"], node["node_type"]),
        "attributes": node["attributes"],
    }
