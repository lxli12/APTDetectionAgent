"""按 ProvAgent §4.1 构建语义、操作频率和空闲时间特征及细粒度身份。"""

from pathlib import PurePosixPath
import re

import numpy as np
import torch
from gensim.models import Word2Vec

from apt_detection_agent.preprocessing.featurization import graph_nodes, graph_windows
from apt_detection_agent.preprocessing.graphs import readonly_store
from apt_detection_agent.utils.configuration import SEED, execution_settings

KINDS = {"SUBJECT_PROCESS": "subject", "FILE_OBJECT_FILE": "file", "NetFlowObject": "netflow", "subject": "subject", "file": "file", "netflow": "netflow"}


def identity(node):
    """身份采用表1的进程名、文件名和服务端口；解析约定见比较文档。"""
    kind, attrs = KINDS[node["node_type"]], node["attributes"]
    if kind == "netflow":
        return "netflow:" + str(attrs.get("dst_port") or attrs.get("src_port") or "")
    value = attrs.get("path") or (attrs.get("cmd") or "").split(" ")[0]
    return kind + ":" + PurePosixPath(str(value).replace("\\", "/")).name


def windows(store, split):
    """复用项目正常共享图读取，不读取 test 或标签。"""
    with readonly_store(store) as db:
        _, _, nodes = graph_nodes(db)
        for window, edges in graph_windows(db, split):
            yield window, edges, nodes


def summaries(edges, nodes):
    """把自身属性与按事件时间排序的一跳操作构成 Word2Vec 训练摘要。"""
    tokens, times, counts = {}, {}, {}
    for edge in edges:
        for uuid in (edge.src_uuid, edge.dst_uuid):
            if uuid not in tokens:
                node = nodes[uuid]
                text = " ".join(str(value) for value in node["attributes"].values() if value is not None)
                tokens[uuid] = [KINDS[node["node_type"]], *re.findall(r"[\w]+", text)]
                times[uuid], counts[uuid] = [], []
            tokens[uuid].append(edge.relation.lower())
            times[uuid].append(edge.event_ns)
            counts[uuid].append(edge.relation)
    return tokens, times, counts


class Corpus:
    """可重读的正常训练摘要语料。"""

    def __init__(self, store):
        """绑定唯一正常共享图输入。"""
        self.store = store

    def __iter__(self):
        """每轮只生成正常训练窗口的摘要。"""
        for _, edges, nodes in windows(self.store, "train"):
            yield from summaries(edges, nodes)[0].values()


def fit_text(store, options, destination):
    """仅用 train 拟合 skip-gram，未知 token 在后续特征中忽略。"""
    feature = options["features"]
    model = Word2Vec(sentences=Corpus(store), vector_size=options["model"]["semantic_dim"], sg=1, min_count=1,
                     window=feature["word2vec_window"], negative=feature["word2vec_negative"], epochs=feature["word2vec_epochs"],
                     workers=execution_settings()["detector_training"]["embedding_workers"], seed=SEED)
    model.save(str(destination))
    return model


def encode(edges, nodes, text, relations):
    """保留有向邻接；操作向量 L2 归一，时间三统计按论文式2在节点内缩放。"""
    tokens, times, counts = summaries(edges, nodes)
    uuids = sorted(tokens)
    ids = {uuid: index for index, uuid in enumerate(uuids)}
    relation_ids = {relation: index for index, relation in enumerate(relations)}
    values = np.zeros((len(uuids), text.vector_size + len(relations) + 3), dtype=np.float32)
    for index, uuid in enumerate(uuids):
        known = [text.wv[token] for token in tokens[uuid] if token in text.wv]
        if known:
            values[index, :text.vector_size] = np.mean(known, axis=0)
        histogram = np.zeros(len(relations), dtype=np.float32)
        for relation in counts[uuid]:
            histogram[relation_ids[relation]] += 1
        values[index, text.vector_size:text.vector_size + len(relations)] = histogram / max(np.linalg.norm(histogram), np.finfo(np.float32).tiny)
        intervals = np.diff(np.sort(times[uuid])).astype(np.float64) / 1e9
        if len(intervals):
            stats = np.asarray([intervals.min(), intervals.max(), intervals.mean()])
            span = stats.max() - stats.min()
            values[index, -3:] = (stats - stats.min()) / span if span else 0
    edge_index = torch.tensor([[ids[e.src_uuid] for e in edges], [ids[e.dst_uuid] for e in edges]], dtype=torch.long)
    return {"x": torch.from_numpy(values), "edge_index": edge_index, "uuids": uuids,
            "identities": [identity(nodes[uuid]) for uuid in uuids]}
