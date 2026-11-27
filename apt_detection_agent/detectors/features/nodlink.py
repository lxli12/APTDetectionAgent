"""节点文本分词、嵌入训练及特征表示。"""

from __future__ import annotations
from apt_detection_agent.detectors.features.velox import tokenize_label
from apt_detection_agent.utils.configuration import SEED
from pathlib import Path
import os
import re
from gensim.models import FastText, Word2Vec
from gensim.models.callbacks import CallbackAny2Vec
from gensim.models.doc2vec import TaggedDocument
from nltk.tokenize import word_tokenize
from torch_geometric.data import Data
import numpy as np
import torch
from apt_detection_agent.preprocessing.events import validate_view, view_manifest
from apt_detection_agent.utils.runtime import log, log_start, log_tqdm
from apt_detection_agent.utils.storage import atomic_json, digest, file_hash






# 上游来源、固定版本与实现范围见 THIRD_PARTY_NOTICES.md。
# 授权及修改说明见 THIRD_PARTY_NOTICES.md 与 licenses/。


# ' '.join((str(attrs.get(k, attrs.get(fallback, ''))) for (k, fallback) in
# (('remote_ip', 'dst_addr'), ('remote_port', 'dst_port'))))。
def nodlink_label(node):
    attrs = node.attributes
    if node.node_type == "subject":
        return str(attrs.get("cmd_line", attrs.get("cmd", "")))
    if node.node_type == "file":
        return str(attrs.get("path", ""))
    return " ".join(
        str(attrs.get(k, attrs.get(fallback, "")))
        for k, fallback in (("remote_ip", "dst_addr"), ("remote_port", "dst_port"))
    )


def fit_nodlink_text(views, output, embedding_epochs=100, workers=1):
    """只使用正常训练节点的去重标签拟合 PIDSMaker FastText。"""

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    labels, corpus = set(), []
    for view in views:
        if view["split"] != "train":
            raise ValueError("NODLINK text reference must use normal train only")
        nodes, _ = validate_view(view)
        for node in nodes:
            label = nodlink_label(node)
            if label not in labels:
                labels.add(label)
                corpus.append(tokenize_label(label, node.node_type))
    model = FastText(
        min_count=2,
        vector_size=256,
        workers=workers,
        alpha=0.01,
        window=3,
        negative=3,
        seed=SEED,
    )
    model.build_vocab(corpus)
    if not len(model.wv):
        raise ValueError("normal text has no tokens meeting min_count=2")

    class EpochProgress(CallbackAny2Vec):
        def on_epoch_end(self, model):
            progress.update(1)

    with log_tqdm(range(embedding_epochs), "FastText epoch") as progress:
        model.train(
            corpus,
            epochs=embedding_epochs,
            total_examples=len(corpus),
            callbacks=[EpochProgress()],
        )
    model.save(str(output / "fasttext.pkl"))
    atomic_json(
        output / "text.json",
        {
            "fit_split": "train",
            "epochs": embedding_epochs,
            "workers": workers,
            "source_views": [digest(v) for v in views],
        },
    )
    return {"model": model, "manifest_hash": file_hash(output / "text.json")}


def nodlink_features(view, text_reference):
    """与 PIDSMaker 相同的标签均值/L2向量及补反向边规则；不在线拟合。"""

    nodes, edges = validate_view(view)
    nodes = sorted(nodes, key=lambda node: node.node_uuid)
    vectors = []
    for node in nodes:
        tokens = tokenize_label(nodlink_label(node), node.node_type)
        vector = np.mean([text_reference["model"].wv[word] for word in tokens], axis=0)
        vector = vector / (np.linalg.norm(vector) + 1e-12)
        if not np.isfinite(vector).all():
            raise ValueError("nonfinite PIDSMaker node embedding")
        vectors.append(vector)
    ids = [n.node_uuid for n in nodes]
    positions = {node: i for i, node in enumerate(ids)}
    pairs = [(positions[e.src_uuid], positions[e.dst_uuid]) for e in edges]
    # 与 transformation_undirected.main 一致：只对原图不存在反向边的边补边。
    present = set(pairs)
    pairs += [(v, u) for u, v in list(pairs) if (v, u) not in present]
    data = Data(
        x=torch.tensor(np.asarray(vectors), dtype=torch.float32),
        edge_index=torch.tensor(pairs, dtype=torch.long).t().contiguous(),
    )
    return data, view_manifest(view, ids, text_reference["manifest_hash"])




















# 原生 Sysdig 输入投影：只使用真实已观察属性。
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


def observed_text(value):
    if value is None or str(value).strip() in {"", "None", "NA", "null"}:
        return None
    return str(value)


# observed_text(attributes.get('path'))；或 '->'.join(endpoints) or None。
def label(node):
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


# 'unsupported_endpoint_types')；或 (None, 'unsupported_native_operation')；或 其他分支见函数内
# return。
def project_event(source, target, relation):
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
