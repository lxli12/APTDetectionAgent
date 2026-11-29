"""ORTHRUS 原生分词、Word2Vec 特征和边批次。

只在 benign train 拟合词向量；未知词用零向量，验证和测试不更新词表。
"""

from pathlib import Path

from gensim.models import Word2Vec
import networkx as nx
import numpy as np
import torch
from torch_geometric.data import TemporalData
from torch_geometric.loader import TemporalDataLoader

from apt_detection_agent.detectors.features import (
    cal_word_weight,
    tokenize_netflow,
    tokenize_path,
)
from apt_detection_agent.preprocessing.graphs import fuse_window
from apt_detection_agent.utils.configuration import SEED
from apt_detection_agent.utils.runtime import log, log_tqdm

rel2id = {
    1: "EVENT_CONNECT",
    "EVENT_CONNECT": 1,
    2: "EVENT_EXECUTE",
    "EVENT_EXECUTE": 2,
    3: "EVENT_OPEN",
    "EVENT_OPEN": 3,
    4: "EVENT_READ",
    "EVENT_READ": 4,
    5: "EVENT_RECVFROM",
    "EVENT_RECVFROM": 5,
    6: "EVENT_RECVMSG",
    "EVENT_RECVMSG": 6,
    7: "EVENT_SENDMSG",
    "EVENT_SENDMSG": 7,
    8: "EVENT_SENDTO",
    "EVENT_SENDTO": 8,
    9: "EVENT_WRITE",
    "EVENT_WRITE": 9,
    10: "EVENT_CLONE",
    "EVENT_CLONE": 10,
}
ntype2id = {
    1: "subject",
    "subject": 1,
    2: "file",
    "file": 2,
    3: "netflow",
    "netflow": 3,
}


class OrthrusFeatures:
    """使用正常训练词表编码窗口内可见节点和交互。"""

    def __init__(self, cfg, ids, text=None, fuse=True):
        """绑定方法配置、公开节点索引和可选冻结词向量。"""
        self.cfg, self.ids, self.text, self.fuse = cfg, ids, text, fuse
        self.options = cfg.edge_featurization.embed_nodes.feature_word2vec
        self.vectors = {}

    def label(self, node):
        """按节点类型和配置提取可见路径、命令或网络端点。"""
        attrs = node["attributes"]
        kind = {
            "SUBJECT_PROCESS": "subject",
            "FILE_OBJECT_FILE": "file",
            "NetFlowObject": "netflow",
        }.get(node["node_type"], node["node_type"])
        if kind == "subject":
            label = str(attrs.get("path")) + (
                " " + str(attrs.get("cmd")) if self.options.use_cmd else ""
            )
        elif kind == "file":
            label = str(attrs.get("path"))
        else:
            label = str(attrs.get("dst_addr")) + (
                ":" + str(attrs.get("dst_port")) if self.options.use_port else ""
            )
        return kind, label

    def tokens(self, kind, label):
        """按配置加入节点类型前缀并使用对应分词规则。"""
        tokenizer = {
            "subject": tokenize_path,
            "file": tokenize_path,
            "netflow": tokenize_netflow,
        }[kind]
        return tokenizer(f"{kind} {label}" if self.options.use_node_types else label)

    def fit(self, nodes, path):
        """仅用正常训练节点的去重标签拟合并归一化词向量。"""
        corpus = {}
        for node in nodes:
            kind, label = self.label(node)
            corpus[label] = self.tokens(kind, label)
        corpus = list(corpus.values())
        opts = self.options
        log("ORTHRUS word vectors: building vocabulary and training first epoch")
        self.text = Word2Vec(
            corpus,
            vector_size=self.cfg.edge_featurization.embed_nodes.emb_dim,
            window=opts.window_size,
            min_count=opts.min_count,
            sg=opts.use_skip_gram,
            workers=opts.num_workers,
            epochs=1,
            compute_loss=opts.compute_loss,
            negative=opts.negative,
            seed=SEED,
        )
        for _ in log_tqdm(
            range(opts.epochs - 1),
            f"ORTHRUS word vectors (epochs 2–{opts.epochs})",
            unit="epoch",
        ):
            self.text.train(
                corpus,
                epochs=1,
                total_examples=len(corpus),
                compute_loss=opts.compute_loss,
            )
        log("ORTHRUS word vectors: normalizing and saving")
        # 等价于原码 init_sims(replace=True)，训练后将冻结词向量归一化。
        self.text.wv.fill_norms(force=True)
        self.text.wv.vectors = self.text.wv.get_normed_vectors()
        self.text.wv.norms = np.ones(len(self.text.wv), dtype=np.float32)
        self.text.save(str(path))
        log("ORTHRUS word vectors: saved; preparing window features")

    def vector(self, node):
        """按原位置权重计算文本向量，未知词使用零向量。"""
        kind, label = self.label(node)
        key = kind, label
        if key not in self.vectors:
            tokens = self.tokens(kind, label)
            zero = np.zeros(self.text.vector_size)
            weights = (
                cal_word_weight(len(tokens), self.options.decline_rate)
                if tokens
                else []
            )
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
            self.vectors[key] = vector / norm if norm else vector
        return kind, self.vectors[key]

    def encode(self, edges, nodes):
        """按原图遍历顺序融合窗口边并拼接两端文本、类型与关系。"""
        graph = nx.MultiDiGraph()
        for edge in fuse_window(edges, self.fuse):
            graph.add_edge(edge.src_uuid, edge.dst_uuid, event=edge)
        ordered = [attrs["event"] for _, _, attrs in graph.edges(data=True)]
        messages = []
        for edge in ordered:
            sk, sv = self.vector(nodes[edge.src_uuid])
            tk, tv = self.vector(nodes[edge.dst_uuid])
            messages.append(
                torch.cat(
                    (
                        torch.nn.functional.one_hot(torch.tensor(ntype2id[sk] - 1), 3),
                        torch.from_numpy(sv),
                        torch.nn.functional.one_hot(
                            torch.tensor(rel2id[edge.relation] - 1), 10
                        ),
                        torch.nn.functional.one_hot(torch.tensor(ntype2id[tk] - 1), 3),
                        torch.from_numpy(tv),
                    )
                )
            )
        data = TemporalData(
            src=torch.tensor([self.ids[e.src_uuid] for e in ordered]),
            dst=torch.tensor([self.ids[e.dst_uuid] for e in ordered]),
            t=torch.tensor([e.event_ns for e in ordered]),
            msg=torch.stack(messages).float(),
        )
        return data, ordered


def load_data_set(cfg, path, split):
    """顺序读取已保存的正常图特征，并转换为网络输入。"""
    data = [
        torch.load(p, weights_only=False, map_location="cpu")
        for p in sorted((Path(path) / split).glob("*.pt"))
    ]
    return extract_msg_from_data(data, cfg) if data else []


def extract_msg_from_data(data_set: list[TemporalData], cfg) -> list[TemporalData]:
    """拆分端点类型、文本向量和关系，构造节点与边特征。"""
    emb_dim = cfg.edge_featurization.embed_nodes.emb_dim
    node_type_dim = cfg.dataset.num_node_types
    edge_type_dim = cfg.dataset.num_edge_types

    msg_len = data_set[0].msg.shape[1]
    expected_msg_len = (emb_dim * 2) + (node_type_dim * 2) + edge_type_dim
    if msg_len != expected_msg_len:
        raise ValueError(
            f"The msg has an invalid shape, found {msg_len} instead of {expected_msg_len}"
        )

    field_to_size = [
        ("src_type", node_type_dim),
        ("src_emb", emb_dim),
        ("edge_type", edge_type_dim),
        ("dst_type", node_type_dim),
        ("dst_emb", emb_dim),
    ]
    for g in data_set:
        fields = {}
        idx = 0
        for field, size in field_to_size:
            fields[field] = g.msg[:, idx : idx + size]
            idx += size

        x_src = fields["src_emb"]
        x_dst = fields["dst_emb"]

        if cfg.detection.gnn_training.encoder.use_node_type_in_node_feats:
            x_src = torch.cat([x_src, fields["src_type"]], dim=-1)
            x_dst = torch.cat([x_dst, fields["dst_type"]], dim=-1)

        if "predict_edge_type" in cfg.detection.gnn_training.decoder.used_methods:
            msg = torch.cat([x_src, x_dst], dim=-1)
        else:
            msg = torch.cat([x_src, x_dst, fields["edge_type"]], dim=-1)

        edge_feats = build_edge_feats(fields, msg, cfg)

        g.x_src = x_src
        g.x_dst = x_dst
        g.msg = msg
        g.edge_type = fields["edge_type"]
        g.edge_feats = edge_feats
        g.edge_index = torch.stack([g.src, g.dst])

    return data_set


def extract_msg_node_type_only(data_set: list[TemporalData], cfg) -> list[TemporalData]:
    """拆分仅含节点类型的消息，并构造配置要求的边特征。"""
    node_type_dim = cfg.dataset.num_node_types
    edge_type_dim = cfg.dataset.num_edge_types

    msg_len = data_set[0].msg.shape[1]
    expected_msg_len = (node_type_dim * 2) + edge_type_dim
    if msg_len != expected_msg_len:
        raise ValueError(
            f"The msg has an invalid shape, found {msg_len} instead of {expected_msg_len}"
        )

    field_to_size = [
        ("src_type", node_type_dim),
        ("edge_type", edge_type_dim),
        ("dst_type", node_type_dim),
    ]
    for g in data_set:
        fields = {}
        idx = 0
        for field, size in field_to_size:
            fields[field] = g.msg[:, idx : idx + size]
            idx += size

        x_src = fields["src_type"]
        x_dst = fields["dst_type"]

        if "predict_edge_type" in cfg.detection.gnn_training.decoder.used_methods:
            msg = torch.cat([x_src, x_dst], dim=-1)
        else:
            msg = torch.cat([x_src, x_dst, fields["edge_type"]], dim=-1)

        edge_feats = build_edge_feats(fields, msg, cfg)

        g.x_src = x_src
        g.x_dst = x_dst
        g.msg = msg
        g.edge_type = fields["edge_type"]
        g.edge_feats = edge_feats
        g.edge_index = torch.stack([g.src, g.dst])

    return data_set


def build_edge_feats(fields, msg, cfg):
    """按配置次序拼接关系类型与端点消息，避免将预测目标混入消息。"""
    edge_features = list(
        map(
            lambda x: x.strip(),
            cfg.detection.gnn_training.encoder.edge_features.split(","),
        )
    )
    edge_feats = []
    if "edge_type" in edge_features:
        edge_feats.append(fields["edge_type"])
    if "msg" in edge_features:
        edge_feats.append(msg)
    edge_feats = torch.cat(edge_feats, dim=-1) if len(edge_feats) > 0 else None
    return edge_feats


def custom_temporal_data_loader(data: TemporalData, batch_size: int, *args, **kwargs):
    """顺序切分窗口事件，并同步重建每个批次的边索引。"""
    loader = TemporalDataLoader(data, batch_size=batch_size, *args, **kwargs)
    for batch in loader:
        batch.edge_index = torch.stack([batch.src, batch.dst])
        yield batch
