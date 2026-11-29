"""VELOX 训练语料、冻结文本向量与窗口图批次；不依赖上游仓库路径。

"""

from gensim.models import Word2Vec
import numpy as np
import torch
from torch.nn import functional as F

from apt_detection_agent.detectors.features import (
    cal_word_weight,
    tokenize_netflow,
    tokenize_path,
)
from apt_detection_agent.preprocessing.events import NODE_TYPES
from apt_detection_agent.preprocessing.graph_data import (
    CollatableTemporalData,
    GraphReindexer,
)
from apt_detection_agent.preprocessing.graphs import NATIVE_TYPES, fuse_window
from apt_detection_agent.utils.configuration import SEED
from apt_detection_agent.utils.runtime import log, log_tqdm


class VeloxFeatures:
    """复用训练词表编码当前窗口，测试阶段不更新词向量或文本统计。"""

    def __init__(self, config, node_ids, partition, text=None):
        """绑定原方法特征参数、公开节点编号和当前分区的关系顺序。"""
        self.config = config
        self.node_ids = node_ids
        self.text = text
        self.vectors = {}
        self.node_types = {name: index for index, name in enumerate(NODE_TYPES)}
        # source_relations 用于查询时排序；模型编号必须保留原方法词表顺序。
        from_types = config["relation_vocabulary"]
        self.relations = {name: index for index, name in enumerate(from_types)}
        self.partition = partition

    def fit(self, nodes, path, workers):
        """仅以正常训练节点构造去重语料，按原码的首轮和后续轮次训练 Word2Vec。"""
        corpus, seen = [], set()
        for node in nodes:
            kind, label = self.label(node)
            if label not in seen:
                seen.add(label)
                corpus.append(tokenize_label(label, kind))
        settings = self.config["text"]
        log("VELOX word vectors: building vocabulary and training first epoch")
        self.text = Word2Vec(
            corpus,
            alpha=settings["alpha"],
            vector_size=settings["dimensions"],
            window=settings["window"],
            min_count=settings["min_count"],
            sg=settings["skip_gram"],
            workers=workers,
            epochs=1,
            compute_loss=settings["compute_loss"],
            negative=settings["negative"],
            seed=SEED,
        )
        for _ in log_tqdm(
            range(settings["epochs"] - 1),
            f"VELOX word vectors (epochs 2–{settings['epochs']})",
            unit="epoch",
        ):
            self.text.running_training_loss = 0
            self.text.train(
                corpus,
                epochs=1,
                total_examples=len(corpus),
                compute_loss=settings["compute_loss"],
            )
        log("VELOX word vectors: normalizing and saving")
        self.text.init_sims(replace=True)
        self.text.save(str(path))
        log("VELOX word vectors: saved; preparing graph features")
        self.vectors.clear()

    def encode(self, edges, nodes):
        """按原方法融合和遍历窗口边，产生类型与文本组成的端点特征。"""
        ordered = fuse_window(edges, self.config["fuse_edges"])
        for edge in ordered:
            for uuid in (edge.src_uuid, edge.dst_uuid):
                self.node_ids.setdefault(uuid, len(self.node_ids))
        source, target, relation = [], [], []
        for edge in ordered:
            source.append(self.vector(nodes[edge.src_uuid]))
            target.append(self.vector(nodes[edge.dst_uuid]))
            relation.append(self.relations[edge.relation])
        graph = CollatableTemporalData(
            src=torch.tensor([self.node_ids[e.src_uuid] for e in ordered]),
            dst=torch.tensor([self.node_ids[e.dst_uuid] for e in ordered]),
            t=torch.tensor([e.event_ns for e in ordered]),
            x_src=torch.stack(source),
            x_dst=torch.stack(target),
            edge_type=F.one_hot(torch.tensor(relation), len(self.relations)).float(),
        )
        return graph, ordered

    def batches(self, graph, device):
        """先按原批大小截取边，再保留原方法的两次均值节点特征聚合。"""
        reindexer = GraphReindexer(
            device, len(self.node_ids), fix_buggy_graph_reindexer=False
        )
        size = self.config["batch_size"]
        for start in range(0, graph.num_events, size):
            batch = graph[start : start + size].to(device)
            batch.original_edge_index = batch.edge_index.clone()
            batch.x, edge_index, batch.original_n_id = reindexer._reindex_graph(
                batch.edge_index, batch.x_src, batch.x_dst
            )
            batch.src, batch.dst = edge_index
            yield batch

    def label(self, node):
        """按原配置拼接节点类型、可见路径、命令及网络端点字段。"""
        kind = NATIVE_TYPES.get(node["node_type"], node["node_type"])
        attributes = node["attributes"]
        fields = {
            "type": kind,
            "path": str(attributes.get("path")),
            "cmd_line": str(attributes.get("cmd")),
            "remote_ip": str(attributes.get("dst_addr")),
            "remote_port": str(attributes.get("dst_port")),
        }
        return kind, " ".join(fields[name] for name in self.config["node_labels"][kind])

    def vector(self, node):
        """按词元位置加权并归一化文本向量，再拼接节点类型。"""
        kind, label = self.label(node)
        key = kind, label
        if key not in self.vectors:
            tokens = tokenize_label(label, kind)
            zeros = np.zeros(self.text.vector_size)
            weights = (
                cal_word_weight(len(tokens), self.config["text"]["decline_rate"])
                if tokens
                else []
            )
            vector = (
                np.mean(
                    [
                        weight
                        * (self.text.wv[token] if token in self.text.wv else zeros)
                        for weight, token in zip(weights, tokens)
                    ],
                    axis=0,
                )
                if tokens
                else zeros
            )
            vector = vector / (np.linalg.norm(vector) + 1e-12)
            node_type = F.one_hot(
                torch.tensor(self.node_types[kind]), len(self.node_types)
            )
            self.vectors[key] = torch.cat((torch.from_numpy(vector), node_type)).float()
        return self.vectors[key]


def tokenize_label(node_label, node_type):
    """根据节点类型选择文本分词规则，空标签保留一个空词元。"""
    if node_label == "":
        return [""]
    elif node_type in {"subject", "file"}:
        return tokenize_path(node_label)
    elif node_type == "netflow":
        return tokenize_netflow(node_label)
    raise ValueError("Invalid node type")
