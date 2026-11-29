"""用当前窗口事件生成 FLASH 语料、冻结词向量及正弦位置编码图特征。

算法来源：DART-Laboratory/Flash-IDS 的 Theia.ipynb；字段适配参考 PIDSMaker。
不跨 train/validation/test 汇总语料，不使用未来窗口或嵌入复用数据库。
"""

import math
from collections import defaultdict

import numpy as np
import torch
from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec
from torch_geometric.data import Data

from apt_detection_agent.preprocessing.graphs import NATIVE_TYPES
from apt_detection_agent.utils.configuration import SEED
from apt_detection_agent.utils.runtime import log, log_tqdm


class FlashFeatures:
    """以三元组语料编码可见节点，保持事件顺序和原始有向多重边。"""

    def __init__(self, config, node_types, text=None):
        """绑定共享节点词表并一次性构造官方正弦位置表。"""
        self.config = config
        self.node_types = {name: index for index, name in enumerate(node_types)}
        self.text = text
        dimensions = config["text"]["dimensions"]
        position = torch.arange(config["text"]["max_positions"]).unsqueeze(1)
        divisor = torch.exp(
            torch.arange(0, dimensions, 2) * (-math.log(10000.0) / dimensions)
        )
        self.positions = torch.zeros(len(position), dimensions)
        self.positions[:, 0::2] = torch.sin(position * divisor)
        self.positions[:, 1::2] = torch.cos(position * divisor)

    def documents(self, edges, nodes):
        """按源标签、操作、目标标签为两端追加语料，空路径不产生词元。"""
        documents = defaultdict(list)
        for edge in edges:
            properties = [self.label(nodes[edge.src_uuid]), edge.relation]
            target = self.label(nodes[edge.dst_uuid])
            if target:
                properties.append(target)
            documents[edge.src_uuid].extend(properties)
            documents[edge.dst_uuid].extend(properties)
        return documents

    def label(self, node):
        """将统一属性映射为进程路径和命令、文件路径或远程网络端点。"""
        kind = NATIVE_TYPES.get(node["node_type"], node["node_type"])
        attributes = node["attributes"]
        fields = {
            "subject": ("path", "cmd"),
            "file": ("path",),
            "netflow": ("dst_addr", "dst_port"),
        }[kind]
        return " ".join(
            str(attributes[name]) for name in fields if attributes.get(name) is not None
        )

    def fit(self, corpus, path, workers):
        """仅拟合正常训练语料，保留官方 Word2Vec 默认算法与 300 轮参数。"""
        settings = self.config["text"]
        log("FLASH word vectors: building vocabulary")
        with log_tqdm(
            None, "FLASH word vectors", total=settings["epochs"], unit="epoch"
        ) as progress:
            self.text = Word2Vec(
                sentences=corpus,
                vector_size=settings["dimensions"],
                window=settings["window"],
                min_count=settings["min_count"],
                workers=workers,
                epochs=settings["epochs"],
                sg=settings["skip_gram"],
                alpha=settings["alpha"],
                min_alpha=settings["min_alpha"],
                negative=settings["negative"],
                sample=settings["sample"],
                seed=SEED,
                callbacks=[_EpochProgress(progress)],
            )
        self.text.save(str(path))
        log("FLASH word vectors: saved; preparing window features")

    def encode(self, edges, nodes):
        """编码当前窗口的节点文档，并返回图与同序公开 UUID。"""
        documents = self.documents(edges, nodes)
        uuids = list(documents)
        index = {uuid: position for position, uuid in enumerate(uuids)}
        vectors = [self.vector(document) for document in documents.values()]
        graph = Data(
            x=torch.from_numpy(np.asarray(vectors, dtype=np.float32)),
            y=torch.tensor(
                [
                    self.node_types[
                        NATIVE_TYPES.get(
                            nodes[uuid]["node_type"], nodes[uuid]["node_type"]
                        )
                    ]
                    for uuid in uuids
                ],
                dtype=torch.long,
            ),
            edge_index=torch.tensor(
                [
                    [index[edge.src_uuid] for edge in edges],
                    [index[edge.dst_uuid] for edge in edges],
                ],
                dtype=torch.long,
            ),
        )
        graph.n_id = torch.arange(len(uuids))
        return graph, uuids

    def vector(self, document):
        """忽略未知词元，按官方长度条件叠加位置编码后平均；空文档维数取模型值。"""
        vectors = [self.text.wv[word] for word in document if word in self.text.wv]
        if not vectors:
            return np.zeros(self.text.vector_size, dtype=np.float32)
        values = torch.from_numpy(np.asarray(vectors, dtype=np.float32))
        if len(document) < self.config["text"]["max_positions"]:
            values = values + self.positions[: len(values)]
        return values.numpy().mean(axis=0)


class _EpochProgress(CallbackAny2Vec):
    """通过官方词向量回调刷新进度，不拆分训练调用或改变学习率调度。"""

    def __init__(self, progress):
        """绑定一次训练的终端进度。"""
        self.progress = progress

    def on_epoch_end(self, model):
        """每完成一轮词向量优化后更新计数。"""
        self.progress.update(1)
