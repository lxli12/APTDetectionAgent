"""将共享窗口变换为 MAGIC 的节点类型与关系类型独热图。

基于 FDUDSDE/MAGIC，Copyright (c) 2023 Jimmyokok；MIT，见 licenses/MAGIC-MIT.txt。
保留官方有向简单图的首条端点边，不读取文本、攻击标签或未来窗口。
"""

import torch
from torch.nn import functional as F
from torch_geometric.data import Data

from apt_detection_agent.preprocessing.graphs import NATIVE_TYPES


class MagicFeatures:
    """使用共享词表和原始顺序生成当前窗口的类型图。"""

    def __init__(self, node_types, relations):
        """绑定固定公开词表，所有数据角色共用相同维数。"""
        self.node_types = {name: index for index, name in enumerate(node_types)}
        self.relations = {name: index for index, name in enumerate(relations)}

    def encode(self, edges, nodes):
        """同一有向端点对只保留第一条边，节点按首次出现顺序编号。"""
        selected = {}
        indices = {}
        for edge in edges:
            indices.setdefault(edge.src_uuid, len(indices))
            indices.setdefault(edge.dst_uuid, len(indices))
            selected.setdefault((edge.src_uuid, edge.dst_uuid), edge)
        uuids = list(indices)
        ordered = list(selected.values())
        types = torch.tensor(
            [
                self.node_types[
                    NATIVE_TYPES.get(nodes[uuid]["node_type"], nodes[uuid]["node_type"])
                ]
                for uuid in uuids
            ],
            dtype=torch.long,
        )
        relations = torch.tensor(
            [self.relations[edge.relation] for edge in ordered], dtype=torch.long
        )
        return Data(
            x=F.one_hot(types, len(self.node_types)).float(),
            edge_index=torch.tensor(
                [
                    [indices[edge.src_uuid] for edge in ordered],
                    [indices[edge.dst_uuid] for edge in ordered],
                ],
                dtype=torch.long,
            ),
            edge_attr=F.one_hot(relations, len(self.relations)).float(),
        ), uuids
