"""将共享窗口变换为 ProvFusion 的属性图和有向合并关系图。

依据 Yang 等人的 ProvFusion 特征流程；固定来源见 THIRD_PARTY_NOTICES.md。
文本拟合复用 ORTHRUS 的同源分词和词向量流程，只消费正常训练节点。
"""

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Data

from apt_detection_agent.detectors.features.orthrus import OrthrusFeatures, ntype2id


class ProvFusionFeatures(OrthrusFeatures):
    """复用正常文本资源，保留作者三类节点、方向和关系向量归一化。"""

    def encode(self, edges, nodes):
        """按原始索引排序节点，批量合并同端点关系，再加入独立自环类别。"""
        uuids = sorted({uuid for edge in edges for uuid in (edge.src_uuid, edge.dst_uuid)})
        indices = {uuid: index for index, uuid in enumerate(uuids)}
        kinds, vectors = zip(*(self.vector(nodes[uuid]) for uuid in uuids))
        types = torch.tensor([ntype2id[kind] - 1 for kind in kinds])
        x = torch.cat((F.one_hot(types, 3).float(), torch.from_numpy(np.stack(vectors)).float()), dim=1)
        pairs = torch.tensor([[indices[edge.src_uuid], indices[edge.dst_uuid]] for edge in edges])
        unique, inverse = torch.unique(pairs, dim=0, return_inverse=True)
        relations = torch.tensor([self.rel2id[edge.relation] - 1 for edge in edges])
        width = self.cfg.dataset.num_edge_types + 1
        labels = torch.zeros(len(unique), width)
        labels.scatter_reduce_(0, inverse[:, None].expand(-1, width), F.one_hot(relations, width).float(), reduce="amax")
        nonself = unique[:, 0] != unique[:, 1]
        loop = torch.arange(len(uuids))
        edge_index = torch.cat((unique[nonself].T, torch.stack((loop, loop))), dim=1)
        edge_attr = torch.cat((labels[nonself], F.one_hot(torch.full_like(loop, width - 1), width).float()))
        edge_attr = edge_attr / edge_attr.sum(dim=1, keepdim=True)
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr), uuids
