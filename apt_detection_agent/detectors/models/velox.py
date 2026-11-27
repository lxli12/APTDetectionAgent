"""VELOX 线性编码器与关系预测网络，保留原码的层顺序、初始化顺序和交叉熵。

来源：ubc-provenance/PIDSMaker 91ba9a1ce20be8099dc9afea270b2031ce59607c，Apache-2.0。
"""

import torch
from torch import nn
from torch.nn import functional as F


class VeloxModel(nn.Module):
    """以节点特征预测边关系，输出训练均值损失或逐边异常分数。"""

    def __init__(self, input_dim, output_dim, relation_count, projection_factor):
        """按原码先初始化编码器和解码 MLP，再初始化两端投影。"""
        super().__init__()
        self.encoder = nn.Linear(input_dim, output_dim)
        projected = output_dim * projection_factor
        self.decoder = nn.Sequential(
            nn.Linear(projected * 2, projected),
            nn.ReLU(),
            nn.Linear(projected, relation_count),
        )
        self.source_projection = nn.Linear(output_dim, projected)
        self.target_projection = nn.Linear(output_dim, projected)

    def forward(self, batch, inference=False):
        """编码已重索引节点，拼接边两端投影并计算关系交叉熵。"""
        hidden = self.encoder(batch.x)
        source = self.source_projection(hidden[batch.src])
        target = self.target_projection(hidden[batch.dst])
        logits = self.decoder(torch.cat((source, target), dim=-1))
        return F.cross_entropy(
            logits,
            batch.edge_type.argmax(dim=1),
            reduction="none" if inference else "mean",
        )
