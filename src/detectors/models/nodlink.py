"""NODLINK 编码器、解码器与重构模型。"""

# 上游来源、固定版本与符号映射见 docs/detector-source-manifest.json。
# 授权及修改说明见 THIRD_PARTY_NOTICES.md 与 licenses/。


from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class NODLINKEncoder(nn.Module):
    def __init__(self, latent_dims, device="cpu"):
        super(NODLINKEncoder, self).__init__()
        self.linear1 = nn.Linear(256, 128)
        self.linear2 = nn.Linear(128, 64)
        self.linear3 = nn.Linear(64, latent_dims)
        self.linear4 = nn.Linear(64, latent_dims)

        self.N = torch.distributions.Normal(0, 1)
        self.N.loc = self.N.loc.to(device)
        self.N.scale = self.N.scale.to(device)
        self.kl = 0

    # 执行该计算层的前向变换。
    def forward(self, x):
        x = F.relu(self.linear1(x))
        x = F.relu(self.linear2(x))
        mu = self.linear3(x)
        sigma = torch.exp(self.linear4(x))
        z = mu + sigma * self.N.sample(mu.shape)
        self.kl = (sigma**2 + mu**2 - torch.log(sigma) - 1 / 2).sum()
        return z


class NODLINKDecoder(nn.Module):
    def __init__(self, latent_dims):
        super(NODLINKDecoder, self).__init__()
        self.linear1 = nn.Linear(latent_dims, 64)
        self.linear2 = nn.Linear(64, 128)
        self.linear3 = nn.Linear(128, 256)

    # 执行该计算层的前向变换。
    def forward(self, z):
        z = F.relu(self.linear1(z))
        z = F.relu(self.linear2(z))
        z = self.linear3(z)
        return z


class NODLINKModel(nn.Module):
    """PIDSMaker SumAggregation + NodLinkDecoder，重构每个节点的 FastText 向量。

    来源：PIDSMaker 32602734 的 encoders/sum_aggregation.py、
    decoders/nodlink_decoder.py 和 objectives/reconstruct_node_feat.py。
    训练用均值 MSE，推理用逐节点平方误差之和；不混入 Sysdig 的 KL/IDF。
    """

    def __init__(self, latent_dims=32, device="cpu"):
        super().__init__()
        self.lin1 = nn.Linear(256, 256)
        self.lin2 = nn.Linear(256, 256)
        self.encoder = NODLINKEncoder(latent_dims, device)
        self.decoder = NODLINKDecoder(latent_dims)

    # 执行该计算层的前向变换。
    def forward(self, data):
        neighbors = torch.zeros_like(data.x)
        neighbors.index_add_(0, data.edge_index[1], data.x[data.edge_index[0]])
        h = self.lin2(torch.tanh(self.lin1(neighbors)))
        return self.decoder(self.encoder(h))
