"""NODLINK 编码器、解码器与重构模型。"""

# 模块关系：邻居求和聚合 → 编码器采样潜变量 → 解码器重构 256 维特征；外层以重构误差构造异常分数。

# 上游来源、固定版本与实现范围见 THIRD_PARTY_NOTICES.md。
# 授权及修改说明见 THIRD_PARTY_NOTICES.md 与 licenses/。


from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# 类型职责：将 256 维节点特征映射为潜变量均值与尺度，并按原生规则采样。
class NODLINKEncoder(nn.Module):
    # 用途：初始化 NODLINKEncoder 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：latent_dims：网络输入、输出或潜变量维度。
    #       device：计算设备或是否强制使用 CPU；默认 'cpu'。
    # 返回：None；依赖引用与初始状态保存在实例上。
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

    # 用途：把 256 维特征映射为均值与尺度并采样潜变量，同时记录原生 KL 项。
    # 输入：x：当前层的特征、潜变量或隐藏状态张量；维度由该层合同决定。
    # 返回：潜变量 z；形状为节点数×latent_dims。
    # 状态：更新实例字段 kl。
    def forward(self, x):
        x = F.relu(self.linear1(x))
        x = F.relu(self.linear2(x))
        mu = self.linear3(x)
        sigma = torch.exp(self.linear4(x))
        z = mu + sigma * self.N.sample(mu.shape)
        self.kl = (sigma**2 + mu**2 - torch.log(sigma) - 1 / 2).sum()
        return z


# 类型职责：把潜变量逐层映射回 256 维节点特征空间。
class NODLINKDecoder(nn.Module):
    # 用途：初始化 NODLINKDecoder 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：latent_dims：网络输入、输出或潜变量维度。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, latent_dims):
        super(NODLINKDecoder, self).__init__()
        self.linear1 = nn.Linear(latent_dims, 64)
        self.linear2 = nn.Linear(64, 128)
        self.linear3 = nn.Linear(128, 256)

    # 用途：将潜变量通过三层线性网络还原为原特征空间。
    # 输入：z：当前层的特征、潜变量或隐藏状态张量；维度由该层合同决定。
    # 返回：节点数×256 的重构特征；最后一层不施加激活。
    def forward(self, z):
        z = F.relu(self.linear1(z))
        z = F.relu(self.linear2(z))
        z = self.linear3(z)
        return z


# 类型职责：PIDSMaker SumAggregation + NodLinkDecoder，重构每个节点的 FastText 向量。
class NODLINKModel(nn.Module):
    """PIDSMaker SumAggregation + NodLinkDecoder，重构每个节点的 FastText 向量。

    来源：PIDSMaker 32602734 的 encoders/sum_aggregation.py、
    decoders/nodlink_decoder.py 和 objectives/reconstruct_node_feat.py。
    训练用均值 MSE，推理用逐节点平方误差之和；不混入 Sysdig 的 KL/IDF。
    """

    # 用途：初始化 NODLINKModel 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：latent_dims：网络输入、输出或潜变量维度；默认 32。
    #       device：计算设备或是否强制使用 CPU；默认 'cpu'。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, latent_dims=32, device="cpu"):
        super().__init__()
        self.lin1 = nn.Linear(256, 256)
        self.lin2 = nn.Linear(256, 256)
        self.encoder = NODLINKEncoder(latent_dims, device)
        self.decoder = NODLINKDecoder(latent_dims)

    # 用途：沿入边累加邻居特征，再进行线性变换、编码和解码。
    # 输入：data：当前模型或预处理阶段使用的图／特征对象。
    # 返回：与 data.x 同形状的重构特征；异常分数由外层重构误差计算。
    def forward(self, data):
        neighbors = torch.zeros_like(data.x)
        neighbors.index_add_(0, data.edge_index[1], data.x[data.edge_index[0]])
        h = self.lin2(torch.tanh(self.lin1(neighbors)))
        return self.decoder(self.encoder(h))
