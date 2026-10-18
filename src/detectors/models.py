"""Velox、ORTHRUS、OCR-APT、NODLINK 的网络、预测目标与共同计算层。"""

from __future__ import annotations

# NODLINK参考：PIDSMaker 32602734（Apache-2.0），按项目职责组织。
# pidsmaker/encoders/sum_aggregation.py
# pidsmaker/decoders/nodlink_decoder.py

from abc import ABC, abstractmethod
from inspect import signature
from typing import Callable, Dict, Optional, Tuple, Union
import copy
import numbers
import time
import warnings

from scipy.special import erf
from scipy.stats import binom
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch import Tensor
from torch.nn import GRUCell, Linear, Parameter, Parameter as Param
from torch_geometric import compile
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import GIN, TransformerConv
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.typing import Adj, OptTensor, SparseTensor, pyg_lib, torch_sparse
from torch_geometric.utils import index_sort, one_hot, scatter, spmm
from torch_geometric.utils._scatter import scatter_argmax
from torch_geometric.utils.sparse import index2ptr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.typing

from config import decoder_matches_objective
from preprocessing.datasets import get_node_map, get_num_edge_type, get_rel2id
from preprocessing.graphs import GraphReindexer
from runtime_metrics import log

# 来源：pidsmaker/utils/utils.py
# 数学组件来源见 docs/detector-source-manifest.json，授权文本见 licenses/。

# Derived from https://github.com/ubc-provenance/PIDSMaker
# Commit: 32602734bc9f896be5fc0f03f0a185c967cd6624
# License: Apache-2.0; see THIRD_PARTY_NOTICES.md and licenses/.
# Original paths:
#   pidsmaker/encoders/custom_mlp.py
#   pidsmaker/encoders/linear_encoder.py
#   pidsmaker/decoders/custom_edge_mlp_decoder.py
# Project modifications: Consolidated selected project components; see per-source
# modification records in THIRD_PARTY_NOTICES.md. Original algorithms retained.


# ── 共同感知机、分类目标与损失 ──
# 按类别频数计算平衡权重，缺失类别保持零权重。
def compute_class_weights(labels, num_classes):
    """
    Compute balanced class weights for a given set of labels using PyTorch,
    and pad the weights with 0s if some classes are missing in the batch.

    Parameters:
        labels (Tensor): A 1D tensor containing class indices for each sample.
        num_classes (int): The number of unique classes.

    Returns:
        Tensor: A tensor containing the weight for each class, padded to num_classes.
    """

    # From 1-hot to label index
    labels = labels.argmax(dim=-1)

    # Count the number of instances for each class
    class_counts = torch.bincount(labels, minlength=num_classes).float()
    total_count = len(labels)

    # Initialize weights with zeros for all classes
    class_weights = torch.zeros(num_classes, device=labels.device)

    # Avoid division by zero by checking for non-zero class counts
    non_zero_classes = class_counts > 0
    class_weights[non_zero_classes] = total_count / (
        num_classes * class_counts[non_zero_classes]
    )

    return class_weights


# 保存可配置多层感知机及输入输出维度。
class CustomMLPBase(nn.Module):
    # 初始化实例的参数、依赖和状态。
    def __init__(self, in_dim, out_dim, architecture, dropout):
        super().__init__()
        self.mlp = build_mlp_from_string(architecture, in_dim, out_dim, dropout)

    # 返回网络输入维度。
    @property
    def in_dim(self):
        return self.mlp.in_dim

    # 返回网络输出维度。
    @property
    def out_dim(self):
        return self.mlp.out_dim


# 包装网络和维度信息。
class CustomModel(nn.Module):
    # 初始化实例的参数、依赖和状态。
    def __init__(self, in_dim, out_dim, mlp):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.mlp = mlp

    # 执行该计算层的前向变换。
    def forward(self, *args, **kwargs):
        return self.mlp(*args, **kwargs)


# 将层结构字符串解析为多层感知机。
def build_mlp_from_string(arch_str, in_dim, out_dim, dropout):
    # 解析单组线性层、激活和随机失活定义。
    def parse_layer(layer_str, in_dim):
        layers = []
        parts = layer_str.lower().split(",")

        for part in parts:
            if part.startswith("linear"):
                _, coeff_out = part.split("(")
                coeff_out = float(coeff_out.strip(")"))
                out_dim = int(in_dim * coeff_out)
                layers.append(nn.Linear(in_dim, out_dim))
                in_dim = out_dim  # Update in_dim for the next layer

            elif part.startswith("dropout"):
                layers.append(nn.Dropout(dropout))

            elif part == "tanh":
                layers.append(nn.Tanh())

            elif part == "relu":
                layers.append(nn.ReLU())

            elif part == "leaky_relu":
                layers.append(nn.LeakyReLU())

            elif part == "none":
                pass

            else:
                raise ValueError(f"Invalid layer {part}")

        return layers, in_dim

    original_in_dim = in_dim
    arch_str = arch_str.strip().lower().replace(" ", "")
    layer_groups = arch_str.split("|")

    layers = []
    for group in layer_groups:
        group_layers, in_dim = parse_layer(group, in_dim)
        layers.extend(group_layers)
    layers.append(nn.Linear(in_dim, out_dim))

    model = CustomModel(
        in_dim=original_in_dim, out_dim=out_dim, mlp=nn.Sequential(*layers)
    )
    return model


# 以线性映射编码事件端点特征。
class LinearEncoder(nn.Module):
    # 初始化实例的参数、依赖和状态。
    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    # 执行该计算层的前向变换。
    def forward(self, x, *args, **kwargs):
        # Handle both tuples and lists (PyG batching may convert tuples to lists)
        if isinstance(x, (tuple, list)):
            h = self.dropout(self.lin1(x[0])), self.dropout(self.lin1(x[1]))
        else:
            h = self.dropout(self.lin1(x))
        return {"h": h}


# 分别投影源与目标节点后预测边特征。
class CustomEdgeMLP(CustomMLPBase):
    # 初始化实例的参数、依赖和状态。
    def __init__(self, in_dim, out_dim, architecture, dropout, src_dst_projection_coef):
        super().__init__(
            in_dim * 2 * src_dst_projection_coef, out_dim, architecture, dropout
        )

        self.lin_src = nn.Linear(in_dim, in_dim * src_dst_projection_coef)
        self.lin_dst = nn.Linear(in_dim, in_dim * src_dst_projection_coef)

    # 执行该计算层的前向变换。
    def forward(self, h_src, h_dst):
        h = torch.cat([self.lin_src(h_src), self.lin_dst(h_dst)], dim=-1)
        h = self.mlp(h)
        return h


# Derived from https://github.com/ubc-provenance/PIDSMaker
# Commit: 32602734bc9f896be5fc0f03f0a185c967cd6624
# License: Apache-2.0; see THIRD_PARTY_NOTICES.md and licenses/.
# Original paths:
#   pidsmaker/losses.py
#   pidsmaker/objectives/predict_edge_type.py
#   pidsmaker/objectives/validation_wrapper.py
# Project modifications: Consolidated selected project components; see per-source
# modification records in THIRD_PARTY_NOTICES.md. Original algorithms retained.


# 计算分类交叉熵目标。
def cross_entropy(x, y, inference=False, weight=None, **kwargs):
    reduction = "none" if inference else "mean"
    return F.cross_entropy(x, y, reduction=reduction, weight=weight)


# 以边关系类型作为自监督预测目标。
class EdgeTypePrediction(nn.Module):
    # 初始化实例的参数、依赖和状态。
    def __init__(self, decoder, loss_fn, balanced_loss, edge_type_dim):
        super(EdgeTypePrediction, self).__init__()
        self.decoder = decoder
        self.loss_fn = loss_fn
        self.balanced_loss = balanced_loss
        self.edge_type_dim = edge_type_dim

    # 执行该计算层的前向变换。
    def forward(self, h_src, h_dst, edge_type, inference, **kwargs):
        h = self.decoder(h_src=h_src, h_dst=h_dst)

        class_weights = (
            compute_class_weights(edge_type, num_classes=self.edge_type_dim)
            if self.balanced_loss
            else None
        )

        edge_type_classes = edge_type.argmax(dim=1)
        loss = self.loss_fn(
            h, edge_type_classes, inference=inference, class_weights=class_weights
        )
        return {"loss": loss}


# 封装验证模式及验证指标计算。
class ValidationWrapper(nn.Module):
    """
    Binded to a an objective object to store the scores seen in the validation set.
    """

    # 初始化实例的参数、依赖和状态。
    def __init__(
        self, objective, graph_reindexer, is_edge_type_prediction, use_few_shot
    ):
        super().__init__()
        self.objective = objective
        self.graph_reindexer = graph_reindexer
        self.is_edge_type_prediction = is_edge_type_prediction

        self.use_few_shot = use_few_shot
        self.losses = []
        self.ys = []

    # 计算验证阶段的评分。
    def get_val_score(self) -> float:
        if self.use_few_shot:
            self.losses = torch.tensor(self.losses)
            self.ys = torch.tensor(self.ys)
            malicious_mean = self.losses[self.ys == 1].mean()
            benign_mean = self.losses[self.ys == 0].mean()
            log(f"=> Total mean score of fake malicious edges: {malicious_mean:.4f}")
            log(f"=> Total mean score of benign malicious edges: {benign_mean:.4f}")
            # ap = ap_score(self.ys, self.losses)
            score = malicious_mean - benign_mean
        else:
            score = 0.0

        self.losses = []
        self.ys = []
        return score

    # 执行该计算层的前向变换。
    def forward(self, edge_type, y_edge, validation, inference, *args, **kwargs):
        results = self.objective(
            *args, edge_type=edge_type, y_edge=y_edge, inference=inference, **kwargs
        )
        assert isinstance(
            results, dict
        ), "Return value of an objective should be a dict"

        loss_or_losses = results["loss"]

        if validation and self.use_few_shot:
            self.losses.extend(loss_or_losses.cpu())
            self.ys.extend(y_edge.cpu())

        return results


# Derived from https://github.com/ubc-provenance/PIDSMaker
# Commit: 32602734bc9f896be5fc0f03f0a185c967cd6624
# Original path: pidsmaker/tgn.py
# License: Apache-2.0; see LICENSE in this component directory.
# Project modifications: Local namespace; retain original algorithms. Trusted graph cache loads explicitly allow object deserialization.


TGNMessageStoreType = Dict[int, Tuple[Tensor, Tensor, Tensor, Tensor]]


# ── 时序记忆和消息聚合 ──
# 维护节点的时序记忆与待聚合消息。
class TGNMemory(torch.nn.Module):
    r"""The Temporal Graph Network (TGN) memory model from the
    `"Temporal Graph Networks for Deep Learning on Dynamic Graphs"
    <https://arxiv.org/abs/2006.10637>`_ paper.

    .. note::

        For an example of using TGN, see `examples/tgn.py
        <https://github.com/pyg-team/pytorch_geometric/blob/master/examples/
        tgn.py>`_.

    Args:
        num_nodes (int): The number of nodes to save memories for.
        raw_msg_dim (int): The raw message dimensionality.
        memory_dim (int): The hidden memory dimensionality.
        time_dim (int): The time encoding dimensionality.
        message_module (torch.nn.Module): The message function which
            combines source and destination node memory embeddings, the raw
            message and the time encoding.
        aggregator_module (torch.nn.Module): The message aggregator function
            which aggregates messages to the same destination into a single
            representation.
    """

    # 初始化实例的参数、依赖和状态。
    def __init__(
        self,
        num_nodes: int,
        raw_msg_dim: int,
        memory_dim: int,
        time_dim: int,
        message_module: Callable,
        aggregator_module: Callable,
        device,
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.raw_msg_dim = raw_msg_dim
        self.memory_dim = memory_dim
        self.time_dim = time_dim
        self.device = device

        self.msg_s_module = message_module
        self.msg_d_module = copy.deepcopy(message_module)
        self.aggr_module = aggregator_module
        self.time_enc = TimeEncoder(time_dim)
        self.gru = GRUCell(message_module.out_channels, memory_dim)

        self.register_buffer("memory", torch.empty(num_nodes, memory_dim))
        last_update = torch.empty(self.num_nodes, dtype=torch.long)
        self.register_buffer("last_update", last_update)
        self.register_buffer("_assoc", torch.empty(num_nodes, dtype=torch.long))

        self.msg_s_store = {}
        self.msg_d_store = {}

        self.reset_parameters()

    # 重新初始化可学习参数。
    def reset_parameters(self):
        r"""Resets all learnable parameters of the module."""
        if hasattr(self.msg_s_module, "reset_parameters"):
            self.msg_s_module.reset_parameters()
        if hasattr(self.msg_d_module, "reset_parameters"):
            self.msg_d_module.reset_parameters()
        if hasattr(self.aggr_module, "reset_parameters"):
            self.aggr_module.reset_parameters()
        self.time_enc.reset_parameters()
        self.gru.reset_parameters()
        self.reset_state()

    # 清除当前模型运行状态。
    def reset_state(self):
        """Resets the memory to its initial state."""
        zeros(self.memory)
        zeros(self.last_update)
        self._reset_message_store()

    # 分离历史状态的自动求导图。
    def detach(self):
        """Detaches the memory from gradient computation."""
        self.memory.detach_()

    # 执行该计算层的前向变换。
    def forward(self, n_id: Tensor) -> Tuple[Tensor, Tensor]:
        """Returns, for all nodes :obj:`n_id`, their current memory and their
        last updated timestamp.
        """
        if self.training:
            memory, last_update = self._get_updated_memory(n_id)
        else:
            memory, last_update = self.memory[n_id], self.last_update[n_id]

        return memory, last_update

    # 将当前事件写入后续推理状态。
    def update_state(self, src: Tensor, dst: Tensor, t: Tensor, raw_msg: Tensor):
        """Updates the memory with newly encountered interactions
        :obj:`(src, dst, t, raw_msg)`.
        """
        n_id = torch.cat([src, dst]).unique()

        if self.training:
            self._update_memory(n_id)
            self._update_msg_store(src, dst, t, raw_msg, self.msg_s_store)
            self._update_msg_store(dst, src, t, raw_msg, self.msg_d_store)
        else:
            self._update_msg_store(src, dst, t, raw_msg, self.msg_s_store)
            self._update_msg_store(dst, src, t, raw_msg, self.msg_d_store)
            self._update_memory(n_id)

    # 清空待处理消息缓冲。
    def _reset_message_store(self):
        i = self.memory.new_empty((0,), device=self.device, dtype=torch.long)
        msg = self.memory.new_empty((0, self.raw_msg_dim), device=self.device)
        # Message store format: (src, dst, t, msg)
        self.msg_s_store = {j: (i, i, i, msg) for j in range(self.num_nodes)}
        self.msg_d_store = {j: (i, i, i, msg) for j in range(self.num_nodes)}

    # 聚合待处理消息并更新节点记忆。
    def _update_memory(self, n_id: Tensor):
        memory, last_update = self._get_updated_memory(n_id)
        self.memory[n_id] = memory
        self.last_update[n_id] = last_update

    # 计算待提交的新记忆与更新时间。
    def _get_updated_memory(self, n_id: Tensor) -> Tuple[Tensor, Tensor]:
        self._assoc[n_id] = torch.arange(n_id.size(0), device=n_id.device)

        # Compute messages (src -> dst).
        msg_s, t_s, src_s, dst_s = self._compute_msg(
            n_id, self.msg_s_store, self.msg_s_module
        )

        # Compute messages (dst -> src).
        msg_d, t_d, src_d, dst_d = self._compute_msg(
            n_id, self.msg_d_store, self.msg_d_module
        )

        # Aggregate messages.
        idx = torch.cat([src_s, src_d], dim=0)
        msg = torch.cat([msg_s, msg_d], dim=0)
        t = torch.cat([t_s, t_d], dim=0)
        aggr = self.aggr_module(msg, self._assoc[idx], t, n_id.size(0))

        # Get local copy of updated memory.
        memory = self.gru(aggr, self.memory[n_id])

        # Get local copy of updated `last_update`.
        dim_size = self.last_update.size(0)
        last_update = scatter(t, idx, 0, dim_size, reduce="max")[n_id]

        return memory, last_update

    # 保存当前事件消息供后续聚合。
    def _update_msg_store(
        self,
        src: Tensor,
        dst: Tensor,
        t: Tensor,
        raw_msg: Tensor,
        msg_store: TGNMessageStoreType,
    ):
        n_id, perm = src.sort()
        n_id, count = n_id.unique_consecutive(return_counts=True)
        for i, idx in zip(n_id.tolist(), perm.split(count.tolist())):
            msg_store[i] = (src[idx], dst[idx], t[idx], raw_msg[idx])

    # 根据端点状态和时间构造消息。
    def _compute_msg(
        self, n_id: Tensor, msg_store: TGNMessageStoreType, msg_module: Callable
    ):
        data = [msg_store[i] for i in n_id.tolist()]
        src, dst, t, raw_msg = list(zip(*data))
        src = torch.cat(src, dim=0)
        dst = torch.cat(dst, dim=0)
        t = torch.cat(t, dim=0)
        # Filter out empty tensors to avoid `invalid configuration argument`.
        # TODO Investigate why this is needed.
        raw_msg = [m for i, m in enumerate(raw_msg) if m.numel() > 0 or i == 0]
        raw_msg = torch.cat(raw_msg, dim=0)
        t_rel = t - self.last_update[src]
        t_enc = self.time_enc(t_rel.to(raw_msg.dtype))

        msg = msg_module(self.memory[src], self.memory[dst], raw_msg, t_enc)

        return msg, t, src, dst

    # 切换模型训练状态并处理关联缓冲。
    def train(self, mode: bool = True):
        """Sets the module in training mode."""
        if self.training and not mode:
            # Flush message store to memory in case we just entered eval mode.
            # NOTE: this line below was originaly here. However, it is called when calling model.eval()
            # during inference and generates a memory overflow on large datasets like CADETS_E5.
            # As we load directly the memory from a pkl file, I don't think we need this line anymore so we
            # removed it. If results become strange in the future, try to add this line back to ensure it
            # doen't affect performance.
            self._update_memory(torch.arange(self.num_nodes, device=self.memory.device))
            self._reset_message_store()
        super().train(mode)


# 维护事件时间信息用于时序编码。
class TimeEncodingMemory(torch.nn.Module):
    """Custom lightweight class to only memorize past timestamps."""

    # 初始化实例的参数、依赖和状态。
    def __init__(self, num_nodes: int, time_dim: int, device):
        super().__init__()

        self.num_nodes = num_nodes
        self.device = device
        self.time_enc = TimeEncoder(time_dim)
        self.device = device

        last_update = torch.empty(self.num_nodes, dtype=torch.long)
        self.register_buffer("last_update", last_update)
        self.register_buffer("_assoc", torch.empty(num_nodes, dtype=torch.long))

        self.msg_s_store = {}
        self.msg_d_store = {}

        self.reset_parameters()

    # 重新初始化可学习参数。
    def reset_parameters(self):
        r"""Resets all learnable parameters of the module."""
        self.time_enc.reset_parameters()
        self.reset_state()

    # 清除当前模型运行状态。
    def reset_state(self):
        """Resets the memory to its initial state."""
        zeros(self.last_update)
        self._reset_message_store()

    # 将当前事件写入后续推理状态。
    def update_state(self, src: Tensor, dst: Tensor, t: Tensor, raw_msg: Tensor):
        """Updates the memory with newly encountered interactions
        :obj:`(src, dst, t, raw_msg)`.
        """
        n_id = torch.cat([src, dst]).unique()

        if self.training:
            self._update_memory(n_id)
            self._update_msg_store(src, dst, t, raw_msg, self.msg_s_store)
            self._update_msg_store(dst, src, t, raw_msg, self.msg_d_store)
        else:
            self._update_msg_store(src, dst, t, raw_msg, self.msg_s_store)
            self._update_msg_store(dst, src, t, raw_msg, self.msg_d_store)
            self._update_memory(n_id)

    # 清空待处理消息缓冲。
    def _reset_message_store(self):
        i = torch.empty((0,), device=self.device, dtype=torch.long)
        # Message store format: (src, dst, t)
        self.msg_s_store = {j: (i, i, i) for j in range(self.num_nodes)}
        self.msg_d_store = {j: (i, i, i) for j in range(self.num_nodes)}

    # 聚合待处理消息并更新节点记忆。
    def _update_memory(self, n_id: Tensor):
        last_update = self.get_last_update(n_id)
        self.last_update[n_id] = last_update

    # 计算节点最近事件时间。
    def _compute_last_update(self, n_id: Tensor, msg_store: TGNMessageStoreType):
        data = [msg_store[i] for i in n_id.tolist()]
        src, dst, t = list(zip(*data))
        src = torch.cat(src, dim=0)
        dst = torch.cat(dst, dim=0)
        t = torch.cat(t, dim=0)

        return t, src, dst

    # 读取节点最近更新时间。
    def get_last_update(self, n_id: Tensor) -> Tensor:
        self._assoc[n_id] = torch.arange(n_id.size(0), device=n_id.device)

        t_s, src_s, dst_s = self._compute_last_update(n_id, self.msg_s_store)
        t_d, src_d, dst_d = self._compute_last_update(n_id, self.msg_d_store)

        idx = torch.cat([src_s, src_d], dim=0)
        t = torch.cat([t_s, t_d], dim=0)
        dim_size = self.last_update.size(0)

        last_update = scatter(t, idx, 0, dim_size, reduce="max")[n_id]
        return last_update

    # 保存当前事件消息供后续聚合。
    def _update_msg_store(
        self,
        src: Tensor,
        dst: Tensor,
        t: Tensor,
        raw_msg: Tensor,
        msg_store: TGNMessageStoreType,
    ):
        n_id, perm = src.sort()
        n_id, count = n_id.unique_consecutive(return_counts=True)
        for i, idx in zip(n_id.tolist(), perm.split(count.tolist())):
            msg_store[i] = (src[idx], dst[idx], t[idx])

    # 切换模型训练状态并处理关联缓冲。
    def train(self, mode: bool = True):
        """Sets the module in training mode."""
        if self.training and not mode:
            # Flush message store to memory in case we just entered eval mode.
            # NOTE: this line below was originaly here. However, it is called when calling model.eval()
            # during inference and generates a memory overflow on large datasets like CADETS_E5.
            # As we load directly the memory from a pkl file, I don't think we need this line anymore so we
            # removed it. If results become strange in the future, try to add this line back to ensure it
            # doen't affect performance.
            self._update_memory(torch.arange(self.num_nodes, device=self.device))
            self._reset_message_store()
        super().train(mode)


# 构造源目标记忆与时间的消息表示。
class IdentityMessage(torch.nn.Module):
    # 初始化实例的参数、依赖和状态。
    def __init__(self, raw_msg_dim: int, memory_dim: int, time_dim: int):
        super().__init__()
        self.out_channels = raw_msg_dim + 2 * memory_dim + time_dim

    # 执行该计算层的前向变换。
    def forward(self, z_src: Tensor, z_dst: Tensor, raw_msg: Tensor, t_enc: Tensor):
        return torch.cat([z_src, z_dst, raw_msg, t_enc], dim=-1)


# 按时间选择最后消息。
class LastAggregator(torch.nn.Module):
    # 执行该计算层的前向变换。
    def forward(self, msg: Tensor, index: Tensor, t: Tensor, dim_size: int):
        argmax = scatter_argmax(t, index, dim=0, dim_size=dim_size)
        out = msg.new_zeros((dim_size, msg.size(-1)))
        mask = argmax < msg.size(0)  # Filter items with at least one entry.
        out[mask] = msg[argmax[mask]]
        return out


# 按节点求消息均值。
class MeanAggregator(torch.nn.Module):
    # 执行该计算层的前向变换。
    def forward(self, msg: Tensor, index: Tensor, t: Tensor, dim_size: int):
        return scatter(msg, index, dim=0, dim_size=dim_size, reduce="mean")


# 将时间差编码为可学习表示。
class TimeEncoder(torch.nn.Module):
    # 初始化实例的参数、依赖和状态。
    def __init__(self, out_channels: int):
        super().__init__()
        self.out_channels = out_channels
        self.lin = Linear(1, out_channels)

    # 重新初始化可学习参数。
    def reset_parameters(self):
        self.lin.reset_parameters()

    # 执行该计算层的前向变换。
    def forward(self, t: Tensor) -> Tensor:
        return self.lin(t.view(-1, 1)).cos()


# Derived from https://github.com/ubc-provenance/PIDSMaker
# Commit: 32602734bc9f896be5fc0f03f0a185c967cd6624
# Original path: pidsmaker/encoders/graph_attention.py
# License: Apache-2.0; see LICENSE in this component directory.
# Project modifications: Local namespace; retain original algorithms. Trusted graph cache loads explicitly allow object deserialization.


# ── 图注意力与时序编码 ──
# 聚合时间邻居以生成图注意力表示。
class GraphAttentionEmbedding(nn.Module):
    # 初始化实例的参数、依赖和状态。
    def __init__(
        self,
        in_dim,
        hid_dim,
        out_dim,
        edge_dim,
        dropout,
        activation,
        num_heads,
        concat,
        num_layers,
        flow="source_to_target",
    ):
        super().__init__()
        self.activation = activation
        self.dropout = nn.Dropout(dropout)

        self.convs = nn.ModuleList()

        current_dim = in_dim
        for _ in range(num_layers - 1):
            out_channels = hid_dim
            conv = TransformerConv(
                current_dim,
                out_channels,
                heads=num_heads,
                dropout=dropout,
                edge_dim=edge_dim,
                concat=concat,
                flow=flow,
            )
            self.convs.append(conv)
            current_dim = hid_dim * num_heads if concat else hid_dim

        self.convs.append(
            TransformerConv(
                current_dim,
                out_dim,
                heads=1,
                concat=False,
                dropout=dropout,
                edge_dim=edge_dim,
                flow=flow,
            )
        )

    # 执行该计算层的前向变换。
    def forward(self, x, edge_index, edge_feats=None, **kwargs):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index, edge_feats)
            x = self.activation(x)
            x = self.dropout(x)

        x = self.convs[-1](x, edge_index, edge_feats)
        return {"h": x}


# Derived from https://github.com/ubc-provenance/PIDSMaker
# Commit: 32602734bc9f896be5fc0f03f0a185c967cd6624
# Original path: pidsmaker/encoders/gru.py
# License: Apache-2.0; see LICENSE in this component directory.
# Project modifications: Local namespace; retain original algorithms. Trusted graph cache loads explicitly allow object deserialization.


# 用门控循环单元更新节点状态。
class GRU(nn.Module):
    # 初始化实例的参数、依赖和状态。
    def __init__(self, x_dim, h_dim, device, hidden_units=1):
        super(GRU, self).__init__()
        self.rnn = nn.GRU(x_dim, h_dim, num_layers=hidden_units)
        self.hidden_units = hidden_units

        self.h_dim = h_dim
        self.device = device
        self.reset_state()

    # 清除当前模型运行状态。
    def reset_state(self):
        self.hidden = self._init_hidden()

    # 分离历史隐藏状态的自动求导图。
    def detach_state(self):
        self.hidden = self.hidden.detach()

    # 初始化循环层隐藏状态。
    def _init_hidden(self):
        return torch.zeros(self.hidden_units, self.h_dim, requires_grad=True).to(
            self.device
        )

    # 执行该计算层的前向变换。
    def forward(self, xs, h0=None, include_h=False):
        xs, self.hidden = self.rnn(xs, self.hidden)

        if not include_h:
            return xs
        return xs, self.hidden


# Derived from https://github.com/ubc-provenance/PIDSMaker
# Commit: 32602734bc9f896be5fc0f03f0a185c967cd6624
# Original path: pidsmaker/encoders/tgn_encoder.py
# License: Apache-2.0; see LICENSE in this component directory.
# Project modifications: Local namespace; retain original algorithms. Trusted graph cache loads explicitly allow object deserialization.


# 组合时序记忆、邻居采样与图注意力。
class TGNEncoder(nn.Module):
    # Code adapted from https://github.com/pyg-team/pytorch_geometric/blob/master/examples/tgn.py
    # 初始化实例的参数、依赖和状态。
    def __init__(
        self,
        encoder,
        memory,
        time_encoder,
        in_dim,
        memory_dim,
        use_node_feats_in_gnn,
        edge_features,
        device,
        use_memory,
        use_time_enc,
        edge_dim,
        use_time_order_encoding,
        project_src_dst,
        node_map,
        edge_map,
    ):
        super(TGNEncoder, self).__init__()
        self.encoder = encoder
        self.memory = memory
        self.device = device

        self.edge_features = edge_features
        if "time_encoding" in self.edge_features:
            self.time_encoder = time_encoder

        self.use_memory = use_memory
        self.use_time_enc = use_time_enc

        self.use_node_feats_in_gnn = use_node_feats_in_gnn
        self.project_src_dst = project_src_dst
        if not self.use_memory or self.use_node_feats_in_gnn:
            if self.project_src_dst:
                self.src_linear = nn.Linear(in_dim, memory_dim)
                self.dst_linear = nn.Linear(in_dim, memory_dim)
            else:
                self.linear = nn.Linear(in_dim, memory_dim)

        self.use_time_order_encoding = use_time_order_encoding
        if self.use_time_order_encoding:
            self.gru = GRU(edge_dim, edge_dim, device)

        self.node_map = node_map
        self.edge_map = edge_map

    # 执行该计算层的前向变换。
    def forward(self, batch, inference=False, **kwargs):
        n_id = (
            batch.n_id_tgn
        )  # NOTE: this one may need to be updated with no __inc__, or memory is get for unknown nodes
        edge_index = batch.edge_index_tgn
        x = batch.x_tgn

        # NOTE: these are shape (N,) not (E,)
        x_s = batch.x_from_tgn
        x_d = batch.x_to_tgn

        x_proj = None
        if (not self.use_memory) or self.use_node_feats_in_gnn:
            if self.project_src_dst:
                x_proj = self.src_linear(x_s) + self.dst_linear(x_d)
            else:
                x_proj = self.linear(x)

        if self.use_memory:
            h, last_update = self.memory(n_id)
            if self.use_node_feats_in_gnn:
                h = h + x_proj
        else:
            h = x_proj

        # Edge features
        edge_feats = []
        if (
            "edge_type_triplet" in self.edge_features
            or "edge_type" in self.edge_features
        ):
            edge_feats.append(batch.edge_type_tgn)
        if "msg" in self.edge_features:
            edge_feats.append(batch.msg_tgn)
        if "time_encoding" in self.edge_features:  # or self.use_time_enc
            if not self.use_memory:
                last_update = self.memory.get_last_update(n_id)
            curr_t = batch.t_tgn
            rel_t = last_update[edge_index[0]] - curr_t
            rel_t_enc = self.time_encoder(rel_t.to(h.dtype))
            edge_feats.append(rel_t_enc)
        edge_feats = torch.cat(edge_feats, dim=-1) if len(edge_feats) > 0 else None

        if self.use_time_order_encoding:
            if len(edge_feats) > 0:  # GRU doesn't work with empty sequences
                edge_feats = self.gru(edge_feats)
                self.gru.detach_state()

        node_type = batch.node_type_tgn
        edge_type = batch.edge_type_tgn

        x_dict, edge_index_dict = None, None
        node_type_argmax = None

        tgn_kwargs = {
            "x": h,
            "edge_index": edge_index,
            "edge_feats": edge_feats,
            "node_type": node_type,
            "edge_types": edge_type,
            "original_n_id": n_id,
            "x_dict": x_dict,
            "edge_index_dict": edge_index_dict,
            "node_type_argmax": node_type_argmax,
        }
        kwargs = {**kwargs, **tgn_kwargs}
        h = self.encoder(**kwargs)["h"]

        h_src = h[batch.reindexed_edge_index_tgn[0]]
        h_dst = h[batch.reindexed_edge_index_tgn[1]]

        # in the neigh loader, n_id is original n_id and the n_id of neighbors, here we remove neighbors and keep original node IDs
        h = h[batch.reindexed_original_n_id_tgn]

        # Update memory and neighbor loader with ground-truth state.
        if self.use_memory or self.use_time_enc:
            self.memory.update_state(batch.src, batch.dst, batch.t, batch.msg)

        # Detaching memory is only useful for backprop in training
        if self.use_memory and not inference:
            self.memory.detach()

        return {"h": h, "h_src": h_src, "h_dst": h_dst}

    # 清除当前模型运行状态。
    def reset_state(self):
        if self.use_memory or self.use_time_enc:  # if memory is used
            self.memory.reset_state()  # Flushes memory.

    # 迁移参数及运行状态到指定设备。
    def to_device(self, device):
        self.device = device
        if hasattr(self, "gru"):
            self.gru.device = device
        return self


# Derived from https://github.com/ubc-provenance/PIDSMaker
# Commit: 32602734bc9f896be5fc0f03f0a185c967cd6624
# Original path: pidsmaker/model.py
# License: Apache-2.0; see LICENSE in this component directory.
# Project modifications: Local namespace; remove optional MC-dropout experiment dependency and reject activation; original core forward math unchanged. Trusted graph cache loads explicitly allow object deserialization.


# ── Velox 与 ORTHRUS 模型 ──
# 连接节点编码器和边预测目标。
class EdgePredictionModel(nn.Module):
    """Main PIDS model combining graph encoder with training objectives.

    Attributes:
        encoder: Neural network encoder (SAGE, GAT, TGN, etc.)
        objectives: List of training objectives (reconstruction, prediction, etc.)
        objective_few_shot: Few-shot detection objective (optional)
        device: PyTorch device (cuda/cpu)
        few_shot_mode: Whether currently in few-shot fine-tuning mode
    """

    # 初始化实例的参数、依赖和状态。
    def __init__(
        self,
        encoder: nn.Module,
        objectives: list[nn.Module],
        objective_few_shot: nn.Module,
        device,
        is_running_mc_dropout,
        use_few_shot,
        freeze_encoder,
    ):
        super().__init__()

        self.encoder = encoder
        self.objectives = nn.ModuleList(objectives)
        self.device = device
        self.is_running_mc_dropout = is_running_mc_dropout

        self.objective_few_shot = objective_few_shot
        self.use_few_shot = use_few_shot
        self.few_shot_mode = False
        self.freeze_encoder = freeze_encoder

    # 生成当前输入的编码表示。
    def embed(self, batch, inference=False, **kwargs):
        """Generate node embeddings for batch using encoder.

        Args:
            batch: Data batch with edge_index, node features, timestamps, etc.
            inference: If True, run in inference mode (no gradients)
            **kwargs: Additional arguments passed to encoder

        Returns:
            tuple: (h, h_src, h_dst) where:
                - h: All node embeddings (N, d) or tuple of (src_nodes, dst_nodes)
                - h_src: Source node embeddings for edges (E, d)
                - h_dst: Destination node embeddings for edges (E, d)
        """
        train_mode = not inference
        edge_index = batch.edge_index
        with torch.set_grad_enabled(train_mode):
            res = self.encoder(
                edge_index=edge_index,
                t=batch.t,
                x_src=batch.x_src,
                x_dst=batch.x_dst,
                msg=batch.msg,
                edge_feats=getattr(batch, "edge_feats", None),
                inference=inference,
                edge_types=batch.edge_type,
                node_type_src=batch.node_type_src,
                node_type_dst=batch.node_type_dst,
                batch=batch,
                # Reindexing attr
                x=getattr(batch, "x", None),
                original_n_id=getattr(batch, "original_n_id", None),
                node_type=getattr(batch, "node_type", None),
                node_type_argmax=getattr(batch, "node_type_argmax", None),
            )
        h, h_src, h_dst = self.gather_h(batch, res)
        return h, h_src, h_dst

    # 构造节点编码输入与输出。
    def _embed_nodes(self, batch, inference):
        """Runs the encoder, optionally applying input masking for reconstruction objectives."""
        train_mode = not inference
        mask_nodes = None
        x_for_encoding = getattr(batch, "x", None)

        if train_mode and x_for_encoding is not None:
            # Check if we have a GMAEFeatReconstruction objective
            for objective in self.objectives:
                # ValidationWrapper hides the underlying objective's methods (like mask_input).
                # We need to access the inner objective to find and call mask_input if it exists.
                # TODO: make ValidationWrapper transparently proxy method calls or use a more generic unwrapping approach.
                actual_objective = objective
                if hasattr(objective, "objective"):
                    actual_objective = objective.objective

                if hasattr(actual_objective, "mask_input"):
                    x_for_encoding, mask_nodes = actual_objective.mask_input(
                        x_for_encoding
                    )
                    break  # Only mask once

        with torch.set_grad_enabled(train_mode):
            # Pass masked input to encoder if masking was applied
            if (
                mask_nodes is not None
                and hasattr(batch, "x")
                and x_for_encoding is not None
            ):
                # Temporarily replace batch.x with masked version
                original_x = batch.x
                batch.x = x_for_encoding
                h, h_src, h_dst = self.embed(batch, inference=inference)
                batch.x = original_x  # Restore original for objectives
            else:
                h, h_src, h_dst = self.embed(batch, inference=inference)

        return h, h_src, h_dst, mask_nodes

    # 执行该计算层的前向变换。
    def forward(self, batch, inference=False, validation=False):
        """Forward pass: embed nodes and compute loss/scores across all objectives.

        Args:
            batch: Data batch with graph structure and features
            inference: If True, return anomaly scores; if False, return training loss
            validation: If True, compute validation metrics

        Returns:
            dict: Contains 'loss' key with:
                - Training mode: scalar loss (sum of all objective losses)
                - Inference mode: per-edge anomaly scores (E,)
        """
        h, h_src, h_dst, mask_nodes = self._embed_nodes(batch, inference)
        train_mode = not inference

        with torch.set_grad_enabled(train_mode):
            # Train mode: loss | Inference mode: scores
            loss_or_scores = None

            for objective in self.objectives:
                results = objective(
                    h_src=h_src,  # shape (E, d)
                    h_dst=h_dst,  # shape (E, d)
                    h=h,  # shape (N, d)
                    edge_index=batch.edge_index,
                    edge_type=batch.edge_type,
                    y_edge=batch.y,
                    inference=inference,
                    x=getattr(batch, "x", None),
                    node_type=getattr(batch, "node_type", None),
                    node_type_src=batch.node_type_src,
                    node_type_dst=batch.node_type_dst,
                    validation=validation,
                    batch=batch,
                    mask_nodes=mask_nodes,  # Pass mask_nodes to objectives
                )
                loss = results["loss"]

                if loss_or_scores is None:
                    loss_or_scores = (
                        torch.zeros(1)
                        if train_mode
                        else torch.zeros(loss.shape[0], dtype=torch.float)
                    ).to(batch.edge_index.device)

                if loss.numel() != loss_or_scores.numel():
                    raise TypeError(
                        f"Shapes of loss/score do not match ({loss.numel()} vs {loss_or_scores.numel()})"
                    )
                loss_or_scores = loss_or_scores + loss

            results["loss"] = loss_or_scores
            return results

    # 取得验证集平均精确率。
    def get_val_ap(self):
        """Get average validation score across all objectives.

        Returns:
            float: Mean validation score (average precision)
        """
        return np.mean([d.get_val_score() for d in self.objectives])

    # 迁移参数及运行状态到指定设备。
    def to_device(self, device):
        """Move model and associated components to specified device.

        Handles special device migration for TGN memory and graph reindexer.

        Args:
            device: Target PyTorch device

        Returns:
            Model: Self for chaining
        """
        if self.device == device:
            return self

        for objective in self.objectives:
            objective.graph_reindexer.to(device)

        if isinstance(self.encoder, TGNEncoder):
            self.encoder.to_device(device)

        self.device = device
        return self.to(device)

    # 切换至模型评价模式。
    def eval(self):
        """Set model to evaluation mode.

        Overrides default eval() to keep dropout active for MC Dropout uncertainty.
        """
        super().eval()

        if self.is_running_mc_dropout:
            raise ValueError("MC dropout is outside the frozen core profile")

    # 收集目标节点隐藏表示。
    def gather_h(self, batch, res):
        """Extract source and destination node embeddings from encoder output.

        Handles different encoder output formats:
        - Single tensor h (N, d): index by edge_index to get h_src, h_dst
        - Tuple (h_src_nodes, h_dst_nodes): separate embeddings for src/dst nodes
        - Pre-computed (h_src, h_dst): already indexed for edges

        Args:
            batch: Data batch with edge_index
            res: Encoder output dict with 'h', optionally 'h_src', 'h_dst'

        Returns:
            tuple: (h, h_src, h_dst) node embeddings
        """
        h = res["h"]
        h_src = res.get("h_src", None)
        h_dst = res.get("h_dst", None)

        if None in [h_src, h_dst]:
            if isinstance(h, torch.Tensor):
                # h is a single tensor with node embeddings - index by edge_index
                h_src, h_dst = h[batch.edge_index[0]], h[batch.edge_index[1]]
            elif isinstance(h, (tuple, list)):
                # h is (h_src_nodes, h_dst_nodes) with separate node embeddings - index each
                h_src, h_dst = h[0][batch.edge_index[0]], h[1][batch.edge_index[1]]
            else:
                h_src, h_dst = h

        return h, h_src, h_dst

    # 为微调阶段调整模型状态。
    def to_fine_tuning(self, do: bool):
        """Switch between self-supervised pretraining and few-shot fine-tuning.

        When entering few-shot mode:
        - Optionally freezes encoder weights
        - Replaces pretraining objectives with few-shot detection objective

        When exiting few-shot mode:
        - Unfreezes encoder
        - Restores pretraining objectives

        Args:
            do: True to enter few-shot mode, False to exit
        """
        if not self.use_few_shot:
            return
        if do and not self.few_shot_mode:
            if self.freeze_encoder:
                self.encoder.eval()
                for param in self.encoder.parameters():  # freeze the encoder
                    param.requires_grad = False

            # the objective is replaced by a copy of the objective_few_shot + the old objective is saved for later switch
            ssl_objective = (
                self.objectives
            )  # switch the pretext objective and fine-tuning objective
            self.objectives = copy.deepcopy(self.objective_few_shot)
            self.ssl_objective = ssl_objective
            self.few_shot_mode = True

        if not do and self.few_shot_mode:
            self.encoder.train()
            for param in self.encoder.parameters():
                param.requires_grad = True

            # the ssl objective is set back
            self.objectives = self.ssl_objective
            self.few_shot_mode = False

    # 清除当前模型运行状态。
    def reset_state(self):
        """Reset encoder state (e.g., TGN memory) between evaluation windows."""
        if hasattr(self.encoder, "reset_state"):
            self.encoder.reset_state()


# Derived from https://github.com/ubc-provenance/PIDSMaker
# Commit: 32602734bc9f896be5fc0f03f0a185c967cd6624
# Original path: pidsmaker/factory.py
# License: Apache-2.0; see LICENSE in this component directory.
# Project modifications: Select original linear/TGN+graph-attention, edge MLP, edge-type objective, Adam factory branches; remove other detector/few-shot/uncertainty branches; normalize formatting. Trusted graph cache loads explicitly allow object deserialization.


class VeloxModel(EdgePredictionModel):
    """Velox：仅接受线性编码器，边类型预测及损失沿用共同实现。"""

    # 初始化实例的参数、依赖和状态。
    def __init__(self, encoder, **kwargs):
        if not isinstance(encoder, LinearEncoder):
            raise ValueError("Velox requires LinearEncoder")
        super().__init__(encoder=encoder, **kwargs)


class ORTHRUSModel(EdgePredictionModel):
    """ORTHRUS：TGN包装的图注意力编码；是否启用记忆由冻结配置决定。"""

    # 初始化实例的参数、依赖和状态。
    def __init__(self, encoder, **kwargs):
        if not isinstance(encoder, TGNEncoder):
            raise ValueError("ORTHRUS requires TGNEncoder")
        super().__init__(encoder=encoder, **kwargs)


# ── 模型组件装配 ──
# 按配置构建编码器与目标模块。
def build_model(data_sample, device, cfg, max_node_num):
    """
    Builds and loads the initial model into memory.
    The `data_sample` is required to infer the shape of the layers.
    """
    msg_dim, edge_dim, in_dim = get_dimensions_from_data_sample(data_sample)
    graph_reindexer = GraphReindexer(
        device=device,
        num_nodes=max_node_num,
        fix_buggy_graph_reindexer=cfg.batching.fix_buggy_graph_reindexer,
    )
    encoder = encoder_factory(
        cfg,
        msg_dim=msg_dim,
        in_dim=in_dim,
        device=device,
        max_node_num=max_node_num,
        graph_reindexer=graph_reindexer,
    )
    objectives = objective_factory(
        cfg, in_dim=in_dim, graph_reindexer=graph_reindexer, device=device
    )
    objective_few_shot = few_shot_decoder_factory(
        cfg, device=device, graph_reindexer=graph_reindexer
    )
    model = model_factory(encoder, objectives, objective_few_shot, cfg, device=device)
    return model


def model_factory(encoder, objectives, objective_few_shot, cfg, device):
    """按明确的方法配置选择模型；拒绝未知配置，避免误接为 ORTHRUS。"""
    methods = cfg.training.encoder.used_methods
    if methods == "none":
        model_type = VeloxModel
    elif methods == "tgn,graph_attention":
        model_type = ORTHRUSModel
    else:
        raise ValueError(f"unsupported detector encoder profile: {methods}")
    return model_type(
        encoder=encoder,
        objectives=objectives,
        objective_few_shot=objective_few_shot,
        device=device,
        is_running_mc_dropout=cfg._is_running_mc_dropout,
        use_few_shot=cfg.training.decoder.use_few_shot,
        freeze_encoder=cfg.training.decoder.few_shot.freeze_encoder,
    ).to(device)


def encoder_factory(cfg, msg_dim, in_dim, device, max_node_num, graph_reindexer):
    """根据已支持的线性或 TGN/图注意力配置构建编码器。"""
    node_hid_dim = cfg.training.node_hid_dim
    node_out_dim = cfg.training.node_out_dim
    tgn_memory_dim = cfg.training.encoder.tgn.tgn_memory_dim
    use_tgn = "tgn" in cfg.training.encoder.used_methods
    dropout = cfg.training.encoder.dropout
    node_map = get_node_map(from_zero=True)
    edge_map = get_rel2id(cfg, from_zero=True)
    edge_dim = get_edge_dim(cfg, msg_dim)
    original_in_dim = in_dim
    if use_tgn:
        in_dim = tgn_memory_dim
    for method in map(
        lambda x: x.strip(),
        cfg.training.encoder.used_methods.replace("-", ",").split(","),
    ):
        if method in ["tgn"]:
            pass
        elif method == "graph_attention":
            encoder = GraphAttentionEmbedding(
                in_dim=in_dim,
                hid_dim=node_hid_dim,
                out_dim=node_out_dim,
                edge_dim=edge_dim or None,
                activation=activation_fn_factory(
                    cfg.training.encoder.graph_attention.activation
                ),
                dropout=dropout,
                num_heads=cfg.training.encoder.graph_attention.num_heads,
                concat=cfg.training.encoder.graph_attention.concat,
                flow=cfg.training.encoder.graph_attention.flow,
                num_layers=cfg.training.encoder.graph_attention.num_layers,
            )
        else:
            if method == "none":
                encoder = LinearEncoder(in_dim, node_out_dim)
            else:
                raise ValueError(f"Invalid encoder {method}")
    if use_tgn:
        tgn_cfg = cfg.training.encoder.tgn
        time_dim = tgn_cfg.tgn_time_dim
        use_node_feats_in_gnn = tgn_cfg.use_node_feats_in_gnn
        use_memory = tgn_cfg.use_memory
        use_time_order_encoding = tgn_cfg.use_time_order_encoding
        project_src_dst = tgn_cfg.project_src_dst
        edge_features = list(
            map(lambda x: x.strip(), cfg.batching.edge_features.split(","))
        )
        use_time_enc = "time_encoding" in cfg.batching.edge_features
        if use_memory:
            memory = TGNMemory(
                max_node_num,
                msg_dim,
                tgn_memory_dim,
                time_dim,
                message_module=IdentityMessage(msg_dim, tgn_memory_dim, time_dim),
                aggregator_module=LastAggregator(),
                device=device,
            )
        elif use_time_enc:
            memory = TimeEncodingMemory(max_node_num, time_dim, device=device)
        else:
            memory = None
        encoder = TGNEncoder(
            encoder=encoder,
            memory=memory,
            time_encoder=memory.time_enc if memory else None,
            in_dim=original_in_dim,
            memory_dim=tgn_memory_dim,
            use_node_feats_in_gnn=use_node_feats_in_gnn,
            edge_features=edge_features,
            device=device,
            use_memory=use_memory,
            use_time_enc=use_time_enc,
            edge_dim=edge_dim,
            use_time_order_encoding=use_time_order_encoding,
            project_src_dst=project_src_dst,
            node_map=node_map,
            edge_map=edge_map,
        )
    return encoder


# 选择配置对应的解码器。
def decoder_factory(
    method, objective, cfg, in_dim, out_dim, device, objective_cfg=None
):
    """Build decoder for specified objective and method.

    Args:
        method: NODLINKDecoder type (edge_mlp, node_mlp, nodlink, magic_gat, none)
        objective: Objective name (for config lookup)
        cfg: Global configuration
        in_dim: Input dimension (encoder output)
        out_dim: Output dimension (target task dimension)
        device: PyTorch device
        objective_cfg: Objective-specific config (defaults to cfg.training.decoder)

    Returns:
        decoder: NODLINKDecoder module or identity function
    """
    if objective_cfg is None:
        objective_cfg = cfg.training.decoder
    decoder_cfg = getattr(getattr(objective_cfg, objective), method, None)
    if method == "edge_mlp":
        return CustomEdgeMLP(
            in_dim=in_dim,
            out_dim=out_dim,
            architecture=decoder_cfg.architecture_str,
            dropout=cfg.training.encoder.dropout,
            src_dst_projection_coef=decoder_cfg.src_dst_projection_coef,
        )
    else:
        if method == "none":
            return lambda x: x
        else:
            raise ValueError(f"Invalid decoder {method}")


# 选择配置对应的训练目标。
def objective_factory(cfg, in_dim, graph_reindexer, device, objective_cfg=None):
    """Build training objectives from configuration.

    Supported objectives:
    - reconstruct_node_features: Node feature reconstruction
    - reconstruct_node_embeddings: Node embedding reconstruction
    - reconstruct_edge_embeddings: Edge embedding reconstruction
    - predict_edge_type: Edge type classification
    - predict_node_type: Node type classification
    - reconstruct_masked_features: Masked feature reconstruction (MAGIC)
    - predict_masked_struct: Masked structure prediction (MAGIC)
    - detect_edge_few_shot: Few-shot edge detection
    - predict_edge_contrastive: Contrastive edge prediction

    Args:
        cfg: Global configuration
        in_dim: Input feature dimension
        graph_reindexer: Graph reindexing utility
        device: PyTorch device
        objective_cfg: Objective-specific config (defaults to cfg.training.decoder)

    Returns:
        list: List of objective modules wrapped in ValidationWrapper
    """
    if objective_cfg is None:
        objective_cfg = cfg.training.decoder
    node_out_dim = cfg.training.node_out_dim
    objectives = []
    for objective in map(lambda x: x.strip(), objective_cfg.used_methods.split(",")):
        method = getattr(getattr(objective_cfg, objective.strip()), "decoder")
        if not decoder_matches_objective(decoder=method, objective=objective):
            raise ValueError(
                f"NODLINKDecoder {method} doesn't match with objective {objective}"
            )
        if objective == "predict_edge_type":
            loss_fn = categorical_loss_fn_factory("cross_entropy")
            balanced_loss = objective_cfg.predict_edge_type.balanced_loss
            num_edge_types = get_num_edge_type(cfg)
            decoder = decoder_factory(
                method,
                objective,
                cfg,
                in_dim=node_out_dim,
                out_dim=num_edge_types,
                device=device,
            )
            objectives.append(
                EdgeTypePrediction(
                    decoder=decoder,
                    loss_fn=loss_fn,
                    balanced_loss=balanced_loss,
                    edge_type_dim=num_edge_types,
                )
            )
        else:
            raise ValueError(f"Invalid objective {objective}")
    is_edge_type_prediction = objective_cfg.used_methods.strip() == "predict_edge_type"
    objectives = [
        ValidationWrapper(
            objective,
            graph_reindexer,
            is_edge_type_prediction,
            use_few_shot=cfg.training.decoder.use_few_shot,
        )
        for objective in objectives
    ]
    return objectives


# 构建少样本分类解码器。
def few_shot_decoder_factory(cfg, graph_reindexer, device, objective_cfg=None):
    if cfg.training.decoder.use_few_shot:
        raise ValueError("few-shot is excluded")
    return None


# 选择分类损失函数。
def categorical_loss_fn_factory(loss: str):
    """Create categorical loss function (cross_entropy or BCE).

    Args:
        loss: Loss function name

    Returns:
        Loss function

    Raises:
        ValueError: If loss function name is invalid
    """
    if loss == "cross_entropy":
        return cross_entropy
    raise ValueError(f"Invalid loss function {loss}")


# 选择激活函数。
def activation_fn_factory(activation: str):
    """Create activation function (sigmoid, relu, tanh, prelu, etc.).

    Args:
        activation: Activation function name

    Returns:
        nn.Module: Activation function

    Raises:
        ValueError: If activation function name is invalid
    """
    if activation == "sigmoid":
        return nn.Sigmoid()
    if activation == "relu":
        return nn.ReLU()
    if activation == "tanh":
        return nn.Tanh()
    if activation == "prelu":
        return nn.PReLU()
    if activation == "none":
        return nn.Identity()
    raise ValueError(f"Invalid activation function {activation}")


# 根据配置创建优化器。
def optimizer_factory(cfg, parameters):
    """Create Adam optimizer with configured learning rate and weight decay.

    Args:
        cfg: Configuration with training.lr and training.weight_decay
        parameters: Model parameters to optimize

    Returns:
        torch.optim.Adam: Configured optimizer
    """
    lr = cfg.training.lr
    weight_decay = cfg.training.weight_decay
    return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)


# 从样本推断节点与边特征维度。
def get_dimensions_from_data_sample(data):
    """Extract dimensions from data sample for model initialization.

    Args:
        data: Data batch sample with node and edge features

    Returns:
        tuple: (msg_dim, edge_dim, in_dim) dimensions
    """
    edge_dim = data.edge_feats.shape[1] if hasattr(data, "edge_feats") else None
    msg_dim = data.msg.shape[1] if hasattr(data, "msg") else edge_dim
    in_dim = data.x_src.shape[1] if hasattr(data, "x_src") else data.x.shape[1]
    return (msg_dim, edge_dim, in_dim)


# 确定边特征维度。
def get_edge_dim(cfg, msg_dim):
    """Calculate edge feature dimension based on configured edge features.

    Edge features can include: edge_type, edge_type_triplet, msg, time_encoding.

    Args:
        cfg: Configuration with batching.edge_features specification
        msg_dim: Message dimension

    Returns:
        int: Total edge feature dimension

    Raises:
        TypeError: If time_encoding used without TGN
        ValueError: If invalid edge feature specified
    """
    edge_dim = 0
    edge_features = list(
        map(lambda x: x.strip(), cfg.batching.edge_features.split(","))
    )
    use_tgn = "tgn" in cfg.training.encoder.used_methods
    tgn_memory_dim = cfg.training.encoder.tgn.tgn_memory_dim
    for edge_feat in edge_features:
        if edge_feat in ["edge_type", "edge_type_triplet"]:
            edge_dim += get_num_edge_type(cfg)
        elif edge_feat == "msg":
            edge_dim += msg_dim
        elif edge_feat == "time_encoding":
            if not use_tgn:
                raise TypeError(
                    "Edge feature `time_encoding` is only available if TGN is used."
                )
            edge_dim += tgn_memory_dim
        elif edge_feat == "none":
            pass
        else:
            raise ValueError(f"Invalid edge feature {edge_feat}")
    return edge_dim


MAX_INT = np.iinfo(np.int32).max
MIN_INT = np.iinfo(np.int32).min


# ── OCR-APT 原实现的训练评价辅助 ──
# 根据异常评分计算 ROC 曲线下面积。
def eval_roc_auc(label, score):
    """
    ROC-AUC score for binary classification.

    Parameters
    ----------
    label : torch.Tensor
        Labels in shape of ``(N, )``, where 1 represents outliers,
        0 represents normal instances.
    score : torch.Tensor
        Outlier scores in shape of ``(N, )``.

    Returns
    -------
    roc_auc : float
        Average ROC-AUC score across different labels.
    """

    roc_auc = roc_auc_score(y_true=label, y_score=score)
    return roc_auc


# 计算前若干高分样本的召回率。
def eval_recall_at_k(label, score, k=None):
    """
    Recall score for top k instances with the highest outlier scores.

    Parameters
    ----------
    label : torch.Tensor
        Labels in shape of ``(N, )``, where 1 represents outliers,
        0 represents normal instances.
    score : torch.Tensor
        Outlier scores in shape of ``(N, )``.
    k : int, optional
        The number of instances to evaluate. ``None`` for
        recall. Default: ``None``.

    Returns
    -------
    recall_at_k : float
        Recall for top k instances with the highest outlier scores.
    """

    if k is None:
        k = sum(label)
    recall_at_k = sum(label[score.topk(k).indices]) / sum(label)
    return recall_at_k


# 计算前若干高分样本的精确率。
def eval_precision_at_k(label, score, k=None):
    """
    Precision score for top k instances with the highest outlier scores.

    Parameters
    ----------
    label : torch.Tensor
        Labels in shape of ``(N, )``, where 1 represents outliers,
        0 represents normal instances.
    score : torch.Tensor
        Outlier scores in shape of ``(N, )``.
    k : int, optional
        The number of instances to evaluate. ``None`` for
        precision. Default: ``None``.

    Returns
    -------
    precision_at_k : float
        Precision for top k instances with the highest outlier scores.
    """

    if k is None:
        k = sum(label)
    precision_at_k = sum(label[score.topk(k).indices]) / k
    return precision_at_k


# 计算平均精确率。
def eval_average_precision(label, score):
    """
    Average precision score for binary classification.

    Parameters
    ----------
    label : torch.Tensor
        Labels in shape of ``(N, )``, where 1 represents outliers,
        0 represents normal instances.
    score : torch.Tensor
        Outlier scores in shape of ``(N, )``.

    Returns
    -------
    ap : float
        Average precision score.
    """

    ap = average_precision_score(y_true=label, y_score=score)
    return ap


# 计算二分类 F1。
def eval_f1(label, pred):
    """
    F1 score for binary classification.

    Parameters
    ----------
    label : torch.Tensor
        Labels in shape of ``(N, )``, where 1 represents outliers,
        0 represents normal instances.
    pred : torch.Tensor
        Outlier prediction in shape of ``(N, )``.

    Returns
    -------
    f1 : float
        F1 score.
    """

    f1 = f1_score(y_true=label, y_pred=pred)
    return f1


# 解析模型计算设备。
def validate_device(gpu_id):
    """Validate the input GPU ID is valid on the given environment.
    If no GPU is presented, return 'cpu'.

    Parameters
    ----------
    gpu_id : int
        GPU ID to check.

    Returns
    -------
    device : str
        Valid device, e.g., 'cuda:0' or 'cpu'.
    """

    # cast to int for checking
    gpu_id = int(gpu_id)

    # if it is cpu
    if gpu_id == -1:
        return "cpu"

    # if gpu is available
    if torch.cuda.is_available():
        # check if gpu id is between 0 and the total number of GPUs
        check_parameter(
            gpu_id,
            0,
            torch.cuda.device_count(),
            param_name="gpu id",
            include_left=True,
            include_right=False,
        )
        device = "cuda:{}".format(gpu_id)
    else:
        if gpu_id != "cpu":
            warnings.warn("The cuda is not available. Set to cpu.")
        device = "cpu"

    return device


# 验证参数范围及边界条件。
def check_parameter(
    param,
    low=MIN_INT,
    high=MAX_INT,
    param_name="",
    include_left=False,
    include_right=False,
):
    """Check if an input is within the defined range.
    Parameters
    ----------
    param : int, float
        The input parameter to check.
    low : int, float
        The lower bound of the range.
    high : int, float
        The higher bound of the range.
    param_name : str, optional (default='')
        The name of the parameter.
    include_left : bool, optional (default=False)
        Whether includes the lower bound (lower bound <=).
    include_right : bool, optional (default=False)
        Whether includes the higher bound (<= higher bound).
    Returns
    -------
    within_range : bool or raise errors
        Whether the parameter is within the range of (low, high)
    """

    # param, low and high should all be numerical
    if not isinstance(param, (numbers.Integral, int, float)):
        raise TypeError(
            "{param_name} is set to {param} Not numerical".format(
                param=param, param_name=param_name
            )
        )

    if not isinstance(low, (numbers.Integral, int, float)):
        raise TypeError("low is set to {low}. Not numerical".format(low=low))

    if not isinstance(high, (numbers.Integral, int, float)):
        raise TypeError("high is set to {high}. Not numerical".format(high=high))

    # at least one of the bounds should be specified
    if low is MIN_INT and high is MAX_INT:
        raise ValueError("Neither low nor high bounds is undefined")

    # if wrong bound values are used
    if low > high:
        raise ValueError("Lower bound > Higher bound")

    # value check under different bound conditions
    if (include_left and include_right) and (param < low or param > high):
        raise ValueError(
            "{param_name} is set to {param}. "
            "Not in the range of [{low}, {high}].".format(
                param=param, low=low, high=high, param_name=param_name
            )
        )

    elif (include_left and not include_right) and (param < low or param >= high):
        raise ValueError(
            "{param_name} is set to {param}. "
            "Not in the range of [{low}, {high}).".format(
                param=param, low=low, high=high, param_name=param_name
            )
        )

    elif (not include_left and include_right) and (param <= low or param > high):
        raise ValueError(
            "{param_name} is set to {param}. "
            "Not in the range of ({low}, {high}].".format(
                param=param, low=low, high=high, param_name=param_name
            )
        )

    elif (not include_left and not include_right) and (param <= low or param >= high):
        raise ValueError(
            "{param_name} is set to {param}. "
            "Not in the range of ({low}, {high}).".format(
                param=param, low=low, high=high, param_name=param_name
            )
        )
    else:
        return True


# 打印方法训练和评价记录。
def logger(
    epoch=0,
    loss=0,
    score=None,
    target=None,
    time=None,
    verbose=0,
    train=True,
    deep=True,
):
    """
    Logger for detector.

    Parameters
    ----------
    epoch : int, optional
        The current epoch.
    loss : float, optional
        The current epoch loss value.
    score : torch.Tensor, optional
        The current outlier scores.
    target : torch.Tensor, optional
        The ground truth labels.
    time : float, optional
        The current epoch time.
    verbose : int, optional
        Verbosity mode. Range in [0, 3]. Larger value for printing out
        more log information. Default: ``0``.
    train : bool, optional
        Whether the logger is used for training.
    deep : bool, optional
        Whether the logger is used for deep detector.
    """
    if verbose > 0:
        if deep:
            if train:
                print("Epoch {:04d}: ".format(epoch), end="")
            else:
                print("Test: ", end="")

            if isinstance(loss, tuple):
                print(
                    "Loss G {:.4f} | Loss D {:.4f} | ".format(loss[0], loss[1]), end=""
                )
            else:
                print("Loss {:.4f} | ".format(loss), end="")

        if verbose > 1:
            if target is not None:
                auc = eval_roc_auc(target, score)
                print("AUC {:.4f}".format(auc), end="")

            if verbose > 2:
                if target is not None:
                    pos_size = target.nonzero().size(0)
                    rec = eval_recall_at_k(target, score, pos_size)
                    pre = eval_precision_at_k(target, score, pos_size)
                    ap = eval_average_precision(target, score)

                    contamination = sum(target) / len(target)
                    threshold = np.percentile(score, 100 * (1 - contamination))
                    pred = (score > threshold).long()
                    f1 = eval_f1(target, pred)

                    print(
                        " | Recall {:.4f} | Precision {:.4f} "
                        "| AP {:.4f} | F1 {:.4f}".format(rec, pre, ap, f1),
                        end="",
                    )

            if time is not None:
                print(" | Time {:.2f}".format(time), end="")

        print()


# 格式化模型参数说明。
def pprint(params, offset=0, printer=repr):
    """Pretty print the dictionary 'params'

    Parameters
    ----------
    params : dict
        The dictionary to pretty print
    offset : int, optional
        The offset at the beginning of each line.
    printer : callable, optional
        The function to convert entries to strings, typically
        the builtin str or repr.
    """

    params_list = list()
    this_line_length = offset
    line_sep = ",\n" + (1 + offset) * " "
    for i, (k, v) in enumerate(sorted(params.items())):
        if type(v) is float:
            # use str for representing floating point numbers
            # this way we get consistent representation across
            # architectures and versions.
            this_repr = "%s=%s" % (k, str(v))
        else:
            # use repr of the rest
            this_repr = "%s=%s" % (k, printer(v))
        if len(this_repr) > 500:
            this_repr = this_repr[:300] + "..." + this_repr[-100:]
        if i > 0:
            if this_line_length + len(this_repr) >= 75 or "\n" in this_repr:
                params_list.append(line_sep)
                this_line_length = len(line_sep)
            else:
                params_list.append(", ")
                this_line_length += 2
        params_list.append(this_repr)
        this_line_length += len(this_repr)

    lines = "".join(params_list)
    # Strip trailing space to avoid nightmare in doctests
    lines = "\n".join(l.rstrip(" ") for l in lines.split("\n"))
    return lines


# 检查模型是否已经完成拟合。
def is_fitted(detector, attributes=None):
    """
    Check if the detector is fitted.

    Parameters
    ----------
    detector : pygod.detector.Detector
        The detector to check.
    attributes : list, optional
        The attributes to check.
        Default: ``None``.

    Returns
    -------
    is_fitted : bool
        Whether the detector is fitted.
    """
    if attributes is None:
        attributes = ["model"]
    assert all(
        hasattr(detector, attr) and eval("detector.%s" % attr) is not None
        for attr in attributes
    ), "The detector is not fitted yet"


# 参考 OCR-APT 固定版本：nn/rgcn_conv.py；本地组织，保留原计算。


# ── OCR-APT 关系图卷积 ──
# TorchScript 按 Tensor / SparseTensor 分派，以下两个声明不是重复实现。
@torch.jit._overload
def masked_edge_index(edge_index, edge_mask):
    # type: (Tensor, Tensor) -> Tensor
    pass


# 依据掩码选择图边，保留张量与稀疏图签名。
@torch.jit._overload
def masked_edge_index(edge_index, edge_mask):
    # type: (SparseTensor, Tensor) -> SparseTensor
    pass


# 依据掩码选择图边，保留张量与稀疏图签名。
def masked_edge_index(edge_index, edge_mask):
    if isinstance(edge_index, Tensor):
        return edge_index[:, edge_mask]
    return torch_sparse.masked_select_nnz(edge_index, edge_mask, layout="coo")


# 执行按关系类型分组的图卷积。
class RGCNConv(MessagePassing):
    r"""The relational graph convolutional operator from the `"Modeling
    Relational Data with Graph Convolutional Networks"
    <https://arxiv.org/abs/1703.06103>`_ paper

    .. math::
        \mathbf{x}^{\prime}_i = \mathbf{\Theta}_{\textrm{root}} \cdot
        \mathbf{x}_i + \sum_{r \in \mathcal{R}} \sum_{j \in \mathcal{N}_r(i)}
        \frac{1}{|\mathcal{N}_r(i)|} \mathbf{\Theta}_r \cdot \mathbf{x}_j,

    where :math:`\mathcal{R}` denotes the set of relations, *i.e.* edge types.
    Edge type needs to be a one-dimensional :obj:`torch.long` tensor which
    stores a relation identifier
    :math:`\in \{ 0, \ldots, |\mathcal{R}| - 1\}` for each edge.

    .. note::
        This implementation is as memory-efficient as possible by iterating
        over each individual relation type.
        Therefore, it may result in low GPU utilization in case the graph has a
        large number of relations.
        As an alternative approach, :class:`FastRGCNConv` does not iterate over
        each individual type, but may consume a large amount of memory to
        compensate.
        We advise to check out both implementations to see which one fits your
        needs.

    .. note::
        :class:`RGCNConv` can use `dynamic shapes
        <https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index
        .html#work_dynamic_shapes>`_, which means that the shape of the interim
        tensors can be determined at runtime.
        If your device doesn't support dynamic shapes, use
        :class:`FastRGCNConv` instead.

    Args:
        in_channels (int or tuple): Size of each input sample. A tuple
            corresponds to the sizes of source and target dimensionalities.
            In case no input features are given, this argument should
            correspond to the number of nodes in your graph.
        out_channels (int): Size of each output sample.
        num_relations (int): Number of relations.
        num_bases (int, optional): If set, this layer will use the
            basis-decomposition regularization scheme where :obj:`num_bases`
            denotes the number of bases to use. (default: :obj:`None`)
        num_blocks (int, optional): If set, this layer will use the
            block-diagonal-decomposition regularization scheme where
            :obj:`num_blocks` denotes the number of blocks to use.
            (default: :obj:`None`)
        aggr (str, optional): The aggregation scheme to use
            (:obj:`"add"`, :obj:`"mean"`, :obj:`"max"`).
            (default: :obj:`"mean"`)
        root_weight (bool, optional): If set to :obj:`False`, the layer will
            not add transformed root node features to the output.
            (default: :obj:`True`)
        is_sorted (bool, optional): If set to :obj:`True`, assumes that
            :obj:`edge_index` is sorted by :obj:`edge_type`. This avoids
            internal re-sorting of the data and can improve runtime and memory
            efficiency. (default: :obj:`False`)
        bias (bool, optional): If set to :obj:`False`, the layer will not learn
            an additive bias. (default: :obj:`True`)
        **kwargs (optional): Additional arguments of
            :class:`torch_geometric.nn.conv.MessagePassing`.
    """

    # 初始化实例的参数、依赖和状态。
    def __init__(
        self,
        in_channels: Union[int, Tuple[int, int]],
        out_channels: int,
        num_relations: int,
        num_bases: Optional[int] = None,
        num_blocks: Optional[int] = None,
        aggr: str = "mean",
        root_weight: bool = True,
        is_sorted: bool = False,
        bias: bool = True,
        visualize=False,
        **kwargs,
    ):
        kwargs.setdefault("aggr", aggr)
        super().__init__(node_dim=0, **kwargs)

        if num_bases is not None and num_blocks is not None:
            raise ValueError(
                "Can not apply both basis-decomposition and "
                "block-diagonal-decomposition at the same time."
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_relations = num_relations
        self.num_bases = num_bases
        self.num_blocks = num_blocks
        self.is_sorted = is_sorted

        if isinstance(in_channels, int):
            in_channels = (in_channels, in_channels)
        self.in_channels_l = in_channels[0]

        if num_bases is not None:
            self.weight = Parameter(
                torch.Tensor(num_bases, in_channels[0], out_channels)
            )
            self.comp = Parameter(torch.Tensor(num_relations, num_bases))

        elif num_blocks is not None:
            assert in_channels[0] % num_blocks == 0 and out_channels % num_blocks == 0
            self.weight = Parameter(
                torch.Tensor(
                    num_relations,
                    num_blocks,
                    in_channels[0] // num_blocks,
                    out_channels // num_blocks,
                )
            )
            self.register_parameter("comp", None)

        else:
            self.weight = Parameter(
                torch.Tensor(num_relations, in_channels[0], out_channels)
            )
            self.register_parameter("comp", None)

        if root_weight:
            self.root = Param(torch.Tensor(in_channels[1], out_channels))
        else:
            self.register_parameter("root", None)

        if bias:
            self.bias = Param(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    # 重新初始化可学习参数。
    def reset_parameters(self):
        super().reset_parameters()
        glorot(self.weight)
        glorot(self.comp)
        glorot(self.root)
        zeros(self.bias)

    # 执行该计算层的前向变换。
    def forward(
        self,
        x: Union[OptTensor, Tuple[OptTensor, Tensor]],
        edge_index: Adj,
        edge_type: OptTensor = None,
    ):
        r"""Runs the forward pass of the module.

        Args:
            x (torch.Tensor or tuple, optional): The input node features.
                Can be either a :obj:`[num_nodes, in_channels]` node feature
                matrix, or an optional one-dimensional node index tensor (in
                which case input features are treated as trainable node
                embeddings).
                Furthermore, :obj:`x` can be of type :obj:`tuple` denoting
                source and destination node features.
            edge_index (torch.Tensor or SparseTensor): The edge indices.
            edge_type (torch.Tensor, optional): The one-dimensional relation
                type/index for each edge in :obj:`edge_index`.
                Should be only :obj:`None` in case :obj:`edge_index` is of type
                :class:`torch_sparse.SparseTensor`. (default: :obj:`None`)
        """
        # Convert input features to a pair of node features or node indices.
        x_l: OptTensor = None
        if isinstance(x, tuple):
            x_l = x[0]
        else:
            x_l = x
        if x_l is None:
            x_l = torch.arange(self.in_channels_l, device=self.weight.device)

        x_r: Tensor = x_l
        if isinstance(x, tuple):
            x_r = x[1]

        size = (x_l.size(0), x_r.size(0))

        if isinstance(edge_index, SparseTensor):
            edge_type = edge_index.storage.value()
        assert edge_type is not None

        # propagate_type: (x: Tensor, edge_type_ptr: OptTensor)
        out = torch.zeros(x_r.size(0), self.out_channels, device=x_r.device)

        weight = self.weight
        if self.num_bases is not None:  # Basis-decomposition =================
            weight = (self.comp @ weight.view(self.num_bases, -1)).view(
                self.num_relations, self.in_channels_l, self.out_channels
            )

        if self.num_blocks is not None:  # Block-diagonal-decomposition =====

            if not torch.is_floating_point(x_r) and self.num_blocks is not None:
                raise ValueError(
                    "Block-diagonal decomposition not supported "
                    "for non-continuous input features."
                )

            for i in range(self.num_relations):
                tmp = masked_edge_index(edge_index, edge_type == i)
                h = self.propagate(tmp, x=x_l, edge_type_ptr=None, size=size)
                h = h.view(-1, weight.size(1), weight.size(2))
                h = torch.einsum("abc,bcd->abd", h, weight[i])
                out = out + h.contiguous().view(-1, self.out_channels)

        else:  # No regularization/Basis-decomposition ========================
            if (
                torch_geometric.typing.WITH_PYG_LIB
                and self.num_bases is None
                and x_l.is_floating_point()
                and isinstance(edge_index, Tensor)
            ):
                if not self.is_sorted:
                    if (edge_type[1:] < edge_type[:-1]).any():
                        edge_type, perm = index_sort(
                            edge_type, max_value=self.num_relations
                        )
                        edge_index = edge_index[:, perm]
                edge_type_ptr = index2ptr(edge_type, self.num_relations)
                out = self.propagate(
                    edge_index, x=x_l, edge_type_ptr=edge_type_ptr, size=size
                )
            else:
                for i in range(self.num_relations):
                    tmp = masked_edge_index(edge_index, edge_type == i)

                    if not torch.is_floating_point(x_r):
                        out = out + self.propagate(
                            tmp,
                            x=weight[i, x_l],
                            edge_type_ptr=None,
                            size=size,
                        )
                    else:
                        h = self.propagate(tmp, x=x_l, edge_type_ptr=None, size=size)
                        out = out + (h @ weight[i])

        root = self.root
        if root is not None:
            if not torch.is_floating_point(x_r):
                out = out + root[x_r]
            else:
                out = out + x_r @ root

        if self.bias is not None:
            out = out + self.bias

        return out

    # 构造邻居聚合消息。
    def message(self, x_j: Tensor, edge_type_ptr: OptTensor) -> Tensor:
        if torch_geometric.typing.WITH_PYG_LIB and edge_type_ptr is not None:
            # TODO Re-weight according to edge type degree for `aggr=mean`.
            return pyg_lib.ops.segment_matmul(x_j, edge_type_ptr, self.weight)

        return x_j

    # 联合执行稀疏消息传递与聚合。
    def message_and_aggregate(self, adj_t: SparseTensor, x: Tensor) -> Tensor:
        adj_t = adj_t.set_value(None)
        return spmm(adj_t, x, reduce=self.aggr)

    # 返回可读对象说明。
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}({self.in_channels}, "
            f"{self.out_channels}, num_relations={self.num_relations})"
        )


# 以关系向量化方式执行图卷积。
class FastRGCNConv(RGCNConv):
    r"""See :class:`RGCNConv`."""

    # 执行该计算层的前向变换。
    def forward(
        self,
        x: Union[OptTensor, Tuple[OptTensor, Tensor]],
        edge_index: Adj,
        edge_type: OptTensor = None,
    ):

        self.fuse = False
        assert self.aggr in ["add", "sum", "mean"]

        # Convert input features to a pair of node features or node indices.
        x_l: OptTensor = None
        if isinstance(x, tuple):
            x_l = x[0]
        else:
            x_l = x
        if x_l is None:
            x_l = torch.arange(self.in_channels_l, device=self.weight.device)

        x_r: Tensor = x_l
        if isinstance(x, tuple):
            x_r = x[1]

        size = (x_l.size(0), x_r.size(0))

        # propagate_type: (x: Tensor, edge_type: OptTensor)
        out = self.propagate(edge_index, x=x_l, edge_type=edge_type, size=size)

        root = self.root
        if root is not None:
            if not torch.is_floating_point(x_r):
                out = out + root[x_r]
            else:
                out = out + x_r @ root

        if self.bias is not None:
            out = out + self.bias

        return out

    # 构造邻居聚合消息。
    def message(self, x_j: Tensor, edge_type: Tensor, edge_index_j: Tensor) -> Tensor:
        weight = self.weight
        if self.num_bases is not None:  # Basis-decomposition =================
            weight = (self.comp @ weight.view(self.num_bases, -1)).view(
                self.num_relations, self.in_channels_l, self.out_channels
            )

        if self.num_blocks is not None:  # Block-diagonal-decomposition =======
            if not torch.is_floating_point(x_j):
                raise ValueError(
                    "Block-diagonal decomposition not supported "
                    "for non-continuous input features."
                )

            weight = weight[edge_type].view(-1, weight.size(2), weight.size(3))
            x_j = x_j.view(-1, 1, weight.size(1))
            return torch.bmm(x_j, weight).view(-1, self.out_channels)

        else:  # No regularization/Basis-decomposition ========================
            if not torch.is_floating_point(x_j):
                weight_index = edge_type * weight.size(1) + edge_index_j
                return weight.view(-1, self.out_channels)[weight_index]

            return torch.bmm(x_j.unsqueeze(-2), weight[edge_type]).squeeze(-2)

    # 按目标节点聚合消息。
    def aggregate(
        self,
        inputs: Tensor,
        edge_type: Tensor,
        index: Tensor,
        dim_size: Optional[int] = None,
    ) -> Tensor:

        # Compute normalization in separation for each `edge_type`.
        if self.aggr == "mean":
            norm = one_hot(edge_type, self.num_relations, dtype=inputs.dtype)
            norm = scatter(norm, index, dim=0, dim_size=dim_size)[index]
            norm = torch.gather(norm, 1, edge_type.view(-1, 1))
            norm = 1.0 / norm.clamp_(1.0)
            inputs = norm * inputs

        return scatter(inputs, index, dim=self.node_dim, dim_size=dim_size)


# 参考 OCR-APT 固定版本：nn/ocrgcn.py；本地组织，保留原计算。


# ── OCR-APT 网络与原训练封装 ──
class OCRGCNBase(nn.Module):
    """
    cite: OCR-APT: Reconstructing APT Stories through Subgraph Anomaly Detection and LLMs

    OCRAPTModel is an anomaly detector that measures the
    distance of anomaly to the centroid, in a similar fashion to the
    support vector machine, but in the embedding space after feeding
    towards several layers of RGCN.


    Parameters
    ----------
    in_dim : int
        Input dimension of model.
    num_relations: int
        Number of relations.
    hid_dim :  int, optional
        Hidden dimension of model. Default: ``64``.
    num_layers : int, optional
        Total number of layers in model. Default: ``2``.
    dropout : float, optional
        Dropout rate. Default: ``0.``.
    act : callable activation function or None, optional
        Activation function if not None.
        Default: ``torch.nn.functional.relu``.
    backbone : torch.nn.Module
        The backbone of the deep detector implemented in PyG.
        Default: ``torch_geometric.nn.GCN``.
    beta : float, optional
        The weight between the reconstruction loss and radius.
        Default: ``0.5``.
    warmup : int, optional
        The number of epochs for warm-up training. Default: ``2``.
    eps : float, optional
        The slack variable. Default: ``0.001``.
    **kwargs
        Other parameters for the backbone model.
    """

    # 初始化实例的参数、依赖和状态。
    def __init__(
        self,
        in_dim,
        hid_dim,
        num_relations,
        num_layers=2,
        dropout=0.0,
        act=torch.nn.functional.relu,
        backbone=RGCNConv,
        beta=0.5,
        warmup=2,
        eps=0.001,
        min_delta=0.01,
        max_delta=0.2,
        patience=5,
        **kwargs,
    ):
        super(OCRGCNBase, self).__init__()

        self.beta = beta
        self.warmup = warmup
        self.eps = eps

        self.dropout = torch.nn.Dropout(p=dropout)
        self.num_layers = num_layers
        self.act = act

        self.first_epoch = True
        self.patience = patience
        self.max_validation_auc = 0
        self.max_validation_f1_score = 0
        self.counter = 0
        self.max_validation_TNR = 0
        self.max_validation_TPR = 0
        self.TPR_baseline = 0.5
        self.TNR_baseline = 0.5
        self.early_stop = 0

        self.min_delta = min_delta
        self.min_delta_f1_score = min_delta / 2
        self.min_delta_auc = min_delta / 2
        self.max_delta = max_delta

        self.last_validation_TPR = 0
        self.last_validation_TNR = 0
        self.last_validation_f1_score = 0
        self.last_validation_auc = 0

        self.gnn = backbone(
            in_channels=in_dim,
            out_channels=hid_dim,
            num_relations=num_relations,
            **kwargs,
        )
        self.hidden_gnn = backbone(
            in_channels=hid_dim,
            out_channels=hid_dim,
            num_relations=num_relations,
            **kwargs,
        )

        self.r = 0
        self.c = torch.zeros(hid_dim)

        self.emb = None

    # 重新初始化各计算层参数。
    def reset_layer_parameters(self, gnn):
        for layer in gnn.children():
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        gnn.reset_parameters()

    # 执行该计算层的前向变换。
    def forward(self, x, edge_index, edge_type):
        """
        Forward computation.

        Parameters
        ----------
        x : torch.Tensor
            Input attribute embeddings.
        edge_index : torch.Tensor
            Edge index.
        edge_type
        Returns
        -------
        emb : torch.Tensor
            Output embeddings.
        """

        emb = self.gnn(x, edge_index, edge_type)
        for _ in range(self.num_layers - 1):
            emb = self.act(emb)
            emb = self.dropout(emb)
            emb = self.hidden_gnn(emb, edge_index, edge_type)
        self.emb = emb

        return self.emb

    # 按方法原有验证指标更新停止状态。
    def early_stop_f1_auc_max(
        self, validation_auc, validation_f1_score, validation_TNR
    ):
        # set early stopping technique f1_score & AUC & TNR
        if self.malicious_percentage > 0.05:
            # Optimize on F1-Score when relatively balanced data
            if validation_f1_score > self.max_validation_f1_score:
                self.max_validation_f1_score = validation_f1_score
                self.counter = 0
            elif (validation_f1_score < self.f1_baseline) or (
                validation_f1_score < (self.max_validation_f1_score - self.max_delta)
            ):
                self.counter = 0
            elif validation_f1_score <= self.max_validation_f1_score:
                self.counter += 1
                if self.counter >= self.patience:
                    return 1
        else:
            # # set early stopping technique TPR & TNR
            if self.malicious_percentage > 0:
                # Optimize on auc when imbalanced data
                if validation_auc > self.max_validation_auc:
                    self.max_validation_auc = validation_auc
                    self.counter = 0
                elif (validation_auc <= 0.5) or (
                    validation_auc < (self.max_validation_auc - self.max_delta)
                ):
                    self.counter = 0
                elif validation_auc <= self.max_validation_auc:
                    self.counter += 1
                    if self.counter >= self.patience:
                        return 1
            else:
                # Optimize on TNR when no malicious samples
                if validation_TNR > self.max_validation_TNR:
                    self.counter = 0
                    self.max_validation_TNR = validation_TNR
                elif (validation_TNR <= 0.01) or (
                    validation_TNR < self.max_validation_TNR - self.max_delta
                ):
                    self.counter = 0
                elif validation_TNR <= self.max_validation_TNR:
                    self.counter += 1
                    if self.counter >= self.patience:
                        return 1
        return 0

    # 由预测与标签统计混淆矩阵。
    def man_confusion_matrix(self, y_true, y_pred):
        TP, FP, TN, FN = 0, 0, 0, 0
        TP = len([i for i in range(len(y_pred)) if (y_true[i] == y_pred[i] == 1)])
        FP = len(
            [
                i
                for i in range(len(y_pred))
                if (y_pred[i] == 1 and y_true[i] != y_pred[i])
            ]
        )
        TN = len([i for i in range(len(y_pred)) if (y_true[i] == y_pred[i] == 0)])
        FN = len(
            [
                i
                for i in range(len(y_pred))
                if (y_pred[i] == 0 and y_true[i] != y_pred[i])
            ]
        )
        return (TP, FP, TN, FN)

    # 计算模型验证目标。
    def loss_func_val(self, emb, label, threshold, fig_title=None, visualize=False):
        if self.first_epoch:
            self.malicious_percentage = sum(label) / len(label)
            self.f1_baseline = (self.malicious_percentage * 2) / (
                self.malicious_percentage + 1
            )
            print("Malicious Percentage: ", self.malicious_percentage)
            print("F1-Score baseline is: ", self.f1_baseline)
        validation_dist = torch.sum(torch.pow(emb - self.c, 2), 1)
        validation_score = validation_dist - self.r**2
        if sum(label) > 0:
            validation_auc = roc_auc_score(label, validation_score.detach())
            print("Validation AUC is:", validation_auc)
        else:
            validation_auc = None
        validation_pred = (validation_score.detach() > threshold).long()
        validation_pred = validation_pred.reshape(len(validation_pred), 1)
        validation_f1_score = f1_score(
            y_true=label, y_pred=validation_pred, zero_division=0
        )
        print("Validation F1-score:", round(validation_f1_score, 5))
        TP, FP, TN, FN = self.man_confusion_matrix(
            y_true=label.int(), y_pred=validation_pred
        )
        if (TP + FN) == 0:
            validation_TPR = None
        else:
            validation_TPR = TP / (TP + FN)
            print("Validation TPR (sensitivity):", round(validation_TPR, 5))
        if (TN + FP) == 0:
            validation_TNR = None
        else:
            validation_TNR = TN / (TN + FP)
            print("Validation TNR (selectivity):", round(validation_TNR, 5))
            validation_FPR = FP / (FP + TN)
            print("Validation FPR:", round(validation_FPR, 5))
        if visualize:
            self.visualize(emb, label, fig_title=fig_title)

        self.early_stop = self.early_stop_f1_auc_max(
            validation_auc, validation_f1_score, validation_TNR
        )

        self.first_epoch = False
        del validation_pred, validation_dist, validation_score
        return self.early_stop

    # 按距离分布采样。
    def sample_per_dist(self, dist, emb2D, n_bins, n_sample):
        df_dist = pd.DataFrame(dist.detach().numpy(), columns=["dist"])
        df_dist["dist_cat"] = pd.cut(
            df_dist["dist"], n_bins, labels=list(range(0, n_bins)), retbins=True
        )[0]
        sampled_df_dist = df_dist.groupby(
            "dist_cat", group_keys=False, observed=True
        ).apply(lambda x: x.sample(n_sample) if len(x) > n_sample else x)
        sample_emb2D = emb2D[sampled_df_dist.index]
        return sample_emb2D

    # 绘制当前方法的诊断表示。
    def visualize(self, emb, label=None, train=True, fig_title=None):
        dist = torch.sum(torch.pow(emb - self.c, 2), 1)
        transformTo2D = PCA(n_components=2)
        emb2D = transformTo2D.fit_transform(emb.detach().numpy())
        if train:
            self.c2D = transformTo2D.transform(self.c.reshape(1, -1)).reshape(-1)
        if torch.is_tensor(label):
            label = label.reshape(-1)
            benign_emb2D = emb2D[~label]
            if len(benign_emb2D) > 0:
                benign_dist = dist[~label]
                benign_emb2D = self.sample_per_dist(
                    benign_dist, benign_emb2D, n_bins=50, n_sample=200
                )
                plt.plot(benign_emb2D[:, 0], benign_emb2D[:, 1], ".", color="blue")
                del benign_emb2D, benign_dist
            malicious_emb2D = emb2D[label]
            if len(malicious_emb2D) > 0:
                malicious_dist = dist[label]
                malicious_emb2D = self.sample_per_dist(
                    malicious_dist, malicious_emb2D, n_bins=50, n_sample=200
                )
                plt.plot(malicious_emb2D[:, 0], malicious_emb2D[:, 1], ".", color="red")
                del malicious_emb2D, malicious_dist
        else:
            emb2D = self.sample_per_dist(dist, emb2D, n_bins=50, n_sample=200)
            plt.plot(emb2D[:, 0], emb2D[:, 1], ".", color="blue")

        plt.plot(self.c2D[0], self.c2D[1], color="orange", marker="o")
        hypershpere_circle = plt.Circle(
            (self.c2D[0], self.c2D[1]),
            self.r,
            color="orange",
            linestyle="--",
            fill=False,
        )
        plt.yscale("symlog")
        plt.xscale("symlog")
        fig = plt.gcf()
        ax = fig.gca()
        ax.add_patch(hypershpere_circle)
        ax.set_title(fig_title.split("/")[-1].replace(".png", ""))
        # fig.show()
        fig.savefig(fig_title)
        fig.clf()
        plt.cla()
        ax.cla()
        del emb2D

        return

    # 计算当前方法的训练损失。
    def loss_func(self, emb, train=True, visualize=False, label=None, fig_title=None):
        """
        Loss function for OCGNN

        Parameters
        ----------
        emb : torch.Tensor
            Embeddings.

        Returns
        -------
        loss : torch.Tensor
            Loss value.
        score : torch.Tensor
            Outlier scores of shape :math:`N` with gradients.
        """

        if train:
            with torch.no_grad():
                self.c = torch.mean(emb, 0)
                self.c[(abs(self.c) < self.eps) & (self.c < 0)] = -self.eps
                self.c[(abs(self.c) < self.eps) & (self.c > 0)] = self.eps

        dist = torch.sum(torch.pow(emb - self.c, 2), 1)
        score = dist - self.r**2
        loss = self.r**2 + 1 / self.beta * torch.mean(torch.relu(score))

        if train:
            with torch.no_grad():
                self.r = torch.quantile(torch.sqrt(dist), 1 - self.beta)

        if visualize:
            self.visualize(emb, label, train, fig_title)
            print("Radious of the hypersphere is", self.r)
        del dist
        return loss, score


# 参考 OCR-APT 固定版本：detector/ocrapt_base.py；本地组织，保留原计算。


class Detector(ABC):
    """Abstract class for all outlier detection algorithms.

    Parameters
    ----------
    contamination : float, optional
        The amount of contamination of the dataset in (0., 0.5], i.e.,
        the proportion of outliers in the dataset. Used when fitting to
        define the threshold on the decision function. Default: ``0.1``.
    verbose : int, optional
        Verbosity mode. Range in [0, 3]. Larger value for printing out
        more log information. Default: ``0``.

    Attributes
    ----------
    decision_score_ : torch.Tensor
        The outlier scores of the training data. Outliers tend to have
        higher scores. This value is available once the detector is
        fitted.

    threshold_ : float
        The threshold is based on ``contamination``. It is the
        :math:`N`*``contamination`` most abnormal samples in
        ``decision_score_``. The threshold is calculated for generating
        binary outlier labels.

    label_ : torch.Tensor
        The binary labels of the training data. 0 stands for inliers
        and 1 for outliers. It is generated by applying
        ``threshold_`` on ``decision_score_``.
    """

    # 初始化实例的参数、依赖和状态。
    def __init__(self, contamination=0.1, verbose=0):

        if not (0.0 < contamination <= 0.5):
            raise ValueError(
                "contamination must be in (0, 0.5], " "got: %f" % contamination
            )

        self.contamination = contamination
        self.verbose = verbose
        self.decision_score_ = None

    # 准备模型需要的图输入字段。
    @abstractmethod
    def process_graph(self, data):
        """
        Data preprocessing for the input graph.
        Parameters
        ----------
        data : torch_geometric.data.Data
            The input graph.
        """

    # 拟合模型并保存评分状态。
    @abstractmethod
    def fit(self, data, label=None, fig_title=None):
        """Fit detector with training data.

        Parameters
        ----------
        data : torch_geometric.data.Data
            The training graph.
        label : torch.Tensor, optional
            The optional outlier ground truth labels used to monitor
            the training progress. They are not used to optimize the
            unsupervised model. Default: ``None``.

        Returns
        -------
        self : object
            Fitted detector.
        """

    # 返回未阈值化的异常评分。
    @abstractmethod
    def decision_function(self, data, label=None, batch_size=None):
        """Predict raw outlier scores of testing data using the fitted
        detector. Outliers are assigned with higher outlier scores.

        Parameters
        ----------
        data : torch_geometric.data.Data
            The testing graph.
        label : torch.Tensor, optional
            The optional outlier ground truth labels used for testing.
            Default: ``None``.

        Returns
        -------
        score : torch.Tensor
            The outlier scores of shape :math:`N`.
        """

    # 根据已拟合模型生成预测。
    def predict(
        self,
        data=None,
        label=None,
        batch_size=None,
        fig_title=None,
        return_pred=True,
        return_score=False,
        return_prob=False,
        prob_method="linear",
        return_conf=False,
    ):
        """Prediction for testing data using the fitted detector.
        Return predicted labels by default.

        Parameters
        ----------
        data : torch_geometric.data.Data, optional
            The testing graph. If ``None``, the training data is used.
            Default: ``None``.
        label : torch.Tensor, optional
            The optional outlier ground truth labels used for testing.
            Default: ``None``.
        return_pred : bool, optional
            Whether to return the predicted binary labels. The labels
            are determined by the outlier contamination on the raw
            outlier scores. Default: ``True``.
        return_score : bool, optional
            Whether to return the raw outlier scores.
            Default: ``False``.
        return_prob : bool, optional
            Whether to return the outlier probabilities.
            Default: ``False``.
        prob_method : str, optional
            The method to convert the outlier scores to probabilities.
            Two approaches are possible:

            1. ``'linear'``: simply use min-max conversion to linearly
            transform the outlier scores into the range of
            [0,1]. The model must be fitted first.

            2. ``'unify'``: use unifying scores,
            see :cite:`kriegel2011interpreting`.

            Default: ``'linear'``.
        return_conf : boolean, optional
            Whether to return the model's confidence in making the same
            prediction under slightly different training sets.
            See :cite:`perini2020quantifying`. Default: ``False``.

        Returns
        -------
        pred : torch.Tensor
            The predicted binary outlier labels of shape :math:`N`.
            0 stands for inliers and 1 for outliers.
            Only available when ``return_label=True``.
        score : torch.Tensor
            The raw outlier scores of shape :math:`N`.
            Only available when ``return_score=True``.
        prob : torch.Tensor
            The outlier probabilities of shape :math:`N`.
            Only available when ``return_prob=True``.
        conf : torch.Tensor
            The prediction confidence of shape :math:`N`.
            Only available when ``return_conf=True``.
        """

        is_fitted(self, ["decision_score_", "threshold_", "label_"])
        output = ()
        self.fig_title = fig_title
        if data is None:
            score = self.decision_score_
            logger(
                score=self.decision_score_,
                target=label,
                verbose=self.verbose,
                train=False,
            )
        else:
            score = self.decision_function(data, label, batch_size)
        if return_pred:
            pred = (score > self.threshold_).long()
            output += (pred,)
        if return_score:
            output += (score,)
        if return_prob:
            prob = self._predict_prob(score, prob_method)
            output += (prob,)
        if return_conf:
            conf = self._predict_conf(score)
            output += (conf,)

        if len(output) == 1:
            return output[0]
        else:
            return output

    # 将评分转换为概率表示。
    def _predict_prob(self, score, method="linear"):
        """Predict the probabilities of being outliers. Two approaches
        are possible:

        'linear': simply use min-max conversion to linearly
                  transform the outlier scores into the range of
                  [0,1]. The model must be fitted first.

        'unify': use unifying scores,
                 see :cite:`kriegel2011interpreting`.

        Parameters
        ----------
        score : torch.Tensor
            The outlier scores of shape :math:`N`.

        method : str
            probability conversion method. It must be one of
            'linear' or 'unify'. Default: ``linear``.

        Returns
        -------
        prob : torch.Tensor
            The outlier probabilities of shape :math:`N`.
        """

        if method == "linear":
            train_score = self.decision_score_
            prob = score - train_score.min()
            prob /= train_score.max() - train_score.min()
            prob = prob.clamp(0, 1)
        elif method == "unify":
            mu = torch.mean(self.decision_score_)
            sigma = torch.std(self.decision_score_)
            pre_erf_score = (score - mu) / (sigma * np.sqrt(2))
            erf_score = erf(pre_erf_score)
            prob = erf_score.clamp(0, 1)
        else:
            raise ValueError(method, "is not a valid probability conversion method")
        return prob

    # 估计预测置信程度。
    def _predict_conf(self, score):
        """Predict the model's confidence in making the same prediction
        under slightly different training sets.
        See :cite:`perini2020quantifying`.

        Parameters
        ----------
        score : torch.Tensor
            The outlier score of shape :math:`N`.

        Returns
        -------
        conf : torch.Tensor
            The prediction confidence of shape :math:`N`.
        """

        n = len(self.decision_score_)
        k = n - int(n * self.contamination)

        n_ins = (self.decision_score_.view(n, 1) <= score).count_nonzero(dim=0)

        # Derive the outlier probability using Bayesian approach
        post_prob = (1 + n_ins) / (2 + n)

        # Transform the outlier probability into a confidence value
        conf = torch.Tensor(1 - binom.cdf(k, n, post_prob))

        pred = (score > self.threshold_).long()
        conf = torch.where(pred == 0, 1 - conf, conf)
        return conf

    # 根据拟合评分确定阈值与标签。
    def _process_decision_score(self):
        """Internal function to calculate key attributes:
        - threshold_: used to decide the binary label
        - label_: binary labels of training data
        """
        print("Final contamination is:", self.contamination)
        self.threshold_ = np.percentile(
            self.decision_score_, 100 * (1 - self.contamination)
        )
        self.label_ = (self.decision_score_ > self.threshold_).long()

    # 返回可读对象说明。
    def __repr__(self):

        class_name = self.__class__.__name__
        init_signature = signature(self.__init__)
        parameters = [
            p
            for p in init_signature.parameters.values()
            if p.name != "self" and p.kind != p.VAR_KEYWORD
        ]
        params = {}
        for key in sorted([p.name for p in parameters]):
            params[key] = getattr(self, key, None)
        return "%s(%s)" % (class_name, pprint(params, offset=len(class_name)))


# 提供 OCR 图检测模型的拟合与预测流程。
class OCRAPT_DeepDetector(Detector, ABC):
    """
    Abstract class for deep outlier detection algorithms.

    Parameters
    ----------
    hid_dim :  int, optional
        Hidden dimension of model. Default: ``64``.
    num_layers : int, optional
        Total number of layers in model. Default: ``2``.
    dropout : float, optional
        Dropout rate. Default: ``0.``.
    weight_decay : float, optional
        Weight decay (L2 penalty). Default: ``0.``.
    act : callable activation function or None, optional
        Activation function if not None.
        Default: ``torch.nn.functional.relu``.
    backbone : torch.nn.Module
        The backbone of the deep detector implemented in PyG.
        Default: ``torch_geometric.nn.GIN``.
    contamination : float, optional
        The amount of contamination of the dataset in (0., 0.5], i.e.,
        the proportion of outliers in the dataset. Used when fitting to
        define the threshold on the decision function. Default: ``0.1``.
    lr : float, optional
        Learning rate. Default: ``0.004``.
    epoch : int, optional
        Maximum number of training epoch. Default: ``100``.
    gpu : int
        GPU Index, -1 for using CPU. Default: ``-1``.
    batch_size : int, optional
        Minibatch size, 0 for full batch training. Default: ``0``.
    num_neigh : int, optional
        Number of neighbors in sampling, -1 for all neighbors.
        Default: ``-1``.
    gan : bool, optional
        Whether using adversarial training. Default: ``False``.
    verbose : int, optional
        Verbosity mode. Range in [0, 3]. Larger value for printing out
        more log information. Default: ``0``.
    save_emb : bool, optional
        Whether to save the embedding. Default: ``False``.
    compile_model : bool, optional
        Whether to compile the model with ``torch_geometric.compile``.
        Default: ``False``.
    **kwargs
        Other parameters for the backbone.

    Attributes
    ----------
    decision_score_ : torch.Tensor
        The outlier scores of the training data. Outliers tend to have
        higher scores. This value is available once the detector is
        fitted.
    threshold_ : float
        The threshold is based on ``contamination``. It is the
        :math:`N`*``contamination`` most abnormal samples in
        ``decision_score_``. The threshold is calculated for generating
        binary outlier labels.
    label_ : torch.Tensor
        The binary labels of the training data. 0 stands for inliers
        and 1 for outliers. It is generated by applying
        ``threshold_`` on ``decision_score_``.
    emb : torch.Tensor or tuple of torch.Tensor or None
        The learned node hidden embeddings of shape
        :math:`N \\times` ``hid_dim``. Only available when ``save_emb``
        is ``True``. When the detector has not been fitted, ``emb`` is
        ``None``. When the detector has multiple embeddings,
        ``emb`` is a tuple of torch.Tensor.
    """

    # 初始化实例的参数、依赖和状态。
    def __init__(
        self,
        hid_dim=64,
        num_layers=2,
        num_relations=48,
        dropout=0.0,
        weight_decay=0.0,
        act=torch.nn.functional.relu,
        backbone=GIN,
        contamination=0.1,
        lr=4e-3,
        epoch=100,
        gpu=-1,
        batch_size=0,
        num_neigh=-1,
        verbose=0,
        gan=False,
        save_emb=False,
        compile_model=False,
        **kwargs,
    ):

        super(OCRAPT_DeepDetector, self).__init__(
            contamination=contamination, verbose=verbose
        )

        # model param
        self.in_dim = None
        self.num_nodes = None
        self.hid_dim = hid_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.act = act
        self.backbone = backbone
        self.num_relations = num_relations
        self.kwargs = kwargs

        # training param
        self.lr = lr
        self.epoch = epoch
        self.device = validate_device(gpu)
        self.batch_size = batch_size
        self.gan = gan
        if type(num_neigh) is int:
            self.num_neigh = [num_neigh] * self.num_layers
        elif type(num_neigh) is list:
            if len(num_neigh) != self.num_layers:
                raise ValueError(
                    "Number of neighbors should have the "
                    "same length as hidden layers dimension or"
                    "the number of layers."
                )
            self.num_neigh = num_neigh
        else:
            raise ValueError("Number of neighbors must be int or list of int")

        # other param
        self.model = None
        self.save_emb = save_emb
        if save_emb:
            self.emb = None
        self.compile_model = compile_model
        self.con_delta = 0.005

    # 拟合模型并保存评分状态。
    def fit(self, data, label=None, fig_title=None):
        self.num_nodes, self.in_dim = data.x.shape
        self.process_graph(data)
        if self.batch_size == 0:
            self.batch_size = data.x.shape[0]
        loader = NeighborLoader(data, self.num_neigh, batch_size=self.batch_size)
        self.model = self.init_model(**self.kwargs)
        if self.compile_model:
            self.model = compile(self.model)
        if not self.gan:
            optimizer = torch.optim.Adam(
                self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
        else:
            self.opt_g = torch.optim.Adam(
                self.model.generator.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
            )
            optimizer = torch.optim.Adam(
                self.model.discriminator.parameters(),
                lr=self.lr,
                weight_decay=self.weight_decay,
            )

        self.model.train()
        self.decision_score_ = torch.zeros(data.x.shape[0])
        early_stop = 0
        retrain = True
        while retrain:
            retrain = False
            for epoch in range(self.epoch):
                start_time = time.time()
                epoch_loss = 0
                if self.gan:
                    self.epoch_loss_g = 0
                for sampled_data in loader:
                    batch_size = sampled_data.batch_size
                    node_idx = sampled_data.n_id
                    if (epoch % 10 == 0) or (epoch == self.epoch - 1):
                        loss, score = self.forward_model(
                            sampled_data,
                            visualize=self.visualize,
                            fig_title=str(fig_title + "epoch_" + str(epoch) + ".png"),
                        )
                    else:
                        loss, score = self.forward_model(sampled_data)
                    epoch_loss += loss.item() * batch_size
                    if self.save_emb:
                        if type(self.emb) == tuple:
                            self.emb[0][node_idx[:batch_size]] = self.model.emb[0][
                                :batch_size
                            ].cpu()
                            self.emb[1][node_idx[:batch_size]] = self.model.emb[1][
                                :batch_size
                            ].cpu()
                        else:
                            self.emb[node_idx[:batch_size]] = self.model.emb[
                                :batch_size
                            ].cpu()
                    self.decision_score_[
                        node_idx[sampled_data.active_mask][:batch_size]
                    ] = score
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    print(f"Epoch:{epoch:02d}" f" (Loss={loss:.6f})")
                loss_value = epoch_loss / data.x[data.active_mask, :].shape[0]
                if self.gan:
                    loss_value = (
                        self.epoch_loss_g / data.x[data.active_mask, :].shape[0],
                        loss_value,
                    )
                logger(
                    epoch=epoch,
                    loss=loss_value,
                    score=self.decision_score_,
                    target=label,
                    time=time.time() - start_time,
                    verbose=self.verbose,
                    train=True,
                )
                early_stop = self.validate_model(
                    data,
                    visualize=self.visualize,
                    fig_title=str(fig_title + "epoch_" + str(epoch) + ".png"),
                )

                if early_stop == 1:
                    break
                elif early_stop == 2:
                    if (self.contamination + self.con_delta) < 0.5:
                        self.contamination += self.con_delta
                        retrain = True
                        print("Adjust to more contamination", self.contamination)
                    break
        self.decision_score_ = self.decision_score_[data.active_mask]
        self._process_decision_score()
        return self

    # 返回未阈值化的异常评分。
    def decision_function(self, data, label=None, batch_size=None):

        self.process_graph(data)
        if batch_size:
            self.batch_size = batch_size
        loader = NeighborLoader(data, self.num_neigh, batch_size=self.batch_size)

        self.model.eval()

        outlier_score = torch.zeros(data.x.shape[0])
        if self.save_emb:
            if type(self.hid_dim) is tuple:
                self.emb = (
                    torch.zeros(data.x.shape[0], self.hid_dim[0]),
                    torch.zeros(data.x.shape[0], self.hid_dim[1]),
                )
            else:
                self.emb = torch.zeros(data.x.shape[0], self.hid_dim)
        start_time = time.time()
        for sampled_data in loader:
            if self.visualize:
                loss, score = self.forward_model(
                    sampled_data,
                    train=False,
                    visualize=self.visualize,
                    label=label,
                    fig_title=self.fig_title,
                )
            else:
                loss, score = self.forward_model(sampled_data, train=False)
            batch_size = sampled_data.batch_size
            node_idx = sampled_data.n_id
            if self.save_emb:
                if type(self.hid_dim) is tuple:
                    self.emb[0][node_idx[:batch_size]] = self.model.emb[0][
                        :batch_size
                    ].cpu()
                    self.emb[1][node_idx[:batch_size]] = self.model.emb[1][
                        :batch_size
                    ].cpu()
                else:
                    self.emb[node_idx[:batch_size]] = self.model.emb[:batch_size].cpu()

            outlier_score[node_idx[sampled_data.active_mask][:batch_size]] = score

        logger(
            loss=loss.item() / data.x[data.active_mask, :].shape[0],
            score=outlier_score,
            target=label,
            time=time.time() - start_time,
            verbose=self.verbose,
            train=False,
        )
        outlier_score = outlier_score[data.active_mask]
        return outlier_score

    # 根据已拟合模型生成预测。
    def predict(
        self,
        data=None,
        label=None,
        batch_size=None,
        fig_title=None,
        return_pred=True,
        return_score=False,
        return_prob=False,
        prob_method="linear",
        return_conf=False,
        return_emb=False,
    ):
        """Prediction for testing data using the fitted detector.
        Return predicted labels by default.

        Parameters
        ----------
        data : torch_geometric.data.Data, optional
            The testing graph. If ``None``, the training data is used.
            Default: ``None``.
        label : torch.Tensor, optional
            The optional outlier ground truth labels used for testing.
            Default: ``None``.
        return_pred : bool, optional
            Whether to return the predicted binary labels. The labels
            are determined by the outlier contamination on the raw
            outlier scores. Default: ``True``.
        return_score : bool, optional
            Whether to return the raw outlier scores.
            Default: ``False``.
        return_prob : bool, optional
            Whether to return the outlier probabilities.
            Default: ``False``.
        prob_method : str, optional
            The method to convert the outlier scores to probabilities.
            Two approaches are possible:

            1. ``'linear'``: simply use min-max conversion to linearly
            transform the outlier scores into the range of
            [0,1]. The model must be fitted first.

            2. ``'unify'``: use unifying scores,
            see :cite:`kriegel2011interpreting`.

            Default: ``'linear'``.
        return_conf : boolean, optional
            Whether to return the model's confidence in making the same
            prediction under slightly different training sets.
            See :cite:`perini2020quantifying`. Default: ``False``.
        return_emb : bool, optional
            Whether to return the learned node representations.
            Default: ``False``.

        Returns
        -------
        pred : torch.Tensor
            The predicted binary outlier labels of shape :math:`N`.
            0 stands for inliers and 1 for outliers.
            Only available when ``return_label=True``.
        score : torch.Tensor
            The raw outlier scores of shape :math:`N`.
            Only available when ``return_score=True``.
        prob : torch.Tensor
            The outlier probabilities of shape :math:`N`.
            Only available when ``return_prob=True``.
        conf : torch.Tensor
            The prediction confidence of shape :math:`N`.
            Only available when ``return_conf=True``.
        """
        if return_emb:
            self.save_emb = True

        output = super(OCRAPT_DeepDetector, self).predict(
            data,
            label,
            batch_size,
            fig_title,
            return_pred,
            return_score,
            return_prob,
            prob_method,
            return_conf,
        )
        if return_emb:
            if type(output) == tuple:
                output += (self.emb,)
            else:
                output = (output, self.emb)

        return output

    # 初始化具体模型结构。
    @abstractmethod
    def init_model(self):
        """
        Initialize the neural network detector.

        Returns
        -------
        model : torch.nn.Module
            The initialized neural network detector.
        """

    # 执行模型并返回损失及评分。
    @abstractmethod
    def forward_model(
        self, data, train=True, visualize=False, label=None, fig_title=None
    ):
        """
        Forward pass of the neural network detector.

        Parameters
        ----------
        data : torch_geometric.data.Data
            The input graph.

        Returns
        -------
        loss : torch.Tensor
            The loss of the current batch.
        score : torch.Tensor
            The outlier scores of the current batch.
        early_stop : bool
        """

    # 在验证输入上计算模型目标。
    @abstractmethod
    def validate_model(self, data, visualize=False, fig_title=None):
        """
        get validation loss for the one class classifier detector.

        Parameters
        ----------
        data : torch_geometric.data.Data
            The input graph.
        Returns
        -------
        early_stop : bool
                    0 to continue training, 1 to stop training, 2 to stop training and retrain with more contamination rate,
                    3 to stop training and retrain with less contamination rate.
        """


# 参考 OCR-APT 固定版本：detector/ocrgcn.py；本地组织，保留原计算。


class OCRAPTModel(OCRAPT_DeepDetector):
    """
    cite: OCR-APT: Reconstructing APT Stories through Subgraph Anomaly Detection and LLMs

    OCRAPTModel is an anomaly detector that measures the
    distance of anomaly to the centroid, in a similar fashion to the
    support vector machine, but in the embedding space after feeding
    towards several layers of RGCN.

    Parameters
    ----------
    hid_dim :  int, optional
        Hidden dimension of model. Default: ``64``.
    num_relations: int
        Number of relations.
    num_layers : int, optional
        Total number of layers in model. Default: ``2``.
    dropout : float, optional
        Dropout rate. Default: ``0.``.
    weight_decay : float, optional
        Weight decay (L2 penalty). Default: ``0.``.
    act : callable activation function or None, optional
        Activation function if not None.
        Default: ``torch.nn.functional.relu``.
    backbone : torch.nn.Module
        The backbone of the deep detector implemented in PyG.
        Default: ``torch_geometric.nn.GCN``.
    contamination : float, optional
        The amount of contamination of the dataset in (0., 0.5], i.e.,
        the proportion of outliers in the dataset. Used when fitting to
        define the threshold on the decision function. Default: ``0.1``.
    lr : float, optional
        Learning rate. Default: ``0.004``.
    epoch : int, optional
        Maximum number of training epoch. Default: ``100``.
    gpu : int
        GPU Index, -1 for using CPU. Default: ``-1``.
    batch_size : int, optional
        Minibatch size, 0 for full batch training. Default: ``0``.
    num_neigh : int, optional
        Number of neighbors in sampling, -1 for all neighbors.
        Default: ``-1``.
    beta : float, optional
        The weight between the reconstruction loss and radius.
        Default: ``0.5``.
    warmup : int, optional
        The number of epochs for warm-up training. Default: ``2``.
    eps : float, optional
        The slack variable. Default: ``0.001``.
    verbose : int, optional
        Verbosity mode. Range in [0, 3]. Larger value for printing out
        more log information. Default: ``0``.
    save_emb : bool, optional
        Whether to save the embedding. Default: ``False``.
    compile_model : bool, optional
        Whether to compile the model with ``torch_geometric.compile``.
        Default: ``False``.
    **kwargs
        Other parameters for the backbone model.

    Attributes
    ----------
    decision_score_ : torch.Tensor
        The outlier scores of the training data. Outliers tend to have
        higher scores. This value is available once the detector is
        fitted.
    threshold_ : float
        The threshold is based on ``contamination``. It is the
        :math:`N`*``contamination`` most abnormal samples in
        ``decision_score_``. The threshold is calculated for generating
        binary outlier labels.
    label_ : torch.Tensor
        The binary labels of the training data. 0 stands for inliers
        and 1 for outliers. It is generated by applying
        ``threshold_`` on ``decision_score_``.
    emb : torch.Tensor or tuple of torch.Tensor or None
        The learned node hidden embeddings of shape
        :math:`N \\times` ``hid_dim``. Only available when ``save_emb``
        is ``True``. When the detector has not been fitted, ``emb`` is
        ``None``. When the detector has multiple embeddings,
        ``emb`` is a tuple of torch.Tensor.
    """

    # 初始化实例的参数、依赖和状态。
    def __init__(
        self,
        num_relations=48,
        hid_dim=64,
        num_layers=2,
        dropout=0.0,
        weight_decay=0.0,
        act=torch.nn.functional.relu,
        backbone=RGCNConv,
        contamination=0.1,
        lr=4e-3,
        epoch=100,
        gpu=-1,
        batch_size=0,
        num_neigh=-1,
        beta=0.5,
        warmup=2,
        eps=0.001,
        verbose=0,
        save_emb=False,
        compile_model=False,
        visualize=False,
        **kwargs,
    ):
        super(OCRAPTModel, self).__init__(
            hid_dim=hid_dim,
            num_relations=num_relations,
            num_layers=num_layers,
            dropout=dropout,
            weight_decay=weight_decay,
            act=act,
            backbone=backbone,
            contamination=contamination,
            lr=lr,
            epoch=epoch,
            gpu=gpu,
            batch_size=batch_size,
            num_neigh=num_neigh,
            verbose=verbose,
            save_emb=save_emb,
            compile_model=compile_model,
            visualize=visualize,
            **kwargs,
        )

        self.beta = beta
        self.warmup = warmup
        self.eps = eps
        self.num_relations = num_relations
        self.visualize = visualize

    # 准备模型需要的图输入字段。
    def process_graph(self, data):
        pass

    # 初始化具体模型结构。
    def init_model(self, **kwargs):
        if self.save_emb:
            self.emb = torch.zeros(self.num_nodes, self.hid_dim)

        return OCRGCNBase(
            in_dim=self.in_dim,
            hid_dim=self.hid_dim,
            num_relations=self.num_relations,
            num_layers=self.num_layers,
            dropout=self.dropout,
            act=self.act,
            beta=self.beta,
            warmup=self.warmup,
            eps=self.eps,
            backbone=self.backbone,
            **kwargs,
        ).to(self.device)

    # 在验证输入上计算模型目标。
    def validate_model(self, data, visualize=False, fig_title=None):
        # validate at the end of each epoch, not after each batch
        early_stop = 0
        x = data.x.to(self.device)
        edge_index = data.edge_index.to(self.device)
        edge_type = data.edge_attr.to(self.device)

        emb = self.model(x, edge_index, edge_type)
        loss, score = self.model.loss_func(emb[data.active_mask, :], train=False)

        current_threshold = np.percentile(
            score.detach().cpu(), 100 * (1 - self.contamination)
        )
        if visualize:
            fig_title = fig_title.replace("epoch_", "validation_epoch_")
        early_stop = self.model.loss_func_val(
            emb[data.val_mask, :],
            label=data.y[data.val_mask],
            threshold=current_threshold,
            visualize=visualize,
            fig_title=fig_title,
        )
        del emb, edge_type, edge_index, x, loss, score
        return early_stop

    # 执行模型并返回损失及评分。
    def forward_model(
        self, data, train=True, visualize=False, label=None, fig_title=None
    ):
        batch_size = data.batch_size
        x = data.x.to(self.device)
        edge_index = data.edge_index.to(self.device)
        edge_type = data.edge_attr.to(self.device)

        emb = self.model(x, edge_index, edge_type)
        loss, score = self.model.loss_func(
            emb[data.active_mask, :][:batch_size],
            train=train,
            visualize=visualize,
            label=label,
            fig_title=fig_title,
        )
        del emb, edge_type, edge_index, x
        return loss, score.detach().cpu()


# PIDSMaker NODLINK 的 VAE 结构；由调用方指定设备，保留随机隐变量计算。


# ── NODLINK 编码器、解码器与模型 ──
class NODLINKEncoder(nn.Module):
    # 初始化实例的参数、依赖和状态。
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


# 以潜变量重构节点特征。
class NODLINKDecoder(nn.Module):
    # 初始化实例的参数、依赖和状态。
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

    # 初始化实例的参数、依赖和状态。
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


# 来源：pidsmaker/encoders/__init__.py（编码器选择逻辑）。
