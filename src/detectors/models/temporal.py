"""Velox 与 ORTHRUS 共用的时序模型及预测目标。"""

# 模块关系：共享网络层、时序记忆、编码／解码和目标工厂；保留原生数学计算，Agent 工具只读取适配后的分数。

# 上游来源、固定版本与实现范围见 THIRD_PARTY_NOTICES.md。
# 授权及修改说明见 THIRD_PARTY_NOTICES.md 与 licenses/。


from __future__ import annotations

from typing import Callable, Dict, Tuple
import copy

from torch import Tensor
from torch.nn import GRUCell, Linear
from torch_geometric.nn import TransformerConv
from torch_geometric.nn.inits import zeros
from torch_geometric.utils import scatter
from torch_geometric.utils._scatter import scatter_argmax
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import decoder_matches_objective
from preprocessing.datasets import get_node_map, get_num_edge_type, get_rel2id
from preprocessing.graph_data import GraphReindexer
from runtime_metrics import log


# 用途：由 one-hot 标签计算类别均衡权重，缺失类别权重保持零。
# 输入：labels：训练或评价的目标标签；调查运行时不能引入真实攻击标签。
#       num_classes：目标类别数或事件关系类型数。
# 返回：class_weights。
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


# 类型职责：按结构配置生成 MLP，并公开一致的输入／输出维度。
class CustomMLPBase(nn.Module):
    # 用途：初始化 CustomMLPBase 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：in_dim：网络输入、输出或潜变量维度。
    #       out_dim：网络输入、输出或潜变量维度。
    #       architecture：网络层结构描述。
    #       dropout：训练时随机失活概率。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, in_dim, out_dim, architecture, dropout):
        super().__init__()
        self.mlp = build_mlp_from_string(architecture, in_dim, out_dim, dropout)

    # 用途：返回网络输入维度。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self.mlp.in_dim。
    @property
    def in_dim(self):
        return self.mlp.in_dim

    # 用途：返回网络输出维度。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self.mlp.out_dim。
    @property
    def out_dim(self):
        return self.mlp.out_dim


# 类型职责：包装已经构造的 MLP，统一转发前向参数和结果。
class CustomModel(nn.Module):
    # 用途：初始化 CustomModel 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：in_dim：网络输入、输出或潜变量维度。
    #       out_dim：网络输入、输出或潜变量维度。
    #       mlp：已构造的多层感知机。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, in_dim, out_dim, mlp):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.mlp = mlp

    # 用途：执行该计算层的前向变换。
    # 输入：args：当前函数或工具操作的入参集合。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：self.mlp(*args, **kwargs)。
    def forward(self, *args, **kwargs):
        return self.mlp(*args, **kwargs)


# 用途：解析层结构字符串，构造输入／输出维度一致的多层感知机。
# 输入：arch_str：网络层结构描述。
#       in_dim：网络输入、输出或潜变量维度。
#       out_dim：网络输入、输出或潜变量维度。
#       dropout：训练时随机失活概率。
# 返回：model。
def build_mlp_from_string(arch_str, in_dim, out_dim, dropout):
    # 用途：解析单组线性层、激活和随机失活定义。
    # 输入：layer_str：网络层结构描述。
    #       in_dim：网络输入、输出或潜变量维度。
    # 返回：(layers, in_dim)。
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


# 类型职责：将图节点或边输入通过线性／MLP 结构映射为编码向量。
class LinearEncoder(nn.Module):
    # 用途：初始化 LinearEncoder 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：in_dim：网络输入、输出或潜变量维度。
    #       out_dim：网络输入、输出或潜变量维度。
    #       dropout：训练时随机失活概率；默认 0.0。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, in_dim, out_dim, dropout=0.0):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    # 用途：执行该计算层的前向变换。
    # 输入：x：当前层的特征、潜变量或隐藏状态张量；维度由该层合同决定。
    #       args：当前函数或工具操作的入参集合。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：字典（h）。
    def forward(self, x, *args, **kwargs):
        # Handle both tuples and lists (PyG batching may convert tuples to lists)
        if isinstance(x, (tuple, list)):
            h = self.dropout(self.lin1(x[0])), self.dropout(self.lin1(x[1]))
        else:
            h = self.dropout(self.lin1(x))
        return {"h": h}


# 类型职责：拼接源端与目标端表示并执行边级 MLP，供边关系预测。
class CustomEdgeMLP(CustomMLPBase):
    # 用途：初始化 CustomEdgeMLP 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：in_dim：网络输入、输出或潜变量维度。
    #       out_dim：网络输入、输出或潜变量维度。
    #       architecture：网络层结构描述。
    #       dropout：训练时随机失活概率。
    #       src_dst_projection_coef：源端与目标端投影维度比例。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, in_dim, out_dim, architecture, dropout, src_dst_projection_coef):
        super().__init__(
            in_dim * 2 * src_dst_projection_coef, out_dim, architecture, dropout
        )

        self.lin_src = nn.Linear(in_dim, in_dim * src_dst_projection_coef)
        self.lin_dst = nn.Linear(in_dim, in_dim * src_dst_projection_coef)

    # 用途：执行该计算层的前向变换。
    # 输入：h_src：源端与目标端节点隐藏向量。
    #       h_dst：源端与目标端节点隐藏向量。
    # 返回：h。
    def forward(self, h_src, h_dst):
        h = torch.cat([self.lin_src(h_src), self.lin_dst(h_dst)], dim=-1)
        h = self.mlp(h)
        return h


# 用途：计算当前预测目标的交叉熵损失。
# 输入：x：当前层的特征、潜变量或隐藏状态张量；维度由该层合同决定。
#       y：训练或评价的目标标签；调查运行时不能引入真实攻击标签。
#       inference：是否以推理模式执行当前前向过程；默认 False。
#       weight：损失权重或模型参数；默认 None。
#       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
# 返回：F.cross_entropy(x, y, reduction=reduction, weight=weight)。
def cross_entropy(x, y, inference=False, weight=None, **kwargs):
    reduction = "none" if inference else "mean"
    return F.cross_entropy(x, y, reduction=reduction, weight=weight)


# 类型职责：把解码器输出与边关系标签比较，计算指定分类损失。
class EdgeTypePrediction(nn.Module):
    # 用途：初始化 EdgeTypePrediction 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：decoder：解码器和预测目标标识。
    #       loss_fn：已选择的损失计算函数。
    #       balanced_loss：是否按类别平衡权重计算损失。
    #       edge_type_dim：关系类型编码或边特征维度。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, decoder, loss_fn, balanced_loss, edge_type_dim):
        super(EdgeTypePrediction, self).__init__()
        self.decoder = decoder
        self.loss_fn = loss_fn
        self.balanced_loss = balanced_loss
        self.edge_type_dim = edge_type_dim

    # 用途：执行该计算层的前向变换。
    # 输入：h_src：源端与目标端节点隐藏向量。
    #       h_dst：源端与目标端节点隐藏向量。
    #       edge_type：边关系类型索引或 one-hot 编码。
    #       inference：是否以推理模式执行当前前向过程。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：字典（loss）。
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


# 类型职责：管理验证阶段的计算和损失输出，复用训练目标定义。
class ValidationWrapper(nn.Module):
    """
    Binded to a an objective object to store the scores seen in the validation set.
    """

    # 用途：初始化 ValidationWrapper 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：objective：解码器和预测目标标识。
    #       graph_reindexer：局部节点重编号器。
    #       is_edge_type_prediction：当前目标是否预测边关系类型。
    #       use_few_shot：是否启用原生少样本解码分支。
    # 返回：None；依赖引用与初始状态保存在实例上。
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

    # 用途：计算验证阶段的评分。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回类型：float：score。
    # 状态：更新实例字段 losses, ys。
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

    # 用途：执行该计算层的前向变换。
    # 输入：edge_type：边关系类型索引或 one-hot 编码。
    #       y_edge：边关系的监督目标。
    #       validation：验证数据或验证配置，不可用测试数据替代。
    #       inference：是否以推理模式执行当前前向过程。
    #       args：当前函数或工具操作的入参集合。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：results。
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


TGNMessageStoreType = Dict[int, Tuple[Tensor, Tensor, Tensor, Tensor]]


# 类型职责：按节点缓存时序消息与隐藏状态，按原生训练／推理更新顺序维护记忆。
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

    # 用途：初始化 TGNMemory 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：num_nodes：max 节点索引容量或图中节点数，由当前函数合同决定。
    #       raw_msg_dim：原始消息或聚合消息向量维度。
    #       memory_dim：时序记忆或时间编码维度。
    #       time_dim：时序记忆或时间编码维度。
    #       message_module：生成时序消息的模块。
    #       aggregator_module：聚合时序消息的模块。
    #       device：计算设备或是否强制使用 CPU。
    # 返回：None；依赖引用与初始状态保存在实例上。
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

    # 用途：重新初始化可学习参数。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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

    # 用途：清除当前模型运行状态。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def reset_state(self):
        """Resets the memory to its initial state."""
        zeros(self.memory)
        zeros(self.last_update)
        self._reset_message_store()

    # 用途：分离历史状态的自动求导图。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def detach(self):
        """Detaches the memory from gradient computation."""
        self.memory.detach_()

    # 用途：执行该计算层的前向变换。
    # 输入：n_id：当前计算涉及的节点内部索引。
    # 返回类型：Tuple[Tensor, Tensor]：(memory, last_update)。
    def forward(self, n_id: Tensor) -> Tuple[Tensor, Tensor]:
        """Returns, for all nodes :obj:`n_id`, their current memory and their
        last updated timestamp.
        """
        if self.training:
            memory, last_update = self._get_updated_memory(n_id)
        else:
            memory, last_update = self.memory[n_id], self.last_update[n_id]

        return memory, last_update

    # 用途：将当前事件写入后续推理状态。
    # 输入：src：源端与目标端节点内部索引。
    #       dst：源端与目标端节点内部索引。
    #       t：时序模型的事件时间张量。
    #       raw_msg：边特征或时序消息张量。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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

    # 用途：清空待处理消息缓冲。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 msg_s_store, msg_d_store。
    def _reset_message_store(self):
        i = self.memory.new_empty((0,), device=self.device, dtype=torch.long)
        msg = self.memory.new_empty((0, self.raw_msg_dim), device=self.device)
        # Message store format: (src, dst, t, msg)
        self.msg_s_store = {j: (i, i, i, msg) for j in range(self.num_nodes)}
        self.msg_d_store = {j: (i, i, i, msg) for j in range(self.num_nodes)}

    # 用途：聚合待处理消息并更新节点记忆。
    # 输入：n_id：当前计算涉及的节点内部索引。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def _update_memory(self, n_id: Tensor):
        memory, last_update = self._get_updated_memory(n_id)
        self.memory[n_id] = memory
        self.last_update[n_id] = last_update

    # 用途：计算待提交的新记忆与更新时间。
    # 输入：n_id：当前计算涉及的节点内部索引。
    # 返回类型：Tuple[Tensor, Tensor]：(memory, last_update)。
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

    # 用途：保存当前事件消息供后续聚合。
    # 输入：src：源端与目标端节点内部索引。
    #       dst：源端与目标端节点内部索引。
    #       t：时序模型的事件时间张量。
    #       raw_msg：边特征或时序消息张量。
    #       msg_store：按节点保存的待处理时序消息缓存。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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

    # 用途：根据端点状态和时间构造消息。
    # 输入：n_id：当前计算涉及的节点内部索引。
    #       msg_store：按节点保存的待处理时序消息缓存。
    #       msg_module：生成时序消息的模块。
    # 返回：(msg, t, src, dst)。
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

    # 用途：切换模型训练状态并处理关联缓冲。
    # 输入：mode：当前模块的训练／推理或处理模式；默认 True。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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


# 类型职责：仅维护节点最后更新时间及时间消息，不储存完整 TGN 隐状态。
class TimeEncodingMemory(torch.nn.Module):
    """Custom lightweight class to only memorize past timestamps."""

    # 用途：初始化 TimeEncodingMemory 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：num_nodes：max 节点索引容量或图中节点数，由当前函数合同决定。
    #       time_dim：时序记忆或时间编码维度。
    #       device：计算设备或是否强制使用 CPU。
    # 返回：None；依赖引用与初始状态保存在实例上。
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

    # 用途：重新初始化可学习参数。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def reset_parameters(self):
        r"""Resets all learnable parameters of the module."""
        self.time_enc.reset_parameters()
        self.reset_state()

    # 用途：清除当前模型运行状态。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def reset_state(self):
        """Resets the memory to its initial state."""
        zeros(self.last_update)
        self._reset_message_store()

    # 用途：将当前事件写入后续推理状态。
    # 输入：src：源端与目标端节点内部索引。
    #       dst：源端与目标端节点内部索引。
    #       t：时序模型的事件时间张量。
    #       raw_msg：边特征或时序消息张量。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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

    # 用途：清空待处理消息缓冲。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 msg_s_store, msg_d_store。
    def _reset_message_store(self):
        i = torch.empty((0,), device=self.device, dtype=torch.long)
        # Message store format: (src, dst, t)
        self.msg_s_store = {j: (i, i, i) for j in range(self.num_nodes)}
        self.msg_d_store = {j: (i, i, i) for j in range(self.num_nodes)}

    # 用途：聚合待处理消息并更新节点记忆。
    # 输入：n_id：当前计算涉及的节点内部索引。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def _update_memory(self, n_id: Tensor):
        last_update = self.get_last_update(n_id)
        self.last_update[n_id] = last_update

    # 用途：计算节点最近事件时间。
    # 输入：n_id：当前计算涉及的节点内部索引。
    #       msg_store：按节点保存的待处理时序消息缓存。
    # 返回：(t, src, dst)。
    def _compute_last_update(self, n_id: Tensor, msg_store: TGNMessageStoreType):
        data = [msg_store[i] for i in n_id.tolist()]
        src, dst, t = list(zip(*data))
        src = torch.cat(src, dim=0)
        dst = torch.cat(dst, dim=0)
        t = torch.cat(t, dim=0)

        return t, src, dst

    # 用途：读取节点最近更新时间。
    # 输入：n_id：当前计算涉及的节点内部索引。
    # 返回类型：Tensor：last_update。
    def get_last_update(self, n_id: Tensor) -> Tensor:
        self._assoc[n_id] = torch.arange(n_id.size(0), device=n_id.device)

        t_s, src_s, dst_s = self._compute_last_update(n_id, self.msg_s_store)
        t_d, src_d, dst_d = self._compute_last_update(n_id, self.msg_d_store)

        idx = torch.cat([src_s, src_d], dim=0)
        t = torch.cat([t_s, t_d], dim=0)
        dim_size = self.last_update.size(0)

        last_update = scatter(t, idx, 0, dim_size, reduce="max")[n_id]
        return last_update

    # 用途：保存当前事件消息供后续聚合。
    # 输入：src：源端与目标端节点内部索引。
    #       dst：源端与目标端节点内部索引。
    #       t：时序模型的事件时间张量。
    #       raw_msg：边特征或时序消息张量；本实现不读取此参数，保留统一回调／协议签名。
    #       msg_store：按节点保存的待处理时序消息缓存。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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

    # 用途：切换模型训练状态并处理关联缓冲。
    # 输入：mode：当前模块的训练／推理或处理模式；默认 True。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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


# 类型职责：拼接源端、目标端、原始消息和时间编码，形成时序消息向量。
class IdentityMessage(torch.nn.Module):
    # 用途：初始化 IdentityMessage 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：raw_msg_dim：原始消息或聚合消息向量维度。
    #       memory_dim：时序记忆或时间编码维度。
    #       time_dim：时序记忆或时间编码维度。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, raw_msg_dim: int, memory_dim: int, time_dim: int):
        super().__init__()
        self.out_channels = raw_msg_dim + 2 * memory_dim + time_dim

    # 用途：执行该计算层的前向变换。
    # 输入：z_src：源端和目标端节点编码向量。
    #       z_dst：源端和目标端节点编码向量。
    #       raw_msg：边特征或时序消息张量。
    #       t_enc：已经编码的时间特征。
    # 返回：torch.cat([z_src, z_dst, raw_msg, t_enc], dim=-1)。
    def forward(self, z_src: Tensor, z_dst: Tensor, raw_msg: Tensor, t_enc: Tensor):
        return torch.cat([z_src, z_dst, raw_msg, t_enc], dim=-1)


# 类型职责：按事件时间为每个节点选择最近一条消息。
class LastAggregator(torch.nn.Module):
    # 用途：执行该计算层的前向变换。
    # 输入：msg：边特征或时序消息张量。
    #       index：当前对象中的位置或索引集合。
    #       t：时序模型的事件时间张量。
    #       dim_size：聚合输出的节点维度大小。
    # 返回：out。
    def forward(self, msg: Tensor, index: Tensor, t: Tensor, dim_size: int):
        argmax = scatter_argmax(t, index, dim=0, dim_size=dim_size)
        out = msg.new_zeros((dim_size, msg.size(-1)))
        mask = argmax < msg.size(0)  # Filter items with at least one entry.
        out[mask] = msg[argmax[mask]]
        return out


# 类型职责：按节点对输入消息求均值。
class MeanAggregator(torch.nn.Module):
    # 用途：执行该计算层的前向变换。
    # 输入：msg：边特征或时序消息张量。
    #       index：当前对象中的位置或索引集合。
    #       t：时序模型的事件时间张量；本实现不读取此参数，保留统一回调／协议签名。
    #       dim_size：聚合输出的节点维度大小。
    # 返回：scatter(msg, index, dim=0, dim_size=dim_size, reduce='mean')。
    def forward(self, msg: Tensor, index: Tensor, t: Tensor, dim_size: int):
        return scatter(msg, index, dim=0, dim_size=dim_size, reduce="mean")


# 类型职责：用线性映射和余弦变换编码时间差。
class TimeEncoder(torch.nn.Module):
    # 用途：初始化 TimeEncoder 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：out_channels：图网络输入、输出或隐藏通道数。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, out_channels: int):
        super().__init__()
        self.out_channels = out_channels
        self.lin = Linear(1, out_channels)

    # 用途：重新初始化可学习参数。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def reset_parameters(self):
        self.lin.reset_parameters()

    # 用途：执行该计算层的前向变换。
    # 输入：t：时序模型的事件时间张量。
    # 返回类型：Tensor：self.lin(t.view(-1, 1)).cos()。
    def forward(self, t: Tensor) -> Tensor:
        return self.lin(t.view(-1, 1)).cos()


# 类型职责：用图注意力及边／时间特征计算当前邻居图上的节点表示。
class GraphAttentionEmbedding(nn.Module):
    # 用途：初始化 GraphAttentionEmbedding 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：in_dim：网络输入、输出或潜变量维度。
    #       hid_dim：图网络输入、输出或隐藏通道数。
    #       out_dim：网络输入、输出或潜变量维度。
    #       edge_dim：关系类型编码或边特征维度。
    #       dropout：训练时随机失活概率。
    #       activation：激活层标识或实例。
    #       num_heads：注意力头数量。
    #       concat：多头输出是否拼接。
    #       num_layers：神经网络层数。
    #       flow：图消息传播方向；默认 'source_to_target'。
    # 返回：None；依赖引用与初始状态保存在实例上。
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

    # 用途：执行该计算层的前向变换。
    # 输入：x：当前层的特征、潜变量或隐藏状态张量；维度由该层合同决定。
    #       edge_index：形状为 2×E 的边端点索引。
    #       edge_feats：当前批次边特征张量；默认 None。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：字典（h）。
    def forward(self, x, edge_index, edge_feats=None, **kwargs):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index, edge_feats)
            x = self.activation(x)
            x = self.dropout(x)

        x = self.convs[-1](x, edge_index, edge_feats)
        return {"h": x}


# 类型职责：用 GRUCell 更新节点隐藏状态，并按节点保存跨批次状态。
class GRU(nn.Module):
    # 用途：初始化 GRU 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：x_dim：输入特征和隐藏状态维度。
    #       h_dim：输入特征和隐藏状态维度。
    #       device：计算设备或是否强制使用 CPU。
    #       hidden_units：网络隐藏层宽度；默认 1。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, x_dim, h_dim, device, hidden_units=1):
        super(GRU, self).__init__()
        self.rnn = nn.GRU(x_dim, h_dim, num_layers=hidden_units)
        self.hidden_units = hidden_units

        self.h_dim = h_dim
        self.device = device
        self.reset_state()

    # 用途：清除当前模型运行状态。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 hidden。
    def reset_state(self):
        self.hidden = self._init_hidden()

    # 用途：分离历史隐藏状态的自动求导图。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 hidden。
    def detach_state(self):
        self.hidden = self.hidden.detach()

    # 用途：初始化循环层隐藏状态。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：torch.zeros(self.hidden_units, self.h_dim,
    # requires_grad=True).to(self.device)。
    def _init_hidden(self):
        return torch.zeros(self.hidden_units, self.h_dim, requires_grad=True).to(
            self.device
        )

    # 用途：执行该计算层的前向变换。
    # 输入：xs：输入特征序列或分组特征。
    #       h0：当前层的特征、潜变量或隐藏状态张量；维度由该层合同决定；默认 None；本实现不读取此参数，保留统一回调／协议签名。
    #       include_h：输出中是否包含隐藏表示；默认 False。
    # 返回：xs；或 (xs, self.hidden)。
    # 状态：更新实例字段 hidden。
    def forward(self, xs, h0=None, include_h=False):
        xs, self.hidden = self.rnn(xs, self.hidden)

        if not include_h:
            return xs
        return xs, self.hidden


# 类型职责：组合节点记忆、时间编码和邻居图表示，生成时序边端点嵌入。
class TGNEncoder(nn.Module):
    # Code adapted from https://github.com/pyg-team/pytorch_geometric/blob/master/examples/tgn.py
    # 用途：初始化 TGNEncoder 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：encoder：节点／图编码器或时间编码器。
    #       memory：调查记忆控制器或其受限视图。
    #       time_encoder：节点／图编码器或时间编码器。
    #       in_dim：网络输入、输出或潜变量维度。
    #       memory_dim：时序记忆或时间编码维度。
    #       use_node_feats_in_gnn：图编码时是否加入节点属性特征。
    #       edge_features：边特征或时序消息张量。
    #       device：计算设备或是否强制使用 CPU。
    #       use_memory：时序检测模型是否使用节点记忆；不同于 Agent 调查记忆消融。
    #       use_time_enc：是否加入时间编码或时间顺序编码。
    #       edge_dim：关系类型编码或边特征维度。
    #       use_time_order_encoding：是否加入时间编码或时间顺序编码。
    #       project_src_dst：是否分别投影源端与目标端表示。
    #       node_map：公开节点类型或事件关系的编号映射。
    #       edge_map：公开节点类型或事件关系的编号映射。
    # 返回：None；依赖引用与初始状态保存在实例上。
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

    # 用途：执行该计算层的前向变换。
    # 输入：batch：原生模型计算批次；与工具返回页大小分开。
    #       inference：是否以推理模式执行当前前向过程；默认 False。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：字典（h, h_src, h_dst）。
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

    # 用途：清除当前模型运行状态。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def reset_state(self):
        if self.use_memory or self.use_time_enc:  # if memory is used
            self.memory.reset_state()  # Flushes memory.

    # 用途：迁移参数及运行状态到指定设备。
    # 输入：device：计算设备或是否强制使用 CPU。
    # 返回：self。
    # 状态：更新实例字段 device。
    def to_device(self, device):
        self.device = device
        if hasattr(self, "gru"):
            self.gru.device = device
        return self


# 类型职责：连接编码器、解码器与训练目标，提供状态重置和推理接口。
class EdgePredictionModel(nn.Module):
    """Main PIDS model combining graph encoder with training objectives.

    Attributes:
        encoder: Neural network encoder (SAGE, GAT, TGN, etc.)
        objectives: List of training objectives (reconstruction, prediction, etc.)
        objective_few_shot: Few-shot detection objective (optional)
        device: PyTorch device (cuda/cpu)
        few_shot_mode: Whether currently in few-shot fine-tuning mode
    """

    # 用途：初始化 EdgePredictionModel 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：encoder：节点／图编码器或时间编码器。
    #       objectives：模型优化目标集合或少样本目标。
    #       objective_few_shot：模型优化目标集合或少样本目标。
    #       device：计算设备或是否强制使用 CPU。
    #       is_running_mc_dropout：是否执行 Monte Carlo dropout 推理。
    #       use_few_shot：是否启用原生少样本解码分支。
    #       freeze_encoder：是否冻结编码器权重。
    # 返回：None；依赖引用与初始状态保存在实例上。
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

    # 用途：生成当前输入的编码表示。
    # 输入：batch：原生模型计算批次；与工具返回页大小分开。
    #       inference：是否以推理模式执行当前前向过程；默认 False。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：(h, h_src, h_dst)。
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

    # 用途：构造节点编码输入与输出。
    # 输入：batch：原生模型计算批次；与工具返回页大小分开。
    #       inference：是否以推理模式执行当前前向过程。
    # 返回：(h, h_src, h_dst, mask_nodes)。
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

    # 用途：执行该计算层的前向变换。
    # 输入：batch：原生模型计算批次；与工具返回页大小分开。
    #       inference：是否以推理模式执行当前前向过程；默认 False。
    #       validation：验证数据或验证配置，不可用测试数据替代；默认 False。
    # 返回：results。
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

    # 用途：取得验证集平均精确率。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：np.mean([d.get_val_score() for d in self.objectives])。
    def get_val_ap(self):
        """Get average validation score across all objectives.

        Returns:
            float: Mean validation score (average precision)
        """
        return np.mean([d.get_val_score() for d in self.objectives])

    # 用途：迁移参数及运行状态到指定设备。
    # 输入：device：计算设备或是否强制使用 CPU。
    # 返回：self；或 self.to(device)。
    # 状态：更新实例字段 device。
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

    # 用途：切换至模型评价模式。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def eval(self):
        """Set model to evaluation mode.

        Overrides default eval() to keep dropout active for MC Dropout uncertainty.
        """
        super().eval()

        if self.is_running_mc_dropout:
            raise ValueError("MC dropout is outside the frozen core profile")

    # 用途：收集目标节点隐藏表示。
    # 输入：batch：原生模型计算批次；与工具返回页大小分开。
    #       res：原生前向计算的中间结果。
    # 返回：(h, h_src, h_dst)。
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

    # 用途：为微调阶段调整模型状态。
    # 输入：do：原生流程的操作／输出选择。
    # 返回：None。
    # 状态：更新实例字段 objectives, ssl_objective, few_shot_mode。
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

    # 用途：清除当前模型运行状态。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def reset_state(self):
        """Reset encoder state (e.g., TGN memory) between evaluation windows."""
        if hasattr(self.encoder, "reset_state"):
            self.encoder.reset_state()


# 类型职责：Velox：仅接受线性编码器，边类型预测及损失沿用共同实现。
class VeloxModel(EdgePredictionModel):
    """Velox：仅接受线性编码器，边类型预测及损失沿用共同实现。"""

    # 用途：初始化 VeloxModel 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：encoder：节点／图编码器或时间编码器。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, encoder, **kwargs):
        if not isinstance(encoder, LinearEncoder):
            raise ValueError("Velox requires LinearEncoder")
        super().__init__(encoder=encoder, **kwargs)


# 类型职责：ORTHRUS：TGN包装的图注意力编码；是否启用记忆由冻结配置决定。
class ORTHRUSModel(EdgePredictionModel):
    """ORTHRUS：TGN包装的图注意力编码；是否启用记忆由冻结配置决定。"""

    # 用途：初始化 ORTHRUSModel 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：encoder：节点／图编码器或时间编码器。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, encoder, **kwargs):
        if not isinstance(encoder, TGNEncoder):
            raise ValueError("ORTHRUS requires TGNEncoder")
        super().__init__(encoder=encoder, **kwargs)


# 用途：按配置组装编码器、解码器和目标函数，并设置计算设备。
# 输入：data_sample：用于推导输入维度的实际图样本。
#       device：计算设备或是否强制使用 CPU。
#       cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       max_node_num：max 节点索引容量或图中节点数，由当前函数合同决定。
# 返回：model。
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


# 输入：encoder：节点／图编码器或时间编码器。
#       objectives：模型优化目标集合或少样本目标。
#       objective_few_shot：模型优化目标集合或少样本目标。
#       cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       device：计算设备或是否强制使用 CPU。
# 返回：model_type(encoder=encoder, objectives=objectives,
# objective_few_shot=objective_few_shot, device=device,
# is_running_mc_dropout=cfg._is_running_mc_d…。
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


# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       msg_dim：原始消息或聚合消息向量维度。
#       in_dim：网络输入、输出或潜变量维度。
#       device：计算设备或是否强制使用 CPU。
#       max_node_num：max 节点索引容量或图中节点数，由当前函数合同决定。
#       graph_reindexer：局部节点重编号器；本实现不读取此参数，保留统一回调／协议签名。
# 返回：encoder。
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


# 用途：按配置选择解码器并核对与目标函数的兼容性。
# 输入：method：当前检测器或算法实现标识。
#       objective：解码器和预测目标标识。
#       cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       in_dim：网络输入、输出或潜变量维度。
#       out_dim：网络输入、输出或潜变量维度。
#       device：计算设备或是否强制使用 CPU；本实现不读取此参数，保留统一回调／协议签名。
#       objective_cfg：训练目标配置；默认 None。
# 返回：CustomEdgeMLP(in_dim=in_dim, out_dim=out_dim,
# architecture=decoder_cfg.architecture_str, dropout=cfg.training.encoder.dropout,
# src_dst_projection_c…；或 lambda x: x。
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


# 用途：按配置选择损失目标及其所需的类别和维度。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       in_dim：网络输入、输出或潜变量维度；本实现不读取此参数，保留统一回调／协议签名。
#       graph_reindexer：局部节点重编号器。
#       device：计算设备或是否强制使用 CPU。
#       objective_cfg：训练目标配置；默认 None。
# 返回：objectives。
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


# 用途：按配置构造少样本解码模块，保留原生模型接口。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       graph_reindexer：局部节点重编号器；本实现不读取此参数，保留统一回调／协议签名。
#       device：计算设备或是否强制使用 CPU；本实现不读取此参数，保留统一回调／协议签名。
#       objective_cfg：训练目标配置；默认 None；本实现不读取此参数，保留统一回调／协议签名。
# 返回：None。
def few_shot_decoder_factory(cfg, graph_reindexer, device, objective_cfg=None):
    if cfg.training.decoder.use_few_shot:
        raise ValueError("few-shot is excluded")
    return None


# 用途：根据配置建立分类损失函数及权重。
# 输入：loss：本次模型计算的损失值。
# 返回：cross_entropy。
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


# 用途：把激活函数标识映射为对应 Torch 层。
# 输入：activation：激活层标识或实例。
# 返回：nn.Sigmoid()；或 nn.ReLU()；或 nn.Tanh()；或 其他分支见函数内 return。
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


# 用途：按配置选择优化器并绑定待训练参数。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       parameters：当前组件的参数映射。
# 返回：torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)。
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


# 用途：从一个实际输入图推导模型所需特征维度。
# 输入：data：当前模型或预处理阶段使用的图／特征对象。
# 返回：(msg_dim, edge_dim, in_dim)。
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


# 用途：从输入配置和图特征确定边编码维度。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       msg_dim：原始消息或聚合消息向量维度。
# 返回：edge_dim。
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
