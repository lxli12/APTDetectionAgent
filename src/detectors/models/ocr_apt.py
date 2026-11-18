"""OCR-APT 模型及上游关系卷积、拟合与评价辅助。"""

# 模块关系：原生评价辅助与关系卷积 → OCR 单类型拟合／推理 → 多类型冻结模型封装；保留第三方来源和既有算法语义。

# 上游来源、固定版本与实现范围见 THIRD_PARTY_NOTICES.md。
# 授权及修改说明见 THIRD_PARTY_NOTICES.md 与 licenses/。


from __future__ import annotations

from abc import ABC, abstractmethod
from inspect import signature
from typing import Optional, Tuple, Union
import numbers
import time
import warnings

from scipy.special import erf
from scipy.stats import binom
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch import Tensor
from torch.nn import Parameter, Parameter as Param
from torch_geometric import compile
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import GIN
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.typing import Adj, OptTensor, SparseTensor, pyg_lib, torch_sparse
from torch_geometric.utils import index_sort, one_hot, scatter, spmm
from torch_geometric.utils.sparse import index2ptr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch_geometric.typing

from runtime_metrics import log_tqdm

MAX_INT = np.iinfo(np.int32).max
MIN_INT = np.iinfo(np.int32).min


# 用途：用真实二分类标签与异常分数计算 ROC-AUC。
# 输入：label：训练或评价的目标标签；调查运行时不能引入真实攻击标签。
#       score：检测器输出的异常分数；不是恶意标签或置信概率。
# 返回：roc_auc。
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


# 用途：在分数最高的 k 个样本中计算标签恶意／异常样本召回率。
# 输入：label：训练或评价的目标标签；调查运行时不能引入真实攻击标签。
#       score：检测器输出的异常分数；不是恶意标签或置信概率。
#       k：原生排名／近邻计算的选取数量，不是 Agent 工具页大小；默认 None。
# 返回：recall_at_k。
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


# 用途：在分数最高的 k 个样本中计算精确率。
# 输入：label：训练或评价的目标标签；调查运行时不能引入真实攻击标签。
#       score：检测器输出的异常分数；不是恶意标签或置信概率。
#       k：原生排名／近邻计算的选取数量，不是 Agent 工具页大小；默认 None。
# 返回：precision_at_k。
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


# 用途：用标签与连续分数计算平均精确率。
# 输入：label：训练或评价的目标标签；调查运行时不能引入真实攻击标签。
#       score：检测器输出的异常分数；不是恶意标签或置信概率。
# 返回：ap。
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


# 用途：用标签与离散预测计算 F1。
# 输入：label：训练或评价的目标标签；调查运行时不能引入真实攻击标签。
#       pred：离散预测标签或模型预测张量。
# 返回：f1。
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


# 用途：校验并选择原生 OCR 计算设备。
# 输入：gpu_id：原生实现使用的 GPU 编号或设备选项。
# 返回：'cpu'；或 device。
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


# 用途：检查数值参数是否位于声明的开闭区间。
# 输入：param：待校验的数值参数及其名称。
#       low：参数允许范围的下界／上界；默认 MIN_INT。
#       high：参数允许范围的下界／上界；默认 MAX_INT。
#       param_name：待校验的数值参数及其名称；默认 ''。
#       include_left：数值区间是否包含左／右端点；默认 False。
#       include_right：数值区间是否包含左／右端点；默认 False。
# 返回：True。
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


# 用途：按原生 OCR 训练阶段输出损失、指标和耗时。
# 输入：epoch：训练更新步或轮次；默认 0。
#       loss：本次模型计算的损失值；默认 0。
#       score：检测器输出的异常分数；不是恶意标签或置信概率；默认 None。
#       target：来源对象／源实体与目标实体，具体结构由调用点决定；默认 None。
#       time：原生训练日志中的耗时值；默认 None。
#       verbose：原生训练日志的详细程度；默认 0。
#       train：是否处于训练分支；默认 True。
#       deep：是否递归显示嵌套模型参数；默认 True。
# 返回：None；具体状态／文件更新见下方执行步骤。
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


# 用途：按原生估计器格式整理参数文本供显示。
# 输入：params：当前组件的参数映射。
#       offset：底层分页容量或页起点；不是模型自由填写的控制字段；默认 0。
#       printer：格式化输出使用的打印回调；默认 repr。
# 返回：lines。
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


# 输入：detector：待训练、评价或显示的检测模型。
#       attributes：实体属性映射或模型属性名集合；默认 None。
# 返回：None；具体状态／文件更新见下方执行步骤。
def is_fitted(detector, attributes=None) -> None:
    """验证拟合状态；所需属性缺失或为 None 时抛出 ValueError。"""
    if attributes is None:
        attributes = ["model"]
    if any(getattr(detector, attr, None) is None for attr in attributes):
        raise ValueError("The detector is not fitted yet")


# 用途：按边掩码筛选稠密或稀疏边索引，保持对应存储格式。
# 输入：edge_index：形状为 2×E 的边端点索引；本实现不读取此参数，保留统一回调／协议签名。
#       edge_mask：用于筛选边的布尔掩码；本实现不读取此参数，保留统一回调／协议签名。
# 返回：None；具体状态／文件更新见下方执行步骤。
@torch.jit._overload
def masked_edge_index(edge_index, edge_mask):
    # type: (Tensor, Tensor) -> Tensor
    pass


# 用途：按边掩码筛选稠密或稀疏边索引，保持对应存储格式。
# 输入：edge_index：形状为 2×E 的边端点索引；本实现不读取此参数，保留统一回调／协议签名。
#       edge_mask：用于筛选边的布尔掩码；本实现不读取此参数，保留统一回调／协议签名。
# 返回：None；具体状态／文件更新见下方执行步骤。
@torch.jit._overload
def masked_edge_index(edge_index, edge_mask):
    # type: (SparseTensor, Tensor) -> SparseTensor
    pass


# 用途：按边掩码筛选稠密或稀疏边索引，保持对应存储格式。
# 输入：edge_index：形状为 2×E 的边端点索引。
#       edge_mask：用于筛选边的布尔掩码。
# 返回：edge_index[:, edge_mask]；或 torch_sparse.masked_select_nnz(edge_index, edge_mask,
# layout='coo')。
def masked_edge_index(edge_index, edge_mask):
    if isinstance(edge_index, Tensor):
        return edge_index[:, edge_mask]
    return torch_sparse.masked_select_nnz(edge_index, edge_mask, layout="coo")


# 类型职责：关系图卷积层，按关系变换邻居消息并聚合；保留原生基／块分解选项。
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

    # 用途：初始化 RGCNConv 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：in_channels：图网络输入、输出或隐藏通道数。
    #       out_channels：图网络输入、输出或隐藏通道数。
    #       num_relations：关系卷积的关系类型数量。
    #       num_bases：关系卷积的基分解数量或块分解数量；默认 None。
    #       num_blocks：关系卷积的基分解数量或块分解数量；默认 None。
    #       aggr：消息聚合规则；默认 'mean'。
    #       root_weight：是否加入节点自身的线性变换；默认 True。
    #       is_sorted：输入边是否已按关系类型排序；默认 False。
    #       bias：线性层是否包含偏置项；默认 True。
    #       visualize：原生模型可视化参数；当前构造函数未消费该值；默认 False。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：None；依赖引用与初始状态保存在实例上。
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

    # 用途：重新初始化可学习参数。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def reset_parameters(self):
        super().reset_parameters()
        glorot(self.weight)
        glorot(self.comp)
        glorot(self.root)
        zeros(self.bias)

    # 用途：执行该计算层的前向变换。
    # 输入：x：当前层的特征、潜变量或隐藏状态张量；维度由该层合同决定。
    #       edge_index：形状为 2×E 的边端点索引。
    #       edge_type：边关系类型索引或 one-hot 编码；默认 None。
    # 返回：out。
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

    # 用途：构造邻居聚合消息。
    # 输入：x_j：消息传递中邻居节点的特征张量。
    #       edge_type_ptr：按关系分组的边位置指针。
    # 返回类型：Tensor：pyg_lib.ops.segment_matmul(x_j, edge_type_ptr, self.weight)；或 x_j。
    def message(self, x_j: Tensor, edge_type_ptr: OptTensor) -> Tensor:
        if torch_geometric.typing.WITH_PYG_LIB and edge_type_ptr is not None:
            # TODO Re-weight according to edge type degree for `aggr=mean`.
            return pyg_lib.ops.segment_matmul(x_j, edge_type_ptr, self.weight)

        return x_j

    # 用途：联合执行稀疏消息传递与聚合。
    # 输入：adj_t：转置稀疏邻接矩阵。
    #       x：当前层的特征、潜变量或隐藏状态张量；维度由该层合同决定。
    # 返回类型：Tensor：spmm(adj_t, x, reduce=self.aggr)。
    def message_and_aggregate(self, adj_t: SparseTensor, x: Tensor) -> Tensor:
        adj_t = adj_t.set_value(None)
        return spmm(adj_t, x, reduce=self.aggr)

    # 用途：返回可读对象说明。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回类型：str：f'{self.__class__.__name__}({self.in_channels}, {self.out_channels},
    # num_relations={self.num_relations})'。
    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}({self.in_channels}, "
            f"{self.out_channels}, num_relations={self.num_relations})"
        )


# 类型职责：按关系索引向量化计算的 RGCN 变体，以内存换取关系卷积效率。
class FastRGCNConv(RGCNConv):
    r"""See :class:`RGCNConv`."""

    # 用途：执行该计算层的前向变换。
    # 输入：x：当前层的特征、潜变量或隐藏状态张量；维度由该层合同决定。
    #       edge_index：形状为 2×E 的边端点索引。
    #       edge_type：边关系类型索引或 one-hot 编码；默认 None。
    # 返回：out。
    # 状态：更新实例字段 fuse。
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

    # 用途：构造邻居聚合消息。
    # 输入：x_j：消息传递中邻居节点的特征张量。
    #       edge_type：边关系类型索引或 one-hot 编码。
    #       edge_index_j：消息来源节点索引。
    # 返回类型：Tensor：torch.bmm(x_j, weight).view(-1, self.out_channels)；或
    # weight.view(-1, self.out_channels)[weight_index]；或 torch.bmm(x_j.unsqueeze(-2),
    # weight[edge_type]).squeeze(-2)。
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

    # 用途：按目标节点聚合消息。
    # 输入：inputs：当前阶段的输入清单或依赖记录。
    #       edge_type：边关系类型索引或 one-hot 编码。
    #       index：当前对象中的位置或索引集合。
    #       dim_size：聚合输出的节点维度大小；默认 None。
    # 返回类型：Tensor：scatter(inputs, index, dim=self.node_dim, dim_size=dim_size)。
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


# 类型职责：OCR 图网络与中心／半径损失实现，管理预热和验证停止状态。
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

    # 用途：初始化 OCRGCNBase 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：in_dim：网络输入、输出或潜变量维度。
    #       hid_dim：图网络输入、输出或隐藏通道数。
    #       num_relations：关系卷积的关系类型数量。
    #       num_layers：神经网络层数；默认 2。
    #       dropout：训练时随机失活概率；默认 0.0。
    #       act：激活函数实例或名称；默认 torch.nn.functional.relu。
    #       backbone：原生模型使用的图网络骨干；默认 RGCNConv。
    #       beta：原生损失中的加权系数；默认 0.5。
    #       warmup：初始化中心／半径前的预热轮数；默认 2。
    #       eps：数值稳定项或当前算法的平滑参数；默认 0.001。
    #       min_delta：早停或数值判定允许的变化阈值；默认 0.01。
    #       max_delta：早停或数值判定允许的变化阈值；默认 0.2。
    #       patience：连续无改进的允许轮数；默认 5。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：None；依赖引用与初始状态保存在实例上。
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

    # 用途：重新初始化各计算层参数。
    # 输入：gnn：已经构造的图神经网络。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def reset_layer_parameters(self, gnn):
        for layer in gnn.children():
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        gnn.reset_parameters()

    # 用途：执行该计算层的前向变换。
    # 输入：x：当前层的特征、潜变量或隐藏状态张量；维度由该层合同决定。
    #       edge_index：形状为 2×E 的边端点索引。
    #       edge_type：边关系类型索引或 one-hot 编码。
    # 返回：self.emb。
    # 状态：更新实例字段 emb。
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

    # 用途：按方法原有验证指标更新停止状态。
    # 输入：validation_auc：验证集实际计算的评价指标。
    #       validation_f1_score：验证集实际计算的评价指标。
    #       validation_TNR：验证集实际计算的评价指标。
    # 返回：1；或 0。
    # 状态：更新实例字段 max_validation_f1_score, counter, max_validation_auc,
    # max_validation_TNR。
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

    # 用途：由预测与标签统计混淆矩阵。
    # 输入：y_true：训练或评价的目标标签；调查运行时不能引入真实攻击标签。
    #       y_pred：模型给出的预测值或预测节点集合。
    # 返回：(TP, FP, TN, FN)。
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

    # 用途：计算模型验证目标。
    # 输入：emb：节点嵌入或降维到二维的显示坐标。
    #       label：训练或评价的目标标签；调查运行时不能引入真实攻击标签。
    #       threshold：方法规定的异常阈值或分组阈值集合。
    #       fig_title：图像标题；默认 None。
    #       visualize：原生模型可视化参数；当前构造函数未消费该值；默认 False。
    # 返回：self.early_stop。
    # 状态：更新实例字段 malicious_percentage, f1_baseline, early_stop, first_epoch。
    def loss_func_val(self, emb, label, threshold, fig_title=None, visualize=False):
        label = label.detach().cpu()
        if self.first_epoch:
            self.malicious_percentage = sum(label) / len(label)
            self.f1_baseline = (self.malicious_percentage * 2) / (
                self.malicious_percentage + 1
            )
            print("Malicious Percentage: ", self.malicious_percentage)
            print("F1-Score baseline is: ", self.f1_baseline)
        validation_dist = torch.sum(torch.pow(emb - self.c, 2), 1)
        # sklearn 只接收 CPU 数据；距离与模型状态仍在原设备上计算。
        validation_score = (validation_dist - self.r**2).detach().cpu()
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

    # 用途：按距离分布采样。
    # 输入：dist：节点到模型中心的距离。
    #       emb2D：节点嵌入或降维到二维的显示坐标。
    #       n_bins：统计直方图的分箱数。
    #       n_sample：原生分布采样的数量。
    # 返回：sample_emb2D。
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

    # 用途：绘制当前方法的诊断表示。
    # 输入：emb：节点嵌入或降维到二维的显示坐标。
    #       label：训练或评价的目标标签；调查运行时不能引入真实攻击标签；默认 None。
    #       train：是否处于训练分支；默认 True。
    #       fig_title：图像标题；默认 None。
    # 返回：None。
    # 状态：更新实例字段 c2D。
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

    # 用途：计算当前方法的训练损失。
    # 输入：emb：节点嵌入或降维到二维的显示坐标。
    #       train：是否处于训练分支；默认 True。
    #       visualize：原生模型可视化参数；当前构造函数未消费该值；默认 False。
    #       label：训练或评价的目标标签；调查运行时不能引入真实攻击标签；默认 None。
    #       fig_title：图像标题；默认 None。
    # 返回：(loss, score)。
    # 状态：更新实例字段 c, r。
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


# 类型职责：原生异常估计器抽象接口，统一拟合、分数、阈值及预测概率转换。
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

    # 用途：初始化 Detector 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：contamination：原生异常比例参数，用于由分数确定标签阈值；默认 0.1。
    #       verbose：原生训练日志的详细程度；默认 0。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, contamination=0.1, verbose=0):

        if not (0.0 < contamination <= 0.5):
            raise ValueError(
                "contamination must be in (0, 0.5], " "got: %f" % contamination
            )

        self.contamination = contamination
        self.verbose = verbose
        self.decision_score_ = None

    # 用途：准备模型需要的图输入字段。
    # 输入：data：当前模型或预处理阶段使用的图／特征对象；本实现不读取此参数，保留统一回调／协议签名。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    @abstractmethod
    def process_graph(self, data):
        """
        Data preprocessing for the input graph.
        Parameters
        ----------
        data : torch_geometric.data.Data
            The input graph.
        """

    # 用途：拟合模型并保存评分状态。
    # 输入：data：当前模型或预处理阶段使用的图／特征对象；本实现不读取此参数，保留统一回调／协议签名。
    #       label：训练或评价的目标标签；调查运行时不能引入真实攻击标签；默认 None；本实现不读取此参数，保留统一回调／协议签名。
    #       fig_title：图像标题；默认 None；本实现不读取此参数，保留统一回调／协议签名。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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

    # 用途：返回未阈值化的异常评分。
    # 输入：data：当前模型或预处理阶段使用的图／特征对象；本实现不读取此参数，保留统一回调／协议签名。
    #       label：训练或评价的目标标签；调查运行时不能引入真实攻击标签；默认 None；本实现不读取此参数，保留统一回调／协议签名。
    #       batch_size：原生训练／图计算小批大小，不是工具展示数量；默认 None；本实现不读取此参数，保留统一回调／协议签名。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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

    # 用途：根据已拟合模型生成预测。
    # 输入：data：当前模型或预处理阶段使用的图／特征对象；默认 None。
    #       label：训练或评价的目标标签；调查运行时不能引入真实攻击标签；默认 None。
    #       batch_size：原生训练／图计算小批大小，不是工具展示数量；默认 None。
    #       fig_title：图像标题；默认 None。
    #       return_pred：是否在原生预测返回值中包含对应标签、分数、概率、置信度或嵌入；默认 True。
    #       return_score：是否在原生预测返回值中包含对应标签、分数、概率、置信度或嵌入；默认 False。
    #       return_prob：是否在原生预测返回值中包含对应标签、分数、概率、置信度或嵌入；默认 False。
    #       prob_method：把原始异常分数映射成概率的原生方法；默认 'linear'。
    #       return_conf：是否在原生预测返回值中包含对应标签、分数、概率、置信度或嵌入；默认 False。
    # 返回：output[0]；或 output。
    # 状态：更新实例字段 fig_title。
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

    # 用途：将评分转换为概率表示。
    # 输入：score：检测器输出的异常分数；不是恶意标签或置信概率。
    #       method：当前检测器或算法实现标识；默认 'linear'。
    # 返回：prob。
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

    # 用途：估计预测置信程度。
    # 输入：score：检测器输出的异常分数；不是恶意标签或置信概率。
    # 返回：conf。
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

    # 用途：根据拟合评分确定阈值与标签。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 threshold_, label_。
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

    # 用途：返回可读对象说明。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：'%s(%s)' % (class_name, pprint(params, offset=len(class_name)))。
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


# 类型职责：OCR 深度检测器公共训练／推理骨架，具体图处理与前向由子类实现。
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

    # 用途：初始化 OCRAPT_DeepDetector 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：hid_dim：图网络输入、输出或隐藏通道数；默认 64。
    #       num_layers：神经网络层数；默认 2。
    #       num_relations：关系卷积的关系类型数量；默认 48。
    #       dropout：训练时随机失活概率；默认 0.0。
    #       weight_decay：优化器的权重衰减或学习率；默认 0.0。
    #       act：激活函数实例或名称；默认 torch.nn.functional.relu。
    #       backbone：原生模型使用的图网络骨干；默认 GIN。
    #       contamination：原生异常比例参数，用于由分数确定标签阈值；默认 0.1。
    #       lr：优化器的权重衰减或学习率；默认 0.004。
    #       epoch：训练更新步或轮次；默认 100。
    #       gpu：原生实现使用的 GPU 编号或设备选项；默认 -1。
    #       batch_size：原生训练／图计算小批大小，不是工具展示数量；默认 0。
    #       num_neigh：图邻居采样数量；默认 -1。
    #       verbose：原生训练日志的详细程度；默认 0。
    #       gan：原生模型是否使用对抗训练分支；默认 False。
    #       save_emb：是否保存节点嵌入结果；默认 False。
    #       compile_model：是否编译图模型计算；默认 False。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：None；依赖引用与初始状态保存在实例上。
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

    # 用途：拟合模型并保存评分状态。
    # 输入：data：当前模型或预处理阶段使用的图／特征对象。
    #       label：训练或评价的目标标签；调查运行时不能引入真实攻击标签；默认 None。
    #       fig_title：图像标题；默认 None。
    # 返回：self。
    # 状态：更新实例字段 num_nodes, in_dim, batch_size, model, opt_g, decision_score_,
    # epoch_loss_g, contamination。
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
            for epoch in log_tqdm(range(self.epoch), "OCR training epochs"):
                start_time = time.time()
                epoch_loss = 0
                if self.gan:
                    self.epoch_loss_g = 0
                for sampled_data in log_tqdm(loader, "OCR batches", leave=False):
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

    # 用途：返回未阈值化的异常评分。
    # 输入：data：当前模型或预处理阶段使用的图／特征对象。
    #       label：训练或评价的目标标签；调查运行时不能引入真实攻击标签；默认 None。
    #       batch_size：原生训练／图计算小批大小，不是工具展示数量；默认 None。
    # 返回：outlier_score。
    # 状态：更新实例字段 batch_size, emb。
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
        for sampled_data in log_tqdm(loader, "OCR batches", leave=False):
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

    # 用途：根据已拟合模型生成预测。
    # 输入：data：当前模型或预处理阶段使用的图／特征对象；默认 None。
    #       label：训练或评价的目标标签；调查运行时不能引入真实攻击标签；默认 None。
    #       batch_size：原生训练／图计算小批大小，不是工具展示数量；默认 None。
    #       fig_title：图像标题；默认 None。
    #       return_pred：是否在原生预测返回值中包含对应标签、分数、概率、置信度或嵌入；默认 True。
    #       return_score：是否在原生预测返回值中包含对应标签、分数、概率、置信度或嵌入；默认 False。
    #       return_prob：是否在原生预测返回值中包含对应标签、分数、概率、置信度或嵌入；默认 False。
    #       prob_method：把原始异常分数映射成概率的原生方法；默认 'linear'。
    #       return_conf：是否在原生预测返回值中包含对应标签、分数、概率、置信度或嵌入；默认 False。
    #       return_emb：是否在原生预测返回值中包含对应标签、分数、概率、置信度或嵌入；默认 False。
    # 返回：output。
    # 状态：更新实例字段 save_emb。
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

    # 用途：初始化具体模型结构。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    @abstractmethod
    def init_model(self):
        """
        Initialize the neural network detector.

        Returns
        -------
        model : torch.nn.Module
            The initialized neural network detector.
        """

    # 用途：执行模型并返回损失及评分。
    # 输入：data：当前模型或预处理阶段使用的图／特征对象；本实现不读取此参数，保留统一回调／协议签名。
    #       train：是否处于训练分支；默认 True；本实现不读取此参数，保留统一回调／协议签名。
    #       visualize：原生模型可视化参数；当前构造函数未消费该值；默认 False；本实现不读取此参数，保留统一回调／协议签名。
    #       label：训练或评价的目标标签；调查运行时不能引入真实攻击标签；默认 None；本实现不读取此参数，保留统一回调／协议签名。
    #       fig_title：图像标题；默认 None；本实现不读取此参数，保留统一回调／协议签名。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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

    # 用途：在验证输入上计算模型目标。
    # 输入：data：当前模型或预处理阶段使用的图／特征对象；本实现不读取此参数，保留统一回调／协议签名。
    #       visualize：原生模型可视化参数；当前构造函数未消费该值；默认 False；本实现不读取此参数，保留统一回调／协议签名。
    #       fig_title：图像标题；默认 None；本实现不读取此参数，保留统一回调／协议签名。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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


# 类型职责：OCR 图输入处理及关系网络适配，使用原生损失与验证规则。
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

    # 用途：初始化 OCRAPTModel 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：num_relations：关系卷积的关系类型数量；默认 48。
    #       hid_dim：图网络输入、输出或隐藏通道数；默认 64。
    #       num_layers：神经网络层数；默认 2。
    #       dropout：训练时随机失活概率；默认 0.0。
    #       weight_decay：优化器的权重衰减或学习率；默认 0.0。
    #       act：激活函数实例或名称；默认 torch.nn.functional.relu。
    #       backbone：原生模型使用的图网络骨干；默认 RGCNConv。
    #       contamination：原生异常比例参数，用于由分数确定标签阈值；默认 0.1。
    #       lr：优化器的权重衰减或学习率；默认 0.004。
    #       epoch：训练更新步或轮次；默认 100。
    #       gpu：原生实现使用的 GPU 编号或设备选项；默认 -1。
    #       batch_size：原生训练／图计算小批大小，不是工具展示数量；默认 0。
    #       num_neigh：图邻居采样数量；默认 -1。
    #       beta：原生损失中的加权系数；默认 0.5。
    #       warmup：初始化中心／半径前的预热轮数；默认 2。
    #       eps：数值稳定项或当前算法的平滑参数；默认 0.001。
    #       verbose：原生训练日志的详细程度；默认 0。
    #       save_emb：是否保存节点嵌入结果；默认 False。
    #       compile_model：是否编译图模型计算；默认 False。
    #       visualize：原生模型可视化参数；当前构造函数未消费该值；默认 False。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：None；依赖引用与初始状态保存在实例上。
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

    # 用途：准备模型需要的图输入字段。
    # 输入：data：当前模型或预处理阶段使用的图／特征对象；本实现不读取此参数，保留统一回调／协议签名。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def process_graph(self, data):
        pass

    # 用途：初始化具体模型结构。
    # 输入：kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：OCRGCNBase(in_dim=self.in_dim, hid_dim=self.hid_dim,
    # num_relations=self.num_relations, num_layers=self.num_layers,
    # dropout=self.dropout, act=self.a…。
    # 状态：更新实例字段 emb。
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

    # 用途：在验证输入上计算模型目标。
    # 输入：data：当前模型或预处理阶段使用的图／特征对象。
    #       visualize：原生模型可视化参数；当前构造函数未消费该值；默认 False。
    #       fig_title：图像标题；默认 None。
    # 返回：early_stop。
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

    # 用途：执行模型并返回损失及评分。
    # 输入：data：当前模型或预处理阶段使用的图／特征对象。
    #       train：是否处于训练分支；默认 True。
    #       visualize：原生模型可视化参数；当前构造函数未消费该值；默认 False。
    #       label：训练或评价的目标标签；调查运行时不能引入真实攻击标签；默认 None。
    #       fig_title：图像标题；默认 None。
    # 返回：(loss, score.detach().cpu())。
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


# 类型职责：各类型独立 OCRGCN；全图消息传递后选择所属节点评分。
class TypedOCRAPTModel(nn.Module):
    """各类型独立 OCRGCN；全图消息传递后选择所属节点评分。"""

    type_names = ("subject", "file", "netflow")

    # 用途：初始化 TypedOCRAPTModel 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：profile：方法配置、执行配置或正常统计参照，按当前组件区分。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, **profile):
        super().__init__()
        self.profile = profile
        self.prototype = OCRAPTModel(**profile)
        self.device = self.prototype.device
        self.contamination = self.prototype.contamination
        self.models = nn.ModuleDict()
        self.frozen_types = set()

    # 用途：建立按实体类型区分的 OCR 模型、中心和半径状态。
    # 输入：in_dim：网络输入、输出或潜变量维度。
    #       type_ids：实体类型索引或名称集合。
    #       seed：实验随机种子；默认 None。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 in_dim, models。
    def initialize(self, in_dim, type_ids, seed=None):
        self.in_dim = in_dim
        self.prototype.in_dim = in_dim
        self.models = nn.ModuleDict()
        for type_id in sorted(type_ids):
            if seed is not None:
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
            self.models[str(type_id)] = self.prototype.init_model(
                **self.prototype.kwargs
            )
        self.frozen_types.clear()

    # 用途：冻结指定类型的训练结果，供后续只读推理使用。
    # 输入：type_id：实体类型索引或名称集合。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def freeze_type(self, type_id):
        self.frozen_types.add(type_id)
        self.models[str(type_id)].requires_grad_(False)

    # 用途：对输入图计算原生异常分数，训练状态是否复用由所属模型实现规定。
    # 输入：features：当前模型或预处理阶段使用的图／特征对象。
    # 返回：torch.cat(output)。
    def decision_function(self, features):
        graphs = (
            features.to_data_list() if hasattr(features, "to_data_list") else [features]
        )
        output = []
        self.eval()
        with torch.no_grad():
            for graph in graphs:
                graph = graph.to(self.device)
                scores = torch.empty(graph.num_nodes, device=self.device)
                for type_id in graph.node_type.unique().tolist():
                    model = self.models[str(type_id)]
                    mask = graph.node_type == type_id
                    emb = model(graph.x, graph.edge_index, graph.edge_attr)
                    _, scores[mask] = model.loss_func(emb[mask], train=False)
                output.append(scores.cpu())
                graph.to("cpu")
        return torch.cat(output)

    # 用途：捕获恢复所需的当前状态，交给调用方持久化，不推进数据窗口。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：字典（in_dim, types）。
    def snapshot(self):
        return {
            "in_dim": self.in_dim,
            "types": {
                int(type_id): {
                    "state_dict": model.state_dict(),
                    "center": model.c,
                    "radius": model.r,
                }
                for type_id, model in self.models.items()
            },
        }

    # 用途：从调用方提供的快照还原状态，并执行本实现的身份或一致性检查。
    # 输入：weights：损失权重或模型参数。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def restore(self, weights):
        self.initialize(weights["in_dim"], weights["types"])
        for type_id, saved in weights["types"].items():
            model = self.models[str(type_id)]
            model.load_state_dict(saved["state_dict"])
            model.c = saved["center"].to(self.device)
            model.r = torch.as_tensor(saved["radius"], device=self.device)
            model.eval()
