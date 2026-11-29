"""OCR-APT 分类型单类检测网络及原始关系卷积。

来源和许可见 THIRD_PARTY_NOTICES.md 及 licenses/OCR-APT-Apache-2.0.txt。
训练与正常验证阈值由 training.py 管理，测试标签不进入本模块。
"""

from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn
from torch.nn import Parameter
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.conv.rgcn_conv import masked_edge_index
from torch_geometric.nn.inits import glorot, zeros
from torch_geometric.typing import Adj, OptTensor, SparseTensor, pyg_lib
import torch_geometric.typing
from torch_geometric.utils import index_sort, spmm
from torch_geometric.utils.sparse import index2ptr

from apt_detection_agent.utils.configuration import SEED
from apt_detection_agent.utils.runtime import log_tqdm


class TypedOCRAPTModel(nn.Module):
    """各类型独立 OCRGCN；全图消息传递后选择所属节点评分。"""

    type_names = ("subject", "file", "netflow")

    def __init__(self, profile, device):
        """按冻结方法参数和当前执行设备持有分类型模型。"""
        super().__init__()
        self.profile = profile
        self.device = torch.device(device)
        self.contamination = profile["contamination"]
        self.models = nn.ModuleDict()

    def create_type(self, in_dim):
        """用同一结构创建一个类型的独立网络，保持调用方随机状态。"""
        return OCRGCNBase(
            in_dim=in_dim,
            **{
                name: self.profile[name]
                for name in (
                    "hid_dim",
                    "num_relations",
                    "num_layers",
                    "dropout",
                    "beta",
                    "eps",
                )
            },
        ).to(self.device)

    def initialize(self, in_dim, type_ids):
        """按固定种子顺序建立恢复快照所需的各类型网络。"""
        self.in_dim = in_dim
        self.models = nn.ModuleDict()
        for type_id in sorted(type_ids):
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            self.models[str(type_id)] = self.create_type(in_dim)

    def freeze_type(self, type_id):
        """冻结已完成训练的类型网络参数。"""
        self.models[str(type_id)].requires_grad_(False)

    def decision_function(self, features, progress_label=None):
        """逐图进行全图消息传递，再提取各类型所属节点的单类分数。"""
        graphs = (
            features.to_data_list() if hasattr(features, "to_data_list") else [features]
        )
        if progress_label is not None:
            graphs = log_tqdm(graphs, progress_label, unit="window")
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

    def snapshot(self):
        """保存类型权重及不属于网络参数的中心和半径。"""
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

    def restore(self, weights):
        """恢复冻结权重、中心和半径并切换到推理模式。"""
        self.initialize(weights["in_dim"], weights["types"])
        for type_id, saved in weights["types"].items():
            model = self.models[str(type_id)]
            model.load_state_dict(saved["state_dict"])
            model.c = saved["center"].to(self.device)
            model.r = torch.as_tensor(saved["radius"], device=self.device)
            model.eval()


class OCRGCNBase(nn.Module):
    """关系卷积嵌入及原始单类中心、半径损失。"""

    def __init__(self, in_dim, hid_dim, num_relations, num_layers, dropout, beta, eps):
        """创建输入卷积和各隐藏层共用的关系卷积权重。"""
        super().__init__()
        self.beta, self.eps = beta, eps
        self.num_layers = num_layers
        self.dropout = nn.Dropout(dropout)
        self.act = torch.nn.functional.relu
        self.gnn = RGCNConv(in_dim, hid_dim, num_relations)
        self.hidden_gnn = RGCNConv(hid_dim, hid_dim, num_relations)
        self.r = 0
        self.c = torch.zeros(hid_dim)
        self.emb = None

    def forward(self, x, edge_index, edge_type):
        """先经过输入卷积，再重复使用同一隐藏卷积计算嵌入。"""

        emb = self.gnn(x, edge_index, edge_type)
        for _ in range(self.num_layers - 1):
            emb = self.act(emb)
            emb = self.dropout(emb)
            emb = self.hidden_gnn(emb, edge_index, edge_type)
        self.emb = emb

        return self.emb

    def loss_func(self, emb, train=True):
        """训练时先更新中心，用旧半径计算损失，最后更新半径。"""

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

        del dist
        return loss, score


class RGCNConv(MessagePassing):
    """保留原码按关系聚合及可用时的分段矩阵乘法路径。"""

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
        **kwargs,
    ):
        """按关系数创建权重及可选分解、根节点和偏置参数。"""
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
            self.root = Parameter(torch.Tensor(in_channels[1], out_channels))
        else:
            self.register_parameter("root", None)

        if bias:
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        """按照原始初始化规则重置各组参数。"""
        super().reset_parameters()
        glorot(self.weight)
        glorot(self.comp)
        glorot(self.root)
        zeros(self.bias)

    def forward(
        self,
        x: Union[OptTensor, Tuple[OptTensor, Tensor]],
        edge_index: Adj,
        edge_type: OptTensor = None,
    ):
        """按原始分解和聚合路径计算关系消息，再叠加根节点与偏置。"""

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
        if self.num_bases is not None:
            weight = (self.comp @ weight.view(self.num_bases, -1)).view(
                self.num_relations, self.in_channels_l, self.out_channels
            )

        if self.num_blocks is not None:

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

        else:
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

    def message(self, x_j: Tensor, edge_type_ptr: OptTensor) -> Tensor:
        """分段路径先变换消息；逐关系路径直接传递节点特征。"""
        if torch_geometric.typing.WITH_PYG_LIB and edge_type_ptr is not None:
            return pyg_lib.ops.segment_matmul(x_j, edge_type_ptr, self.weight)

        return x_j

    def message_and_aggregate(self, adj_t: SparseTensor, x: Tensor) -> Tensor:
        """对稀疏邻接矩阵执行指定聚合。"""
        adj_t = adj_t.set_value(None)
        return spmm(adj_t, x, reduce=self.aggr)

    def __repr__(self) -> str:
        """显示输入、输出维度及关系数量。"""
        return (
            f"{self.__class__.__name__}({self.in_channels}, "
            f"{self.out_channels}, num_relations={self.num_relations})"
        )
