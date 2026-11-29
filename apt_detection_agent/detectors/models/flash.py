"""实现 FLASH 官方 THEIA 的双层 GraphSAGE、快照剪枝与节点置信度评分。

算法来源：DART-Laboratory/Flash-IDS 的 Theia.ipynb，作者 Mati Ur Rehman、
Hadi Ahmadi、Wajih Ul Hassan；固定版本见 THIRD_PARTY_NOTICES.md。
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import SAGEConv

from apt_detection_agent.utils.runtime import log_tqdm


class FlashModel(nn.Module):
    """保留作者的归一化 SAGE 层、ReLU、dropout 与原始输出。"""

    def __init__(self, config, node_types):
        """由共享节点词表确定输出维数，其余网络参数使用官方默认值。"""
        super().__init__()
        model = config["model"]
        self.conv1 = SAGEConv(
            config["text"]["dimensions"],
            model["hidden_dim"],
            normalize=model["normalize"],
        )
        self.conv2 = SAGEConv(
            model["hidden_dim"],
            node_types,
            normalize=model["normalize"],
        )
        self.dropout = model["dropout"]

    def forward(self, x, edge_index):
        """使用原始 logits 训练和计算置信度，不增加 softmax。"""
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)


def flash_batches(graph, config, input_nodes=None):
    """按作者完整两跳入邻居采样，不打乱种子节点顺序。"""
    return NeighborLoader(
        graph,
        num_neighbors=config["num_neighbors"],
        batch_size=config["batch_size"],
        input_nodes=input_nodes,
    )


def flash_predictions(output):
    """保留官方按批次归一化的前两类输出差值及预测类别。"""
    ordered, indices = output.sort(dim=1, descending=True)
    confidence = (ordered[:, 0] - ordered[:, 1]) / ordered[:, 0]
    confidence = (confidence - confidence.min()) / confidence.max()
    return indices[:, 0], confidence


@torch.no_grad()
def flash_scores(model, snapshots, graph, config, progress_label=None):
    """逐快照评分并取最小异常度，保留任一快照判为正常即解除告警的规则。"""
    scores = graph.x.new_full((graph.num_nodes,), float("inf"))
    loader = flash_batches(graph, config["optimization"])
    epochs = snapshots
    if progress_label is not None:
        epochs = log_tqdm(snapshots, progress_label, unit="snapshot", leave=False)
    model.eval()
    for snapshot in epochs:
        model.load_state_dict(snapshot)
        for batch in loader:
            prediction, confidence = flash_predictions(model(batch.x, batch.edge_index))
            # 错误类型固定保留告警；正确类型的分数与官方 0.53 门槛直接对应。
            normal = (prediction == batch.y) & (
                confidence > config["detection"]["confidence"]
            )
            values = torch.where(normal, 1 - confidence, 1.0)
            scores.scatter_reduce_(
                0, batch.n_id, values, reduce="amin", include_self=True
            )
    return scores
