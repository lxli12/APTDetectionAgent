"""按 ProvAgent 式4—8重实现身份对比编码、正常原型及几何偏离检测。"""

from collections import defaultdict
from math import ceil
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from apt_detection_agent.baselines.provagent.features import encode, fit_text, windows
from apt_detection_agent.preprocessing.events import source_relations
from apt_detection_agent.utils.configuration import SEED
from apt_detection_agent.utils.storage import atomic_json


class Encoder(nn.Module):
    """用自身加有向入邻居的均值消息传递实现论文通用 GNN 公式。"""

    def __init__(self, width, hidden, layers):
        """建立论文选定深度的线性消息层。"""
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(width if index == 0 else hidden, hidden) for index in range(layers))

    def forward(self, graph):
        """逐层聚合自身和入邻居，不引入额外反向边或测试时状态更新。"""
        values, (src, dst) = graph["x"], graph["edge_index"]
        for layer in self.layers:
            summed = values.clone().index_add_(0, dst, values[src])
            degree = torch.ones(len(values), device=values.device).index_add_(0, dst, torch.ones(len(dst), device=values.device))
            values = F.relu(layer(summed / degree[:, None]))
        return values


def train(args, options, source, paths, device):
    """正常 train 学习编码和原型，正常 validation 校准身份半径。"""
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    store = source.artifacts / "graphs/graph.sqlite"
    paths.model_weights.parent.mkdir(parents=True, exist_ok=True)
    text_path = paths.artifacts / "features/word2vec.model"
    text_path.parent.mkdir(parents=True, exist_ok=True)
    text = fit_text(store, options, text_path)
    relations = source_relations(args.datasets_name)
    network = Encoder(text.vector_size + len(relations) + 3, options["model"]["hidden_dim"], options["model"]["layers"]).to(device)
    training = options["training"]
    optimizer = torch.optim.Adam(network.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"])
    losses = []
    for epoch in range(training["epochs"]):
        pending, loss_sum, steps = [], 0.0, 0
        for window_id, edges, nodes in windows(store, "train"):
            pending.append(encode(edges, nodes, text, relations))
            if len(pending) == training["graphs_per_step"]:
                loss = contrastive_step(network, pending, optimizer, training, device, rng)
                if loss is not None:
                    loss_sum += loss
                    steps += 1
                pending = []
        if pending:
            loss = contrastive_step(network, pending, optimizer, training, device, rng)
            if loss is not None:
                loss_sum += loss
                steps += 1
        losses.append({"epoch": epoch + 1, "loss": loss_sum / steps if steps else None, "optimizer_steps": steps})
    if not sum(row["optimizer_steps"] for row in losses):
        raise ValueError("InfoNCE training has no same-identity positive pairs; no trained model can be published")
    network.eval()
    reference = defaultdict(list)
    records, reference_values = [], []
    with torch.no_grad():
        for window_id, edges, nodes in windows(store, "train"):
            graph = encode(edges, nodes, text, relations)
            values = network(to_device(graph, device)).cpu().numpy()
            reference_values.append(values)
            records.extend({"uuid": uuid, "identity": label, "window_id": window_id} for uuid, label in zip(graph["uuids"], graph["identities"]))
            for label, value in zip(graph["identities"], values):
                reference[label].append(value)
        labels = sorted(reference)
        prototypes = np.stack([np.mean(reference[label], axis=0) for label in labels])
        positions = {label: index for index, label in enumerate(labels)}
        distances = defaultdict(list)
        for _, edges, nodes in windows(store, "validation"):
            graph = encode(edges, nodes, text, relations)
            values = network(to_device(graph, device)).cpu().numpy()
            for label, value in zip(graph["identities"], values):
                if label in positions:
                    distances[label].append(float(np.linalg.norm(value - prototypes[positions[label]])))
    quantile = 1 - options["calibration"]["tolerance"]
    radii = []
    for index, label in enumerate(labels):
        values = distances[label] or np.linalg.norm(np.asarray(reference[label]) - prototypes[index], axis=1).tolist()
        radii.append(float(np.sort(values)[max(0, ceil(quantile * len(values)) - 1)]))
    paths.model_state.mkdir(parents=True, exist_ok=True)
    np.save(paths.model_state / "reference.npy", np.concatenate(reference_values))
    atomic_json(paths.model_state / "reference.json", records)
    torch.save({"state_dict": network.cpu().state_dict(), "options": options, "relations": list(relations), "labels": labels,
                "prototypes": torch.from_numpy(prototypes), "radii": torch.tensor(radii), "partition": args.datasets_name, "training_graph": str(store)}, paths.model_weights)
    atomic_json(paths.calibration, {"rule": "identity_mismatch_or_distance_above_radius", "quantile": quantile,
                                  "radius_source": "benign_validation_per_identity_else_benign_train", "unseen_identity": "anomalous"})
    atomic_json(paths.results / "fit.json", {"losses": losses, "selection": "fixed_final_epoch", "identity_classes": len(labels)})


def contrastive_step(network, graphs, optimizer, options, device, rng):
    """同身份抽取正例，其他身份为负例；单例不伪造正样本。"""
    labels = [label for graph in graphs for label in graph["identities"]]
    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[label].append(index)
    anchors = [index for indices in groups.values() if len(indices) > 1 for index in indices]
    if not anchors:
        return None
    anchors = rng.sample(anchors, min(len(anchors), options["batch_size"]))
    group_positions = {index: position for indices in groups.values() for position, index in enumerate(indices)}
    positive = []
    for anchor in anchors:
        indices = groups[labels[anchor]]
        position = rng.randrange(len(indices) - 1)
        positive.append(indices[position + (position >= group_positions[anchor])])
    optimizer.zero_grad()
    embeddings = torch.cat([network(to_device(graph, device)) for graph in graphs])
    values = F.normalize(embeddings, dim=1)
    selected = list(dict.fromkeys([*anchors, *positive]))
    offsets = {index: offset for offset, index in enumerate(selected)}
    logits = values[anchors] @ values[selected].T / options["temperature"]
    label_ids = {label: index for index, label in enumerate(groups)}
    anchor_labels = torch.tensor([label_ids[labels[index]] for index in anchors], device=device)
    selected_labels = torch.tensor([label_ids[labels[index]] for index in selected], device=device)
    targets = torch.tensor([offsets[index] for index in positive], device=device)
    mask = anchor_labels[:, None] == selected_labels[None, :]
    mask[torch.arange(len(anchors), device=device), targets] = False
    logits = logits.masked_fill(mask, -torch.inf)
    loss = F.cross_entropy(logits, targets)
    loss.backward()
    optimizer.step()
    return loss.item()


def to_device(graph, device):
    """只迁移当前图张量，原始身份与 UUID 保持在主机映射中。"""
    return {**graph, "x": graph["x"].to(device), "edge_index": graph["edge_index"].to(device)}


def nearest(values, prototypes, options):
    """双向分块精确求最近身份原型，避免物化全实体乘全身份距离矩阵。"""
    distances, indices = [], []
    for block in values.split(options["query_batch_size"]):
        best = torch.full((len(block),), torch.inf, device=block.device)
        chosen = torch.zeros(len(block), dtype=torch.long, device=block.device)
        offset = 0
        for reference in prototypes.split(options["reference_batch_size"]):
            squared = (block.square().sum(1)[:, None] + reference.square().sum(1)[None, :] - 2 * block @ reference.T).clamp_min(0)
            current, index = squared.min(dim=1)
            improved = current < best
            chosen = torch.where(improved, index + offset, chosen)
            best = torch.minimum(best, current)
            offset += len(reference)
        distances.append(best.sqrt())
        indices.append(chosen)
    return torch.cat(distances), torch.cat(indices)
