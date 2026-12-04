"""保留 ProvSeek 事件特征与 AE，使用共享正常窗口训练和校准。

方法来源：Kunal Mukherjee、Murat Kantarcioglu，provseek-anonymous-DDDD。
缺失训练项由 PIDSMaker NODLINK 默认配置补充，见 THIRD_PARTY_NOTICES.md。
"""

from collections import Counter
import json
from pathlib import Path
import sqlite3

import numpy as np
import torch
from torch import nn

from apt_detection_agent.preprocessing.events import Edge
from apt_detection_agent.utils.configuration import SEED, execution_settings
from apt_detection_agent.utils.storage import atomic_json

TYPE_NAMES = {"subject": "process", "SUBJECT_PROCESS": "process", "FILE_OBJECT_FILE": "file", "netflow": "ip", "NetFlowObject": "ip", "file": "file"}
TYPES = ("process", "file", "ip")


class ProvSeekAE(nn.Module):
    """按作者结构重构事件特征，不引入图神经网络或特征标准化。"""

    def __init__(self, in_dim, hidden, bottleneck):
        """构造两层编码和两层解码网络。"""
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, bottleneck), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(bottleneck, hidden), nn.ReLU(), nn.Linear(hidden, in_dim))

    def forward(self, values):
        """返回事件的重构向量。"""
        return self.dec(self.enc(values))


def event_rows(edges, nodes):
    """一次聚合当前窗口重复计数和端点度数，保留原始 UUID 及边引用。"""
    out_degree = Counter(e.src_uuid for e in edges)
    in_degree = Counter(e.dst_uuid for e in edges)
    duplicates = Counter((e.src_uuid, e.dst_uuid, e.relation) for e in edges)
    rows = []
    for edge in edges:
        source, destination = nodes[edge.src_uuid], nodes[edge.dst_uuid]
        rows.append({
            "edge_id": edge.edge_id, "event_ns": edge.event_ns,
            "source_id": edge.src_uuid, "source_type": TYPE_NAMES[source["node_type"]], "source_label": node_label(source),
            "event_type": edge.relation.lower(),
            "dest_id": edge.dst_uuid, "dest_type": TYPE_NAMES[destination["node_type"]], "dest_label": node_label(destination),
            "dup_count": duplicates[(edge.src_uuid, edge.dst_uuid, edge.relation)],
            "src_outdeg": out_degree[edge.src_uuid], "dst_indeg": in_degree[edge.dst_uuid],
        })
    return rows


def node_label(node):
    """沿用作者命令行优先的进程标签和网络流端点描述。"""
    attrs = node["attributes"]
    kind = TYPE_NAMES[node["node_type"]]
    if kind == "process":
        label = attrs.get("cmd") or attrs.get("path") or ""
    elif kind == "file":
        label = attrs.get("path") or ""
    else:
        label = network_endpoint(attrs, "src") + "->" + network_endpoint(attrs, "dst")
    return " ".join(str(label).split())


def network_endpoint(attrs, side):
    """端口非空时才添加冒号，沿用作者 SQL 标签长度语义。"""
    address, port = attrs.get(side + "_addr") or "", attrs.get(side + "_port")
    return str(address) + (":" + str(port) if port is not None and str(port) else "")


def vectorize(rows, vocabulary, db_vocabulary, partition):
    """批量构造作者事件、类型及计数/长度特征；未知类别保持全零。"""
    width = len(vocabulary) + 11 + len(db_vocabulary)
    matrix = np.zeros((len(rows), width), dtype=np.float32)
    for index, row in enumerate(rows):
        relation = vocabulary.get(row["event_type"])
        if relation is not None:
            matrix[index, relation] = 1
        offset = len(vocabulary)
        matrix[index, offset + TYPES.index(row["source_type"])] = 1
        matrix[index, offset + 3 + TYPES.index(row["dest_type"])] = 1
        matrix[index, offset + 6:offset + 11] = (
            np.log1p(row["dup_count"]), np.log1p(row["src_outdeg"]), np.log1p(row["dst_indeg"]),
            len(row["source_label"]), len(row["dest_label"]),
        )
        if partition in db_vocabulary:
            matrix[index, offset + 11 + db_vocabulary[partition]] = 1
    return matrix


def shared_windows(store, split):
    """批量读取共享正常窗口，不访问测试图或标签。"""
    with sqlite3.connect(f"file:{Path(store).resolve()}?mode=ro", uri=True) as db:
        for window_id, in db.execute("SELECT id FROM windows WHERE split=? ORDER BY start_ns,id", (split,)):
            values = db.execute(
                "SELECT e.id,e.src,e.dst,e.relation,e.ns,e.source_row_key,s.type,s.attrs,d.type,d.attrs "
                "FROM edges e JOIN nodes s ON s.uuid=e.src JOIN nodes d ON d.uuid=e.dst "
                "WHERE e.window_id=? ORDER BY e.ns,e.source_order", (window_id,),
            ).fetchall()
            nodes, edges = {}, []
            for edge_id, src, dst, relation, ns, row_key, src_type, src_attrs, dst_type, dst_attrs in values:
                nodes[src] = {"node_type": src_type, "attributes": json.loads(src_attrs)}
                nodes[dst] = {"node_type": dst_type, "attributes": json.loads(dst_attrs)}
                edges.append(Edge(edge_id=edge_id, src_uuid=src, dst_uuid=dst, relation=relation, event_ns=ns, source_row_key=row_key))
            if edges:
                yield event_rows(edges, nodes)


def train_ae(store, paths, partition, options, device):
    """正常 train 拟合事件词表与 AE，固定末轮后用完整正常 validation 校准。"""
    torch.manual_seed(SEED)
    torch.set_num_threads(execution_settings()["detector_training"]["cpu_threads"])
    vocabulary = sorted({row["event_type"] for rows in shared_windows(store, "train") for row in rows})
    vocabulary = {name: index for index, name in enumerate(vocabulary)}
    databases = {partition: 0} if options["database_feature"] else {}
    model = ProvSeekAE(len(vocabulary) + 11 + len(databases), options["hidden"], options["bottleneck"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=options["learning_rate"], weight_decay=options["weight_decay"])
    losses = []
    for epoch in range(options["epochs"]):
        model.train()
        loss_sum, count = 0.0, 0
        for rows in shared_windows(store, "train"):
            values = torch.from_numpy(vectorize(rows, vocabulary, databases, partition)).to(device)
            for indices in torch.randperm(len(values), device=device).split(options["batch_size"]):
                batch = values[indices]
                optimizer.zero_grad()
                loss = (model(batch) - batch).square().mean()
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(batch)
                count += len(batch)
        losses.append({"epoch": epoch + 1, "loss": loss_sum / count})
        print(json.dumps(losses[-1]), flush=True)
    model.eval()
    maximum, count = None, 0
    for rows in shared_windows(store, "validation"):
        scores = score_rows(model, vectorize(rows, vocabulary, databases, partition), options["batch_size"], device)
        maximum = max(maximum if maximum is not None else -float("inf"), float(scores.max()))
        count += len(scores)
    if maximum is None:
        raise ValueError("ProvSeek requires nonempty benign validation windows")
    paths.model_weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "vocabulary": vocabulary, "db_vocabulary": databases,
                "partition": partition, "options": options}, paths.model_weights)
    atomic_json(paths.calibration, {"threshold": maximum, "rule": "score > max_benign_validation", "events": count})
    atomic_json(paths.results / "fit.json", {"losses": losses, "selection": "fixed_final_epoch", "validation_events": count})


def load_ae(paths, device):
    """装载本项目训练的冻结 AE，不读取作者附带权重。"""
    checkpoint = torch.load(paths.model_weights, map_location="cpu", weights_only=True)
    options = checkpoint["options"]
    width = len(checkpoint["vocabulary"]) + 11 + len(checkpoint["db_vocabulary"])
    model = ProvSeekAE(width, options["hidden"], options["bottleneck"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    threshold = json.loads(paths.calibration.read_text())["threshold"]
    return model, checkpoint, threshold


def score_rows(model, matrix, batch_size, device):
    """按批返回作者均方重构误差，供同窗查询复用。"""
    scores = []
    with torch.no_grad():
        for start in range(0, len(matrix), batch_size):
            values = torch.from_numpy(matrix[start:start + batch_size]).to(device)
            scores.append((model(values) - values).square().mean(dim=1).cpu().numpy())
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)
