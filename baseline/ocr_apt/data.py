"""将项目公开溯源图接入 OCR-APT；不重新解析原始日志，不改 UUID。

SQLite 仅作本次完整系统的图查询后端，代替官方 GraphDB 存储；
模型仍读取完整类型图，事件边不按来源窗口分别训练。
"""

from types import SimpleNamespace
import sqlite3

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data

from apt_detection_agent.preprocessing.features.ocr_apt import (
    ocr_feature_engineering,
    typed_relation_vocabulary,
    NODE_TYPES,
)
from apt_detection_agent.preprocessing.datasets import public_dataset
from baseline.common import (
    TYPE_NAMES as TYPE_NAMES,
    NATIVE_TYPES,
    source_index as source_index,
    build_graph_store as build_graph_store,
)

__all__ = ["TYPE_NAMES", "source_index", "build_graph_store", "read_graph", "masks"]


def read_graph(store, roles, feature_config, columns=None, *, partition):
    """官方关系度数/时间特征、类型关系及反向边；图输入沿用项目关系白名单。"""
    public_dataset(partition)
    with sqlite3.connect(store) as db:
        mask = sum(roles)
        nodes = pd.read_sql_query(
            "SELECT uuid,type,attrs,roles FROM nodes WHERE (roles & ?) != 0 ORDER BY type,uuid",
            db,
            params=(mask,),
        )
        edges = pd.read_sql_query(
            'SELECT src AS "source-id",dst AS "destination-id",relation AS "edge-type",ns AS timestamp FROM edges WHERE (role & ?) != 0 ORDER BY ns,id',
            db,
            params=(mask,),
        )
    types = NODE_TYPES
    typed_relations = typed_relation_vocabulary(
        ["EVENT_" + relation.upper() for relation in feature_config["relations"]]
    )
    uuids = nodes.uuid.tolist()
    mapping = {u: i for i, u in enumerate(uuids)}
    relations = feature_config["relations"]
    args = SimpleNamespace(
        dataset="tc3",
        # Public event exports normalize every partition's timestamps to ns.
        host=partition,
        get_timestamps_features=True,
        get_idle_time=True,
        get_cumulative_active_time=False,
        get_lifespan=False,
        timestamps_in_minutes=False,
        fill_with_mean=False,
        normalize_features=True,
    )
    ordered_features = [
        direction + relation for relation in relations for direction in ("out_", "in_")
    ]
    features = ocr_feature_engineering(args, edges, ordered_features).set_index(
        "node_uuid"
    )
    if columns is None:
        columns = features.columns.tolist()
    features = features.reindex(index=uuids, columns=columns, fill_value=0).fillna(0)
    x = torch.tensor(features.to_numpy(dtype=np.float32), dtype=torch.float32)
    del features
    type_index = {t: i for i, t in enumerate(types)}
    node_type = torch.tensor(
        [type_index[NATIVE_TYPES[t]] for t in nodes.type], dtype=torch.long
    )
    src = edges["source-id"].map(mapping).to_numpy(dtype=np.int64)
    dst = edges["destination-id"].map(mapping).to_numpy(dtype=np.int64)
    relation_index = {r: i for i, r in enumerate(typed_relations)}
    node_types = dict(zip(nodes.uuid, nodes.type.map(NATIVE_TYPES)))
    edge_type = np.array(
        [
            relation_index[(node_types[a], r, node_types[b])]
            for a, b, r in zip(
                edges["source-id"], edges["destination-id"], edges["edge-type"]
            )
        ],
        dtype=np.int64,
    )
    count = len(typed_relations)
    graph = Data(
        x=x,
        edge_index=torch.tensor(
            np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])])
        ),
        edge_attr=torch.tensor(
            np.concatenate([edge_type, edge_type + count]), dtype=torch.long
        ),
        node_type=node_type,
    )
    graph.y = torch.zeros((len(uuids), 1), dtype=torch.bool)
    return graph, nodes, columns, 2 * count


def masks(nodes, protocol, seed, truth=frozenset(), validation_fraction=0.15):
    """正常协议保留时间角色；official 单独保留作者节点优先级与标签划分。"""
    roles = nodes.roles.to_numpy()
    if protocol == "normal_validation":
        return tuple(
            torch.tensor((roles & bit) != 0, dtype=torch.bool) for bit in (1, 2, 4)
        )
    train = (roles & 1 != 0) & (roles & 4 == 0)
    test = roles & 4 != 0
    valid = (roles & 2 != 0) & ~test
    train &= ~valid
    if protocol == "official":
        valid = np.zeros(len(nodes), dtype=bool)
        for kind in sorted(nodes.type.unique()):
            indices = np.flatnonzero(test & (nodes.type.to_numpy() == kind))
            if len(indices) < 2:
                raise ValueError(f"Not enough evaluation nodes for {kind}")
            labels = np.array([nodes.iloc[i].uuid in truth for i in indices])
            _, counts = np.unique(labels, return_counts=True)
            held, val = train_test_split(
                indices,
                test_size=validation_fraction,
                random_state=seed,
                stratify=labels if len(counts) > 1 and counts.min() > 1 else None,
            )
            test[val] = False
            valid[val] = True
        train &= ~nodes.uuid.isin(truth).to_numpy()
    elif protocol != "normal_validation":
        raise ValueError("validation protocol must be explicitly selected")
    return tuple(torch.tensor(a, dtype=torch.bool) for a in (train, valid, test))
