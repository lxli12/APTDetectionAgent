"""将项目公开溯源图接入 OCR-APT；不重新解析原始日志，不改 UUID。

SQLite 仅作本次完整系统的图查询后端，代替官方 GraphDB 存储；
模型仍读取完整类型图，事件边不按 detector 的五分钟窗口分别训练。
"""

from pathlib import Path
from types import SimpleNamespace
import json
import sqlite3

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data

from preprocessing.features.ocr_apt import ocr_feature_engineering
from preprocessing.datasets import public_dataset
from storage import file_hash, atomic_json

TYPE_NAMES = {
    "process": "SUBJECT_PROCESS",
    "subject": "SUBJECT_PROCESS",
    "file": "FILE_OBJECT_FILE",
    "netflow": "NetFlowObject",
    "network": "NetFlowObject",
}


def source_index(run_path, partition):
    """引用已生成的公开事件，不复制旧权重或评分。"""
    run = json.loads(Path(run_path).read_text())
    candidates = []
    for item in run["artifacts"].values():
        path = Path(item["path"]) / "feature_views.json"
        if item["kind"] == "feature_source_views" and path.exists():
            index = json.loads(path.read_text())
            if index.get("partition") != partition:
                raise ValueError(
                    "Source graph partition differs from requested dataset"
                )
            if index.get("graph_mode") == "fixed" and all(
                index["views"].get(s) for s in ("train", "validation", "test")
            ):
                candidates.append(path)
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one complete public fixed-window source, got {len(candidates)}"
        )
    return candidates[0]


def build_graph_store(index_path, destination):
    """逐窗写入同一图；相同 UUID 跨日期共用节点，角色作为独立位标记。"""
    index_path, destination = Path(index_path), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    index = json.loads(index_path.read_text())
    db = sqlite3.connect(destination)
    db.executescript("""
    CREATE TABLE nodes(uuid TEXT PRIMARY KEY, type TEXT NOT NULL, attrs TEXT NOT NULL, roles INTEGER NOT NULL);
    CREATE TABLE edges(id TEXT PRIMARY KEY, src TEXT NOT NULL, dst TEXT NOT NULL, relation TEXT NOT NULL, ns INTEGER NOT NULL, role INTEGER NOT NULL);
    """)
    for role, bit in [("train", 1), ("validation", 2), ("test", 4)]:
        for i, ref in enumerate(index["views"][role]):
            path = Path(ref["path"])
            if not path.is_absolute():
                path = index_path.parent / path
            if file_hash(path) != ref["hash"]:
                raise ValueError(f"Changed source graph: {path.name}")
            view = json.loads(path.read_text())
            db.executemany(
                """INSERT INTO nodes VALUES(?,?,?,?) ON CONFLICT(uuid)
                DO UPDATE SET roles=nodes.roles | excluded.roles""",
                [
                    (
                        n["node_uuid"],
                        TYPE_NAMES.get(n["node_type"].lower(), n["node_type"]),
                        json.dumps(n.get("attributes", {})),
                        bit,
                    )
                    for n in view["nodes"]
                ],
            )
            db.executemany(
                "INSERT INTO edges VALUES(?,?,?,?,?,?)",
                [
                    (
                        e["edge_id"],
                        e["src_uuid"],
                        e["dst_uuid"],
                        e["relation"],
                        e["event_ns"],
                        bit,
                    )
                    for e in view["edges"]
                ],
            )
            db.commit()
            if i % 100 == 0:
                print(f'graph {role}: {i+1}/{len(index["views"][role])}', flush=True)
    db.executescript(
        "CREATE INDEX edges_src ON edges(src); CREATE INDEX edges_dst ON edges(dst); CREATE INDEX edges_role ON edges(role);"
    )
    db.close()
    atomic_json(
        destination.parent / "source.json",
        {
            "source_index": str(index_path),
            "source_index_hash": file_hash(index_path),
            "partition": index["partition"],
        },
        indent=2,
    )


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
    with sqlite3.connect(store) as db:
        types = [
            r[0] for r in db.execute("SELECT DISTINCT type FROM nodes ORDER BY type")
        ]
        typed_relations = list(
            db.execute(
                "SELECT DISTINCT s.type,e.relation,d.type FROM edges e JOIN nodes s ON e.src=s.uuid JOIN nodes d ON e.dst=d.uuid ORDER BY s.type,e.relation,d.type"
            )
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
    node_type = torch.tensor([type_index[t] for t in nodes.type], dtype=torch.long)
    src = edges["source-id"].map(mapping).to_numpy(dtype=np.int64)
    dst = edges["destination-id"].map(mapping).to_numpy(dtype=np.int64)
    relation_index = {r: i for i, r in enumerate(typed_relations)}
    node_types = dict(zip(nodes.uuid, nodes.type))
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
    """官方以测试节点优先移除同 UUID 训练节点；只有明确选择官方协议才使用标签划分。"""
    roles = nodes.roles.to_numpy()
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
