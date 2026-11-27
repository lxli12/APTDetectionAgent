"""OCR-APT 关系度与空闲时间特征，统一使用共享图的纳秒时间和事件词表。

计算顺序来自 CoDS-GCS/OCR-APT d927daf6 的 encode_to_PyG.py；
关系列固定为公开词表，时间缩放范围只在正常训练窗口拟合。
"""

from itertools import product

import pandas as pd
from sklearn.preprocessing import normalize
import torch
from torch_geometric.data import Data

from apt_detection_agent.preprocessing.events import validate_view, view_manifest
from apt_detection_agent.utils.storage import digest, file_hash

TIME_COLUMNS = ("avg_idle_time", "max_idle_time", "min_idle_time")
NODE_TYPES = ("file", "netflow", "subject")


def ocr_features(view, time_bounds):
    """固定关系列并复用训练时间范围，构建含反向关系的类型图张量。"""

    nodes, edges = validate_view(view)
    frame = edge_frame(edges)
    columns = relation_columns(view["relation_vocabulary"])
    columns = [*columns, *TIME_COLUMNS]
    features = feature_statistics(frame, columns[:-3], time_bounds).set_index(
        "node_uuid"
    )
    node_ids = sorted(node.node_uuid for node in nodes)
    matrix = features.reindex(index=node_ids, columns=columns, fill_value=0).to_numpy(
        dtype="float32"
    )
    indexes = {node: i for i, node in enumerate(node_ids)}
    types = {node.node_uuid: node.node_type for node in nodes}
    type_ids = {name: i for i, name in enumerate(("subject", "file", "netflow"))}
    relations = {
        relation: i
        for i, relation in enumerate(
            typed_relation_vocabulary(view["relation_vocabulary"])
        )
    }
    forward_types = [
        relations[(types[e.src_uuid], e.relation, types[e.dst_uuid])] for e in edges
    ]
    src = [indexes[e.src_uuid] for e in edges]
    dst = [indexes[e.dst_uuid] for e in edges]
    data = Data(
        x=torch.tensor(matrix),
        edge_index=torch.tensor(
            [
                src + dst,
                dst + src,
            ],
            dtype=torch.long,
        ),
        edge_attr=torch.tensor(
            forward_types + [kind + len(relations) for kind in forward_types],
            dtype=torch.long,
        ),
        active_mask=torch.ones(len(nodes), dtype=torch.bool),
        node_type=torch.tensor([type_ids[types[node]] for node in node_ids]),
    )
    manifest = view_manifest(
        view,
        node_ids,
        digest(
            {
                "extractor": file_hash(__file__),
                "columns": columns,
                "normalization": "original_l2_and_idle_time",
                "time_bounds": time_bounds,
            }
        ),
    )
    return data, manifest


def fit_time_bounds(views):
    """拟合正常训练窗口的时间列范围，供全部数据角色统一变换。"""
    bounds = {column: [float("inf"), float("-inf")] for column in TIME_COLUMNS}
    for view in views:
        _, edges = validate_view(view)
        values = feature_statistics(
            edge_frame(edges), relation_columns(view["relation_vocabulary"])
        )
        for column in TIME_COLUMNS:
            series = values[column] if column in values else pd.Series([0.0])
            bounds[column][0] = min(bounds[column][0], float(series.min()))
            bounds[column][1] = max(bounds[column][1], float(series.max()))
    return bounds


def typed_relation_vocabulary(relations):
    """固定公开类型与操作的组合，避免未来事件改变网络维度。"""
    return list(product(NODE_TYPES, sorted(relations), NODE_TYPES))


def relation_columns(relations):
    """按公开关系顺序为每个操作建立出度、入度两列。"""
    return [
        direction + relation.replace("EVENT_", "").lower()
        for relation in relations
        for direction in ("out_", "in_")
    ]


def edge_frame(edges):
    """将已校验事件转为特征计算使用的固定表格。"""
    return pd.DataFrame(
        [(e.src_uuid, e.dst_uuid, e.relation, e.event_ns) for e in edges],
        columns=["source-id", "destination-id", "edge-type", "timestamp"],
    )


def feature_statistics(frame, columns, time_bounds=None):
    """统计关系度和四舍五入后的秒级空闲时间，按原顺序去零列与归一化。"""
    nodes = set(frame["source-id"]) | set(frame["destination-id"])
    values = {node: dict.fromkeys(columns, 0) for node in nodes}
    timestamps = {node: [] for node in nodes}
    for source, target, relation, timestamp in frame.itertuples(index=False, name=None):
        operation = relation.replace("EVENT_", "").lower()
        values[source]["out_" + operation] += 1
        values[target]["in_" + operation] += 1
        timestamps[source].append(timestamp)
        timestamps[target].append(timestamp)
    for node, times in timestamps.items():
        gaps = pd.Series(sorted(times)).diff().dropna() / 1_000_000_000
        values[node].update(
            zip(
                TIME_COLUMNS,
                (
                    int(round(value)) if not gaps.empty else 0
                    for value in (gaps.mean(), gaps.max(), gaps.min())
                ),
            )
        )
    result = pd.DataFrame.from_dict(values, orient="index")
    result = result.loc[:, (result != 0).any(axis=0)].fillna(0)
    if time_bounds is not None and not result.empty:
        actions = [column for column in columns if column in result]
        result[actions] = normalize(result[actions], norm="l2", axis=1)
        for column in TIME_COLUMNS:
            if column in result:
                low, high = time_bounds[column]
                result[column] = (result[column] - low) / max(high - low, 1)
    return result.rename_axis("node_uuid").reset_index()
