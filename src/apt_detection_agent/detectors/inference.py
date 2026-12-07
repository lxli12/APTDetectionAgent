"""原生检测器评分与冻结模型加载。"""

from __future__ import annotations

from bisect import bisect_right
from importlib import import_module
from math import isfinite

import torch

from apt_detection_agent.utils.storage import load_tensor_artifact


def score_is_anomalous(row, thresholds):
    """原生分组选择优先；只有原生标量规则才比较分数阈值。"""
    if "is_anomalous" in row:
        return row["is_anomalous"]
    cutoff = thresholds[row["node_type"]] if isinstance(thresholds, dict) else thresholds
    return row["score"] > cutoff


def ocr_scores(model, features, progress_label=None):
    """离线与实时共用模型前向；不访问保存的评分，也不更新权重/中心/半径。"""
    with torch.no_grad():
        values = model.decision_function(features, progress_label=progress_label)
    return values.detach().cpu().tolist()


def ocr_score_rows(values, metadata, calibration):
    """图窗口完成时发布节点分数，证据与全部依赖事件分别保存。"""
    if len(values) != len(metadata["node_uuids"]) or not all(isfinite(v) for v in values):
        raise ValueError("invalid reconstruction scores/lineage")
    rows = []
    for index, (node, value) in enumerate(zip(metadata["node_uuids"], values)):
        kind = metadata["node_types"][index]
        reference = calibration[kind]
        rows.append(
            {
                "node_uuids": [node],
                "node_type": kind,
                "edge_ids": metadata["edge_ids_by_node"][node],
                "required_edge_ids": metadata["input_edge_ids"],
                "event_ns": metadata["event_time_max"],
                "score_event_time": metadata["event_time_max"],
                "event_time_min": metadata["event_time_min"],
                "event_time_max": metadata["event_time_max"],
                "available_ns": metadata["available_ns"],
                "score": value,
                "percentile": bisect_right(reference, value) / len(reference),
            }
        )
    return rows


def load_ocr_model(descriptor):
    """只加载冻结资源；训练代码不属于工具进程的依赖。"""
    weights = load_tensor_artifact(descriptor["resources"]["weights"]["path"], map_location="cpu", weights_only=False)
    profile = descriptor["profile"]
    model_type = import_module("apt_detection_agent.detectors.models.ocr_apt").TypedOCRAPTModel
    model = model_type(profile, descriptor["device"])
    model.restore(weights)
    return model
