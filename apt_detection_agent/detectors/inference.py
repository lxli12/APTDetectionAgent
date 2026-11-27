"""原生检测器评分、正常训练参考及取证比较。"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
import json
from math import isfinite
import math
from pathlib import Path

import torch

from apt_detection_agent.detectors.models.ocr_apt import TypedOCRAPTModel
from apt_detection_agent.environment.tools.feedback import ContractError
from apt_detection_agent.utils.storage import digest, load_tensor_artifact


def score_is_anomalous(row, thresholds):
    """原生分组选择优先；只有原生标量规则才比较分数阈值。"""
    if "is_anomalous" in row:
        return row["is_anomalous"]
    cutoff = (
        thresholds[row["node_type"]] if isinstance(thresholds, dict) else thresholds
    )
    return row["score"] > cutoff


# 提供分区内的确定性活动统计、参考比较与异常校准。


# 管理正常训练活动分布与辅助异常评分。
class NormalReference:
    """正常训练活动参考，供 compare_normal_profile 取证比较使用。"""

    def __init__(self, partition, interval_ns):
        """固定正常参考所属分区和统计窗口长度。"""
        self.partition, self.interval_ns = partition, interval_ns

    def fit_windows(self, windows, scratch, progress=None):
        """逐窗汇总正常训练活动；流结束后再用完整训练频率计算参考分布。"""

        scratch = Path(scratch)
        relations, destinations = Counter(), Counter()
        previous = None
        count_windows, count_edges = 0, 0
        owned = False
        try:
            with scratch.open("x") as stream:
                owned = True
                for start, end, edges in windows:
                    if start >= end or previous is not None and start < previous:
                        raise ValueError(
                            "normal fit windows must be ordered and nonoverlapping"
                        )
                    previous = end
                    counts, fanout, patterns = (
                        Counter(),
                        defaultdict(set),
                        defaultdict(Counter),
                    )
                    for edge in edges:
                        if not start <= edge.event_ns < end:
                            raise ValueError("normal fit edge outside window")
                        relations[edge.relation] += 1
                        destinations[edge.dst_uuid] += 1
                        counts[edge.src_uuid] += 1
                        fanout[edge.src_uuid].add(edge.dst_uuid)
                        patterns[edge.src_uuid][edge.relation] += 1
                        count_edges += 1
                    for node, count in counts.items():
                        stream.write(
                            json.dumps(
                                [count, len(fanout[node]), dict(patterns[node])],
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                    count_windows += 1
                    if progress:
                        progress(
                            {
                                "phase": "normal_fit",
                                "windows": count_windows,
                                "edges": count_edges,
                            }
                        )
            if not relations:
                raise ValueError("empty normal profile")
            total = sum(relations.values())
            features = {
                name: []
                for name in ("event_count", "fanout", "rarity", "destination_novelty")
            }
            with scratch.open() as stream:
                for line in stream:
                    count, fan, pattern = json.loads(line)
                    features["event_count"].append(count)
                    features["fanout"].append(fan)
                    features["rarity"].append(
                        sum(n * (1 - relations[r] / total) for r, n in pattern.items())
                        / count
                    )
                    features["destination_novelty"].append(0.0)
            self.profile = {
                "partition": self.partition,
                "interval_ns": self.interval_ns,
                "relation_counts": dict(relations),
                "destination_counts": dict(destinations),
                "total": total,
                "window_counts": sorted(features["event_count"]),
                "window_fanout": sorted(features["fanout"]),
                "fit_split": "train",
            }
            self.feature_distributions = features
            return self.profile
        finally:
            if owned:
                scratch.unlink(missing_ok=True)


def reference_profile(profile, source, feature_distributions):
    """封装统计分布、训练来源及固定参考身份。"""
    body = {
        "profile_kind": "auxiliary_outgoing_entity_window_statistics",
        "partition": profile["partition"],
        "fit_split": "train",
        "interval_ns": profile["interval_ns"],
        "source": source,
        "profile": profile,
        "features": {
            name: {
                "values": sorted(values),
                "sample_size": len(values),
                "source": {
                    "split": "train",
                    "sampling_unit": "active source entity / fixed window",
                    "snapshot_id": source["snapshot_id"],
                },
            }
            for name, values in feature_distributions.items()
        },
    }
    return {**body, "profile_hash": digest(body)}


def validate_reference(body, partition):
    """验证正常参考的分区、训练来源、窗口和排序分布。"""
    if body["fit_split"] != "train":
        raise ValueError("normal reference requires training data")
    if (
        body.get("partition") != partition
        or body.get("profile", {}).get("partition") != partition
    ):
        raise ValueError("normal profile partition mismatch")
    if digest({k: v for k, v in body.items() if k != "profile_hash"}) != body.get(
        "profile_hash"
    ):
        raise ValueError("normal profile checksum mismatch")
    if (
        body["interval_ns"] <= 0
        or body["profile"]["interval_ns"] != body["interval_ns"]
    ):
        raise ValueError("invalid profile window")
    for feature in body["features"].values():
        values = feature["values"]
        if (
            feature["sample_size"] != len(values)
            or values != sorted(values)
            or feature["source"]["split"] != "train"
        ):
            raise ValueError("invalid normal reference distribution")
    return body


# 工具合同与计算共用同一组正常活动特征。
BASELINE_FEATURES = ("event_count", "fanout", "rarity", "destination_novelty")


def current_features(edges, profile):
    """计算当前出向活动统计，稀有度和新目的地只参照正常训练资源。"""
    total = max(1, profile["total"])
    return {
        "event_count": len(edges),
        "fanout": len({e.dst_uuid for e in edges}),
        "rarity": (
            sum(
                1 - profile["relation_counts"].get(e.relation, 0) / total for e in edges
            )
            / len(edges)
            if edges
            else None
        ),
        "destination_novelty": (
            sum(e.dst_uuid not in profile["destination_counts"] for e in edges)
            / len(edges)
            if edges
            else None
        ),
    }


def compare_reference(edges, reference, requested, coverage, *, measured=None):
    """报告指定活动特征与正常参考的差异及比较覆盖范围。"""
    if not requested or any(x not in BASELINE_FEATURES for x in requested):
        raise ContractError("baseline_feature_unsupported")
    valid = bool(reference)
    measured = (
        measured
        if measured is not None
        else (
            current_features(edges, reference["profile"])
            if valid
            else {"event_count": len(edges), "fanout": len({e.dst_uuid for e in edges})}
        )
    )
    output = {}
    # 逐项计算请求特征与冻结正常参考的差异。
    for label in requested:
        name = label
        distribution = reference.get("features", {}).get(name, {}) if valid else {}
        values = distribution.get("values", [])
        current = measured.get(name)
        sufficient = (
            bool(values)
            and current is not None
            and not coverage["truncated"]
            and coverage["end_ns"] - coverage["start_ns"] == reference["interval_ns"]
        )

        quantiles = (
            {
                key: values[max(0, math.ceil(q * len(values)) - 1)]
                for key, q in [("p50", 0.5), ("p90", 0.9), ("p99", 0.99)]
            }
            if values
            else {}
        )
        output[label] = {
            "current": current,
            "sample_size": len(values),
            "normal_quantiles": quantiles,
            "normal_percentile": (
                bisect_right(values, current) / len(values) if sufficient else None
            ),
            "insufficient_reference": not bool(values),
            "comparison_complete": sufficient,
            "distribution_source": distribution.get("source"),
            "reference_scope": "active outgoing entity windows",
        }
    return {
        "current": {name: item["current"] for name, item in output.items()},
        "reference": output,
        "profile_hash": reference.get("profile_hash") if valid else None,
        "coverage": coverage,
    }


def ocr_scores(model, features):
    """离线与实时共用模型前向；不访问保存的评分，也不更新权重/中心/半径。"""
    with torch.no_grad():
        values = model.decision_function(features)
    return values.detach().cpu().tolist()


def ocr_score_rows(values, metadata, calibration):
    """图窗口完成时发布节点分数，证据与全部依赖事件分别保存。"""
    if len(values) != len(metadata["node_uuids"]) or not all(
        isfinite(v) for v in values
    ):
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
    weights = load_tensor_artifact(
        descriptor["resources"]["weights"]["path"],
        map_location="cpu",
        weights_only=False,
    )
    profile = descriptor["profile"]
    model = TypedOCRAPTModel(profile, descriptor["device"])
    model.restore(weights)
    return model
