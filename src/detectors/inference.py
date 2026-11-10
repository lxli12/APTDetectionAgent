"""原生检测器评分、正常训练参考及取证比较。"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
import json
import math

from env.tools.feedback import ContractError
from storage import digest, load_tensor_artifact


def score_is_anomalous(row, thresholds):
    """原生分组选择优先；只有原生标量规则才比较分数阈值。"""
    if "is_anomalous" in row:
        return row["is_anomalous"]
    cutoff = (
        thresholds[row["node_type"]] if isinstance(thresholds, dict) else thresholds
    )
    return row["score"] > cutoff


# ── 原生批次评分转换 ──
# 离线评分与流式推理共用同一原生批次到评分行的转换。
def core_score_rows(
    edges, scores, calibration, template_id, required, event_max, boundary, batch_index
):
    """One shared representation for independent offline and online inference."""
    rows = []
    for edge, score in zip(edges, scores):
        row = {
            "event_ns": edge.event_ns,
            "score_event_time": edge.event_ns,
            "event_time_max": event_max,
            "available_ns": boundary,
            "available_until_exclusive": boundary,
            "batch_index": batch_index,
            "score": float(score),
            "percentile": bisect_right(calibration, score) / len(calibration),
            "node_uuids": [edge.src_uuid, edge.dst_uuid],
            "edge_ids": [edge.edge_id],
            "required_edge_ids": required,
        }
        if template_id == "orthrus_ano_temporal_node":
            rows.extend({**row, "node_uuids": [node]} for node in row["node_uuids"])
        else:
            rows.append(row)
    if template_id == "orthrus_ano_temporal_node":
        grouped = {}
        for row in rows:
            key = row["node_uuids"][0]
            if key not in grouped or row["score"] > grouped[key]["score"]:
                grouped[key] = row
        rows = list(grouped.values())
    return rows


# 提供分区内的确定性活动统计、参考比较与异常校准。


# ── 统计参考拟合与评分 ──
# 管理正常训练活动分布与辅助异常评分。
class NormalReference:
    """正常训练活动参考，供 compare_normal_profile 取证比较使用。"""

    def __init__(self, partition, interval_ns):
        self.partition, self.interval_ns = partition, interval_ns

    # 逐窗口拟合精确统计以限制内存占用。
    def fit_windows(self, windows, scratch, progress=None):
        """Exact fit with only one native window's entity sets resident at a time.

        The temporary summary lives beside the data-disk artifact. Global relation
        probabilities are applied after the train stream ends, never estimated
        from a prefix or from validation/test data.
        """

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


# ── 统计基线对比 ──
# 构建可供查询工具使用的冻结统计参考。
def reference_profile(profile, source, seed, feature_distributions):
    body = {
        "profile_kind": "auxiliary_outgoing_entity_window_statistics",
        "partition": profile["partition"],
        "fit_split": "train",
        "interval_ns": profile["interval_ns"],
        "seed": seed,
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
                    "dump_hash": source["dump_hash"],
                },
            }
            for name, values in feature_distributions.items()
        },
    }
    return {**body, "profile_hash": digest(body)}


# 校验统计参考的身份与适用范围。
def validate_reference(body, partition):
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


# 工具合同与计算共用同一组特征；别名只用于读取历史调用。
BASELINE_FEATURES = ("event_count", "fanout", "rarity", "destination_novelty")


# 提取当前可见事件中的节点出边活动特征。
def current_features(edges, profile):
    """Raw outgoing activity measures; reference probabilities are train-only."""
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


# 比较当前活动与冻结正常参考分布。
def compare_reference(edges, reference, requested, coverage):
    if not requested or any(x not in BASELINE_FEATURES for x in requested):
        raise ContractError("baseline_feature_unsupported")
    valid = bool(reference)
    measured = (
        current_features(edges, reference["profile"])
        if valid
        else {"event_count": len(edges), "fanout": len({e.dst_uuid for e in edges})}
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


# ── 重构模型评分与权重加载 ──
def reconstruction_scores(template, model, features):
    """离线与实时共用模型前向；不访问保存的评分，也不更新权重/中心/半径。"""
    import torch

    with torch.no_grad():
        if template == "ocrapt_local_subgraph":
            values = model.decision_function(features)
        elif template == "nodlink_process_reconstruction":
            model.eval()
            device = next(model.parameters()).device
            graphs = (
                features.to_data_list()
                if hasattr(features, "to_data_list")
                else [features]
            )
            values = torch.cat(
                [
                    ((graph.to(device).x - model(graph)) ** 2).sum(dim=1)
                    for graph in graphs
                ]
            )
        else:
            raise ValueError("unknown reconstruction model")
    return values.detach().cpu().tolist()


def reconstruction_rows(values, metadata, calibration):
    """图窗口完成时发布节点分数，证据与全部依赖事件分别保存。"""
    if len(values) != len(metadata["node_uuids"]) or not all(
        isfinite(v) for v in values
    ):
        raise ValueError("invalid reconstruction scores/lineage")
    rows = []
    for index, (node, value) in enumerate(zip(metadata["node_uuids"], values)):
        kind = metadata.get("node_types", [None] * len(values))[index]
        reference = calibration[kind] if isinstance(calibration, dict) else calibration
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


def load_reconstruction_model(descriptor):
    """只加载冻结资源；训练代码不属于工具进程的依赖。"""
    import torch

    # 神经网络依赖只在装载模型时引入；统计工具与监督启动器不加载 PyTorch。
    from detectors.models.nodlink import NODLINKModel
    from detectors.models.ocr_apt import TypedOCRAPTModel

    weights = load_tensor_artifact(
        descriptor["resources"]["weights"]["path"],
        map_location="cpu",
        weights_only=False,
    )
    profile = descriptor["profile"]
    if descriptor["template_id"] == "ocrapt_local_subgraph":
        model = TypedOCRAPTModel(**profile)
        model.restore(weights)
    else:
        device = profile.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        model = NODLINKModel(device=device).to(device)
        model.load_state_dict(weights["state_dict"])
        model.eval()
    return model
