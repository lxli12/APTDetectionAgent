"""评分读取、数值比较和统计检测计算。"""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
import json
import math

from config import CANDIDATE_METADATA, CORE
from detectors.artifacts import iter_visible_rows
from storage import digest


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


# 将冻结检测器超阈值评分转换为资格评估用节点预测。


# ── 已发布评分的节点归约 ──
# 读取部署评分并汇总严格超过阈值的原始节点 UUID。
def deployed_node_predictions(
    artifact, visible_until_exclusive, released_edge_ids=None
):
    template = artifact["template_id"]
    if artifact.get("production_data") is True:
        from detectors.artifacts import load_deployment

        verified, _ = load_deployment(artifact["deployment_manifest"])
        if verified != artifact:
            raise ValueError("baseline deployment differs")
    if template not in {*CORE, *CANDIDATE_METADATA, "statistical_profile"}:
        raise ValueError("baseline template has no registered node reduction")
    if artifact["score_hash"] != digest(artifact.get("rows", artifact.get("shards"))):
        raise ValueError("score artifact changed")
    if not artifact.get("weights_hash") or not artifact.get("calibration_hash"):
        raise ValueError(
            "baseline requires deployed weights and benign-calibration identity"
        )
    threshold = artifact["threshold"]
    if not isfinite(threshold):
        raise ValueError("invalid deployed threshold")
    predictions, first_available = set(), {}
    # 只从当前可见且严格超阈值的评分提取预测节点。
    for row in iter_visible_rows(artifact, visible_until_exclusive):
        if (
            row["available_ns"] > visible_until_exclusive
            or row["event_ns"] >= visible_until_exclusive
        ):
            continue
        if (
            released_edge_ids is not None
            and not set(row["required_edge_ids"]) <= released_edge_ids
        ):
            continue
        if row["available_ns"] < row["event_ns"] or not isfinite(row["score"]):
            raise ValueError("invalid score time or value")
        if row["score"] <= threshold:
            continue
        for node in row["node_uuids"]:
            if not node.startswith("node:"):
                raise ValueError("baseline requires source UUID lineage")
            predictions.add(node)
            first_available[node] = min(
                first_available.get(node, row["available_ns"]), row["available_ns"]
            )
    return {
        "partition": artifact["partition"],
        "template_id": template,
        "predicted_nodes": sorted(predictions),
        "first_available_detection_ns": first_available,
        "threshold": threshold,
        "threshold_comparison": "strict_greater",
        "score_hash": artifact["score_hash"],
        "weights_hash": artifact["weights_hash"],
        "calibration_hash": artifact["calibration_hash"],
        "node_only": True,
    }


# 提供分区内的确定性活动统计、参考比较与异常校准。


# ── 统计参考拟合与评分 ──
# 管理正常训练活动分布与辅助异常评分。
class StatisticalProfile:
    """Deterministic partition-local auxiliary; no maliciousness inference."""

    def __init__(self, partition, interval_ns):
        self.partition, self.interval_ns = partition, interval_ns

    # 从训练事件拟合活动统计参考。
    def fit(self, train_edges, split_role="train"):
        if split_role != "train":
            raise ValueError("profile fit requires normal train")
        relations = Counter()
        destinations = Counter()
        counts = Counter()
        fanout = defaultdict(set)
        window_relations = defaultdict(Counter)
        for e in train_edges:
            relations[e.relation] += 1
            destinations[e.dst_uuid] += 1
            key = (e.src_uuid, e.event_ns // self.interval_ns)
            counts[key] += 1
            fanout[key].add(e.dst_uuid)
            window_relations[key][e.relation] += 1
        if not relations:
            raise ValueError("empty normal profile")
        self.profile = {
            "partition": self.partition,
            "interval_ns": self.interval_ns,
            "relation_counts": dict(relations),
            "destination_counts": dict(destinations),
            "total": sum(relations.values()),
            "window_counts": sorted(counts.values()),
            "window_fanout": sorted(len(x) for x in fanout.values()),
            "fit_split": "train",
        }
        self.feature_distributions = {
            "event_count": list(counts.values()),
            "fanout": [len(fanout[key]) for key in counts],
            "rarity": [
                sum(
                    number * (1 - relations[relation] / self.profile["total"])
                    for relation, number in window_relations[key].items()
                )
                / counts[key]
                for key in counts
            ],
            "destination_novelty": [0.0 for key in counts],
        }
        return self.profile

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

    # 计算单组活动特征相对于训练分布的偏离程度。
    def score(self, edges, seen=None):
        counts = Counter()
        fanout = defaultdict(set)
        rows = []
        seen = set() if seen is None else seen
        # 累积每个事件对节点活动统计的贡献。
        for e in edges:
            key = (e.src_uuid, e.event_ns // self.interval_ns)
            counts[key] += 1
            fanout[key].add(e.dst_uuid)
            p = self.profile
            rarity = 1 - p["relation_counts"].get(e.relation, 0) / p["total"]
            burst = bisect_right(p["window_counts"], counts[key]) / max(
                1, len(p["window_counts"])
            )
            fan = bisect_right(p["window_fanout"], len(fanout[key])) / max(
                1, len(p["window_fanout"])
            )
            novelty = float(e.dst_uuid not in p["destination_counts"])
            first = float(e.src_uuid not in seen)
            seen.add(e.src_uuid)
            rows.append(
                {
                    "event_ns": e.event_ns,
                    "score_event_time": e.event_ns,
                    "available_ns": e.event_ns,
                    "node_uuids": [e.src_uuid, e.dst_uuid],
                    "edge_ids": [e.edge_id],
                    "required_edge_ids": [e.edge_id],
                    "score": max(rarity, burst, fan, novelty),
                    "features": {
                        "burst": burst,
                        "rarity": rarity,
                        "fanout": fan,
                        "destination_novelty": novelty,
                        "first_seen_in_stream": first,
                    },
                }
            )
        return rows

    # 根据验证评分冻结辅助统计阈值。
    def calibrate(self, validation_edges, split_role="validation"):
        if split_role != "validation":
            raise ValueError("calibration requires benign validation")
        scores = sorted(r["score"] for r in self.score(validation_edges))
        if not scores:
            raise ValueError("empty benign calibration")
        self.calibration = scores
        return {
            "threshold": scores[-1],
            "sample_size": len(scores),
            "split": "validation",
        }

    # 按原生统计窗口生成带来源关联的评分。
    def score_stream(self, test_edges):
        rows = self.score(test_edges)
        for r in rows:
            r["percentile"] = bisect_right(self.calibration, r["score"]) / len(
                self.calibration
            )
        return {
            "partition": self.partition,
            "template_id": "statistical_profile",
            "rows": rows,
            "score_hash": digest(rows),
            "threshold": self.calibration[-1],
            "profile_hash": digest(self.profile),
        }


PROFILE_SCHEMA_VERSION = 1
FEATURE_ALIASES = {"burst": "event_count"}


# ── 统计基线对比 ──
# 构建可供查询工具使用的冻结统计参考。
def reference_profile(profile, source, seed, feature_distributions):
    body = {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "profile_kind": "auxiliary_outgoing_entity_window_statistics",
        "partition": profile["partition"],
        "fit_split": "train",
        "calibration_split": "validation",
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
    if (
        body.get("schema_version") != PROFILE_SCHEMA_VERSION
        or body.get("fit_split") != "train"
        or body.get("calibration_split") != "validation"
    ):
        raise ValueError("versioned train-only normal profile required")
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
    if not requested or any(
        FEATURE_ALIASES.get(x, x) not in BASELINE_FEATURES for x in requested
    ):
        raise ValueError("unsupported baseline feature")
    valid = bool(
        reference and reference.get("schema_version") == PROFILE_SCHEMA_VERSION
    )
    measured = (
        current_features(edges, reference["profile"])
        if valid
        else {"event_count": len(edges), "fanout": len({e.dst_uuid for e in edges})}
    )
    output = {}
    # 逐项计算请求特征与冻结正常参考的差异。
    for label in requested:
        name = FEATURE_ALIASES.get(label, label)
        distribution = reference.get("features", {}).get(name, {}) if valid else {}
        values = distribution.get("values", [])
        current = measured.get(name)
        sufficient = (
            bool(values)
            and current is not None
            and not coverage["truncated"]
            and not coverage["partial_window"]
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
    return [
        {
            "node_uuids": [node],
            "edge_ids": metadata["edge_ids_by_node"][node],
            "required_edge_ids": metadata["input_edge_ids"],
            "event_ns": metadata["event_time_max"],
            "score_event_time": metadata["event_time_max"],
            "event_time_min": metadata["event_time_min"],
            "event_time_max": metadata["event_time_max"],
            "available_ns": metadata["available_ns"],
            "score": value,
            "percentile": bisect_right(calibration, value) / len(calibration),
        }
        for node, value in zip(metadata["node_uuids"], values)
    ]


def load_reconstruction_model(descriptor):
    """只加载冻结资源；训练代码不属于工具进程的依赖。"""
    import torch
    from storage import load_tensor_artifact
    from detectors.models.ocr_apt import OCRAPTModel
    from detectors.models.nodlink import NODLINKModel

    weights = load_tensor_artifact(
        descriptor["resources"]["weights"]["path"],
        map_location="cpu",
        weights_only=False,
    )
    profile = descriptor["profile"]
    if descriptor["template_id"] == "ocrapt_local_subgraph":
        model = OCRAPTModel(**profile)
        model.num_nodes, model.in_dim = weights["num_nodes"], weights["in_dim"]
        model.batch_size = model.batch_size or model.num_nodes
        model.model = model.init_model(**model.kwargs)
        model.model.load_state_dict(weights["state_dict"])
        model.model.c = weights["center"].to(model.device)
        radius = weights["radius"]
        model.model.r = radius.to(model.device) if torch.is_tensor(radius) else radius
    else:
        device = profile.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        model = NODLINKModel(device=device).to(device)
        model.load_state_dict(weights["state_dict"])
        model.eval()
    return model
