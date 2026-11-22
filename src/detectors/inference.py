"""原生检测器评分、正常训练参考及取证比较。"""

# 模块关系：原生检测器评分、正常训练参考及取证比较。

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
import json
import math

from env.tools.feedback import ContractError
from storage import digest, load_tensor_artifact


# 输入：row：当前处理的一条记录或序列元素。
#       thresholds：方法规定的异常阈值或分组阈值集合。
# 返回：row['is_anomalous']；或 row['score'] > cutoff。
def score_is_anomalous(row, thresholds):
    """原生分组选择优先；只有原生标量规则才比较分数阈值。"""
    if "is_anomalous" in row:
        return row["is_anomalous"]
    cutoff = (
        thresholds[row["node_type"]] if isinstance(thresholds, dict) else thresholds
    )
    return row["score"] > cutoff


# ── 原生批次评分转换 ──
# 用途：离线评分与流式推理共用同一原生批次到评分行的转换。
# 输入：edges：当前图窗口的事件边集合。
#       scores：检测器输出的异常分数；不是恶意标签或置信概率。
#       calibration：由验证划分产生的分数分布和阈值。
#       template_id：当前检测器或算法实现标识。
#       required：必须具备的字段或评分依赖集合。
#       event_max：评分依赖中的最大事件时间，UTC 纳秒。
#       boundary：当前允许公开数据的 UTC 纳秒上界，右端不含。
#       batch_index：原生计算批次编号，不是 Agent 窗口序号。
# 返回：rows。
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
        if template_id == "orthrus":
            rows.extend({**row, "node_uuids": [node]} for node in row["node_uuids"])
        else:
            rows.append(row)
    if template_id == "orthrus":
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
# 类型职责：正常训练活动参考，供 compare_normal_profile 取证比较使用。
class NormalReference:
    """正常训练活动参考，供 compare_normal_profile 取证比较使用。"""

    # 用途：初始化 NormalReference 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：partition：数据分区标识；不能与其他分区的资源混用。
    #       interval_ns：数据窗口跨度，单位由命名约定为纳秒。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, partition, interval_ns):
        self.partition, self.interval_ns = partition, interval_ns

    # 用途：逐窗口拟合精确统计以限制内存占用。
    # 输入：windows：按时间排列的窗口输入序列。
    #       scratch：阶段临时计算目录。
    #       progress：进度回调或显示控制；默认 None。
    # 返回：self.profile。
    # 状态：更新实例字段 profile, feature_distributions。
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
# 用途：构建可供查询工具使用的冻结统计参考。
# 输入：profile：方法配置、执行配置或正常统计参照，按当前组件区分。
#       source：来源对象／源实体与目标实体，具体结构由调用点决定。
#       seed：实验随机种子。
#       feature_distributions：正常训练窗口中各统计特征的分布。
# 返回：字典（profile_hash）。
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


# 用途：校验统计参考的身份与适用范围。
# 输入：body：待编码、解析或提交的结构化正文。
#       partition：数据分区标识；不能与其他分区的资源混用。
# 返回：body。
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


# 用途：提取当前可见事件中的节点出边活动特征。
# 输入：edges：当前图窗口的事件边集合。
#       profile：方法配置、执行配置或正常统计参照，按当前组件区分。
# 返回：字典（event_count, fanout, rarity, destination_novelty）。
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


# 用途：比较当前活动与冻结正常参考分布。
# 输入：edges：当前图窗口的事件边集合。
#       reference：只由正常训练数据拟合的参照统计或模型资源。
#       requested：模型原始提议或服务响应，不应在补全时原地改写。
#       coverage：查询或特征处理的覆盖范围及截断说明。
# 返回：字典（current, reference, profile_hash, coverage）。
def compare_reference(edges, reference, requested, coverage, *, measured=None):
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


# ── 重构模型评分与权重加载 ──
# 输入：template：当前检测器或算法实现标识。
#       model：神经网络模型或服务端模型标识；具体类型由当前适配器决定。
#       features：当前模型或预处理阶段使用的图／特征对象。
# 返回：values.detach().cpu().tolist()。
def reconstruction_scores(template, model, features):
    """离线与实时共用模型前向；不访问保存的评分，也不更新权重/中心/半径。"""
    import torch

    with torch.no_grad():
        if template == "ocr_apt":
            values = model.decision_function(features)
        elif template == "nodlink":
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


# 输入：values：待转换、校验或计算的输入值。
#       metadata：与输入成员顺序和来源对应的元数据。
#       calibration：由验证划分产生的分数分布和阈值。
# 返回：rows。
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


# 输入：descriptor：冻结的推理资源和运行参数描述。
# 返回：model。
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
    if descriptor["template_id"] == "ocr_apt":
        model = TypedOCRAPTModel(**profile)
        model.restore(weights)
    else:
        device = profile.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        model = NODLINKModel(device=device).to(device)
        model.load_state_dict(weights["state_dict"])
        model.eval()
    return model
