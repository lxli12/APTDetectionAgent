"""调查效果、告警、证据、TTD及耗时、资源和实时性评价。"""

from __future__ import annotations

from collections import defaultdict
from math import ceil, isfinite, sqrt
from pathlib import Path
from statistics import mean, median, pstdev
import argparse
import json
import os
import socket
import struct
import sys

from evaluation.ground_truth import load_ground_truth
from storage import atomic_json, canonical, digest, file_hash

# 提供确定性矩形匹配、告警图匹配与训练用事件奖励。


# 使用匈牙利算法求取总权重最大的行列匹配。
def maximum_weight_matching(weights):
    """Return (row, column) assignments maximizing total weight.

    Rectangular Hungarian algorithm, O(min(n,m)^2 * max(n,m)). Empty/zero
    weights are supported; callers decide whether zero-weight edges are valid.
    Input order is the deterministic tie-break; no random seed is consumed.
    """
    if not weights or not weights[0]:
        return []
    original_rows, original_columns = len(weights), len(weights[0])
    if any(len(row) != original_columns for row in weights):
        raise ValueError("ragged assignment matrix")
    if any(not isfinite(value) for row in weights for value in row):
        raise ValueError("assignment weights must be finite")
    transpose = original_rows > original_columns
    matrix = [list(row) for row in zip(*weights)] if transpose else weights
    n, m = len(matrix), len(matrix[0])
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    owner, previous = [0] * (m + 1), [0] * (m + 1)
    # 逐行寻找增广路径以扩展最大权重匹配。
    for i in range(1, n + 1):
        owner[0] = i
        column = 0
        minimum, used = [float("inf")] * (m + 1), [False] * (m + 1)
        while True:
            used[column] = True
            row = owner[column]
            delta, next_column = float("inf"), 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                reduced = -matrix[row - 1][j - 1] - u[row] - v[j]
                if reduced < minimum[j]:
                    minimum[j], previous[j] = reduced, column
                if minimum[j] < delta:
                    delta, next_column = minimum[j], j
            for j in range(m + 1):
                if used[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    minimum[j] -= delta
            column = next_column
            if owner[column] == 0:
                break
        while column:
            predecessor = previous[column]
            owner[column] = owner[predecessor]
            column = predecessor
    pairs = [(owner[j] - 1, j - 1) for j in range(1, m + 1) if owner[j]]
    return sorted(
        (column, row) if transpose else (row, column) for row, column in pairs
    )


# 优先最大化匹配数量，再以节点交集大小区分方案。
def graph_matching(predictions, attacks):
    """Maximum cardinality first, intersection size only as a secondary score."""
    intersections = [[len(p & g) for g in attacks] for p in predictions]
    # One additional positive match must dominate every possible overlap sum.
    dominance = 1 + sum(max(row, default=0) for row in intersections)
    weights = [
        [dominance + overlap if overlap else 0 for overlap in row]
        for row in intersections
    ]
    return [(i, j) for i, j in maximum_weight_matching(weights) if intersections[i][j]]


# 通过 Dice 相似度和匹配计算训练用事件奖励。
def incident_reward(predicted_incidents, attack_node_sets):
    """v3 §11.2 soft Dice/Hungarian reward. Never report as a test metric."""
    predictions = [set(nodes) for nodes in predicted_incidents]
    attacks = [set(nodes) for nodes in attack_node_sets]
    if any(not nodes for nodes in attacks):
        raise ValueError("ground-truth attacks must contain nodes")
    if not attacks:
        return 0.0 if predictions else 1.0
    if not predictions:
        return 0.0
    scores = [
        [2 * len(p & g) / (len(p) + len(g)) for g in attacks] for p in predictions
    ]
    matched = sum(scores[i][j] for i, j in maximum_weight_matching(scores))
    # Equivalent to the harmonic mean of matched/n_pred and matched/n_attack.
    return 2 * matched / (len(predictions) + len(attacks))


# 校验预注册实验网格并汇总配置、分区与种子指标。


# 检查运行网格完整性后生成按配置与种子聚合的报告。
def build_report(config):
    partitions, seeds = config["partitions"], config["seeds"]
    if (
        not partitions
        or not seeds
        or len(set(partitions)) != len(partitions)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("prespecified partition/seed sets must be nonempty and unique")
    expected = {(partition, seed) for partition in partitions for seed in seeds}
    groups, inputs = defaultdict(dict), []
    # 加载每次运行并校验实验身份、分区和种子归属。
    for row in config["runs"]:
        key = (row["configuration"], row["execution_profile"])
        if row["execution_profile"] not in {"cold_integrated", "warm_cached"}:
            raise ValueError(
                "cold_integrated/warm_cached profile must be recorded explicitly"
            )
        identity = row["partition"], row["seed"]
        if identity not in expected or identity in groups[key]:
            raise ValueError("duplicate or unregistered partition/seed result")
        path = Path(row["metrics"])
        result = json.loads(path.read_text())
        metadata = result["metadata"]
        if (metadata["partition"], metadata["seed"]) != identity or metadata[
            "freeze_hash"
        ] != config["freeze_hash"]:
            raise ValueError("metric identity differs from report grid/freeze")
        profile = metadata.get("execution_profile")
        if profile != key[1] or metadata.get("warm_cached") is not (
            profile == "warm_cached"
        ):
            raise ValueError("report profile differs from measured run metadata")
        if not metadata.get("hardware_profile") or not metadata.get(
            "concurrency_profile"
        ):
            raise ValueError("report requires frozen hardware/concurrency identity")
        streaming = result.get("streaming", {})
        if streaming and any(
            streaming.get(k) != metadata[k]
            for k in (
                "execution_profile",
                "warm_cached",
                "hardware_profile",
                "concurrency_profile",
            )
        ):
            raise ValueError("efficiency metadata differs from recorded telemetry")
        groups[key][identity] = result
        inputs.append(
            {
                "configuration": key[0],
                "execution_profile": key[1],
                "partition": identity[0],
                "seed": identity[1],
                "metrics_hash": file_hash(path),
            }
        )
    output = []
    # 检查配置网格完整性后分别聚合分区和种子统计。
    for (name, cache), results in sorted(groups.items()):
        if set(results) != expected:
            raise ValueError(
                "incomplete run grid; do not silently drop failures or choose best seeds"
            )
        identities = {
            digest(
                {
                    k: value["metadata"][k]
                    for k in (
                        "execution_profile",
                        "hardware_profile",
                        "concurrency_profile",
                    )
                }
            )
            for value in results.values()
        }
        if len(identities) != 1:
            raise ValueError(
                "hardware/concurrency changed within one report configuration"
            )
        node_only = {value["metadata"]["node_only"] for value in results.values()}
        if len(node_only) != 1:
            raise ValueError("baseline capabilities differ within one configuration")
        per_seed = {
            str(seed): aggregate_partitions(
                [results[(partition, seed)] for partition in partitions]
            )
            for seed in seeds
        }
        per_partition = {
            partition: aggregate_seeds(
                {str(seed): results[(partition, seed)] for seed in seeds}
            )
            for partition in partitions
        }
        output.append(
            {
                "configuration": name,
                "execution_profile": cache,
                "warm_cached": cache == "warm_cached",
                "efficiency_table": (
                    "main" if cache == "cold_integrated" else "extension"
                ),
                "per_partition_across_seeds": per_partition,
                "per_seed_partition_aggregate": per_seed,
                "across_seeds": aggregate_seeds(per_seed),
            }
        )
    if not output:
        raise ValueError("empty report grid")
    return {
        "freeze_hash": config["freeze_hash"],
        "partitions": partitions,
        "seeds": seeds,
        "std_ddof": 0,
        "cold_integrated": [
            row for row in output if row["execution_profile"] == "cold_integrated"
        ],
        "warm_cached": [
            row for row in output if row["execution_profile"] == "warm_cached"
        ],
        "inputs": inputs,
    }


# 读取报告配置并写出实验汇总结果。
def report_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    atomic_json(args.output, build_report(json.loads(args.config.read_text())))


# 计算固定节点总体上的节点、攻击、告警图与检测延迟指标。


# 计算比例，并将无定义的除法结果表示为空值。
def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


# 汇总指标序列的分布统计。
def distribution(values):
    values = sorted(values)
    if not values:
        return {"min": None, "median": None, "p90": None, "max": None}
    return {
        "min": values[0],
        "median": median(values),
        "p90": values[ceil(0.9 * len(values)) - 1],
        "max": values[-1],
    }


# 从混淆矩阵计数计算分类指标。
def confusion_metrics(tp, fp, tn, fn):
    if any(not isinstance(n, int) or n < 0 for n in (tp, fp, tn, fn)):
        raise ValueError("confusion counts must be nonnegative integers")
    denominator = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": ratio(tp + tn, tp + fp + tn + fn),
        "mcc": ratio(tp * tn - fp * fn, denominator),
        "false_positive_nodes": fp,
    }


# 根据节点预测、真实标签与固定总体计算分类计数。
def node_metrics(universe, truth, prediction):
    universe, truth, prediction = set(universe), set(truth), set(prediction)
    if not truth <= universe or not prediction <= universe:
        raise ValueError(
            "submission or ground truth contains a node outside the test universe"
        )
    return confusion_metrics(
        len(prediction & truth),
        len(prediction - truth),
        len(universe - (prediction | truth)),
        len(truth - prediction),
    )


# 规范化告警历史记录以供评估使用。
def _record(value):
    return (
        value.model_dump(mode="json") if hasattr(value, "model_dump") else dict(value)
    )


# 整理待评估的告警集合。
def _alerts(values):
    alerts = [_record(value) for value in values]
    ids = [a["alert_id"] for a in alerts]
    if len(ids) != len(set(ids)):
        raise ValueError("final alert IDs must be unique")
    return sorted(
        (a for a in alerts if a["status"] == "active"), key=lambda a: a["alert_id"]
    )


# 按告警继承关系组织历史变更记录。
def _history_by_lineage(history):
    grouped = defaultdict(list)
    for value in history:
        record = _record(value)
        if record.get("valid") is False:
            raise ValueError("illegal alert history cannot be scored")
        grouped[record["alert_id"]].append(record)
    # 逐条告警继承链检查版本与生命周期顺序。
    for versions in grouped.values():
        versions.sort(key=lambda a: a["version"])
        if [v["version"] for v in versions] != list(range(1, len(versions) + 1)):
            raise ValueError("alert history must contain every version exactly once")
        previous = None
        retracted = False
        for version in versions:
            timestamp = version["updated_at"]
            if not isinstance(timestamp, int) or not isinstance(
                version["emitted_at"], int
            ):
                raise ValueError("alert times must be integer nanoseconds")
            if (
                version["emitted_at"] > timestamp
                or previous is not None
                and timestamp < previous
            ):
                raise ValueError("alert history times are inconsistent")
            if version["status"] not in {"active", "retracted"}:
                raise ValueError("unsupported alert status")
            if retracted:
                raise ValueError(
                    "re-emission after retraction requires a new alert lineage"
                )
            if version["emitted_at"] != versions[0]["emitted_at"]:
                raise ValueError("emitted_at must be stable within a lineage")
            retracted = version["status"] == "retracted"
            previous = timestamp
    return grouped


# 寻找最终命中持续成立的最早时间并计算检测延迟。
def time_to_detection(attacks, active_alerts, history, attack_starts):
    """Earliest start of a continuously valid final hit, not stale past hits."""
    grouped = _history_by_lineage(history)
    rows = []
    active_ids = {a["alert_id"] for a in active_alerts}
    expected_active = {
        key for key, values in grouped.items() if values[-1]["status"] == "active"
    }
    if active_ids != expected_active:
        raise ValueError("final active alerts differ from the complete alert history")
    for alert in active_alerts:
        final = grouped[alert["alert_id"]][-1]
        if (
            set(final["predicted_malicious_nodes"])
            != set(alert["predicted_malicious_nodes"])
            or final["version"] != alert["version"]
        ):
            raise ValueError("final alert does not match its latest history version")
    # 分别计算每个真实攻击的持续命中起点与延迟。
    for attack_id, nodes in sorted(attacks.items()):
        if attack_id not in attack_starts or not isinstance(
            attack_starts[attack_id], int
        ):
            raise ValueError(
                "every attack requires its official start in integer nanoseconds"
            )
        candidates = []
        for alert in active_alerts:
            if not set(alert["predicted_malicious_nodes"]) & nodes:
                continue
            versions = grouped[alert["alert_id"]]
            # A node-set update which removes the hit invalidates the earlier
            # detection, even if the same lineage acquires a hit again later.
            suffix = len(versions) - 1
            while suffix > 0 and (
                versions[suffix - 1]["status"] == "active"
                and set(versions[suffix - 1]["predicted_malicious_nodes"]) & nodes
            ):
                suffix -= 1
            first = versions[suffix]
            candidates.append(
                (first["updated_at"], alert["alert_id"], first["version"])
            )
        if candidates:
            timestamp, lineage, version = min(candidates)
            rows.append(
                {
                    "attack_id": attack_id,
                    "detected": True,
                    "alert_id": lineage,
                    "alert_version": version,
                    "first_valid_emitted_at_ns": timestamp,
                    "official_attack_start_ns": attack_starts[attack_id],
                    "ttd_seconds": (timestamp - attack_starts[attack_id]) / 1e9,
                }
            )
        else:
            rows.append(
                {
                    "attack_id": attack_id,
                    "detected": False,
                    "alert_id": None,
                    "alert_version": None,
                    "first_valid_emitted_at_ns": None,
                    "official_attack_start_ns": attack_starts[attack_id],
                    "ttd_seconds": None,
                }
            )
    timings = distribution([row["ttd_seconds"] for row in rows if row["detected"]])
    summary = {"ttd_" + name + "_seconds": value for name, value in timings.items()}
    summary["detected_attacks_with_ttd"] = sum(row["detected"] for row in rows)
    summary["missed_attacks"] = len(rows) - summary["detected_attacks_with_ttd"]
    return summary, rows


# 统计告警所引用的证据规模。
def _evidence_size(alert):
    nodes = set(alert.get("predicted_malicious_nodes", ())) | set(
        alert.get("anchor_nodes", ())
    )
    edges = set()
    for value in alert.get("evidence_edges", ()):
        edge = _record(value)
        edges.add(edge["edge_id"])
        nodes.update((edge["src_uuid"], edge["dst_uuid"]))
    return nodes, edges


# 将真实标签投影到预先冻结的完整图总体。
def evaluation_scope(universe, attacks):
    """Fixed graph population shared by Agent and baselines, independent of scores.

    References PIDSMaker node_evaluation.py at the pinned source commit: labels
    are assigned within the evaluated population. Unlike a method-specific score
    population, this project freezes one complete graph population for all methods.
    Original campaign sets remain intact for campaign-level reporting.
    """
    from storage import digest

    universe = set(universe)
    original = (
        set().union(*(set(nodes) for nodes in attacks.values())) if attacks else set()
    )
    truth = original & universe
    return truth, {
        "policy": "fixed_graph_population_v1",
        "universe_hash": digest(sorted(universe)),
        "source_nodes": len(universe),
        "original_gt_nodes": len(original),
        "evaluated_gt_nodes": len(truth),
        "excluded_gt_nodes": len(original - universe),
    }


# 评估单分区单种子的告警结果与完整历史。
def evaluate_run(
    universe, attacks, final_alerts, alert_history, attack_starts, usage=None
):
    """Score one partition and one seed. Inputs never reach Agent observations.

    attacks maps stable campaign IDs to node sets; attack_starts maps the same
    IDs to pinned official nanosecond starts. A complete alert history is
    required for TTD; detector-only predictions use evaluate_node_submission.
    """
    attacks = {key: set(nodes) for key, nodes in attacks.items()}
    if any(not nodes for nodes in attacks.values()):
        raise ValueError("empty ground-truth attack")
    from env.schemas import AGENT_WINDOW_NS

    for value in alert_history:
        record = _record(value)
        if any(record[key] % AGENT_WINDOW_NS for key in ("emitted_at", "updated_at")):
            raise ValueError(
                "alert timestamps must use released UTC quarter-hour boundaries"
            )
    active = _alerts(final_alerts)
    universe = set(universe)
    truth, scope = evaluation_scope(universe, attacks)
    predictions = [set(a["predicted_malicious_nodes"]) for a in active]
    prediction = set().union(*predictions) if predictions else set()
    node = node_metrics(universe, truth, prediction)
    attack_rows = [
        {
            "attack_id": key,
            "detected": bool(prediction & nodes),
            "node_coverage": len(prediction & nodes) / len(nodes),
        }
        for key, nodes in sorted(attacks.items())
    ]
    detected = sum(row["detected"] for row in attack_rows)
    attack = {
        "detected": detected,
        "total": len(attacks),
        "recall": ratio(detected, len(attacks)),
        "macro_node_coverage": ratio(
            sum(row["node_coverage"] for row in attack_rows), len(attacks)
        ),
    }
    attack_ids = sorted(attacks)
    matches = graph_matching(predictions, [attacks[key] for key in attack_ids])
    tp, fp, fn = len(matches), len(active) - len(matches), len(attacks) - len(matches)
    burdens = [_evidence_size(a) for a in active]
    node_burden = distribution([len(n) for n, _ in burdens])
    edge_burden = distribution([len(e) for _, e in burdens])
    graph = {
        "agtp": tp,
        "agfp": fp,
        "agfn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "active_alerts": len(active),
        "false_active_alerts": fp,
        "evidence_nodes_per_alert_median": node_burden["median"],
        "evidence_nodes_per_alert_p90": node_burden["p90"],
        "evidence_edges_per_alert_median": edge_burden["median"],
        "evidence_edges_per_alert_p90": edge_burden["p90"],
        "total_unique_evidence_nodes": (
            len(set().union(*(n for n, _ in burdens))) if burdens else 0
        ),
        "total_unique_evidence_edges": (
            len(set().union(*(e for _, e in burdens))) if burdens else 0
        ),
    }
    streaming, ttd_rows = time_to_detection(
        attacks, active, alert_history, attack_starts
    )
    history = [_record(a) for a in alert_history]
    diagnostics = {
        "alert_updates": sum(
            a["status"] == "active" and a["version"] > 1 for a in history
        ),
        "alert_retractions": sum(a["status"] == "retracted" for a in history),
    }
    result = {
        "evaluation_scope": scope,
        "node": node,
        "attack": attack,
        "alert_graph": graph,
        "streaming": streaming,
        "per_attack": attack_rows,
        "per_attack_ttd": ttd_rows,
        "alert_graph_matching": [
            {"alert_id": active[i]["alert_id"], "attack_id": attack_ids[j]}
            for i, j in matches
        ],
        "diagnostics": diagnostics,
    }

    cost, efficiency = summarize_usage(usage or {})
    result["agent_cost"] = cost
    result["streaming"].update(efficiency)
    result["streaming"]["ttd_clock"] = "event_time_window_end_exclusive"
    result["streaming"]["ttd_release_interval_seconds"] = 900
    result["metric_availability"] = {
        "status": "not_defined_by_node_ground_truth",
        "complete_chain_delay_seconds": None,
        "edge_attack_classification": "not_scored_without_edge_labels",
    }
    return result


# 评估仅含节点预测的基线提交。
def evaluate_node_submission(universe, attacks, predicted_nodes):
    """Baseline adapter without invented alert groups, continuous scores or TTD."""
    attacks = {key: set(value) for key, value in attacks.items()}
    if any(not value for value in attacks.values()):
        raise ValueError("empty ground-truth attack")
    predicted = set(predicted_nodes)
    universe = set(universe)
    truth, scope = evaluation_scope(universe, attacks)
    node = node_metrics(universe, truth, predicted)
    rows = [
        {
            "attack_id": key,
            "detected": bool(value & predicted),
            "node_coverage": len(value & predicted) / len(value),
        }
        for key, value in sorted(attacks.items())
    ]
    detected = sum(row["detected"] for row in rows)
    return {
        "evaluation_scope": scope,
        "node": node,
        "attack": {
            "detected": detected,
            "total": len(rows),
            "recall": ratio(detected, len(rows)),
            "macro_node_coverage": ratio(
                sum(row["node_coverage"] for row in rows), len(rows)
            ),
        },
        "per_attack": rows,
    }


# 在调查完成后将临时判断快照转换为训练势能与增量。


# 评估每次判断变更，并为未变更决策延续前一势能。
def score_provisional_snapshots(
    attack_node_sets, snapshots, decision_count, initial_incidents=()
):
    """Score mutation snapshots and forward-fill unmodified decisions (§11.6).

    decision_index is zero based. Returned potentials include the initial
    value at index 0 and one value per completed decision thereafter. Deltas
    have length decision_count; multiple snapshots at one decision use the
    last snapshot in recorded order. Non-monotonic inputs are rejected.
    """
    if not isinstance(decision_count, int) or decision_count < 0:
        raise ValueError("invalid decision count")
    latest, previous = {}, -1
    for value in snapshots:
        row = value.model_dump(mode="json") if hasattr(value, "model_dump") else value
        index = row["decision_index"]
        if (
            not isinstance(index, int)
            or not 0 <= index < decision_count
            or index < previous
        ):
            raise ValueError("snapshot decision order or range is invalid")
        latest[index] = row["predicted_incidents"]
        previous = index
    potentials = [incident_reward(initial_incidents, attack_node_sets)]
    for index in range(decision_count):
        potentials.append(
            incident_reward(latest[index], attack_node_sets)
            if index in latest
            else potentials[-1]
        )
    return {
        "potentials": potentials,
        "deltas": [after - before for before, after in zip(potentials, potentials[1:])],
    }


# 独立读取已完成调查及完整图总体，并提取评估与训练信号。


# 校验运行清单、完成状态和轨迹后读取调查产物。
def read_completed_run(path):
    root = Path(path)
    names = (
        "manifest.json",
        "spans.jsonl",
        "final_alerts.json",
        "alert_history.jsonl",
        "provisional_snapshots.jsonl",
        "knowledge_cards.jsonl",
    )
    for name in names:
        source = root / name
        if source.is_symlink() or not source.is_file():
            raise ValueError("run requires regular completed artifacts")
    hashes = {name: file_hash(root / name) for name in names}
    manifest = json.loads((root / "manifest.json").read_text())
    task = manifest["task"]
    if manifest.get("status") == "failed":
        raise ValueError("failed execution cannot be used as a completed rollout")
    if task["split_role"] != "agent_train" or manifest.get("done") is not True:
        raise ValueError("training signals require completed Agent-Train rollouts")
    if not manifest.get("policy_hash") or not manifest.get("termination_reason"):
        raise ValueError("missing completed run identity")
    ablations = manifest.get("ablations")
    if (
        not isinstance(ablations, dict)
        or set(ablations) != {"disable_knowledge", "disable_memory", "disable_detector"}
        or any(type(v) is not bool for v in ablations.values())
    ):
        raise ValueError("completed run requires explicit ablation identity")
    resources = {
        **task["resource_hashes"],
        "policy": manifest["policy_hash"],
        "ablations": digest(ablations),
    }
    known_knowledge, tool_result = {}, None
    spans, previous, decisions, snapshots = [], None, [], []
    initial_incidents, initial_state = [], None
    pending = None
    # 顺序验证跨度链并重建实际执行的状态和卡片来源。
    for line in (root / "spans.jsonl").read_text().splitlines():
        row = json.loads(line)
        body = {key: value for key, value in row.items() if key != "span_hash"}
        if (
            row["sequence_id"] != len(spans) + 1
            or row["previous_hash"] != previous
            or row["span_hash"] != digest(body)
            or row["rollout_id"] != task["run_id"]
            or row["resource_refs"] != resources
        ):
            raise ValueError("span integrity or resource identity mismatch")
        if row["kind"] == "initial_state":
            state = row["payload"]
            if (
                spans
                or initial_state is not None
                or not task.get("source_checkpoint_hash")
            ):
                raise ValueError("unexpected warm-start initial state")
            memory = state["memory"]
            if (
                state["source_checkpoint_hash"] != task["source_checkpoint_hash"]
                or state["source_memory_hash"] != task["initial_memory_hash"]
                or state["initial_memory_hash"] != digest(memory)
                or state["visible_until_exclusive"]
                != task["initial_visible_until_exclusive"]
                or memory["run_id"] != task["run_id"]
                or memory["partition"] != task["partition"]
            ):
                raise ValueError("warm-start source/memory identity mismatch")
            initial_incidents = [
                case["provisional_malicious_nodes"]
                for case in memory["cases"].values()
                if case["provisional_malicious_nodes"]
                and case["status"] not in ("closed_benign", "merged")
            ]
            if state["initial_incidents"] != initial_incidents:
                raise ValueError("initial incidents differ from public warm memory")
            known_knowledge = dict(memory.get("knowledge", {}))
            from env.schemas import KnowledgeCard

            for key, card in known_knowledge.items():
                if KnowledgeCard.model_validate(
                    card
                ).knowledge_id != key or not resources.get("knowledge_manifest_hash"):
                    raise ValueError("invalid warm-start knowledge identity")
            initial_state = state
        elif row["kind"] == "decision_start":
            if pending is not None:
                raise ValueError("incomplete decision boundary")
            pending = row["span_id"]
            tool_result = None
        elif row["kind"] == "decision_end":
            if pending is None or row["parent_span_id"] != pending:
                raise ValueError("decision end has no matching start")
            decisions.append(row["payload"])
            pending = None
        elif row["kind"] == "tool":
            if (
                pending is None
                or row["parent_span_id"] != pending
                or tool_result is not None
            ):
                raise ValueError("invalid knowledge producer boundary")
            tool_result = row["payload"]
        elif row["kind"] == "cards":
            cards = row["payload"].get("knowledge", [])
            result = tool_result or {}
            if pending is None or row["parent_span_id"] != pending:
                raise ValueError("cards outside decision")
            if [c["knowledge_id"] for c in cards] != result.get(
                "knowledge_card_ids", []
            ):
                raise ValueError("knowledge IDs differ from tool result")
            payload = {
                c["knowledge_id"]: c
                for c in result.get("payload", {}).get("knowledge_cards", [])
            }
            from env.schemas import KnowledgeCard

            for card in cards:
                key = KnowledgeCard.model_validate(card).knowledge_id
                if (
                    result.get("status") != "ok"
                    or not resources.get("knowledge_manifest_hash")
                    or payload.get(key) != card
                ):
                    raise ValueError("fabricated knowledge card span")
                if key in known_knowledge:
                    if known_knowledge[key] != card:
                        raise ValueError("immutable knowledge changed")
                elif card["produced_by_call_id"] != result["call_id"] or result[
                    "tool_name"
                ] not in {
                    "search_attack_knowledge",
                    "get_attack_object",
                    "expand_attack_relations",
                }:
                    raise ValueError("invalid knowledge producer")
                known_knowledge[key] = card
        elif row["kind"] == "memory_transaction":
            snapshot = row["payload"].get("provisional")
            if snapshot is not None:
                if pending is None or snapshot["decision_index"] != len(decisions):
                    raise ValueError("provisional snapshot belongs to another decision")
                snapshots.append(snapshot)
        previous = row["span_hash"]
        spans.append(row)
    if pending is not None or not decisions:
        raise ValueError("rollout has incomplete or empty decisions")
    if task.get("source_checkpoint_hash") and initial_state is None:
        raise ValueError("warm task lacks its pinned source memory")
    written = [
        json.loads(line)
        for line in (root / "provisional_snapshots.jsonl").read_text().splitlines()
        if line.strip()
    ]
    # A final duplicate snapshot is allowed only if it is explicitly traced.
    if written != snapshots:
        raise ValueError("provisional snapshots differ from executed trace")
    written_knowledge = [
        json.loads(line)
        for line in (root / "knowledge_cards.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if (
        len(written_knowledge) != len(known_knowledge)
        or {c["knowledge_id"]: c for c in written_knowledge} != known_knowledge
    ):
        raise ValueError("knowledge artifact differs from executed trace")
    history = [
        json.loads(line)
        for line in (root / "alert_history.jsonl").read_text().splitlines()
        if line.strip()
    ]
    grouped = _history_by_lineage(history)
    alerts = json.loads((root / "final_alerts.json").read_text())
    expected = {
        key: rows[-1] for key, rows in grouped.items() if rows[-1]["status"] == "active"
    }
    if (
        len(alerts) != len(expected)
        or {row["alert_id"]: row for row in alerts} != expected
    ):
        raise ValueError("final alerts differ from executed version history")
    if any(
        file_hash(root / name) != expected_hash
        for name, expected_hash in hashes.items()
    ):
        raise ValueError("run changed during post-rollout evaluation")
    return {
        "manifest": manifest,
        "snapshots": snapshots,
        "alerts": alerts,
        "initial_incidents": initial_incidents,
        "decisions": decisions,
        "spans": spans,
        "artifact_hashes": hashes,
        "source_run_hash": digest(hashes),
    }


# 根据已完成调查与隐藏标签生成训练奖励信号。
def training_signals(run, partition_attacks, universe):
    universe = set(universe)
    if any(
        not isinstance(node, str) or not node.startswith("node:") for node in universe
    ):
        raise ValueError("episode universe requires source UUIDs")
    attacks = [set(nodes) & universe for nodes in partition_attacks.values()]
    attacks = [nodes for nodes in attacks if nodes]
    predictions = [row["predicted_malicious_nodes"] for row in run["alerts"]]
    for prediction in (
        predictions
        + run.get("initial_incidents", [])
        + [nodes for row in run["snapshots"] for nodes in row["predicted_incidents"]]
    ):
        if not set(prediction) <= universe:
            raise ValueError("prediction lies outside the complete episode universe")
    signal = score_provisional_snapshots(
        attacks,
        run["snapshots"],
        len(run["decisions"]),
        run.get("initial_incidents", []),
    )
    result = {
        "run_id": run["manifest"]["task"]["run_id"],
        "policy_hash": run["manifest"]["policy_hash"],
        "source_run_hash": run["source_run_hash"],
        "terminal_reward": incident_reward(predictions, attacks),
        **signal,
    }
    result["signal_hash"] = digest(result)
    return result


# 从实测遥测汇总调查耗时、令牌、内存与效率指标。


# 根据原始计数和延迟样本生成资源使用摘要。
def summarize_usage(usage):
    """Consume runner counters and raw latency samples, without inventing data.

    Durations are seconds, sizes bytes. input_tokens is TOTAL input, including
    cached_input_tokens; cache hits must not be added twice. active_seconds
    includes all frozen detector phases and LLM/tool/DB/harness/retries for
    cold_integrated; warm_cached omits precomputation and is an extension only.
    Offline fit/calibration and replay waits are excluded in either profile.
    """
    count_keys = (
        "policy_decisions",
        "tool_calls_attempted",
        "tool_calls_successful",
        "tool_calls_failed_or_invalid",
        "analytical_tool_calls",
        "detector_tool_calls",
        "provenance_tool_calls",
        "knowledge_retrieval_calls",
        "memory_retrieval_calls",
        "memory_write_operations",
        "control_actions",
        "unique_nodes_retrieved",
        "unique_edges_retrieved",
        "tool_output_bytes",
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
    )
    cost = {key: usage.get(key) for key in count_keys}
    for key, value in cost.items():
        if value is not None and (not isinstance(value, int) or value < 0):
            raise ValueError(f"{key} must be a nonnegative integer or unavailable")

    analytical = [
        cost[k]
        for k in (
            "detector_tool_calls",
            "provenance_tool_calls",
            "knowledge_retrieval_calls",
        )
    ]
    if all(value is not None for value in analytical):
        expected = sum(analytical)
        if (
            cost["analytical_tool_calls"] is not None
            and cost["analytical_tool_calls"] != expected
        ):
            raise ValueError(
                "analytical calls must equal detector + provenance + knowledge"
            )
        cost["analytical_tool_calls"] = expected

    # 仅在测量值可用时计算效率比例。
    def measured_ratio(numerator, denominator):
        a, b = usage.get(numerator), usage.get(denominator)
        return ratio(a, b) if a is not None and b is not None else None

    cost["tool_error_rate"] = measured_ratio(
        "tool_calls_failed_or_invalid", "tool_calls_attempted"
    )
    cost["empty_result_rate"] = measured_ratio(
        "successful_empty_query_calls", "successful_query_calls"
    )
    cost["node_retrieval_ratio"] = measured_ratio(
        "unique_nodes_retrieved", "released_unique_nodes"
    )
    cost["edge_retrieval_ratio"] = measured_ratio(
        "unique_edges_retrieved", "released_unique_edges"
    )
    if (
        cost["input_tokens"] is not None
        and cost["cached_input_tokens"] is not None
        and cost["cached_input_tokens"] > cost["input_tokens"]
    ):
        raise ValueError("cached tokens are a subset of total input tokens")
    cost["api_cost_usd"] = usage.get("api_cost_usd")
    cost["gpu_seconds"] = usage.get("gpu_seconds")
    cost["budget_exhaustion"] = {
        key: usage.get("budget_exhaustion", {}).get(key)
        for key in ("decision", "tool", "token", "evidence")
    }
    profile = usage.get("execution_profile")
    if profile is not None and profile not in {"cold_integrated", "warm_cached"}:
        raise ValueError("unknown streaming execution profile")
    if profile is not None:
        if usage.get("warm_cached") is not (profile == "warm_cached"):
            raise ValueError("execution profile and warm_cached flag disagree")
        if not usage.get("hardware_profile") or not usage.get("concurrency_profile"):
            raise ValueError(
                "streaming efficiency requires frozen hardware/concurrency"
            )
    efficiency = {
        "execution_profile": profile,
        "warm_cached": usage.get("warm_cached"),
        "hardware_profile": usage.get("hardware_profile"),
        "concurrency_profile": usage.get("concurrency_profile"),
        "agent_window_seconds": 900,
        "efficiency_table": (
            "agent_train_diagnostic"
            if usage.get("training_diagnostic")
            else (
                "main"
                if profile == "cold_integrated"
                else "extension" if profile == "warm_cached" else None
            )
        ),
        "detector_window_timings": usage.get("detector_window_timings"),
    }

    for prefix, key in [
        ("window_latency", "window_latency_seconds"),
        ("decision_latency", "decision_latency_seconds"),
    ]:
        samples = usage.get(key, [])
        if any(
            not isinstance(value, (int, float)) or not isfinite(value) or value < 0
            for value in samples
        ):
            raise ValueError("latency must be finite and nonnegative")
        efficiency.update(
            {
                f"{prefix}_{name}_seconds": value
                for name, value in distribution(samples).items()
            }
        )
    efficiency["effective_edges_per_second"] = measured_ratio(
        "released_unique_edges", "active_seconds"
    )
    efficiency["real_time_factor"] = measured_ratio(
        "active_seconds", "replayed_span_seconds"
    )
    for key in (
        "end_to_end_wall_seconds",
        "cpu_utilization_mean",
        "cpu_utilization_p90",
        "peak_cpu_rss_bytes",
        "peak_gpu_allocated_bytes",
        "peak_gpu_reserved_bytes",
    ):
        efficiency[key] = usage.get(key)
    # 锁步事件时钟 TTD 与实际计算耗时分开；已有数据库读取不是日志导入建图。
    efficiency["measurement_scope"] = usage.get("measurement_scope")
    efficiency["raw_log_to_graph_seconds"] = None
    efficiency["raw_log_to_graph_status"] = "preexisting_database_not_measured"
    efficiency["replay_mode"] = "lockstep_event_time"
    efficiency["asynchronous_end_to_end_delay_seconds"] = None
    phases = {}

    def add_samples(name, samples):
        if any(
            not isinstance(v, (int, float)) or not isfinite(v) or v < 0 for v in samples
        ):
            raise ValueError("phase durations must be finite and nonnegative")
        phases[name] = {
            "count": len(samples),
            "total_seconds": sum(samples) if samples else None,
            **distribution(samples),
        }

    for name in ("context_seconds", "policy_seconds"):
        add_samples(name.removesuffix("_seconds"), usage.get(name, []))
    windows = usage.get("detector_window_timings") or []
    for field in ("source_read_ms", "all_detectors_ms"):
        add_samples(
            field.removesuffix("_ms"), [w[field] / 1000 for w in windows if field in w]
        )
    detector_ids = sorted({d["detector_id"] for w in windows for d in w["detectors"]})
    for detector in detector_ids:
        for field in (
            "feature_update_ms",
            "inference_ms",
            "state_update_ms",
            "materialization_ms",
            "total_ms",
        ):
            add_samples(
                detector + "." + field.removesuffix("_ms"),
                [
                    d[field] / 1000
                    for w in windows
                    for d in w["detectors"]
                    if d["detector_id"] == detector and field in d
                ],
            )
    for tool in sorted({t["tool"] for t in usage.get("tool_timings", [])}):
        add_samples(
            "tool." + tool,
            [t["seconds"] for t in usage["tool_timings"] if t["tool"] == tool],
        )
    measurements = [d for w in windows for d in w["detectors"]]
    efficiency["detector_peak_gpu_allocated_bytes"] = max(
        (
            d["peak_gpu_allocated_bytes"]
            for d in measurements
            if d.get("peak_gpu_allocated_bytes") is not None
        ),
        default=None,
    )
    efficiency["detector_peak_gpu_reserved_bytes"] = max(
        (
            d["peak_gpu_reserved_bytes"]
            for d in measurements
            if d.get("peak_gpu_reserved_bytes") is not None
        ),
        default=None,
    )
    efficiency["detector_peak_cpu_rss_bytes"] = max(
        (
            d["peak_cpu_rss_bytes"]
            for d in measurements
            if d.get("peak_cpu_rss_bytes") is not None
        ),
        default=None,
    )
    efficiency["phase_seconds"] = phases
    efficiency["phase_accounting"] = (
        "nested timings; do not sum phases as end-to-end wall time"
    )
    return cost, efficiency


# 提供调查完成后单独启动的私有评估命令入口。


# 读取已完成运行与私有标签并输出评估结果。
def evaluate_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--partition")
    parser.add_argument(
        "--universe",
        type=Path,
        required=True,
        help="JSON unique source node:UUID array",
    )
    parser.add_argument(
        "--submission", type=Path, help="JSON active alert array or baseline node array"
    )
    parser.add_argument(
        "--run",
        type=Path,
        help="Completed Agent-Train run; output post-rollout scalar training signals",
    )
    parser.add_argument(
        "--alert-history", type=Path, help="Complete versioned alert JSONL"
    )
    parser.add_argument(
        "--usage",
        type=Path,
        help="Measured runner usage, including execution profile/hardware/concurrency",
    )
    parser.add_argument(
        "--expected-manifest",
        type=Path,
        required=True,
        help="Previously frozen hidden split manifest",
    )
    parser.add_argument("--node-only", action="store_true")
    parser.add_argument("--frozen-inventory", type=Path)
    parser.add_argument(
        "--seed", type=int, help="Prespecified run seed for metric report identity"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.run and not args.usage:
        parser.error(
            "formal metric scoring requires --usage with execution profile identity"
        )
    if not args.run and (not args.partition or not args.submission):
        parser.error("metric scoring requires --partition and --submission")
    if not args.run and not args.node_only and not args.alert_history:
        parser.error("alert scoring requires complete --alert-history")
    if args.run and (
        args.node_only or args.submission or args.alert_history or args.usage
    ):
        parser.error(
            "--run training signals cannot be combined with metric submission options"
        )
    manifest = json.loads(args.expected_manifest.read_text())
    run = read_completed_run(args.run) if args.run else None
    partition = run["manifest"]["task"]["partition"] if run else args.partition
    if run and args.partition and partition != args.partition:
        parser.error("run partition differs from --partition")
    from preprocessing.datasets import source_TEST as TEST

    freeze_hash = None
    knowledge_manifest_hash = None
    if partition in TEST:
        if not args.frozen_inventory:
            parser.error("Agent-Test scoring requires the test input manifest")
        from storage import require_test_inputs

        freeze_hash = require_test_inputs(args.frozen_inventory)
        frozen = json.loads(args.frozen_inventory.read_text())
        knowledge_manifest_hash = digest(
            json.loads(
                Path(frozen["resources"]["knowledge_manifest_hash"]["path"]).read_text()
            )
        )
    if not run and args.seed is None:
        parser.error("metric output requires the prespecified --seed")
    attacks, starts = load_ground_truth(args.upstream, partition, manifest)
    universe = json.loads(args.universe.read_text())
    submission = json.loads(args.submission.read_text()) if args.submission else None
    usage = json.loads(args.usage.read_text()) if args.usage else {}
    if not run:

        summarize_usage(usage)
        if not usage.get("execution_profile"):
            parser.error("usage must identify cold_integrated or warm_cached execution")
    if run:
        result = training_signals(run, attacks, universe)
    elif args.node_only:
        result = evaluate_node_submission(universe, attacks, submission)
    else:
        history = [
            json.loads(line)
            for line in args.alert_history.read_text().splitlines()
            if line.strip()
        ]
        result = evaluate_run(universe, attacks, submission, history, starts, usage)
    if not run:
        result["metadata"] = {
            "environment_version": "apt-stream-env-v1",
            **{
                k: usage[k]
                for k in (
                    "execution_profile",
                    "warm_cached",
                    "hardware_profile",
                    "concurrency_profile",
                )
            },
            "partition": partition,
            "seed": args.seed,
            "node_only": args.node_only,
            "freeze_hash": freeze_hash,
            "knowledge_manifest_hash": knowledge_manifest_hash,
            "ground_truth_manifest_hash": digest(manifest),
            "universe_hash": file_hash(args.universe),
            "submission_hash": file_hash(args.submission),
        }
    atomic_json(args.output, result)


# 通过独立权限的 Unix 套接字服务评估已完成训练运行。


MAX_REQUEST = 16384
MAX_RESPONSE = 4 * 1024 * 1024


# 解析并限制请求路径必须位于授权输出目录内。
def _confined_path(path, root):
    path, root = Path(path), Path(root).resolve(strict=True)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("run requires a confined absolute path")
    resolved = path.resolve(strict=True)
    if resolved == root or root not in resolved.parents:
        raise ValueError("run is outside the registered completed-run root")
    current = path
    while current != root:
        if current.is_symlink():
            raise ValueError("run path cannot contain symlinks")
        current = current.parent
        if current == current.parent and current != root:
            raise ValueError("run path is not below the configured root")
    return resolved


# 持有私有评估配置并处理受限奖励请求。
class RewardService:
    def __init__(self, config):
        self.config = config
        self.root = Path(config["run_root"]).resolve(strict=True)
        self.manifest = json.loads(Path(config["expected_manifest"]).read_text())
        self.tasks = {}
        for item in config["authorized_tasks"]:
            task = item["task"]
            if task["split_role"] != "agent_train":
                raise ValueError(
                    "reward service accepts only preregistered Agent-Train tasks"
                )
            identity = digest(task)
            if identity in self.tasks:
                raise ValueError("duplicate registered task")
            path = Path(item["universe_path"])
            if (
                not path.is_absolute()
                or path.is_symlink()
                or file_hash(path) != item["universe_hash"]
            ):
                raise ValueError("coordinator episode-universe integrity mismatch")
            self.tasks[identity] = item
        if not self.tasks:
            raise ValueError("no authorized reward tasks")
        self.scored = {}
        self.attacks = {}

    # 校验预注册任务与已完成运行后返回训练奖励。
    def score(self, path):
        root = _confined_path(path, self.root)
        run = read_completed_run(root)
        task = run["manifest"]["task"]
        item = self.tasks.get(digest(task))
        if item is None:
            raise ValueError("task was not preregistered by the coordinator")
        if run["manifest"].get("production_data") is not True:
            raise ValueError("production reward worker rejects fixture data")
        key = task["run_id"]
        if key in self.scored:
            previous = self.scored[key]
            if previous["source_run_hash"] != run["source_run_hash"]:
                raise ValueError("a completed run cannot be changed and rescored")
            return previous
        universe_path = Path(item["universe_path"])
        if file_hash(universe_path) != item["universe_hash"]:
            raise ValueError("episode universe changed")
        partition = task["partition"]
        if partition not in self.attacks:
            self.attacks[partition], _ = load_ground_truth(
                self.config["upstream"], partition, self.manifest
            )
        result = training_signals(
            run, self.attacks[partition], json.loads(universe_path.read_text())
        )
        self.scored[key] = result
        return result

    # 验证连接身份并循环处理奖励请求。
    def serve(self, path, allowed_uids):
        if not hasattr(socket, "SO_PEERCRED") or os.geteuid() == 0:
            raise ValueError(
                "production evaluator service requires Linux and a non-root evaluator UID"
            )
        allowed = set(allowed_uids)
        if not allowed or 0 in allowed or os.geteuid() in allowed:
            raise ValueError("trainer/teacher must have a distinct non-root UID")
        path = Path(path)
        if not path.is_absolute() or path.exists() or path.is_symlink():
            raise ValueError("socket must be a new absolute path")
        # 绑定私有服务套接字并核对请求进程身份。
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(path))
            os.chmod(path, 0o660)
            server.listen(4)
            try:
                while True:
                    conn, _ = server.accept()
                    with conn:
                        conn.settimeout(300)
                        _, uid, _ = struct.unpack(
                            "3i",
                            conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12),
                        )
                        if uid not in allowed:
                            continue
                        with conn.makefile("rwb") as stream:
                            try:
                                raw = stream.readline(MAX_REQUEST + 1)
                                if not raw or len(raw) > MAX_REQUEST:
                                    raise ValueError("request too large")
                                request = json.loads(raw)
                                if set(request) != {"run"}:
                                    raise ValueError("unsupported reward request")
                                response = {"result": self.score(request["run"])}
                            except (ValueError, KeyError, OSError, TypeError):
                                # Error details could disclose label/resource paths.
                                response = {"error": "rejected_completed_run"}
                            stream.write((canonical(response) + "\n").encode())
                            stream.flush()
            finally:
                path.unlink(missing_ok=True)


# 向独立评估服务提交已完成运行目录并读取奖励。
def request_reward(socket_path, run, expected_uid):
    if (
        not hasattr(socket, "SO_PEERCRED")
        or not isinstance(expected_uid, int)
        or expected_uid <= 0
        or expected_uid == os.geteuid()
    ):
        raise ValueError("reward client requires Linux and the distinct evaluator UID")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(300)
        conn.connect(str(socket_path))
        _, server_uid, _ = struct.unpack(
            "3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        )
        if server_uid != expected_uid:
            raise ValueError(
                "reward socket is not owned by the expected evaluator process"
            )
        with conn.makefile("rwb") as stream:
            stream.write(
                (canonical({"run": str(Path(run).absolute())}) + "\n").encode()
            )
            stream.flush()
            raw = stream.readline(MAX_RESPONSE + 1)
            if not raw or len(raw) > MAX_RESPONSE:
                raise ValueError("invalid reward response size")
            response = json.loads(raw)
    if set(response) != {"result"}:
        raise ValueError("independent evaluator rejected completed run")
    result = response["result"]
    body = {key: value for key, value in result.items() if key != "signal_hash"}
    if result.get("signal_hash") != digest(body):
        raise ValueError("reward response integrity mismatch")
    return result


# 启动指定配置和套接字的奖励服务。
def worker_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--config", type=Path, required=True)
    serve.add_argument("--socket", type=Path, required=True)
    serve.add_argument("--allowed-uid", type=int, action="append", required=True)
    client = sub.add_parser("client")
    client.add_argument("--socket", type=Path, required=True)
    client.add_argument("--evaluator-uid", type=int, required=True)
    client.add_argument("--run", type=Path, required=True)
    client.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "serve":
        RewardService(json.loads(args.config.read_text())).serve(
            args.socket, args.allowed_uid
        )
    else:
        atomic_json(
            args.output, request_reward(args.socket, args.run, args.evaluator_uid)
        )


def mean_std(values):
    valid = [value for value in values if value is not None]
    return {
        "mean": mean(valid) if valid else None,
        "std": pstdev(valid) if valid else None,
        "n_valid": len(valid),
        "n_unavailable": len(values) - len(valid),
    }


def aggregate_partitions(results):
    """Combine one seed only; caller must never concatenate different seeds."""
    if not results:
        raise ValueError("at least one partition result is required")
    counts = {
        key: sum(result["node"][key] for result in results)
        for key in ("tp", "fp", "tn", "fn")
    }
    micro = confusion_metrics(**counts)
    macro = {
        key: mean_std([result["node"][key] for result in results])
        for key in ("precision", "recall", "f1", "accuracy", "mcc")
    }
    detected = sum(result["attack"]["detected"] for result in results)
    total = sum(result["attack"]["total"] for result in results)
    coverages = [
        row["node_coverage"] for result in results for row in result["per_attack"]
    ]
    output = {
        "partitions": len(results),
        "node_micro": micro,
        "node_macro": macro,
        "attack_micro": {
            "detected": detected,
            "total": total,
            "recall": ratio(detected, total),
            "macro_node_coverage": mean(coverages) if coverages else None,
        },
    }
    if all("alert_graph" in result for result in results):
        tp, fp, fn = [
            sum(result["alert_graph"][key] for result in results)
            for key in ("agtp", "agfp", "agfn")
        ]
        output["alert_graph_micro"] = {
            "agtp": tp,
            "agfp": fp,
            "agfn": fn,
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
        }
    return output


def aggregate_seeds(results_by_seed):
    """Summarize already computed metrics for a fixed experiment/partition set.

    Population standard deviation (ddof=0) is explicit and reproducible.
    No UUID sets are accepted, so best-of-k or union-of-seeds cannot occur.
    """
    if not results_by_seed:
        raise ValueError("at least one seed is required")

    # 将嵌套指标展平为可按路径聚合的数值项。
    def flatten(value, prefix=""):
        fields = {}
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(item, dict):
                fields.update(flatten(item, path))
            elif (
                item is None
                or isinstance(item, (int, float))
                and not isinstance(item, bool)
            ):
                fields[path] = item
        return fields

    records = [flatten(result) for result in results_by_seed.values()]
    keys = sorted(set().union(*(set(record) for record in records)))
    return {
        "seeds": sorted(results_by_seed, key=str),
        "std_ddof": 0,
        "metrics": {
            key: mean_std([record.get(key) for record in records]) for key in keys
        },
    }


if __name__ == "__main__":

    if sys.argv[1:2] in (["serve"], ["client"]):
        worker_main()
    elif sys.argv[1:2] == ["report"]:
        report_main(sys.argv[2:])
    else:
        evaluate_main()
