"""计算训练奖励、快照增益及决策证据信用，不向 Agent 暴露标签。"""

from __future__ import annotations
from pathlib import Path
import json
from apt_detection_agent.evaluation.labels import load_ground_truth
from apt_detection_agent.evaluation.metrics import maximum_weight_matching
from apt_detection_agent.evaluation import evaluation
from apt_detection_agent.utils.storage import digest
from statistics import mean, pstdev
from apt_detection_agent.agent.trace import validate_trace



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

def score_run(
    run_path: str | Path, metadata: str | Path, universe_path: str | Path
) -> dict:
    """仅对 Agent-Train 已完成轨迹计算训练信号。"""
    run = evaluation.read_completed_run(Path(run_path))
    task = run["manifest"]["task"]
    if task["split_role"] != "agent_train":
        raise ValueError("training reward requires an Agent-Train task")
    attacks, _ = load_ground_truth(metadata, task["partition"])
    universe = json.loads(Path(universe_path).read_text())
    return training_signals(run, attacks, universe)

def evidence_credit(
    # 参数 deltas：逐决策势能增量。
    deltas,
    # 参数 produced_evidence：各决策新产证据。
    produced_evidence,
    # 参数 referenced_evidence：各决策引用证据。
    referenced_evidence,
    # 参数 produced_anomaly：各决策新产异常。
    produced_anomaly,
    # 参数 referenced_anomaly：各决策记忆更新引用的异常来源。
    referenced_anomaly,
    # 参数 trainable：可训练决策掩码。
    trainable=None,
    # 参数 H：信用回溯步数。
    H=4,
    # 参数 kappa：时间衰减系数。
    kappa=0.8,
    # 参数 alpha：直接证据信用权重。
    alpha=0.4,
    # 参数 gamma：异常线索信用权重。
    gamma=0.3,
    # 参数 credit_clip：信用裁剪边界。
    credit_clip=3.0,
    # 参数 epsilon：数值稳定常量。
    epsilon=1e-8,
):
    T = len(deltas)
    if any(
        len(x) != T
        for x in [
            produced_evidence,
            referenced_evidence,
            produced_anomaly,
            referenced_anomaly,
        ]
    ):
        raise ValueError("unaligned call trace")
    if H < 0 or not 0 <= kappa <= 1 or alpha < 0 or gamma < 0 or alpha + gamma > 1:
        raise ValueError("invalid DEC parameters")
    trainable = [True] * T if trainable is None else trainable
    if len(trainable) != T or any(type(value) is not bool for value in trainable):
        raise ValueError("trainable mask must align with every decision")
    direct = [0.0] * T
    lead = [0.0] * T
    temporal = [0.0] * T
    links = []
    lead_links = []
    # 将每次势能变化回传到有效时间范围内的证据生产动作。
    for k, delta in enumerate(deltas):
        eligible = range(max(0, k - H), k + 1)
        producers = [
            t
            for t in eligible
            if set(produced_evidence[t]) & set(referenced_evidence[k])
        ]
        for t in eligible:
            temporal[t] += kappa ** (k - t) * delta
        for t in producers:
            value = kappa ** (k - t) * delta / max(1, len(producers))
            direct[t] += value
            links.append({"producer": t, "update": k, "credit": value})
        # 只按本次记忆更新显式引用的异常来源分配信用，不猜测查询意图。
        lead_producers = [
            t for t in eligible if set(produced_anomaly[t]) & set(referenced_anomaly[k])
        ]
        for t in lead_producers:
            value = kappa ** (k - t) * delta / len(lead_producers)
            lead[t] += value
            lead_links.append({"producer": t, "update": k, "credit": value})
    combined = [
        alpha * l + gamma * a + (1 - alpha - gamma) * e
        for l, a, e in zip(direct, lead, temporal)
    ]
    selected = [c for c, mask in zip(combined, trainable) if mask]
    mu = mean(selected) if selected else 0.0
    sd = pstdev(selected) if selected else 0.0
    normalized = [
        max(-credit_clip, min(credit_clip, (c - mu) / (sd + epsilon))) if mask else 0.0
        for c, mask in zip(combined, trainable)
    ]
    # 返回按字段组织的记录。
    return {
        "temporal": temporal,
        "evidence": direct,
        "lead": lead,
        "combined": combined,
        "normalized": normalized,
        "evidence_links": links,
        "anomaly_lead_links": lead_links,
    }

def advantages(rewards, credits, lambda_dec=0.3, epsilon=1e-8):
    if len(rewards) != len(credits) or not rewards:
        raise ValueError("invalid rollout group")
    mu = mean(rewards)
    sd = pstdev(rewards)
    return [
        [(reward - mu) / (sd + epsilon) + lambda_dec * c for c in credit]
        for reward, credit in zip(rewards, credits)
    ]

def trace_credit(run, reward, **parameters):

    # 调用 validate_trace。
    validate_trace(run["spans"])
    rows = [s["payload"] for s in run["spans"] if s["kind"] == "decision_end"]
    produced_evidence = []
    produced_anomaly = []
    referenced = []
    referenced_anomaly = []
    initial = next(
        (s["payload"] for s in run["spans"] if s["kind"] == "initial_state"),
        # 没有匹配记录时明确返回空值。
        None,
    )
    seen_e = set(initial["memory"]["evidence"]) if initial else set()
    seen_a = set(initial["memory"]["anomalies"]) if initial else set()
    for row in rows:
        result = row["result"] or {}
        decision = row["decision"] or {}
        new_e = set(result.get("evidence_card_ids", [])) - seen_e
        new_a = set(result.get("anomaly_card_ids", [])) - seen_a
        seen_e |= new_e
        seen_a |= new_a
        produced_evidence.append(new_e)
        produced_anomaly.append(new_a)
        referenced.append(
            {
                r
                for op in decision.get("memory_ops", [])
                for r in op.get("evidence_refs", [])
            }
        )
        referenced_anomaly.append(
            {
                ref
                for op in decision.get("memory_ops", [])
                for ref in op.get("anomaly_refs", [])
            }
        )
    if len(reward["deltas"]) != len(rows):
        raise ValueError("hidden reward trace mismatch")
    # 返回evidence_credit 的返回值。
    return evidence_credit(
        reward["deltas"],
        produced_evidence,
        referenced,
        produced_anomaly,
        referenced_anomaly,
        **parameters,
    )
