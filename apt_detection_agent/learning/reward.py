"""计算训练奖励、快照增益及决策证据信用，不向 Agent 暴露标签。"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, pstdev

from apt_detection_agent.evaluation.eval_agent import read_completed_run
from apt_detection_agent.evaluation.labels import load_ground_truth
from apt_detection_agent.evaluation.metrics import maximum_weight_matching


def incident_reward(predicted_incidents, attack_node_sets):
    """按最优一一匹配计算事件集合的软 Dice 训练奖励，不作为测试指标。"""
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

    return 2 * matched / (len(predictions) + len(attacks))


def score_provisional_snapshots(
    attack_node_sets, snapshots, decision_count, initial_incidents=()
):
    """按一基调查步骤编号计算势能增量；同一步取最后快照，未更新时沿用前值。"""
    if not isinstance(decision_count, int) or decision_count < 0:
        raise ValueError("invalid decision count")
    latest, previous = {}, -1
    for value in snapshots:
        row = value.model_dump(mode="json") if hasattr(value, "model_dump") else value
        index = row["step_index"] - 1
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
    """在给定计分节点集合内计算终局奖励与逐决策势能。"""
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
        "policy_ref": run["manifest"]["policy_ref"],
        "source_run_id": run["source_run_id"],
        "terminal_reward": incident_reward(predictions, attacks),
        **signal,
    }
    return result


def score_run(
    run_path: str | Path,
    metadata: str | Path,
    universe_path: str | Path | None = None,
    *,
    scope="segment_new_nodes",
) -> dict:
    """仅对 Agent-Train 已完成轨迹计算训练信号。"""
    run = read_completed_run(Path(run_path))
    task = run["manifest"]["task"]
    if task["split_role"] != "agent_train":
        raise ValueError("training reward requires an Agent-Train task")
    attacks, _ = load_ground_truth(metadata, task["partition"])
    if scope == "segment_new_nodes":
        checkpoint = json.loads(
            (Path(run_path) / "runtime/agent/checkpoint.json").read_text()
        )
        state = checkpoint["environment"]
        root = Path(state["detector_store"])
        universe = set()
        for index in range(task["start_window"], state["replay"]["sequence"] + 1):
            window = json.loads((root / f"win-{index:06d}.json").read_text())
            universe.update(window["new_node_ids"])
        run = project_reward_nodes(run, universe)
    else:
        universe = json.loads(Path(universe_path).read_text())
    return {
        **training_signals(run, attacks, universe),
        "scope": scope,
        "nodes": len(universe),
    }


def project_reward_nodes(run, universe):
    """将预测和势能快照投影到片段新节点，排除继承节点与未来节点。"""

    def incidents(values):
        """保留范围内的预测节点，并去掉投影后为空的告警集合。"""
        return [
            selected for nodes in values if (selected := sorted(set(nodes) & universe))
        ]

    return {
        **run,
        "alerts": [
            {**row, "predicted_malicious_nodes": nodes}
            for row in run["alerts"]
            if (nodes := sorted(set(row["predicted_malicious_nodes"]) & universe))
        ],
        "initial_incidents": incidents(run.get("initial_incidents", [])),
        "snapshots": [
            {**row, "predicted_incidents": incidents(row["predicted_incidents"])}
            for row in run["snapshots"]
        ],
    }


def evidence_credit(
    deltas,
    produced_evidence,
    referenced_evidence,
    produced_anomaly,
    referenced_anomaly,
    trainable=None,
    H=4,
    kappa=0.8,
    alpha=0.4,
    gamma=0.3,
    credit_clip=3.0,
    epsilon=1e-8,
):
    """按证据引用、异常来源和时间距离分配并归一化决策信用。"""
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
    produced_evidence = list(map(set, produced_evidence))
    referenced_evidence = list(map(set, referenced_evidence))
    produced_anomaly = list(map(set, produced_anomaly))
    referenced_anomaly = list(map(set, referenced_anomaly))
    direct = [0.0] * T
    lead = [0.0] * T
    temporal = [0.0] * T
    links = []
    lead_links = []
    # 将每次势能变化回传到有效时间范围内的证据生产动作。
    for k, delta in enumerate(deltas):
        eligible = range(max(0, k - H), k + 1)
        producers = [
            t for t in eligible if produced_evidence[t] & referenced_evidence[k]
        ]
        for t in eligible:
            temporal[t] += kappa ** (k - t) * delta
        for t in producers:
            value = kappa ** (k - t) * delta / max(1, len(producers))
            direct[t] += value
            links.append({"producer": t, "update": k, "credit": value})
        # 只按本次记忆更新显式引用的异常来源分配信用，不猜测查询意图。
        lead_producers = [
            t for t in eligible if produced_anomaly[t] & referenced_anomaly[k]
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
    """合并组内标准化终局奖励与逐决策信用。"""
    if len(rewards) != len(credits) or not rewards:
        raise ValueError("invalid rollout group")
    mu = mean(rewards)
    sd = pstdev(rewards)
    return [
        [(reward - mu) / (sd + epsilon) + lambda_dec * c for c in credit]
        for reward, credit in zip(rewards, credits)
    ]


def trace_credit(run, reward, **parameters):
    """从已提交执行轨迹提取证据生产和引用关系并计算信用。"""
    rows = [s["payload"] for s in run["spans"] if s["kind"] == "decision_end"]
    produced_evidence = []
    produced_anomaly = []
    referenced = []
    referenced_anomaly = []
    initial = next(
        (s["payload"] for s in run["spans"] if s["kind"] == "initial_state"),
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
    return evidence_credit(
        reward["deltas"],
        produced_evidence,
        referenced,
        produced_anomaly,
        referenced_anomaly,
        **parameters,
    )
