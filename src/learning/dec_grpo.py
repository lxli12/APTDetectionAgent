"""DEC-GRPO 的证据信用分配与决策优势；不包含训练调度。"""

from statistics import mean, pstdev


def evidence_credit(
    deltas,
    produced_evidence,
    referenced_evidence,
    produced_anomaly,
    basis_refs,
    trainable=None,
    H=4,
    kappa=0.8,
    alpha=0.4,
    gamma=0.3,
    credit_clip=3.0,
    epsilon=1e-8,
):
    T = len(deltas)
    if any(
        len(x) != T
        for x in [produced_evidence, referenced_evidence, produced_anomaly, basis_refs]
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
        # Count each anomaly producer ONCE per update, even if several evidence
        # queries carry its lead. No similarity or anomaly score enters credit.
        lead_producers = {}
        for t in eligible:
            via = [
                u
                for u in range(t + 1, k + 1)
                if set(produced_anomaly[t]) & set(basis_refs[u])
                and set(produced_evidence[u]) & set(referenced_evidence[k])
            ]
            if via:
                lead_producers[t] = via
        for t, via in lead_producers.items():
            value = kappa ** (k - t) * delta / max(1, len(lead_producers))
            lead[t] += value
            lead_links.append({"producer": t, "via": via, "update": k, "credit": value})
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
    if len(rewards) != len(credits) or not rewards:
        raise ValueError("invalid rollout group")
    mu = mean(rewards)
    sd = pstdev(rewards)
    return [
        [(reward - mu) / (sd + epsilon) + lambda_dec * c for c in credit]
        for reward, credit in zip(rewards, credits)
    ]


def trace_credit(run, reward, **parameters):
    from env.trace import validate_trace

    validate_trace(run["spans"])
    rows = [s["payload"] for s in run["spans"] if s["kind"] == "decision_end"]
    produced_evidence = []
    produced_anomaly = []
    referenced = []
    basis = []
    initial = next(
        (s["payload"] for s in run["spans"] if s["kind"] == "initial_state"), None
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
        basis.append(set(decision.get("next_action", {}).get("basis_refs", [])))
    if len(reward["deltas"]) != len(rows):
        raise ValueError("hidden reward trace mismatch")
    return evidence_credit(
        reward["deltas"],
        produced_evidence,
        referenced,
        produced_anomaly,
        basis,
        **parameters,
    )
