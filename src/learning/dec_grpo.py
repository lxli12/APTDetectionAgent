"""DEC-GRPO 的证据信用分配与决策优势；不包含训练调度。"""

from statistics import mean, pstdev

from env.trace import validate_trace

# 引入 env.trace 的共享接口，避免在业务分支中重复导入。


# 沿证据引用与时间邻近关系分配信用。
def evidence_credit(
    # 参数 deltas：逐决策势能增量。
    deltas,
    # 参数 produced_evidence：各决策新产证据。
    produced_evidence,
    # 参数 referenced_evidence：各决策引用证据。
    referenced_evidence,
    # 参数 produced_anomaly：各决策新产异常。
    produced_anomaly,
    # 参数 basis_refs：工具动作依据。
    basis_refs,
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
        # 每次状态更新只给同一异常生产动作分配一次线索信用，即使
        # 多次证据查询引用它；异常分数及相似度不参与信用计算。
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


# 组合组内归一奖励与决策信用。
def advantages(rewards, credits, lambda_dec=0.3, epsilon=1e-8):
    if len(rewards) != len(credits) or not rewards:
        raise ValueError("invalid rollout group")
    mu = mean(rewards)
    sd = pstdev(rewards)
    return [
        [(reward - mu) / (sd + epsilon) + lambda_dec * c for c in credit]
        for reward, credit in zip(rewards, credits)
    ]


# 从实际轨迹提取生产和引用关系再计算信用。
def trace_credit(run, reward, **parameters):

    # 调用 validate_trace。
    validate_trace(run["spans"])
    rows = [s["payload"] for s in run["spans"] if s["kind"] == "decision_end"]
    produced_evidence = []
    produced_anomaly = []
    referenced = []
    basis = []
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
        basis.append(set(decision.get("next_action", {}).get("basis_refs", [])))
    if len(reward["deltas"]) != len(rows):
        raise ValueError("hidden reward trace mismatch")
    # 返回evidence_credit 的返回值。
    return evidence_credit(
        reward["deltas"],
        produced_evidence,
        referenced,
        produced_anomaly,
        basis,
        **parameters,
    )
