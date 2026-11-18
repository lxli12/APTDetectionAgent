"""DEC-GRPO 的证据信用分配与决策优势；不包含训练调度。"""

# 模块关系：训练链路：任务／轨迹输入 → 本模块的生成、筛选、分词或优化 → 可恢复训练产物；复用同一调查接口，标签评价与模型输入分开。

from statistics import mean, pstdev

from env.trace import validate_trace

# 引入 env.trace 的共享接口，避免在业务分支中重复导入。


# 用途：沿证据引用与时间邻近关系分配信用。
# 输入：deltas：逐动作或逐快照的评价增量。
#       produced_evidence：动作产生和后续引用的证据／异常集合，供信用分配。
#       referenced_evidence：动作产生和后续引用的证据／异常集合，供信用分配。
#       produced_anomaly：动作产生和后续引用的证据／异常集合，供信用分配。
#       referenced_anomaly：动作产生和后续引用的证据／异常集合，供信用分配。
#       trainable：哪些动作 token 或样本参与梯度更新；默认 None。
#       H：决策信用传播的时间范围；默认 4。
#       kappa：信用分配／奖励算法的配置系数或裁剪界限；默认 0.8。
#       alpha：信用分配／奖励算法的配置系数或裁剪界限；默认 0.4。
#       gamma：信用分配／奖励算法的配置系数或裁剪界限；默认 0.3。
#       credit_clip：信用分配／奖励算法的配置系数或裁剪界限；默认 3.0。
#       epsilon：数值稳定项或当前算法的平滑参数；默认 1e-08。
# 返回：字典（temporal, evidence, lead, combined, normalized, evidence_links,
# anomaly_lead_links）。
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


# 用途：组合组内归一奖励与决策信用。
# 输入：rewards：整段奖励、逐动作信用或当前奖励值。
#       credits：整段奖励、逐动作信用或当前奖励值。
#       lambda_dec：信用分配／奖励算法的配置系数或裁剪界限；默认 0.3。
#       epsilon：数值稳定项或当前算法的平滑参数；默认 1e-08。
# 返回：按推导式筛选／映射后的列表。
def advantages(rewards, credits, lambda_dec=0.3, epsilon=1e-8):
    if len(rewards) != len(credits) or not rewards:
        raise ValueError("invalid rollout group")
    mu = mean(rewards)
    sd = pstdev(rewards)
    return [
        [(reward - mu) / (sd + epsilon) + lambda_dec * c for c in credit]
        for reward, credit in zip(rewards, credits)
    ]


# 用途：从实际轨迹提取生产和引用关系再计算信用。
# 输入：run：当前运行的状态集合或实验目录。
#       reward：整段奖励、逐动作信用或当前奖励值。
#       parameters：当前组件的参数映射。
# 返回：evidence_credit(reward['deltas'], produced_evidence, referenced,
# produced_anomaly, referenced_anomaly, **parameters)。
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
