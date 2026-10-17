"""DEC-GRPO 的证据信用分配与决策优势；不包含训练调度。"""

# 引入 mean, pstdev，供本模块下面的接口使用。
from statistics import mean, pstdev

# 引入 env.trace 的共享接口，避免在业务分支中重复导入。
from env.trace import validate_trace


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
    # 将决策总数设为逐决策势能增量的数量。
    T = len(deltas)
    # 满足以下条件时处理该分支：以下条件至少一项成立。
    if any(
        # 取值：x的数量 不同于 决策总数。
        len(x) != T
        # 继续限定当前结果的迭代或筛选条件：for x in [produced_evidence, referenced_evidence, produced_anomaly, basis_refs]。
        for x in [produced_evidence, referenced_evidence, produced_anomaly, basis_refs]
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("unaligned call trace")
    # 按下面的完整表达式计算或检查该状态。
    if H < 0 or not 0 <= kappa <= 1 or alpha < 0 or gamma < 0 or alpha + gamma > 1:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("invalid DEC parameters")
    # 将可训练决策掩码设为条件成立时取 真 乘以 决策总数，否则取 可训练决策掩码。
    trainable = [True] * T if trainable is None else trainable
    # 满足以下条件时处理该分支：可训练决策掩码的数量 不同于 决策总数 或 以下条件至少一项成立。
    if len(trainable) != T or any(type(value) is not bool for value in trainable):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("trainable mask must align with every decision")
    # 将直接证据信用设为0.0 乘以 决策总数。
    direct = [0.0] * T
    # 将异常线索信用设为0.0 乘以 决策总数。
    lead = [0.0] * T
    # 将时间衰减信用设为0.0 乘以 决策总数。
    temporal = [0.0] * T
    # 将证据生产者归因设为空列表。
    links = []
    # 将异常线索归因设为空列表。
    lead_links = []
    # 将每次势能变化回传到有效时间范围内的证据生产动作。
    for k, delta in enumerate(deltas):
        # 将可选样本或信用时间范围设为指定边界内的序号范围。
        eligible = range(max(0, k - H), k + 1)
        # 将被引用证据的生产动作设为按以下迭代与筛选条件收集的结果。
        producers = [
            # 取值：生产动作序号。
            t
            # 继续限定当前结果的迭代或筛选条件：for t in eligible。
            for t in eligible
            # 继续限定当前结果的迭代或筛选条件：if set(produced_evidence[t]) & set(referenced_evidence[k])。
            if set(produced_evidence[t]) & set(referenced_evidence[k])
        ]
        # 依次处理可选样本或信用时间范围中的生产动作序号。
        for t in eligible:
            # 把 时间衰减系数 的幂次 状态更新序号 减去 生产动作序号 乘以 本次势能变化 累计到 时间衰减信用[生产动作序号]。
            temporal[t] += kappa ** (k - t) * delta
        # 依次处理被引用证据的生产动作中的生产动作序号。
        for t in producers:
            # 将本次分配的衰减信用设为时间衰减系数 的幂次 状态更新序号 减去 生产动作序号 乘以 本次势能变化 除以 1的最大值。
            value = kappa ** (k - t) * delta / max(1, len(producers))
            # 把 本次分配的衰减信用 累计到 直接证据信用[生产动作序号]。
            direct[t] += value
            # 追加当前记录；目标为 证据生产者归因。
            links.append({"producer": t, "update": k, "credit": value})
        # 每次状态更新只给同一异常生产动作分配一次线索信用，即使
        # 多次证据查询引用它；异常分数及相似度不参与信用计算。
        lead_producers = {}
        # 依次处理可选样本或信用时间范围中的生产动作序号。
        for t in eligible:
            # 将经由的证据查询动作设为按以下迭代与筛选条件收集的结果。
            via = [
                # 取值：中间证据查询序号。
                u
                # 继续限定当前结果的迭代或筛选条件：for u in range(t + 1, k + 1)。
                for u in range(t + 1, k + 1)
                # 继续限定当前结果的迭代或筛选条件：if set(produced_anomaly[t]) & set(basis_refs[u])。
                if set(produced_anomaly[t]) & set(basis_refs[u])
                # 继续限定当前结果的迭代或筛选条件：and set(produced_evidence[u]) & set(referenced_evidence[k])。
                and set(produced_evidence[u]) & set(referenced_evidence[k])
            ]
            # 满足以下条件时处理该分支：经由的证据查询动作。
            if via:
                # 将异常线索生产动作[生产动作序号]设为经由的证据查询动作。
                lead_producers[t] = via
        # 依次处理异常线索生产动作的键值对中的生产动作序号、经由的证据查询动作。
        for t, via in lead_producers.items():
            # 将本次分配的衰减信用设为时间衰减系数 的幂次 状态更新序号 减去 生产动作序号 乘以 本次势能变化 除以 1的最大值。
            value = kappa ** (k - t) * delta / max(1, len(lead_producers))
            # 把 本次分配的衰减信用 累计到 异常线索信用[生产动作序号]。
            lead[t] += value
            # 追加当前记录；目标为 异常线索归因。
            lead_links.append({"producer": t, "via": via, "update": k, "credit": value})
    # 将混合信用设为按以下迭代与筛选条件收集的结果。
    combined = [
        # 取值：直接证据信用权重 乘以 直接证据信用 加上 异常线索信用权重 乘以 异常线索信用 加上 1 减去 直接证据信用权重 减去 异常线索信用权重 乘以 时间衰减信用。
        alpha * l + gamma * a + (1 - alpha - gamma) * e
        # 继续限定当前结果的迭代或筛选条件：for l, a, e in zip(direct, lead, temporal)。
        for l, a, e in zip(direct, lead, temporal)
    ]
    # 将参与信用归一化的可训练决策设为按以下迭代与筛选条件收集的结果。
    selected = [c for c, mask in zip(combined, trainable) if mask]
    # 将组内均值设为条件成立时取 参与信用归一化的可训练决策的均值，否则取 0.0。
    mu = mean(selected) if selected else 0.0
    # 将组内总体标准差设为条件成立时取 参与信用归一化的可训练决策的总体标准差，否则取 0.0。
    sd = pstdev(selected) if selected else 0.0
    # 将归一化并裁剪的信用设为按以下迭代与筛选条件收集的结果。
    normalized = [
        # 取值：条件成立时取 -credit_clip的最大值，否则取 0.0。
        max(-credit_clip, min(credit_clip, (c - mu) / (sd + epsilon))) if mask else 0.0
        # 继续限定当前结果的迭代或筛选条件：for c, mask in zip(combined, trainable)。
        for c, mask in zip(combined, trainable)
    ]
    # 返回按字段组织的记录。
    return {
        # 字段 temporal：记录 时间衰减信用。
        "temporal": temporal,
        # 字段 evidence：记录 直接证据信用。
        "evidence": direct,
        # 字段 lead：记录 异常线索信用。
        "lead": lead,
        # 字段 combined：记录 混合信用。
        "combined": combined,
        # 字段 normalized：记录 归一化并裁剪的信用。
        "normalized": normalized,
        # 字段 evidence_links：记录 证据生产者归因。
        "evidence_links": links,
        # 字段 anomaly_lead_links：记录 异常线索归因。
        "anomaly_lead_links": lead_links,
    }


# 组合组内归一奖励与决策信用。
def advantages(rewards, credits, lambda_dec=0.3, epsilon=1e-8):
    # 满足以下条件时处理该分支：组内终局奖励的数量 不同于 逐决策信用的数量 或 不满足（组内终局奖励）。
    if len(rewards) != len(credits) or not rewards:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("invalid rollout group")
    # 将组内均值设为组内终局奖励的均值。
    mu = mean(rewards)
    # 将组内总体标准差设为组内终局奖励的总体标准差。
    sd = pstdev(rewards)
    # 返回按以下迭代与筛选条件收集的结果。
    return [
        # 取值：按以下迭代与筛选条件收集的结果。
        [(reward - mu) / (sd + epsilon) + lambda_dec * c for c in credit]
        # 继续限定当前结果的迭代或筛选条件：for reward, credit in zip(rewards, credits)。
        for reward, credit in zip(rewards, credits)
    ]


# 从实际轨迹提取生产和引用关系再计算信用。
def trace_credit(run, reward, **parameters):

    # 调用 validate_trace。
    validate_trace(run["spans"])
    # 将rows设为按以下迭代与筛选条件收集的结果。
    rows = [s["payload"] for s in run["spans"] if s["kind"] == "decision_end"]
    # 将各决策新产证据设为空列表。
    produced_evidence = []
    # 将各决策新产异常设为空列表。
    produced_anomaly = []
    # 将使用过的证据设为空列表。
    referenced = []
    # 将动作依据集合设为空列表。
    basis = []
    # 将续跑初始记忆设为首个匹配项，缺失时采用指定默认值。
    initial = next(
        # 取值：按以下迭代与筛选条件收集的结果。
        (s["payload"] for s in run["spans"] if s["kind"] == "initial_state"),
        # 没有匹配记录时明确返回空值。
        None,
    )
    # 将此前已存在的证据标识设为条件成立时取 续跑初始记忆['memory']['evidence']的去重集合，否则取 空去重集合。
    seen_e = set(initial["memory"]["evidence"]) if initial else set()
    # 将此前已存在的异常标识设为条件成立时取 续跑初始记忆['memory']['anomalies']的去重集合，否则取 空去重集合。
    seen_a = set(initial["memory"]["anomalies"]) if initial else set()
    # 依次处理rows中的row。
    for row in rows:
        # 将result设为row['result'] 或 按字段组织的记录。
        result = row["result"] or {}
        # 将结构化决策设为row['decision'] 或 按字段组织的记录。
        decision = row["decision"] or {}
        # 将本次新产证据标识设为result中键'evidence_card_ids'的值或默认值的去重集合 减去 此前已存在的证据标识。
        new_e = set(result.get("evidence_card_ids", [])) - seen_e
        # 将本次新产异常标识设为result中键'anomaly_card_ids'的值或默认值的去重集合 减去 此前已存在的异常标识。
        new_a = set(result.get("anomaly_card_ids", [])) - seen_a
        # 把 本次新产证据标识 累计到 此前已存在的证据标识。
        seen_e |= new_e
        # 把 本次新产异常标识 累计到 此前已存在的异常标识。
        seen_a |= new_a
        # 追加当前记录；目标为 各决策新产证据。
        produced_evidence.append(new_e)
        # 追加当前记录；目标为 各决策新产异常。
        produced_anomaly.append(new_a)
        # 追加当前记录；目标为 使用过的证据。
        referenced.append(
            {
                # 取值：r。
                r
                # 继续限定当前结果的迭代或筛选条件：for op in decision.get("memory_ops", [])。
                for op in decision.get("memory_ops", [])
                # 继续限定当前结果的迭代或筛选条件：for r in op.get("evidence_refs", [])。
                for r in op.get("evidence_refs", [])
            }
        )
        # 追加当前记录；目标为 动作依据集合。
        basis.append(set(decision.get("next_action", {}).get("basis_refs", [])))
    # 满足以下条件时处理该分支：独立评价奖励['deltas']的数量 不同于 rows的数量。
    if len(reward["deltas"]) != len(rows):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("hidden reward trace mismatch")
    # 返回evidence_credit 的返回值。
    return evidence_credit(
        # 取值：独立评价奖励['deltas']。
        reward["deltas"],
        # 取值：各决策新产证据。
        produced_evidence,
        # 取值：使用过的证据。
        referenced,
        # 取值：各决策新产异常。
        produced_anomaly,
        # 取值：动作依据集合。
        basis,
        # 参数 None：使用 parameters。
        **parameters,
    )
