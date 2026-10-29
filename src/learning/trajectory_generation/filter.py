"""轨迹质量检查、去重、配额筛选及调用版本核验。"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path
import json

from env.trace import validate_trace
from storage import digest

# 延迟解析类型标注，避免类型声明造成运行时循环依赖。

# 引入 datetime，供本模块下面的接口使用。

# 引入 Counter, defaultdict, deque，供本模块下面的接口使用。

# 以路径对象处理资源和产物位置。

# 读写结构化配置和轨迹记录。

# 引入 validate_trace，供本模块下面的接口使用。

# 引入 digest，供本模块下面的接口使用。

# 校验实际执行轨迹，并按质量、去重与配额规则选择训练语料。


# 固定各调查类型在选定语料中的目标比例。
QUOTAS = {
    # 字段 monitor_benign：记录 0.2。
    "monitor_benign": 0.20,
    # 字段 detector_triage：记录 0.15。
    "detector_triage": 0.15,
    # 字段 causal_investigation：记录 0.2。
    "causal_investigation": 0.20,
    # 字段 competing_hypotheses：记录 0.1。
    "competing_hypotheses": 0.10,
    # 字段 long_horizon_memory：记录 0.1。
    "long_horizon_memory": 0.10,
    # 字段 multi_case_scheduling：记录 0.1。
    "multi_case_scheduling": 0.10,
    # 字段 error_recovery：记录 0.05。
    "error_recovery": 0.05,
    # 字段 alert_lifecycle：记录 0.1。
    "alert_lifecycle": 0.10,
}
# 规定各调查类型的最低质量要求。
MINIMUM = {
    # 字段 monitor_benign：记录 4、0.6。
    "monitor_benign": (4, 0.60),
    # 字段 detector_triage：记录 4、0.6。
    "detector_triage": (4, 0.60),
    # 字段 causal_investigation：记录 8、0.6。
    "causal_investigation": (8, 0.60),
    # 字段 competing_hypotheses：记录 8、0.6。
    "competing_hypotheses": (8, 0.60),
    # 字段 long_horizon_memory：记录 12、0.55。
    "long_horizon_memory": (12, 0.55),
    # 字段 multi_case_scheduling：记录 12、0.55。
    "multi_case_scheduling": (12, 0.55),
    # 字段 error_recovery：记录 6、0.55。
    "error_recovery": (6, 0.55),
    # 字段 alert_lifecycle：记录 8、0.6。
    "alert_lifecycle": (8, 0.60),
}
# 将STAGES设为按字段组织的记录。
STAGES = {
    # 字段 pilot-500：记录 500、250、2、4000。
    "pilot-500": (500, 250, 2, 4000),
    # 字段 scale-1000：记录 1000、400、3、8000。
    "scale-1000": (1000, 400, 3, 8000),
    # 字段 full-1500：记录 1500、500、3、12000。
    "full-1500": (1500, 500, 3, 12000),
}


# ── 轨迹语义签名 ──
# 归一化可变标识并计算轨迹动作的语义去重签名。
def semantic_signature(calls):
    # 将生成标识的归一化映射设为按字段组织的记录。
    aliases = {}
    # 将counters设为Counter 的返回值。
    counters = Counter()

    # 递归统一记录标识并排除不影响动作语义的文本字段。
    def normalize(value, key=""):
        # 满足以下条件时处理该分支：isinstance 的返回值。
        if isinstance(value, dict):
            # 返回按以下迭代与筛选条件收集的结果。
            return {
                # 取值：k。
                k: normalize(v, k)
                # 继续限定当前结果的迭代或筛选条件：for k, v in sorted(value.items())。
                for k, v in sorted(value.items())
                # 继续限定当前结果的迭代或筛选条件：if k。
                if k
                # 按下面的完整表达式计算或检查该状态。
                not in {
                    # 取值：'decision_summary'。
                    "decision_summary",
                    # 取值：'expected_information'。
                    "expected_information",
                    # 取值：'summary'。
                    "summary",
                    # 取值：'claim'。
                    "claim",
                    # 取值：'question'。
                    "question",
                    # 取值：'reason'。
                    "reason",
                    # 取值：'resolution'。
                    "resolution",
                    # 取值：'insufficient_evidence_boundary'。
                    "insufficient_evidence_boundary",
                    # 取值：'decision_id'。
                    "decision_id",
                }
            }
        # 满足以下条件时处理该分支：isinstance 的返回值。
        if isinstance(value, list):
            # 返回按以下迭代与筛选条件收集的结果。
            return [normalize(v, key) for v in value]
        # 满足以下条件时处理该分支：key 属于 'attack_id'、'knowledge_version'。
        if key in ("attack_id", "knowledge_version"):
            # 返回value。
            return value
        # 满足以下条件时处理该分支：isinstance 的返回值 且 key.endswith 的返回值 或 key.endswith 的返回值 或 value.startswith 的返回值。
        if isinstance(value, str) and (
            # 取值：key.endswith 的返回值。
            key.endswith("_id")
            # 继续限定当前结果的迭代或筛选条件：or key.endswith("_refs")。
            or key.endswith("_refs")
            # 继续限定当前结果的迭代或筛选条件：or value.startswith(("EV-", "ANOM-", "GAP-", "case-", "alert-"))。
            or value.startswith(("EV-", "ANOM-", "GAP-", "case-", "alert-"))
        ):
            # 保留源节点、边及产物指纹，仅归一化生成的调查记录标识。
            if value.startswith(("node:", "edge:", "sha256:")):
                # 返回value。
                return value
            # 满足以下条件时处理该分支：value 不属于 生成标识的归一化映射。
            if value not in aliases:
                # 将kind设为key 或 'record'。
                kind = key or "record"
                # 把 1 累计到 counters[kind]。
                counters[kind] += 1
                # 将生成标识的归一化映射[value]设为kind 加上 ':' 加上 counters[kind]的文本。
                aliases[value] = kind + ":" + str(counters[kind])
            # 返回生成标识的归一化映射[value]。
            return aliases[value]
        # 返回value。
        return value

    # 返回按以下迭代与筛选条件收集的结果的内容指纹。
    return digest(
        [
            # 取值：normalize。
            normalize(
                {
                    # 字段 action：记录 c中键'llm'的值或默认值中键'response'的值或默认值中键'next_action'的值或默认值。
                    "action": c.get("llm", {})
                    .get("response", {})
                    .get(
                        "tool_calls",
                        c.get("llm", {}).get("response", {}).get("next_action"),
                    ),
                    # 字段 ops：记录 c['operations']。
                    "ops": c["operations"],
                    # 字段 knowledge：记录 按以下迭代与筛选条件收集的结果。
                    "knowledge": [
                        {
                            # 取值：k。
                            k: card[k]
                            # 继续限定当前结果的迭代或筛选条件：for k in (。
                            for k in (
                                # 取值：'attack_id'。
                                "attack_id",
                                # 取值：'knowledge_version'。
                                "knowledge_version",
                                # 取值：'source_object_ids'。
                                "source_object_ids",
                            )
                        }
                        # 继续限定当前结果的迭代或筛选条件：for card in c["cards"].get("knowledge", [])。
                        for card in c["cards"].get("knowledge", [])
                    ],
                    # 字段 facts：记录 按以下迭代与筛选条件收集的结果。
                    "facts": [
                        # 取值：按以下迭代与筛选条件收集的结果。
                        [x["raw_refs"] for x in c["cards"][kind]]
                        # 继续限定当前结果的迭代或筛选条件：for kind in ("evidence", "anomalies")。
                        for kind in ("evidence", "anomalies")
                    ],
                }
            )
            # 继续限定当前结果的迭代或筛选条件：for c in calls。
            for c in calls
        ]
    )


# ── 质量检查与有效决策掩码 ──
# 检查轨迹合法性、证据使用和调查类型等质量指标。
def assess(records):
    # 将调用轨迹设为validate_trace 的返回值。
    calls = validate_trace(records)
    # 将决策总数设为调用轨迹的数量。
    T = len(calls)
    # 满足以下条件时处理该分支：调用轨迹[-1]中键'result'的值或默认值中键'status'的值或默认值 不同于 'ok'。
    if calls[-1].get("result", {}).get("status") != "ok":
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("trajectory ends in illegal tool state")
    # 将后续动作引用集合设为按以下迭代与筛选条件收集的结果。
    later_refs = [set() for _ in calls]
    # 将已被后续动作使用的记录设为空去重集合。
    used = set()
    # 依次处理指定边界内的序号范围中的i。
    for i in range(T - 1, -1, -1):
        # 将后续动作引用集合[i]设为已被后续动作使用的记录的去重集合。
        later_refs[i] = set(used)
        # 将c设为调用轨迹[i]。
        c = calls[i]
        # 满足以下条件时处理该分支：c['valid']。
        if c["valid"]:
            # 依次处理c['operations']中的记忆操作。
            for op in c["operations"]:
                # 合并当前状态；目标为 已被后续动作使用的记录。
                used.update(op["evidence_refs"] + op["anomaly_refs"])
            # 满足以下条件时处理该分支：c中键'result'的值或默认值中键'status'的值或默认值 等于 'ok'。
            if c.get("result", {}).get("status") == "ok":
                # 合并当前状态；目标为 已被后续动作使用的记录。
                used.update(
                    c["end"]["decision"].get("next_action", {}).get("basis_refs", [])
                )
    # 将有效决策掩码设为空列表。
    effective = []
    # 将此前已有的卡片标识设为空去重集合。
    seen_cards = set()
    # 将已统计的语义变更设为空去重集合。
    seen_updates = set()
    # 将出现过的记忆操作设为空去重集合。
    names = set()
    # 将是否完成错误恢复设为假。
    recovered = False
    # 将已唤醒案件设为空去重集合。
    wake_cases = set()
    # 将曾延期案件设为空去重集合。
    deferred_cases = set()
    # 将是否展示跨时段记忆设为假。
    long_memory = False
    # 将案件调度是否带来有效信息设为假。
    focus_improved = False
    # 将续跑初始记忆设为首个匹配项，缺失时采用指定默认值。
    initial = next(
        # 取值：按以下迭代与筛选条件收集的结果。
        (s["payload"]["memory"] for s in records if s["kind"] == "initial_state"),
        # 没有匹配记录时明确返回空值。
        None,
    )
    # 满足以下条件时处理该分支：续跑初始记忆。
    if initial:
        # 合并当前状态；目标为 此前已有的卡片标识。
        seen_cards.update(initial["evidence"])
        # 合并当前状态；目标为 此前已有的卡片标识。
        seen_cards.update(initial["anomalies"])
        # 合并当前状态；目标为 曾延期案件。
        deferred_cases.update(
            # 取值：k。
            k
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for k, c in initial["cases"].items()
            # 继续限定当前分支或筛选项，条件以本行表达式为准。
            if c["status"] == "deferred"
        )
    # 仅依据实际成功执行的动作统计调查技能和有效性。
    for i, c in enumerate(calls):
        # 将工具执行成功标记设为c中键'result'的值或默认值中键'status'的值或默认值 等于 'ok'。
        success = c.get("result", {}).get("status") == "ok"
        # 将本次记忆操作设为c['operations']。
        ops = c["operations"]
        # 将本次操作名称集合设为按以下迭代与筛选条件收集的结果。
        opnames = {o["op"] for o in ops}
        # 把 本次操作名称集合 累计到 出现过的记忆操作。
        names |= opnames
        # 将本次返回事实卡片标识设为按以下迭代与筛选条件收集的结果 与之取并集 按以下迭代与筛选条件收集的结果。
        raw_ids = {x["evidence_id"] for x in c["cards"]["evidence"]} | {
            # 取值：x['anomaly_id']。
            x["anomaly_id"]
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for x in c["cards"]["anomalies"]
        }
        # 将new设为本次返回事实卡片标识 减去 此前已有的卡片标识。
        new = raw_ids - seen_cards
        # 把 本次返回事实卡片标识 累计到 此前已有的卡片标识。
        seen_cards |= raw_ids
        # 将状态变化标记设为假。
        changed = False
        # 依次处理本次记忆操作中的记忆操作。
        for op in ops:
            # 将动作语义签名设为semantic_signature 的返回值。
            sig = semantic_signature(
                [
                    {
                        # 字段 operations：记录 记忆操作。
                        "operations": [op],
                        # 字段 cards：记录 按字段组织的记录。
                        "cards": {"evidence": [], "anomalies": [], "knowledge": []},
                    }
                ]
            )
            # 按下面的完整表达式计算或检查该状态。
            if (
                # 取值：动作语义签名 不属于 已统计的语义变更。
                sig not in seen_updates
                # 继续限定当前结果的迭代或筛选条件：and (op["evidence_refs"] or op["anomaly_refs"])。
                and (op["evidence_refs"] or op["anomaly_refs"])
                # 继续限定当前结果的迭代或筛选条件：and op["op"] not in ("record_detector_choice", "set_focus_case")。
                and op["op"] not in ("record_detector_choice", "set_focus_case")
            ):
                # 将状态变化标记设为真。
                changed = True
            # 纳入当前集合；目标为 已统计的语义变更。
            seen_updates.add(sig)
            # 满足以下条件时处理该分支：记忆操作['op'] 等于 'defer_case'。
            if op["op"] == "defer_case":
                # 纳入当前集合；目标为 曾延期案件。
                deferred_cases.add(op["arguments"]["case_id"])
            # 满足以下条件时处理该分支：记忆操作['op'] 等于 'resume_case' 且 记忆操作['arguments']['case_id'] 属于 已唤醒案件 与之取交集 曾延期案件。
            if (
                # 取值：记忆操作['op'] 等于 'resume_case'。
                op["op"] == "resume_case"
                # 继续限定当前结果的迭代或筛选条件：and op["arguments"]["case_id"] in wake_cases & deferred_cases。
                and op["arguments"]["case_id"] in wake_cases & deferred_cases
            ):
                # 将是否展示跨时段记忆设为真。
                long_memory = True
                # 将状态变化标记设为真。
                changed = True
        # 合并当前状态；目标为 已唤醒案件。
        wake_cases.update(c.get("wake", {}))
        # 将本次是否纠正前次错误设为工具执行成功标记 且 i 大于 0 且 调用轨迹[i 减去 1]中键'result'的值或默认值中键'status'的值或默认值 不同于 'ok'。
        recovery = (
            # 取值：工具执行成功标记 且 i 大于 0 且 调用轨迹[i 减去 1]中键'result'的值或默认值中键'status'的值或默认值 不同于 'ok'。
            success
            # 继续限定当前分支或筛选项，条件以本行表达式为准。
            and i > 0
            # 继续限定当前分支或筛选项，条件以本行表达式为准。
            and calls[i - 1].get("result", {}).get("status") != "ok"
        )
        # 把 本次是否纠正前次错误 累计到 是否完成错误恢复。
        recovered |= recovery
        # 满足以下条件时处理该分支：本次操作名称集合 与之取交集 'set_focus_case'、'merge_cases'、'split_case' 且 new 与之取交集 后续动作引用集合[i]。
        if (
            # 取值：本次操作名称集合 与之取交集 'set_focus_case'、'merge_cases'、'split_case'。
            opnames & {"set_focus_case", "merge_cases", "split_case"}
            # 继续限定当前结果的迭代或筛选条件：and new & later_refs[i]。
            and new & later_refs[i]
        ):
            # 将案件调度是否带来有效信息设为真。
            focus_improved = True
            # 将状态变化标记设为真。
            changed = True
        # 追加当前记录；目标为 有效决策掩码。
        effective.append(
            # 取值：bool。
            bool(
                # 取值：c['valid']。
                c["valid"]
                # 继续限定当前结果的迭代或筛选条件：and (changed or (success and (bool(new & later_refs[i]) or recovery)))。
                and (changed or (success and (bool(new & later_refs[i]) or recovery)))
            )
        )
    # 满足以下条件时处理该分支：是否展示跨时段记忆。
    if long_memory:
        # 将调查主类型设为'long_horizon_memory'。
        primary = "long_horizon_memory"
    # 满足以下条件时处理该分支：案件调度是否带来有效信息。
    elif focus_improved:
        # 将调查主类型设为'multi_case_scheduling'。
        primary = "multi_case_scheduling"
    # 满足以下条件时处理该分支：是否完成错误恢复。
    elif recovered:
        # 将调查主类型设为'error_recovery'。
        primary = "error_recovery"
    # 满足以下条件时处理该分支：出现过的记忆操作 与之取交集 'update_alert'、'retract_alert'、'emit_alert'。
    elif names & {"update_alert", "retract_alert", "emit_alert"}:
        # 将调查主类型设为'alert_lifecycle'。
        primary = "alert_lifecycle"
    # 满足以下条件时处理该分支：'add_benign_alternative' 属于 出现过的记忆操作 且 'record_evidence_assessment' 属于 出现过的记忆操作。
    elif "add_benign_alternative" in names and "record_evidence_assessment" in names:
        # 将调查主类型设为'competing_hypotheses'。
        primary = "competing_hypotheses"
    # 满足以下条件时处理该分支：以下条件至少一项成立。
    elif any(
        # 取值：c['valid'] 且 c中键'result'的值或默认值中键'tool_name'的值或默认值 等于 'trace_provenance'。
        c["valid"] and c.get("result", {}).get("tool_name") == "trace_provenance"
        # 继续限定当前结果的迭代或筛选条件：for c in calls。
        for c in calls
    ):
        # 将调查主类型设为'causal_investigation'。
        primary = "causal_investigation"
    # 满足以下条件时处理该分支：以下条件至少一项成立。
    elif any(
        # 取值：c['valid'] 且 c中键'result'的值或默认值中键'tool_name'的值或默认值 等于 'query_detector'。
        c["valid"] and c.get("result", {}).get("tool_name") == "query_detector"
        # 继续限定当前结果的迭代或筛选条件：for c in calls。
        for c in calls
    ):
        # 将调查主类型设为'detector_triage'。
        primary = "detector_triage"
    # 其余情况使用下面的替代路径。
    else:
        # 将调查主类型设为'monitor_benign'。
        primary = "monitor_benign"
    # 将数量或有效决策数设为有效决策掩码的总和。
    count = sum(effective)
    # 将最低有效决策数、概率比或有效步骤比例设为MINIMUM[调查主类型]。
    minimum, ratio = MINIMUM[primary]
    # 返回按字段组织的记录。
    return {
        # 字段 primary_type：记录 调查主类型。
        "primary_type": primary,
        # 字段 effective_mask：记录 有效决策掩码。
        "effective_mask": effective,
        # 字段 effective_decisions：记录 数量或有效决策数。
        "effective_decisions": count,
        # 字段 total_decisions：记录 决策总数。
        "total_decisions": T,
        # 字段 effective_step_ratio：记录 数量或有效决策数 除以 决策总数。
        "effective_step_ratio": count / T,
        # 字段 accepted：记录 数量或有效决策数 不小于 最低有效决策数 且 数量或有效决策数 除以 决策总数 不小于 概率比或有效步骤比例。
        "accepted": count >= minimum and count / T >= ratio,
        # 字段 signature：记录 semantic_signature 的返回值。
        "signature": semantic_signature(calls),
        # 字段 skill_tags：记录 出现过的记忆操作的有序结果。
        "skill_tags": sorted(names),
        # 字段 error_recovered：记录 是否完成错误恢复。
        "error_recovered": recovered,
    }


# ── 候选来源核验 ──
# 核对候选轨迹与真实完成运行、教师身份和评估结果。
def verify_candidate(candidate, evaluator_socket=None, evaluator_uid=None):
    # 引入 read_completed_run，供本模块下面的接口使用。
    from evaluation.report import read_completed_run

    # 将已执行调查设为read_completed_run 的返回值。
    run = read_completed_run(candidate["run_path"])
    # 将identity设为json.loads 的返回值。
    identity = json.loads((Path(candidate["run_path"]) / "attempt.json").read_text())
    # 按下面的完整表达式计算或检查该状态。
    if (
        # 取值：identity['task'] 不同于 已执行调查['manifest']['task']。
        identity["task"] != run["manifest"]["task"]
        # 继续限定当前结果的迭代或筛选条件：or identity["policy_hash"] != run["manifest"]["policy_hash"]。
        or identity["policy_hash"] != run["manifest"]["policy_hash"]
        # 继续限定当前结果的迭代或筛选条件：or identity["config_hash"] != candidate.get("config_hash")。
        or identity["config_hash"] != candidate.get("config_hash")
        # 继续限定当前结果的迭代或筛选条件：or any(。
        or any(
            # 取值：identity[key] 不同于 候选轨迹或检查点中键key的值或默认值。
            identity[key] != candidate.get(key)
            # 继续限定当前结果的迭代或筛选条件：for key in ("teacher", "task_family_id", "protocol_hash")。
            for key in ("teacher", "task_family_id", "protocol_hash")
        )
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError(
            # 取值：'candidate teacher/family/protocol differs from executed attempt'。
            "candidate teacher/family/protocol differs from executed attempt"
        )

    # 将实际模型版本汇总设为version_inventory 的返回值。
    inventory = version_inventory(run["spans"])
    # 按下面的完整表达式计算或检查该状态。
    if (
        # 取值：实际模型版本汇总 不同于 候选轨迹或检查点中键'version_inventory'的值或默认值。
        inventory != candidate.get("version_inventory")
        # 继续限定当前结果的迭代或筛选条件：or inventory["missing_provenance"]。
        or inventory["missing_provenance"]
        # 继续限定当前结果的迭代或筛选条件：or not inventory["calls"]。
        or not inventory["calls"]
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("candidate lacks complete actual teacher version provenance")
    # 满足以下条件时处理该分支：evaluator_socket 是 空值 或 evaluator_uid 是 空值。
    if evaluator_socket is None or evaluator_uid is None:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("fresh independent evaluator verification required")
    # 引入 request_reward，供本模块下面的接口使用。
    from evaluation.reward import request_reward

    # 将独立评价或审阅回执设为request_reward 的返回值。
    receipt = request_reward(evaluator_socket, candidate["run_path"], evaluator_uid)
    # 将待序列化内容设为按以下迭代与筛选条件收集的结果。
    body = {k: v for k, v in receipt.items() if k != "signal_hash"}
    # 按下面的完整表达式计算或检查该状态。
    if (
        # 取值：待序列化内容的内容指纹 不同于 独立评价或审阅回执中键'signal_hash'的值或默认值。
        digest(body) != receipt.get("signal_hash")
        # 继续限定当前结果的迭代或筛选条件：or receipt.get("source_run_hash") != run["source_run_hash"]。
        or receipt.get("source_run_hash") != run["source_run_hash"]
        # 继续限定当前结果的迭代或筛选条件：or receipt.get("run_id") != candidate["trajectory_id"]。
        or receipt.get("run_id") != candidate["trajectory_id"]
        # 继续限定当前结果的迭代或筛选条件：or receipt.get("policy_hash") != run["manifest"]["policy_hash"]。
        or receipt.get("policy_hash") != run["manifest"]["policy_hash"]
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("evaluation receipt does not match completed execution")
    # 按下面的完整表达式计算或检查该状态。
    if (
        # 取值：已执行调查['spans'] 不同于 候选轨迹或检查点['spans']。
        run["spans"] != candidate["spans"]
        # 继续限定当前结果的迭代或筛选条件：or not run["manifest"]["production_data"]。
        or not run["manifest"]["production_data"]
        # 继续限定当前结果的迭代或筛选条件：or run["manifest"]["termination_reason"] == "protocol_invalid_limit"。
        or run["manifest"]["termination_reason"] == "protocol_invalid_limit"
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("candidate is not a legal production trajectory")
    # 返回已执行调查。
    return run


# ── 语料选择和去重 ──
# 按阶段配额、任务族上限及教师比例选择合格轨迹。
def select_corpus(
    # 参数 candidates：候选线索。
    candidates,
    # 所选择的语料规模阶段。
    stage,
    # 本批质量与审阅规则的身份。
    quality_policy_hash,
    # 独立评价服务的 Unix socket。
    evaluator_socket=None,
    # 用于核验独立评价进程身份的用户编号。
    evaluator_uid=None,
):
    # 将target、任务族数量下限、单任务族轨迹上限、有效决策数量下限设为STAGES[执行阶段]。
    target, families_required, family_cap, effective_required = STAGES[stage]
    # 将按类别与来源分组的候选设为defaultdict 的返回值。
    buckets = defaultdict(lambda: defaultdict(deque))
    # 将拒绝的候选记录设为空列表。
    rejected = []
    # 验证并分组候选轨迹，同时记录拒绝原因。
    for candidate in sorted(candidates, key=lambda c: c["trajectory_id"]):
        # 执行可失败的操作，由下面的异常或收尾分支处理恢复。
        try:
            # 调用 verify_candidate。
            verify_candidate(candidate, evaluator_socket, evaluator_uid)
            # 将冻结知识快照指纹设为候选轨迹或检查点['spans'][0]['resource_refs']中键'knowledge_manifest_hash'的值或默认值。
            knowledge_hash = candidate["spans"][0]["resource_refs"].get(
                # 取值：'knowledge_manifest_hash'。
                "knowledge_manifest_hash"
            )
            # 满足以下条件时处理该分支：不满足（冻结知识快照指纹）。
            if not knowledge_hash:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("candidate lacks frozen knowledge identity")
            # 将轨迹质量结果设为assess 的返回值。
            quality = assess(candidate["spans"])
            # 满足以下条件时处理该分支：不满足（轨迹质量结果['accepted']）。
            if not quality["accepted"]:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("effective-step quality threshold")
        # 捕获此类失败，按下面规则恢复或拒绝继续。
        except (ValueError, KeyError, FileNotFoundError) as exc:
            # 追加当前记录；目标为 拒绝的候选记录。
            rejected.append(
                # 字段 trajectory_id：记录 候选轨迹或检查点['trajectory_id']。
                {"trajectory_id": candidate["trajectory_id"], "reason": str(exc)}
            )
            # 跳过当前项，继续处理下一项。
            continue
        # 按下面的完整表达式计算或检查该状态。
        balance = (
            # 取值：候选轨迹或检查点['partition']。
            candidate["partition"],
            # 取值：候选轨迹或检查点中键'campaign_id'的值或默认值。
            candidate.get("campaign_id", "mixed"),
            # 取值：候选轨迹或检查点['teacher']['family']。
            candidate["teacher"]["family"],
            # 取值：候选轨迹或检查点中键'anomaly_view'的值或默认值。
            candidate.get("anomaly_view", "mixed"),
        )
        # 追加当前记录；目标为 按类别与来源分组的候选[轨迹质量结果['primary_type']][数据分区与教师平衡分组]。
        buckets[quality["primary_type"]][balance].append(
            # 字段 quality：记录 轨迹质量结果。
            {**candidate, "quality": quality}
        )
    # 将选定轨迹设为空列表。
    accepted = []
    # 将各类别缺额设为按字段组织的记录。
    deficits = {}
    # 将已选任务族计数设为Counter 的返回值。
    selected_families = Counter()
    # 将已选语义签名设为空去重集合。
    signatures = set()
    # 按调查类别配额和任务族上限平衡选取轨迹。
    for primary, quota in QUOTAS.items():
        # 将类别目标数量设为round 的返回值。
        required = round(target * quota)
        # 将selected设为空列表。
        selected = []
        # 将groups设为按类别与来源分组的候选[调查主类型]。
        groups = buckets[primary]
        # 条件成立期间继续处理：selected的数量 小于 类别目标数量 且 以下条件至少一项成立。
        while len(selected) < required and any(groups.values()):
            # 依次处理groups的有序结果中的key。
            for key in sorted(groups):
                # 满足以下条件时处理该分支：不满足（groups[key]）。
                if not groups[key]:
                    # 跳过当前项，继续处理下一项。
                    continue
                # 将c设为groups[key].popleft 的返回值。
                c = groups[key].popleft()
                # 将任务族标识设为c['task_family_id']。
                family = c["task_family_id"]
                # 将动作语义签名设为c['quality']['signature']。
                sig = c["quality"]["signature"]
                # 满足以下条件时处理该分支：已选任务族计数[任务族标识] 不小于 单任务族轨迹上限 或 动作语义签名 属于 已选语义签名。
                if selected_families[family] >= family_cap or sig in signatures:
                    # 跳过当前项，继续处理下一项。
                    continue
                # 追加当前记录；目标为 selected。
                selected.append(c)
                # 把 1 累计到 已选任务族计数[任务族标识]。
                selected_families[family] += 1
                # 纳入当前集合；目标为 已选语义签名。
                signatures.add(sig)
                # 满足以下条件时处理该分支：selected的数量 等于 类别目标数量。
                if len(selected) == required:
                    # 结束当前循环，不再继续本轮迭代。
                    break
        # 把 selected 累计到 选定轨迹。
        accepted += selected
        # 满足以下条件时处理该分支：selected的数量 小于 类别目标数量。
        if len(selected) < required:
            # 将各类别缺额[调查主类型]设为类别目标数量 减去 selected的数量。
            deficits[primary] = required - len(selected)
    # 将实际独立任务族数设为已选任务族计数的数量。
    families = len(selected_families)
    # 将有效决策掩码设为按以下迭代与筛选条件收集的结果的总和。
    effective = sum(c["quality"]["effective_decisions"] for c in accepted)
    # 将选定轨迹使用的知识快照设为按以下迭代与筛选条件收集的结果的有序结果。
    knowledge_hashes = sorted(
        # 取值：按以下迭代与筛选条件收集的结果。
        {c["spans"][0]["resource_refs"]["knowledge_manifest_hash"] for c in accepted}
    )
    # 满足以下条件时处理该分支：选定轨迹使用的知识快照的数量 大于 1。
    if len(knowledge_hashes) > 1:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("corpus mixes frozen knowledge snapshots")
    # 将manifest设为按字段组织的记录。
    manifest = {
        # 字段 knowledge_manifest_hash：记录 条件成立时取 选定轨迹使用的知识快照[0]，否则取 空值。
        "knowledge_manifest_hash": knowledge_hashes[0] if knowledge_hashes else None,
        # 字段 corpus_version：记录 执行阶段。
        "corpus_version": stage,
        # 字段 independent_task_families：记录 实际独立任务族数。
        "independent_task_families": families,
        # 字段 max_trajectories_per_family：记录 已选任务族计数的值集合的最大值。
        "max_trajectories_per_family": max(selected_families.values(), default=0),
        # 字段 all_programmatically_verified：记录 真。
        "all_programmatically_verified": True,
        # 字段 quota_passed：记录 不满足（各类别缺额）。
        "quota_passed": not deficits,
        # 字段 split_roles：记录 'agent_train'。
        "split_roles": ["agent_train"],
        # 字段 stage：记录 执行阶段。
        "stage": stage,
        # 字段 quality_policy_hash：记录 quality_policy_hash。
        "quality_policy_hash": quality_policy_hash,
        # 字段 accepted_trajectories：记录 选定轨迹的数量。
        "accepted_trajectories": len(accepted),
        # 字段 independent_families：记录 实际独立任务族数。
        "independent_families": families,
        # 字段 effective_decisions：记录 有效决策掩码。
        "effective_decisions": effective,
        # 字段 deficits：记录 各类别缺额。
        "deficits": deficits,
        # 字段 rejected：记录 拒绝的候选记录。
        "rejected": rejected,
        # 字段 partition_distribution：记录 Counter 的返回值的字典。
        "partition_distribution": dict(Counter(c["partition"] for c in accepted)),
        # 字段 teacher_distribution：记录 Counter 的返回值的字典。
        "teacher_distribution": dict(Counter(c["teacher"]["family"] for c in accepted)),
        # 字段 primary_distribution：记录 Counter 的返回值的字典。
        "primary_distribution": dict(
            # 取值：Counter 的返回值。
            Counter(c["quality"]["primary_type"] for c in accepted)
        ),
        # 字段 source_span_hashes：记录 按以下迭代与筛选条件收集的结果。
        "source_span_hashes": [c["spans"][-1]["span_hash"] for c in accepted],
        # 字段 teacher_version_records：记录 按以下迭代与筛选条件收集的结果。
        "teacher_version_records": [
            {
                # 字段 trajectory_id：记录 c['trajectory_id']。
                "trajectory_id": c["trajectory_id"],
                # 字段 teacher：记录 c['teacher']。
                "teacher": c["teacher"],
                # 字段 protocol_hash：记录 c中键'protocol_hash'的值或默认值。
                "protocol_hash": c.get("protocol_hash"),
                # 字段 inventory：记录 c['version_inventory']。
                "inventory": c["version_inventory"],
            }
            # 继续限定当前结果的迭代或筛选条件：for c in accepted。
            for c in accepted
        ],
        # 字段 complete：记录 假。
        "complete": False,
        # 字段 trajectory_review：记录 按字段组织的记录。
        "trajectory_review": {"status": "pending"},
        # 字段 programmatic_complete：记录 选定轨迹的数量 不小于 target 且 实际独立任务族数 不小于 任务族数量下限 且 有效决策掩码 不小于 有效决策数量下限 且 不满足（各类别缺额）。
        "programmatic_complete": len(accepted) >= target
        # 继续限定当前结果的迭代或筛选条件：and families >= families_required。
        and families >= families_required
        # 继续限定当前结果的迭代或筛选条件：and effective >= effective_required。
        and effective >= effective_required
        # 继续限定当前结果的迭代或筛选条件：and not deficits,。
        and not deficits,
    }
    # 返回选定轨迹、manifest。
    return accepted, manifest


# 生成绑定轨迹身份的审阅样本与待填写回执。


# ── 语料审阅与版本记录 ──
# 按类别和教师分组确定性选取审阅轨迹。
def review_packet(candidates, manifest, count=32, seed=11, reviewer_type="human"):
    # 满足以下条件时处理该分支：数量或有效决策数的类型 不是 int 或 数量或有效决策数 小于 1 或 随机种子的类型 不是 int。
    if type(count) is not int or count < 1 or type(seed) is not int:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("freeze a positive review count and integer seed")
    # 满足以下条件时处理该分支：审阅方式 不属于 'human'、'assistant'。
    if reviewer_type not in {"human", "assistant"}:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("reviewer_type must be human or assistant")
    # 满足以下条件时处理该分支：审阅方式 等于 'assistant'。
    if reviewer_type == "assistant":
        count = len(candidates)  # 替代审阅模式覆盖全部候选轨迹。
    # 将groups设为defaultdict 的返回值。
    groups = defaultdict(list)
    # 依次处理候选线索中的row。
    for row in candidates:
        # 追加当前记录；目标为 groups[row['quality']['primary_type']、row['teacher']['family']]。
        groups[(row["quality"]["primary_type"], row["teacher"]["family"])].append(row)
    # 满足以下条件时处理该分支：数量或有效决策数 小于 groups的数量。
    if count < len(groups):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("review sample must cover every observed skill/teacher group")
    # 将分层审阅顺序设为空列表。
    ordered = []
    # 依次处理groups的有序结果中的key。
    for key in sorted(groups):
        # 调用 groups[key].sort；目标为 groups[key]。
        groups[key].sort(
            # 按下面的完整表达式计算或检查该状态。
            key=lambda c: digest(
                {
                    # 字段 seed：记录 随机种子。
                    "seed": seed,
                    # 字段 trajectory：记录 c['trajectory_id']。
                    "trajectory": c["trajectory_id"],
                    # 字段 span：记录 c['spans'][-1]['span_hash']。
                    "span": c["spans"][-1]["span_hash"],
                }
            )
        )
    # 条件成立期间继续处理：以下条件至少一项成立 且 分层审阅顺序的数量 小于 数量或有效决策数。
    while any(groups.values()) and len(ordered) < count:
        # 依次处理groups的有序结果中的key。
        for key in sorted(groups):
            # 满足以下条件时处理该分支：groups[key] 且 分层审阅顺序的数量 小于 数量或有效决策数。
            if groups[key] and len(ordered) < count:
                # 追加当前记录；目标为 分层审阅顺序。
                ordered.append(groups[key].pop(0))
    # 将待序列化内容设为按字段组织的记录。
    body = {
        # 字段 schema_version：记录 2。
        "schema_version": 2,
        # 字段 reviewer_type：记录 审阅方式。
        "reviewer_type": reviewer_type,
        # 字段 coverage：记录 条件成立时取 'all'，否则取 'stratified_sample'。
        "coverage": "all" if reviewer_type == "assistant" else "stratified_sample",
        # 字段 seed：记录 随机种子。
        "seed": seed,
        # 字段 requested_count：记录 数量或有效决策数。
        "requested_count": count,
        # 字段 selection_hash：记录 manifest['source_span_hashes']的内容指纹。
        "selection_hash": digest(manifest["source_span_hashes"]),
        # 字段 quality_policy_hash：记录 manifest['quality_policy_hash']。
        "quality_policy_hash": manifest["quality_policy_hash"],
        # 字段 samples：记录 按以下迭代与筛选条件收集的结果。
        "samples": [
            {
                # 字段 trajectory_id：记录 c['trajectory_id']。
                "trajectory_id": c["trajectory_id"],
                # 字段 source_span_hash：记录 c['spans'][-1]['span_hash']。
                "source_span_hash": c["spans"][-1]["span_hash"],
                # 字段 run_path：记录 c['run_path']。
                "run_path": c["run_path"],
                # 字段 primary_type：记录 c['quality']['primary_type']。
                "primary_type": c["quality"]["primary_type"],
                # 字段 teacher：记录 c['teacher']['family']。
                "teacher": c["teacher"]["family"],
            }
            # 继续限定当前结果的迭代或筛选条件：for c in ordered。
            for c in ordered
        ],
    }
    # 返回按字段组织的记录。
    return {**body, "packet_hash": digest(body)}


# 为审阅包生成未填写的逐轨迹判断回执。
def pending_receipt(packet):
    # 返回按字段组织的记录。
    return {
        # 字段 packet_hash：记录 审阅样本包['packet_hash']。
        "packet_hash": packet["packet_hash"],
        # 字段 reviewer：记录 空值。
        "reviewer": None,
        # 字段 reviewer_type：记录 审阅样本包['reviewer_type']。
        "reviewer_type": packet["reviewer_type"],
        # 字段 reviewer_model：记录 空值。
        "reviewer_model": None,
        # 字段 reviewed_at_utc：记录 空值。
        "reviewed_at_utc": None,
        # 字段 decisions：记录 按以下迭代与筛选条件收集的结果。
        "decisions": [
            {
                # 字段 trajectory_id：记录 s['trajectory_id']。
                "trajectory_id": s["trajectory_id"],
                # 字段 source_span_hash：记录 s['source_span_hash']。
                "source_span_hash": s["source_span_hash"],
                # 字段 verdict：记录 'pending'。
                "verdict": "pending",
                # 字段 note：记录 ''。
                "note": "",
            }
            # 继续限定当前结果的迭代或筛选条件：for s in packet["samples"]。
            for s in packet["samples"]
        ],
    }


# 汇总实际教师调用版本与用量。
def version_inventory(spans):
    # 将调用轨迹设为按以下迭代与筛选条件收集的结果。
    calls = [r["payload"] for r in spans if r["kind"] == "llm"]
    # 将groups、响应时间列表设为按字段组织的记录、空列表。
    groups, times = {}, []
    # 将来源信息缺失次数设为0。
    missing = 0
    # 保留每次实际调用的模型版本与指纹变化。
    for call in calls:
        # 将来源元数据设为单次模型调用中键'provider_metadata'的值或默认值 或 按字段组织的记录。
        meta = call.get("provider_metadata") or {}
        # 将服务响应时间设为来源元数据中键'observed_at_utc'的值或默认值。
        when = meta.get("observed_at_utc")
        # 满足以下条件时处理该分支：不满足（服务响应时间） 或 不满足（来源元数据中键'request_hash'的值或默认值） 或 不满足（来源元数据中键'raw_response_hash'的值或默认值）。
        if (
            # 取值：不满足（服务响应时间）。
            not when
            # 继续限定当前结果的迭代或筛选条件：or not meta.get("request_hash")。
            or not meta.get("request_hash")
            # 继续限定当前结果的迭代或筛选条件：or not meta.get("raw_response_hash")。
            or not meta.get("raw_response_hash")
        ):
            # 把 1 累计到 来源信息缺失次数。
            missing += 1
            # 跳过当前项，继续处理下一项。
            continue
        # 将identity设为按以下迭代与筛选条件收集的结果。
        identity = {
            # 取值：k。
            k: meta.get(k)
            # 继续限定当前结果的迭代或筛选条件：for k in (。
            for k in (
                # 取值：'wire_model'。
                "wire_model",
                # 取值：'reported_model'。
                "reported_model",
                # 取值：'version_kind'。
                "version_kind",
                # 取值：'snapshot'。
                "snapshot",
                # 取值：'system_fingerprint'。
                "system_fingerprint",
                # 取值：'version_evidence'。
                "version_evidence",
            )
        }
        # 将key设为identity的内容指纹。
        key = digest(identity)
        # 将group设为groups.setdefault 的返回值。
        group = groups.setdefault(
            # 取值：key。
            key,
            {
                # 字段 identity：记录 identity。
                "identity": identity,
                # 字段 response_observed_from_utc：记录 服务响应时间。
                "response_observed_from_utc": when,
                # 字段 response_observed_to_utc：记录 服务响应时间。
                "response_observed_to_utc": when,
                # 字段 calls：记录 0。
                "calls": 0,
            },
        )
        # 将group['response_observed_from_utc']设为group['response_observed_from_utc']的最小值。
        group["response_observed_from_utc"] = min(
            # 取值：group['response_observed_from_utc']。
            group["response_observed_from_utc"],
            # 把本次实际响应时间纳入时间范围。
            when,
        )
        # 将group['response_observed_to_utc']设为group['response_observed_to_utc']的最大值。
        group["response_observed_to_utc"] = max(group["response_observed_to_utc"], when)
        # 把 1 累计到 group['calls']。
        group["calls"] += 1
        # 追加当前记录；目标为 响应时间列表。
        times.append(when)
    # 返回按字段组织的记录。
    return {
        # 字段 calls：记录 调用轨迹的数量。
        "calls": len(calls),
        # 字段 missing_provenance：记录 来源信息缺失次数。
        "missing_provenance": missing,
        # 字段 response_observed_from_utc：记录 条件成立时取 响应时间列表的最小值，否则取 空值。
        "response_observed_from_utc": min(times) if times else None,
        # 字段 response_observed_to_utc：记录 条件成立时取 响应时间列表的最大值，否则取 空值。
        "response_observed_to_utc": max(times) if times else None,
        # 字段 identities：记录 groups的值集合的列表。
        "identities": list(groups.values()),
        # 字段 usage：记录 按以下迭代与筛选条件收集的结果。
        "usage": {
            # 取值：key。
            key: sum(c.get("usage", {}).get(key, 0) for c in calls)
            # 继续限定当前结果的迭代或筛选条件：for key in ("input_tokens", "output_tokens", "cached_input_tokens")。
            for key in ("input_tokens", "output_tokens", "cached_input_tokens")
        },
    }


# 核验审阅回执与选定语料一致。
def verify_corpus_review(corpus):
    """将人工抽查或全量替代审阅回执绑定到当前选定的轨迹集合。"""

    # 将语料审阅记录设为已放行训练语料中键'trajectory_review'的值或默认值 或 按字段组织的记录。
    review = corpus.get("trajectory_review") or {}
    # 将审阅样本包、独立评价或审阅回执设为语料审阅记录中键'packet'的值或默认值、语料审阅记录中键'receipt'的值或默认值。
    packet, receipt = review.get("packet", {}), review.get("receipt", {})
    # 按下面的完整表达式计算或检查该状态。
    if (
        # 取值：不满足（审阅样本包）。
        not packet
        # 继续限定当前结果的迭代或筛选条件：or not receipt。
        or not receipt
        # 继续限定当前结果的迭代或筛选条件：or not isinstance(receipt.get("reviewer"), str)。
        or not isinstance(receipt.get("reviewer"), str)
        # 继续限定当前结果的迭代或筛选条件：or not receipt["reviewer"].strip()。
        or not receipt["reviewer"].strip()
        # 继续限定当前结果的迭代或筛选条件：or packet.get("packet_hash")。
        or packet.get("packet_hash")
        # 取值：按以下迭代与筛选条件收集的结果的内容指纹。
        != digest({k: v for k, v in packet.items() if k != "packet_hash"})
        # 继续限定当前结果的迭代或筛选条件：or receipt.get("packet_hash") != packet["packet_hash"]。
        or receipt.get("packet_hash") != packet["packet_hash"]
        # 继续限定当前结果的迭代或筛选条件：or packet.get("selection_hash") != digest(corpus.get("source_span_hashes", []))。
        or packet.get("selection_hash") != digest(corpus.get("source_span_hashes", []))
        # 继续限定当前结果的迭代或筛选条件：or packet.get("quality_policy_hash") != corpus.get("quality_policy_hash")。
        or packet.get("quality_policy_hash") != corpus.get("quality_policy_hash")
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError(
            # 取值：'matching trajectory review packet and identified reviewer required'。
            "matching trajectory review packet and identified reviewer required"
        )
    # 将审阅方式设为审阅样本包中键'reviewer_type'的值或默认值。
    reviewer_type = packet.get("reviewer_type")
    # 满足以下条件时处理该分支：审阅方式 不属于 'human'、'assistant' 或 独立评价或审阅回执中键'reviewer_type'的值或默认值 不同于 审阅方式。
    if (
        # 取值：审阅方式 不属于 'human'、'assistant'。
        reviewer_type not in {"human", "assistant"}
        # 继续限定当前结果的迭代或筛选条件：or receipt.get("reviewer_type") != reviewer_type。
        or receipt.get("reviewer_type") != reviewer_type
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("reviewer type differs from frozen review policy")
    # 按下面的完整表达式计算或检查该状态。
    if reviewer_type == "assistant" and (
        # 取值：审阅样本包中键'coverage'的值或默认值 不同于 'all'。
        packet.get("coverage") != "all"
        # 继续限定当前结果的迭代或筛选条件：or packet.get("requested_count") != len(corpus.get("source_span_hashes", []))。
        or packet.get("requested_count") != len(corpus.get("source_span_hashes", []))
        # 继续限定当前结果的迭代或筛选条件：or not isinstance(receipt.get("reviewer_model"), str)。
        or not isinstance(receipt.get("reviewer_model"), str)
        # 继续限定当前结果的迭代或筛选条件：or not receipt["reviewer_model"].strip()。
        or not receipt["reviewer_model"].strip()
        # 继续限定当前结果的迭代或筛选条件：or any(。
        or any(
            # 取值：不满足（isinstance 的返回值） 或 不满足（d['note'].strip 的返回值）。
            not isinstance(d.get("note"), str) or not d["note"].strip()
            # 继续限定当前结果的迭代或筛选条件：for d in receipt.get("decisions", [])。
            for d in receipt.get("decisions", [])
        )
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError(
            # 取值：'assistant review requires every trace, model identity and individual notes'。
            "assistant review requires every trace, model identity and individual notes"
        )
    # 执行可失败的操作，由下面的异常或收尾分支处理恢复。
    try:
        # 将带时区审阅时间设为datetime.fromisoformat 的返回值。
        reviewed = datetime.fromisoformat(receipt["reviewed_at_utc"])
        # 满足以下条件时处理该分支：带时区审阅时间.tzinfo 是 空值。
        if reviewed.tzinfo is None:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("timezone missing")
    # 捕获此类失败，按下面规则恢复或拒绝继续。
    except (ValueError, TypeError, KeyError) as exc:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError(
            # 取值：'trajectory review requires a timezone-aware timestamp'。
            "trajectory review requires a timezone-aware timestamp"
            # 取值：exc。
        ) from exc
    # 将监督样本集合设为审阅样本包中键'samples'的值或默认值。
    samples = packet.get("samples", [])
    # 将预期轨迹身份集合设为按以下迭代与筛选条件收集的结果。
    expected = {(s["trajectory_id"], s["source_span_hash"]) for s in samples}
    # 将决策记录设为独立评价或审阅回执中键'decisions'的值或默认值。
    decisions = receipt.get("decisions", [])
    # 按下面的完整表达式计算或检查该状态。
    if (
        # 取值：不满足（监督样本集合）。
        not samples
        # 继续限定当前结果的迭代或筛选条件：or len(expected) != len(samples)。
        or len(expected) != len(samples)
        # 继续限定当前结果的迭代或筛选条件：or len(decisions) != len(expected)。
        or len(decisions) != len(expected)
        # 继续限定当前结果的迭代或筛选条件：or {(d["trajectory_id"], d["source_span_hash"]) for d in decisions} != expected。
        or {(d["trajectory_id"], d["source_span_hash"]) for d in decisions} != expected
        # 继续限定当前结果的迭代或筛选条件：or any(d.get("verdict") != "approve" for d in decisions)。
        or any(d.get("verdict") != "approve" for d in decisions)
        # 继续限定当前结果的迭代或筛选条件：or any(。
        or any(
            # 取值：s['source_span_hash'] 不属于 已放行训练语料['source_span_hashes']。
            s["source_span_hash"] not in corpus["source_span_hashes"]
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for s in samples
        )
        # 继续限定当前结果的迭代或筛选条件：or len(samples)。
        or len(samples)
        # 取值：审阅样本包['requested_count']的最小值。
        != min(packet["requested_count"], len(corpus["source_span_hashes"]))
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError(
            # 取值：'review sample pending/rejected/changed; reexecute corrections and reselect'。
            "review sample pending/rejected/changed; reexecute corrections and reselect"
        )
    # 返回独立评价或审阅回执的内容指纹。
    return digest(receipt)
