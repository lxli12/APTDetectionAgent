"""将筛选后的轨迹转换为 SFT 样本并标记训练目标。"""

# 延迟解析类型标注，避免类型声明造成运行时循环依赖。
from __future__ import annotations

# 引入 assess，供本模块下面的接口使用。
from learning.trajectory_generation.filter import assess

# 引入 canonical, digest，供本模块下面的接口使用。
from storage import canonical, digest

# 将合格执行轨迹转换为仅监督决策输出的 SFT 样本。


# 提取已执行决策及其真实上下文，生成可追溯训练样本。
def trace_to_decisions(trajectory):
    # 将轨迹质量结果设为assess 的返回值。
    quality = assess(trajectory["spans"])
    # 满足以下条件时处理该分支：不满足（轨迹质量结果['accepted']）。
    if not quality["accepted"]:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("trajectory fails quality policy")
    # 将决策记录设为按以下迭代与筛选条件收集的结果。
    decisions = [s for s in trajectory["spans"] if s["kind"] == "decision_end"]
    # 将真实上下文对话前缀设为空列表。
    prefix = []
    # 完整上下文在单轨迹中只保存一次，按决策起点定位。
    contexts = {
        # 用起点跨度标识关联一次调用的输入。
        s["span_id"]: s["payload"]["context"]
        # 遍历原始轨迹，不追加历史对话副本。
        for s in trajectory["spans"]
        # 旧格式直接在决策中提供上下文，新格式从起点读取。
        if s["kind"] == "decision_start" and "context" in s["payload"]
    }
    # 监督目标沿用模型实际输出，执行层补齐的路由字段不要求模型学习复写。
    responses = {
        row["parent_span_id"]: row["payload"]["response"]
        for row in trajectory["spans"]
        if row["kind"] == "llm"
    }
    # 将待导出的监督样本设为空列表。
    targets = []
    # 依次恢复每个执行决策的上下文并生成监督目标。
    for index, span in enumerate(decisions):
        # 将row设为span['payload']。
        row = span["payload"]
        # 兼容旧内联输入与新同文件引用。
        context = row["context"] if "context" in row else contexts[row["context_ref"]]
        # 将结构化决策设为row['decision']。
        decision = row["decision"]
        # 将result设为row['result']。
        result = row["result"]
        # 将真实上下文对话前缀设为当前策略上下文['messages'][:]。
        prefix = context["messages"][:]
        # 将成功执行标记设为result['status'] 等于 'ok'。
        valid = result["status"] == "ok"
        # 将最后推进动作标记设为结构化决策中键'next_action'的值或默认值中键'tool_name'的值或默认值 等于 'advance_time' 且 当前决策序号 等于 决策记录的数量 减去 1 且 成功执行标记。
        terminate = (
            # 取值：结构化决策中键'next_action'的值或默认值中键'tool_name'的值或默认值 等于 'advance_time'。
            decision.get("next_action", {}).get("tool_name") == "advance_time"
            # 继续限定当前结果的迭代或筛选条件：and index == len(decisions) - 1。
            and index == len(decisions) - 1
            # 继续限定当前结果的迭代或筛选条件：and valid。
            and valid
        )
        # 按下面的完整表达式计算或检查该状态。
        knowledge_action = valid and decision.get("next_action", {}).get(
            # 取值：'tool_name'。
            "tool_name"
            # 取值：'search_attack_knowledge'、'get_attack_object'、'expand_attack_relations'。
        ) in ("search_attack_knowledge", "get_attack_object", "expand_attack_relations")
        # 满足以下条件时处理该分支：轨迹质量结果['effective_mask'][当前决策序号] 或 最后推进动作标记 或 成功知识检索标记。
        if quality["effective_mask"][index] or terminate or knowledge_action:
            # 追加当前记录；目标为 待导出的监督样本。
            targets.append(
                {
                    # 字段 knowledge_manifest_hash：记录 span['resource_refs']中键'knowledge_manifest_hash'的值或默认值。
                    "knowledge_manifest_hash": span["resource_refs"].get(
                        # 取值：'knowledge_manifest_hash'。
                        "knowledge_manifest_hash"
                    ),
                    # 字段 sample_id：记录 'SFT-' 加上 执行轨迹['trajectory_id']、当前决策序号的内容指纹[7:27]。
                    "sample_id": "SFT-"
                    # 取值：执行轨迹['trajectory_id']、当前决策序号的内容指纹[7:27]。
                    + digest([trajectory["trajectory_id"], index])[7:27],
                    # 字段 messages：记录 真实上下文对话前缀[:]。
                    "messages": prefix[:],
                    # 字段 target：记录 结构化决策。
                    "target": responses.get(span.get("parent_span_id"), decision),
                    # 字段 source_span_ids：记录 按以下迭代与筛选条件收集的结果。
                    "source_span_ids": [s["span_id"] for s in decisions[: index + 1]],
                    # 字段 task_family_id：记录 执行轨迹['task_family_id']。
                    "task_family_id": trajectory["task_family_id"],
                    # 字段 primary_type：记录 轨迹质量结果['primary_type']。
                    "primary_type": quality["primary_type"],
                    # 字段 partition：记录 执行轨迹['partition']。
                    "partition": trajectory["partition"],
                    # 字段 teacher：记录 执行轨迹['teacher']。
                    "teacher": trajectory["teacher"],
                    # 字段 verified：记录 真。
                    "verified": True,
                    # 字段 trajectory_id：记录 执行轨迹['trajectory_id']。
                    "trajectory_id": trajectory["trajectory_id"],
                }
            )
    # 依次处理待导出的监督样本中的单条监督样本。
    for sample in targets:
        # 将单条监督样本['weight']设为1 除以 待导出的监督样本的数量。
        sample["weight"] = 1 / len(targets)
    # 返回待导出的监督样本。
    return targets


# 按策略对话模板分词，并屏蔽上下文令牌的训练损失。
def tokenize_target(sample, tokenizer, max_length):
    # 与本地策略共用对话模板；上下文令牌全部屏蔽，只监督决策输出。
    prompt = tokenizer.apply_chat_template(
        # 取值：单条监督样本['messages']。
        sample["messages"],
        # 参数 tokenize：使用 假。
        tokenize=False,
        # 参数 add_generation_prompt：使用 真。
        add_generation_prompt=True,
        # 参数 enable_thinking：使用 假。
        enable_thinking=False,
    )
    # 将结构化决策与结束令牌设为canonical 的返回值 加上 分词器.eos_token。
    target = canonical(sample["target"]) + tokenizer.eos_token
    # 将上下文令牌设为tokenizer.encode 的返回值。
    prefix_ids = tokenizer.encode(prompt, add_special_tokens=False)
    # 将决策目标令牌设为tokenizer.encode 的返回值。
    target_ids = tokenizer.encode(target, add_special_tokens=False)
    # 将当前可引用标识或模型令牌设为上下文令牌 加上 决策目标令牌。
    ids = prefix_ids + target_ids
    # 满足以下条件时处理该分支：当前可引用标识或模型令牌的数量 大于 样本长度上限。
    if len(ids) > max_length:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError(
            # 取值：'full replay prefix exceeds frozen sequence length; cannot truncate history'。
            "full replay prefix exceeds frozen sequence length; cannot truncate history"
        )
    # 返回按字段组织的记录。
    return {
        # 字段 input_ids：记录 当前可引用标识或模型令牌。
        "input_ids": ids,
        # 字段 attention_mask：记录 1 乘以 当前可引用标识或模型令牌的数量。
        "attention_mask": [1] * len(ids),
        # 字段 labels：记录 -100 乘以 上下文令牌的数量 加上 决策目标令牌。
        "labels": [-100] * len(prefix_ids) + target_ids,
        # 字段 weight：记录 单条监督样本['weight']。
        "weight": sample["weight"],
    }
