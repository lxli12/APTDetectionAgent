"""将筛选后的轨迹转换为 SFT 样本并标记训练目标。"""

from __future__ import annotations

from learning.trajectory_generation.filter import assess

from storage import canonical, digest

# 将合格执行轨迹转换为仅监督决策输出的 SFT 样本。


# 提取已执行决策及其真实上下文，生成可追溯训练样本。
def trace_to_decisions(trajectory):
    quality = assess(trajectory["spans"])
    if not quality["accepted"]:
        raise ValueError("trajectory fails quality policy")
    decisions = [s for s in trajectory["spans"] if s["kind"] == "decision_end"]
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
    targets = []
    # 依次恢复每个执行决策的上下文并生成监督目标。
    for index, span in enumerate(decisions):
        row = span["payload"]
        # 兼容旧内联输入与新同文件引用。
        context = row["context"] if "context" in row else contexts[row["context_ref"]]
        decision = row["decision"]
        result = row["result"]
        prefix = context["messages"][:]
        valid = result["status"] == "ok"
        terminate = (
            decision.get("next_action", {}).get("tool_name") == "advance_time"
            and index == len(decisions) - 1
            and valid
        )
        knowledge_action = valid and decision.get("next_action", {}).get(
            "tool_name"
        ) in ("search_attack_knowledge", "get_attack_object", "expand_attack_relations")
        if quality["effective_mask"][index] or terminate or knowledge_action:
            targets.append(
                {
                    "knowledge_manifest_hash": span["resource_refs"].get(
                        "knowledge_manifest_hash"
                    ),
                    "sample_id": "SFT-"
                    + digest([trajectory["trajectory_id"], index])[7:27],
                    "messages": prefix[:],
                    "target": responses.get(span.get("parent_span_id"), decision),
                    "source_span_ids": [s["span_id"] for s in decisions[: index + 1]],
                    "task_family_id": trajectory["task_family_id"],
                    "primary_type": quality["primary_type"],
                    "partition": trajectory["partition"],
                    "teacher": trajectory["teacher"],
                    "verified": True,
                    "trajectory_id": trajectory["trajectory_id"],
                }
            )
    for sample in targets:
        sample["weight"] = 1 / len(targets)
    # 返回待导出的监督样本。
    return targets


# 按策略对话模板分词，并屏蔽上下文令牌的训练损失。
def tokenize_target(sample, tokenizer, max_length):
    # 与本地策略共用对话模板；上下文令牌全部屏蔽，只监督决策输出。
    prompt = tokenizer.apply_chat_template(
        sample["messages"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    target = canonical(sample["target"]) + tokenizer.eos_token
    prefix_ids = tokenizer.encode(prompt, add_special_tokens=False)
    target_ids = tokenizer.encode(target, add_special_tokens=False)
    ids = prefix_ids + target_ids
    if len(ids) > max_length:
        raise ValueError(
            "full replay prefix exceeds frozen sequence length; cannot truncate history"
        )
    # 返回按字段组织的记录。
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": [-100] * len(prefix_ids) + target_ids,
        "weight": sample["weight"],
    }
