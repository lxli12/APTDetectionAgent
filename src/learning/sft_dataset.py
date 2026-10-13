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
    targets = []
    # 依次恢复每个执行决策的上下文并生成监督目标。
    for index, span in enumerate(decisions):
        row = span["payload"]
        context = row["context"]
        decision = row["decision"]
        result = row["result"]
        if index == 0:
            prefix = context["messages"][:]
        else:
            prefix.append({"role": "user", "content": canonical(context["body"])})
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
                    "target": decision,
                    "source_span_ids": [s["span_id"] for s in decisions[: index + 1]],
                    "task_family_id": trajectory["task_family_id"],
                    "primary_type": quality["primary_type"],
                    "partition": trajectory["partition"],
                    "teacher": trajectory["teacher"],
                    "verified": True,
                    "trajectory_id": trajectory["trajectory_id"],
                }
            )
        call_id = result["call_id"]
        prefix.append(
            {
                "role": "assistant",
                "content": canonical(decision),
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": decision.get("next_action", {}).get(
                                "tool_name", "invalid"
                            ),
                            "arguments": canonical(
                                decision.get("next_action", {}).get("arguments", {})
                            ),
                        },
                    }
                ],
            }
        )
        prefix.append(
            {"role": "tool", "tool_call_id": call_id, "content": canonical(result)}
        )
    for sample in targets:
        sample["weight"] = 1 / len(targets)
    return targets


# 按策略对话模板分词，并屏蔽上下文令牌的训练损失。
def tokenize_target(sample, tokenizer, max_length):
    # Fixed serialization shared with local policy. Prefix entirely ignored by loss.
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
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": [-100] * len(prefix_ids) + target_ids,
        "weight": sample["weight"],
    }
