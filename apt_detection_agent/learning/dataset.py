"""轨迹质量检查、去重、配额筛选及调用版本核验。"""

from __future__ import annotations
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path
import json
import yaml
from apt_detection_agent.agent.trace import validate_trace
from apt_detection_agent.evaluation.evaluation import read_completed_run
from apt_detection_agent.learning.reward import score_run
from apt_detection_agent.utils.configuration import SEED
from apt_detection_agent.utils.storage import canonical, digest
from apt_detection_agent.utils.configuration import resource_root


# 校验实际执行轨迹，并按质量、去重与配额规则选择训练语料。


# 固定各调查类型在选定语料中的目标比例。
_selection = yaml.safe_load(
    (resource_root() / "configs/learning/selection.yaml").read_text()
)
QUOTAS = _selection["quotas"]
MINIMUM = _selection["minimum"]
STAGES = _selection["stages"]


# 'ops': c['operations'], 'facts': [[x['raw_refs'] for x in c['cards…。
def semantic_signature(calls):
    aliases = {}
    counters = Counter()

    def normalize(value, key=""):
        if isinstance(value, dict):
            return {
                k: normalize(v, k)
                for k, v in sorted(value.items())
                if k
                not in {
                    "decision_summary",
                    "summary",
                    "text",
                    "question",
                    "reason",
                    "decision_id",
                }
            }
        if isinstance(value, list):
            return [normalize(v, key) for v in value]
        if key == "attack_id":
            return value
        if isinstance(value, str) and (
            key.endswith("_id")
            or key.endswith("_refs")
            or value.startswith(("EV-", "ANOM-", "NOTE-", "TASK-", "CASE-", "ALERT-"))
        ):
            # 保留源节点、边及产物指纹，仅归一化生成的调查记录标识。
            if value.startswith(("node:", "edge:", "sha256:")):
                return value
            if value not in aliases:
                kind = key or "record"
                counters[kind] += 1
                aliases[value] = kind + ":" + str(counters[kind])
            return aliases[value]
        return value

    return digest(
        [
            normalize(
                {
                    "action": c.get("llm", {}).get("response", {}).get("action"),
                    "ops": c["operations"],
                    "facts": [
                        [x["raw_refs"] for x in c["cards"][kind]]
                        for kind in ("evidence", "anomalies")
                    ],
                }
            )
            for c in calls
        ]
    )


# ── 质量检查与有效决策掩码 ──
# effective_step_ratio, accepted, signature, skill_tags, error_recovered）。
def assess(records):
    calls = validate_trace(records)
    T = len(calls)
    if calls[-1].get("result", {}).get("status") != "ok":
        raise ValueError("trajectory ends in illegal tool state")
    later_refs = [set() for _ in calls]
    used = set()
    for i in range(T - 1, -1, -1):
        later_refs[i] = set(used)
        c = calls[i]
        if c["valid"]:
            for op in c["operations"]:
                used.update(op["evidence_refs"] + op["anomaly_refs"])
    effective = []
    seen_cards = set()
    seen_updates = set()
    names = set()
    hypothesis_judgments = set()
    recovered = False
    wake_cases = set()
    deferred_cases = set()
    long_memory = False
    focus_improved = False
    initial = next(
        (s["payload"]["memory"] for s in records if s["kind"] == "initial_state"),
        # 没有匹配记录时明确返回空值。
        None,
    )
    if initial:
        seen_cards.update(initial["evidence"])
        seen_cards.update(initial["anomalies"])
        deferred_cases.update(
            task["case_id"]
            for task in initial["tasks"].values()
            if task["state"] == "waiting"
        )
    # 仅依据实际成功执行的动作统计调查技能和有效性。
    for i, c in enumerate(calls):
        success = c.get("result", {}).get("status") == "ok"
        ops = c["operations"]
        opnames = {o["op"] + ":" + o["arguments"]["operation"] for o in ops}
        names |= opnames
        raw_ids = {x["record_id"] for x in c["cards"]["evidence"]} | {
            x["record_id"]
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for x in c["cards"]["anomalies"]
        }
        new = raw_ids - seen_cards
        seen_cards |= raw_ids
        changed = False
        for op in ops:
            sig = semantic_signature(
                [
                    {
                        "operations": [op],
                        "cards": {"evidence": [], "anomalies": []},
                    }
                ]
            )
            if sig not in seen_updates and (op["evidence_refs"] or op["anomaly_refs"]):
                changed = True
            seen_updates.add(sig)
            data = op["arguments"]["data"]
            if op["op"] == "update_investigation":
                if data["operation"] == "task" and data.get("state") == "waiting":
                    deferred_cases.add(op["arguments"]["case_id"])
                if data["operation"] == "note":
                    hypothesis_judgments.update(
                        n["judgment"]
                        for n in data["notes"]
                        if n.get("kind") == "hypothesis"
                        and n.get("judgment") in {"benign", "malicious"}
                    )
            if op["arguments"]["case_id"] in wake_cases & deferred_cases:
                long_memory = True
                changed = True
        wake_cases.update(c.get("wake", {}))
        recovery = (
            success and i > 0 and calls[i - 1].get("result", {}).get("status") != "ok"
        )
        recovered |= recovery
        if opnames & {"update_investigation:link"} and new & later_refs[i]:
            focus_improved = True
            changed = True
        effective.append(
            bool(
                c["valid"]
                and (changed or (success and (bool(new & later_refs[i]) or recovery)))
            )
        )
    if long_memory:
        primary = "long_horizon_memory"
    elif focus_improved:
        primary = "multi_case_scheduling"
    elif recovered:
        primary = "error_recovery"
    elif names & {
        "manage_alert:publish",
        "manage_alert:update",
        "manage_alert:retract",
    }:
        primary = "alert_lifecycle"
    elif hypothesis_judgments == {"benign", "malicious"}:
        primary = "competing_hypotheses"
    elif any(
        c["valid"]
        and c.get("result", {}).get("tool_name") == "query_entity_events"
        and c["end"]["decision"]["action"]["arguments"]["operation"] == "neighbors"
        for c in calls
    ):
        primary = "causal_investigation"
    elif any(
        c["valid"] and c.get("result", {}).get("tool_name") == "query_detector"
        for c in calls
    ):
        primary = "detector_triage"
    # 其余情况使用下面的替代路径。
    else:
        primary = "monitor_benign"
    count = sum(effective)
    minimum, ratio = MINIMUM[primary]
    # 返回按字段组织的记录。
    return {
        "primary_type": primary,
        "effective_mask": effective,
        "effective_decisions": count,
        "total_decisions": T,
        "effective_step_ratio": count / T,
        "accepted": count >= minimum and count / T >= ratio,
        "signature": semantic_signature(calls),
        "skill_tags": sorted(names),
        "error_recovered": recovered,
    }


# ── 候选来源核验 ──
def verify_candidate(candidate, label_metadata=None, universe_path=None):

    run = read_completed_run(candidate["run_path"])
    identity = json.loads((Path(candidate["run_path"]) / "attempt.json").read_text())
    if (
        identity["task"] != run["manifest"]["task"]
        or identity["policy_hash"] != run["manifest"]["policy_hash"]
        or identity["config_hash"] != candidate.get("config_hash")
        or any(
            identity[key] != candidate.get(key)
            for key in ("teacher", "task_family_id", "protocol_hash")
        )
    ):
        raise ValueError(
            "candidate teacher/family/protocol differs from executed attempt"
        )

    inventory = version_inventory(run["spans"])
    if (
        inventory != candidate.get("version_inventory")
        or inventory["missing_provenance"]
        or not inventory["calls"]
    ):
        raise ValueError("candidate lacks complete actual teacher version provenance")
    if label_metadata is None or universe_path is None:
        raise ValueError("label metadata and episode universe are required")

    receipt = score_run(candidate["run_path"], label_metadata, universe_path)
    body = {k: v for k, v in receipt.items() if k != "signal_hash"}
    if (
        digest(body) != receipt.get("signal_hash")
        or receipt.get("source_run_hash") != run["source_run_hash"]
        or receipt.get("run_id") != candidate["trajectory_id"]
        or receipt.get("policy_hash") != run["manifest"]["policy_hash"]
    ):
        raise ValueError("evaluation receipt does not match completed execution")
    if (
        run["spans"] != candidate["spans"]
        or not run["manifest"]["production_data"]
        or run["manifest"]["termination_reason"] == "protocol_invalid_limit"
    ):
        raise ValueError("candidate is not a legal production trajectory")
    # 返回已执行调查。
    return run


# ── 语料选择和去重 ──
def select_corpus(
    # 参数 candidates：候选线索。
    candidates,
    # 所选择的语料规模阶段。
    stage,
    # 本批质量与审阅规则的身份。
    quality_policy_hash,
    # 已有标签目录。
    label_metadata=None,
    # 完整评价节点集合。
    universe_path=None,
):
    target, families_required, family_cap, effective_required = STAGES[stage]
    buckets = defaultdict(lambda: defaultdict(deque))
    rejected = []
    # 验证并分组候选轨迹，同时记录拒绝原因。
    for candidate in sorted(candidates, key=lambda c: c["trajectory_id"]):
        # 执行可失败的操作，由下面的异常或收尾分支处理恢复。
        try:
            # 调用 verify_candidate。
            verify_candidate(candidate, label_metadata, universe_path)
            quality = assess(candidate["spans"])
            if not quality["accepted"]:
                raise ValueError("effective-step quality threshold")
        # 捕获此类失败，按下面规则恢复或拒绝继续。
        except (ValueError, KeyError, FileNotFoundError) as exc:
            rejected.append(
                {"trajectory_id": candidate["trajectory_id"], "reason": str(exc)}
            )
            continue
        balance = (
            candidate["partition"],
            candidate.get("campaign_id", "mixed"),
            candidate["teacher"]["family"],
            candidate.get("anomaly_view", "mixed"),
        )
        buckets[quality["primary_type"]][balance].append(
            {**candidate, "quality": quality}
        )
    accepted = []
    deficits = {}
    selected_families = Counter()
    signatures = set()
    # 按调查类别配额和任务族上限平衡选取轨迹。
    for primary, quota in QUOTAS.items():
        required = round(target * quota)
        selected = []
        groups = buckets[primary]
        while len(selected) < required and any(groups.values()):
            for key in sorted(groups):
                if not groups[key]:
                    continue
                c = groups[key].popleft()
                family = c["task_family_id"]
                sig = c["quality"]["signature"]
                if selected_families[family] >= family_cap or sig in signatures:
                    continue
                selected.append(c)
                selected_families[family] += 1
                signatures.add(sig)
                if len(selected) == required:
                    break
        accepted += selected
        if len(selected) < required:
            deficits[primary] = required - len(selected)
    families = len(selected_families)
    effective = sum(c["quality"]["effective_decisions"] for c in accepted)
    manifest = {
        "selection_parameters": _selection,
        "selection_parameters_hash": digest(_selection),
        "corpus_version": stage,
        "independent_task_families": families,
        "max_trajectories_per_family": max(selected_families.values(), default=0),
        "all_programmatically_verified": True,
        "quota_passed": not deficits,
        "split_roles": ["agent_train"],
        "stage": stage,
        "quality_policy_hash": quality_policy_hash,
        "accepted_trajectories": len(accepted),
        "independent_families": families,
        "effective_decisions": effective,
        "deficits": deficits,
        "rejected": rejected,
        "partition_distribution": dict(Counter(c["partition"] for c in accepted)),
        "teacher_distribution": dict(Counter(c["teacher"]["family"] for c in accepted)),
        "primary_distribution": dict(
            Counter(c["quality"]["primary_type"] for c in accepted)
        ),
        "source_span_hashes": [c["spans"][-1]["span_hash"] for c in accepted],
        "teacher_version_records": [
            {
                "trajectory_id": c["trajectory_id"],
                "teacher": c["teacher"],
                "protocol_hash": c.get("protocol_hash"),
                "inventory": c["version_inventory"],
            }
            for c in accepted
        ],
        "complete": False,
        "trajectory_review": {"status": "pending"},
        "programmatic_complete": len(accepted) >= target
        and families >= families_required
        and effective >= effective_required
        and not deficits,
    }
    # 返回选定轨迹、manifest。
    return accepted, manifest


# 生成绑定轨迹身份的审阅样本与待填写回执。


# ── 语料审阅与版本记录 ──
def review_packet(candidates, manifest, count=32, reviewer_type="human"):
    if type(count) is not int or count < 1:
        raise ValueError("freeze a positive review count")
    if reviewer_type not in {"human", "assistant"}:
        raise ValueError("reviewer_type must be human or assistant")
    if reviewer_type == "assistant":
        count = len(candidates)  # 替代审阅模式覆盖全部候选轨迹。
    groups = defaultdict(list)
    for row in candidates:
        groups[(row["quality"]["primary_type"], row["teacher"]["family"])].append(row)
    if count < len(groups):
        raise ValueError("review sample must cover every observed skill/teacher group")
    ordered = []
    for key in sorted(groups):
        # 调用 groups[key].sort；目标为 groups[key]。
        groups[key].sort(
            key=lambda c: digest(
                {
                    "seed": SEED,
                    "trajectory": c["trajectory_id"],
                    "span": c["spans"][-1]["span_hash"],
                }
            )
        )
    while any(groups.values()) and len(ordered) < count:
        for key in sorted(groups):
            if groups[key] and len(ordered) < count:
                ordered.append(groups[key].pop(0))
    body = {
        "reviewer_type": reviewer_type,
        "coverage": "all" if reviewer_type == "assistant" else "stratified_sample",
        "requested_count": count,
        "selection_hash": digest(manifest["source_span_hashes"]),
        "quality_policy_hash": manifest["quality_policy_hash"],
        "samples": [
            {
                "trajectory_id": c["trajectory_id"],
                "source_span_hash": c["spans"][-1]["span_hash"],
                "run_path": c["run_path"],
                "primary_type": c["quality"]["primary_type"],
                "teacher": c["teacher"]["family"],
            }
            for c in ordered
        ],
    }
    # 返回按字段组织的记录。
    return {**body, "packet_hash": digest(body)}


# decisions）。
def pending_receipt(packet):
    # 返回按字段组织的记录。
    return {
        "packet_hash": packet["packet_hash"],
        "reviewer": None,
        "reviewer_type": packet["reviewer_type"],
        "reviewer_model": None,
        "reviewed_at_utc": None,
        "decisions": [
            {
                "trajectory_id": s["trajectory_id"],
                "source_span_hash": s["source_span_hash"],
                "verdict": "pending",
                "note": "",
            }
            for s in packet["samples"]
        ],
    }


# response_observed_to_utc, identities, usage）。
def version_inventory(spans):
    calls = [r["payload"] for r in spans if r["kind"] == "llm"]
    groups, times = {}, []
    missing = 0
    # 保留每次实际调用的模型版本与指纹变化。
    for call in calls:
        meta = call.get("provider_metadata") or {}
        when = meta.get("observed_at_utc")
        if (
            not when
            or not meta.get("request_hash")
            or not meta.get("raw_response_hash")
        ):
            missing += 1
            continue
        identity = {
            k: meta.get(k)
            for k in (
                "wire_model",
                "reported_model",
                "version_kind",
                "snapshot",
                "system_fingerprint",
                "version_evidence",
            )
        }
        key = digest(identity)
        group = groups.setdefault(
            key,
            {
                "identity": identity,
                "response_observed_from_utc": when,
                "response_observed_to_utc": when,
                "calls": 0,
            },
        )
        group["response_observed_from_utc"] = min(
            group["response_observed_from_utc"],
            # 把本次实际响应时间纳入时间范围。
            when,
        )
        group["response_observed_to_utc"] = max(group["response_observed_to_utc"], when)
        group["calls"] += 1
        times.append(when)
    # 返回按字段组织的记录。
    return {
        "calls": len(calls),
        "missing_provenance": missing,
        "response_observed_from_utc": min(times) if times else None,
        "response_observed_to_utc": max(times) if times else None,
        "identities": list(groups.values()),
        "usage": {
            key: sum(c.get("usage", {}).get(key, 0) for c in calls)
            for key in ("input_tokens", "output_tokens", "cached_input_tokens")
        },
    }


def verify_corpus_review(corpus):
    """将人工抽查或全量替代审阅回执绑定到当前选定的轨迹集合。"""

    review = corpus.get("trajectory_review") or {}
    packet, receipt = review.get("packet", {}), review.get("receipt", {})
    if (
        not packet
        or not receipt
        or not isinstance(receipt.get("reviewer"), str)
        or not receipt["reviewer"].strip()
        or packet.get("packet_hash")
        != digest({k: v for k, v in packet.items() if k != "packet_hash"})
        or receipt.get("packet_hash") != packet["packet_hash"]
        or packet.get("selection_hash") != digest(corpus.get("source_span_hashes", []))
        or packet.get("quality_policy_hash") != corpus.get("quality_policy_hash")
    ):
        raise ValueError(
            "matching trajectory review packet and identified reviewer required"
        )
    reviewer_type = packet.get("reviewer_type")
    if (
        reviewer_type not in {"human", "assistant"}
        or receipt.get("reviewer_type") != reviewer_type
    ):
        raise ValueError("reviewer type differs from frozen review policy")
    if reviewer_type == "assistant" and (
        packet.get("coverage") != "all"
        or packet.get("requested_count") != len(corpus.get("source_span_hashes", []))
        or not isinstance(receipt.get("reviewer_model"), str)
        or not receipt["reviewer_model"].strip()
        or any(
            not isinstance(d.get("note"), str) or not d["note"].strip()
            for d in receipt.get("decisions", [])
        )
    ):
        raise ValueError(
            "assistant review requires every trace, model identity and individual notes"
        )
    # 执行可失败的操作，由下面的异常或收尾分支处理恢复。
    try:
        reviewed = datetime.fromisoformat(receipt["reviewed_at_utc"])
        if reviewed.tzinfo is None:
            raise ValueError("timezone missing")
    # 捕获此类失败，按下面规则恢复或拒绝继续。
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(
            "trajectory review requires a timezone-aware timestamp"
        ) from exc
    samples = packet.get("samples", [])
    expected = {(s["trajectory_id"], s["source_span_hash"]) for s in samples}
    decisions = receipt.get("decisions", [])
    if (
        not samples
        or len(expected) != len(samples)
        or len(decisions) != len(expected)
        or {(d["trajectory_id"], d["source_span_hash"]) for d in decisions} != expected
        or any(d.get("verdict") != "approve" for d in decisions)
        or any(
            s["source_span_hash"] not in corpus["source_span_hashes"]
            # 逐项遍历下面的集合，保持结果与来源记录对齐。
            for s in samples
        )
        or len(samples)
        != min(packet["requested_count"], len(corpus["source_span_hashes"]))
    ):
        raise ValueError(
            "review sample pending/rejected/changed; reexecute corrections and reselect"
        )
    # 返回独立评价或审阅回执的内容指纹。
    return digest(receipt)


# 将合格执行轨迹转换为仅监督决策输出的 SFT 样本。


def trace_to_decisions(trajectory):
    quality = assess(trajectory["spans"])
    if not quality["accepted"]:
        raise ValueError("trajectory fails quality policy")
    decisions = [s for s in trajectory["spans"] if s["kind"] == "decision_end"]
    # 完整上下文在单轨迹中只保存一次，按决策起点定位。
    contexts = {
        # 用起点跨度标识关联一次调用的输入。
        s["span_id"]: s["payload"]["context"]
        # 遍历原始轨迹，不追加历史对话副本。
        for s in trajectory["spans"]
        if s["kind"] == "decision_start"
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
        context = contexts[row["context_ref"]]
        decision = row["decision"]
        result = row["result"]
        prefix = context["messages"][:]
        valid = result["status"] == "ok"
        terminate = (
            decision.get("action", {}).get("tool_name") == "advance_time"
            and index == len(decisions) - 1
            and valid
        )
        if quality["effective_mask"][index] or terminate:
            targets.append(
                {
                    "sample_id": "SFT-"
                    + digest([trajectory["trajectory_id"], index])[7:27],
                    "messages": prefix[:],
                    "target": responses[span["parent_span_id"]],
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
