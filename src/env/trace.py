"""轨迹存储：新运行按决策记录；历史格式只读适配；检查点关联与完整性核验。"""

from __future__ import annotations

from pathlib import Path
import copy
import json

from env.event_store import EventRecorder as TraceRecorder
from storage import atomic_json, canonical, digest


# ── 产物读取与历史格式适配 ──
def investigation_completed(metadata):
    return (
        metadata.get("done") is True
        and metadata.get("termination_reason") == "stream_exhausted"
        and metadata.get("status") != "failed"
    )


def trace_path(root):
    root = Path(root)
    for name in ("events.jsonl", "trace.json", "spans.jsonl"):
        if (root / name).exists():
            return root / name
    raise FileNotFoundError("episode trace is missing")


def run_metadata_path(root):
    root = Path(root)
    return root / ("run.json" if (root / "run.json").exists() else "manifest.json")


def read_trace_document(path, recover=False):
    path = Path(path)
    if path.name == "events.jsonl":
        from env.event_store import read_events

        return {"interrupted_attempts": [], "events": read_events(path)}
    text = path.read_text()
    if path.suffix == ".jsonl":
        return {
            "interrupted_attempts": [],
            "events": [json.loads(x) for x in text.splitlines() if x.strip()],
        }
    try:
        document = json.loads(text)
        if not isinstance(document, dict):
            raise ValueError("invalid trace document")
        if document.get("schema_version") == 3:
            return {
                **document,
                "events": [e for step in document["steps"] for e in step["events"]],
            }
        if document.get("schema_version") == 2:
            return {**document, "events": _expand_steps(document)}
        if not isinstance(document.get("events"), list):
            raise ValueError("invalid trace document")
        return document
    except json.JSONDecodeError:
        if not recover:
            raise
        array_name = "steps" if '\n  "steps": [' in text else "events"
        marker = '\n  "' + array_name + '": ['
        start = text.index(marker) + len(marker)
        header = json.loads(text[:start] + "]}")
        events, position = [], start
        decoder = json.JSONDecoder()
        while True:
            position += len(text[position:]) - len(text[position:].lstrip())
            if position < len(text) and text[position] == ",":
                position += 1
                position += len(text[position:]) - len(text[position:].lstrip())
            try:
                event, end = decoder.raw_decode(text, position)
            except json.JSONDecodeError:
                break
            events.append(event)
            position = end
        header[array_name] = events
        header.setdefault("interrupted_attempts", []).append(
            {"incomplete_tail": text[position:]}
        )
        if array_name == "steps":
            header["events"] = _expand_steps(header)
        return header


def iter_artifact_records(path, record=None):
    path = Path(path)
    if record is not None and record < 1:
        raise ValueError("record must be a positive one-based index")
    if path.suffix == ".json":
        value = json.loads(path.read_text())
        if record is None:
            yield value
            return
        rows = (
            value.get("steps", value.get("events"))
            if isinstance(value, dict)
            else value
        )
        if not isinstance(rows, list) or record > len(rows):
            raise ValueError("record requires an existing array item or trace event")
        yield rows[record - 1]
        return
    if path.suffix != ".jsonl":
        raise ValueError("expected a JSON or JSONL artifact")
    count = 0
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            count += 1
            if record is None or count == record:
                yield json.loads(line)
                if record is not None:
                    return
    if record is not None:
        raise ValueError("record exceeds artifact length")


def read_investigation(root):
    root = Path(root)
    if (root / "investigation.json").exists():
        return json.loads((root / "investigation.json").read_text())
    result = {"alerts": json.loads((root / "final_alerts.json").read_text())}
    for key, name in (
        ("alert_history", "alert_history"),
        ("provisional_snapshots", "provisional_snapshots"),
        ("knowledge", "knowledge_cards"),
    ):
        path = root / (name + ".jsonl")
        if path.exists():
            result[key] = list(iter_artifact_records(path))
    return result


# ── 检查点导出与恢复校验 ──
def public_identity(environment, memory):
    env = copy.deepcopy(environment)
    mem = copy.deepcopy(memory)
    task = env.get("task", {})
    for key in ("run_id", "seed", "budgets"):
        task.pop(key, None)
    mem.pop("run_id", None)
    env.pop("worker_state_ref", None)
    return digest(env), digest(mem)


def export_checkpoint(run_root, state_hash, output):

    root = Path(run_root)
    if (
        not state_hash.startswith("sha256:")
        or len(state_hash) != 71
        or any(c not in "0123456789abcdef" for c in state_hash[7:])
    ):
        raise ValueError("invalid checkpoint hash")
    latest = root / "state/checkpoint.json"
    if not latest.exists():
        latest = root / "checkpoint.json"
    state = json.loads(latest.read_text()) if latest.exists() else None
    if state is None or digest(state) != state_hash:
        archive = root / "state/checkpoints" / (state_hash[7:] + ".json")
        if not archive.exists():
            archive = root / "checkpoints" / (state_hash[7:] + ".json")
        state = json.loads(archive.read_text())
    if digest(state) != state_hash:
        raise ValueError("checkpoint content changed")
    manifest = json.loads(run_metadata_path(root).read_text())
    prefix = read_trace_document(trace_path(root))["events"][: state["trace_sequence"]]
    validate_trace(prefix)
    env_hash, memory_hash = public_identity(state["environment"], state["memory"])
    bundle = {
        "schema_version": 1,
        "state": state,
        "state_hash": state_hash,
        "source_spans": prefix,
        "source_span_hash": prefix[-1]["span_hash"],
        "environment_hash": env_hash,
        "memory_hash": memory_hash,
        "production_data": manifest["production_data"],
    }
    atomic_json(output, bundle)
    return digest(bundle)


def load_checkpoint(path, expected_hash=None):

    bundle = json.loads(Path(path).read_text())
    if expected_hash and digest(bundle) != expected_hash:
        raise ValueError("source checkpoint differs from task")
    state = bundle["state"]
    if digest(state) != bundle["state_hash"]:
        raise ValueError("source checkpoint state corrupt")
    validate_trace(bundle["source_spans"])
    if (
        len(bundle["source_spans"]) != state["trace_sequence"]
        or bundle["source_spans"][-1]["span_hash"] != bundle["source_span_hash"]
    ):
        raise ValueError("source trace does not end at checkpoint")
    env_hash, memory_hash = public_identity(state["environment"], state["memory"])
    if (env_hash, memory_hash) != (bundle["environment_hash"], bundle["memory_hash"]):
        raise ValueError("source public state hash differs")
    if state["memory"]["run_id"] != state["environment"]["task"]["run_id"]:
        raise ValueError("source state cross-run contamination")
    terminal = bundle["source_spans"][-1]
    if terminal["kind"] not in {"decision_end", "recovery_result"}:
        raise ValueError("checkpoint must end after a committed decision or recovery")
    if terminal["payload"]["memory_hash"] != digest(state["memory"]):
        raise ValueError("checkpoint memory differs from executed trace")
    return bundle


# ── 历史事件轨迹兼容 ──
# ── 决策记录格式：输入、模型输出、执行结果各保存一份 ──
_STEP_FIELDS = {
    "decision_start": "input",
    "llm": "model_output",
    "memory_transaction": "memory_update",
    "validation_error": "validation_error",
    "execution_error": "execution_error",
    "tool": "tool_result",
    "wake": "awakened_cases",
    "cards": "evidence_refs",
    "decision_end": "completion",
}


def _trace_decision(value):
    """规范化用于历史读取的决策，保留旧版本结案的原始含义。"""
    from env.schemas import InternalDecisionEnvelope
    from apt_agent.memory.operations import compile_decision

    value = copy.deepcopy(value)
    if value.get("schema_version", "2") == "2":
        for op in value.get("memory_ops", []):
            if op["op"] == "close_case":
                args = op["arguments"]
                args.setdefault(
                    "outcome",
                    (
                        "inconclusive"
                        if args.get("insufficient_evidence_boundary")
                        else "benign"
                    ),
                )
    return (
        compile_decision(value)
        if value.get("schema_version", "2") == "4"
        else InternalDecisionEnvelope.model_validate(value)
    )


def _decision_operations(value):
    """恢复默认字段；旧轨迹未声明 outcome 时保持其原始操作形状。"""
    operations = [op.model_dump() for op in _trace_decision(value).memory_ops]
    if value.get("schema_version", "2") == "2":
        for original, normalized in zip(value.get("memory_ops", []), operations):
            if (
                original["op"] == "close_case"
                and "outcome" not in original["arguments"]
            ):
                normalized["arguments"].pop("outcome", None)
    return operations


# ── 决策步骤的单份存储与投影 ──
def _pack_input(payload):
    """只保存实际模型消息；上下文结构可从同一消息无损恢复。"""
    payload = copy.deepcopy(payload)
    context = payload.get("context", {})
    messages = context.get("messages", [])
    for message in messages:
        content = message.get("content")
        if not isinstance(content, str):
            continue
        try:
            value = json.loads(content)
        except (ValueError, TypeError):
            continue
        if canonical(value) == content and isinstance(value, dict):
            if value.get("context") == context.get("body") and "context" in value:
                context.pop("body", None)
            message["content"] = value
            message["content_encoding"] = "canonical_json"
    return payload


def _unpack_input(payload):
    payload = copy.deepcopy(payload)
    context = payload.get("context", {})
    for message in context.get("messages", []):
        if message.pop("content_encoding", None) == "canonical_json":
            value = message["content"]
            if "context" in value:
                context.setdefault("body", copy.deepcopy(value["context"]))
            message["content"] = canonical(value)
    return payload


def _step_payloads(step):
    """旧评价/学习接口的只读适配；磁盘中仍只有一份按决策组织的轨迹。"""
    if "kind" in step:
        yield step["kind"], step["data"]
        return
    for kind, field in _STEP_FIELDS.items():
        if field not in step:
            continue
        value = copy.deepcopy(step[field])
        if kind == "decision_start":
            value = _unpack_input(value)
        elif kind == "memory_transaction":
            value["operations"] = _decision_operations(step["model_output"]["response"])
        elif kind == "cards":
            payload = step["tool_result"].get("payload", {})
            value = {
                name: payload.get(key, [])
                for name, key in (
                    ("evidence", "evidence"),
                    ("anomalies", "anomalies"),
                    ("knowledge", "knowledge_cards"),
                )
            }
            for name, key in (
                ("evidence", "evidence_id"),
                ("anomalies", "anomaly_id"),
                ("knowledge", "knowledge_id"),
            ):
                if [c[key] for c in value[name]] != step[field][name]:
                    raise ValueError(
                        "trace evidence references differ from observation"
                    )
        elif kind == "decision_end":
            raw = step.get("model_output", {}).get("response")
            resolved = value.pop("resolved", None)
            if resolved:
                decision = _trace_decision(raw).model_dump()
                decision.update(
                    {k: resolved[k] for k in ("decision_id", "focus_case_id")}
                )
                decision["next_action"].update(resolved["action"])
            else:
                decision = raw
            value.update(
                decision=decision,
                result=step.get("tool_result"),
                usage=step.get("model_output", {}).get("usage", {}),
            )
        yield kind, value


def _expand_step(step, run, sequence, previous):
    checksum = step.get("checksum")
    if checksum != digest({k: v for k, v in step.items() if k != "checksum"}):
        raise ValueError("trace step integrity mismatch")
    records, parent = [], None
    for kind, payload in _step_payloads(step):
        sequence += 1
        span_id = f"SPAN-{sequence:08}"
        if kind == "decision_start":
            parent = span_id
        if kind in ("llm", "decision_end"):
            payload["context_ref"] = parent
        row = {
            "rollout_id": run["run_id"],
            "attempt_id": run["run_id"] + "-attempt-1",
            "sequence_id": sequence,
            "span_id": span_id,
            "parent_span_id": (
                None if kind in ("decision_start", "initial_state") else parent
            ),
            "kind": kind,
            "resource_refs": run["resources"],
            "previous_hash": previous,
            "payload": payload,
        }
        row["span_hash"] = digest(row)
        previous = row["span_hash"]
        records.append(row)
    return records


def _expand_steps(document):
    records, previous = [], None
    for step in document["steps"]:
        rows = _expand_step(step, document["run"], len(records), previous)
        records.extend(rows)
        if rows:
            previous = rows[-1]["span_hash"]
    return records


# ── 新轨迹：按决策写入与恢复 ──
# ── 写入接口：每个决策更新文件尾部，已完成步骤保持不变 ──

__all__ = [
    "TraceRecorder",
    "validate_trace",
    "read_trace_document",
    "trace_path",
    "load_checkpoint",
    "export_checkpoint",
    "iter_artifact_records",
    "run_metadata_path",
    "investigation_completed",
]


# ── 轨迹一致性校验 ──
def validate_trace(records):
    previous = None
    known_e = {}
    known_a = {}
    known_k = {}
    resources = records[0]["resource_refs"] if records else {}
    pending = None
    recovery = None
    calls = []
    current = None
    last_time = None
    for index, original in enumerate(records):
        row = dict(original)
        checksum = row.pop("span_hash")
        if (
            row["sequence_id"] != index + 1
            or row["previous_hash"] != previous
            or digest(row) != checksum
        ):
            raise ValueError("invalid trace chain")
        previous = checksum
        if row["resource_refs"] != resources:
            raise ValueError("trace changes frozen resources")
        kind = row["kind"]
        p = row["payload"]
        if kind == "initial_state":
            if pending is not None or calls or index != 0:
                raise ValueError("initial state must precede all decisions")
            known_e = dict(p["memory"]["evidence"])
            known_a = dict(p["memory"]["anomalies"])
            known_k = dict(p["memory"].get("knowledge", {}))
            if any(
                c["visible_until_exclusive"] > p["visible_until_exclusive"]
                or (
                    c["event_time_max"] is not None
                    and c["event_time_max"] >= c["visible_until_exclusive"]
                )
                for c in list(known_e.values()) + list(known_a.values())
            ):
                raise ValueError("future warm-start facts")
            continue
        if kind == "local_recovery":
            if (
                pending is not None
                or recovery is not None
                or row["parent_span_id"] is not None
            ):
                raise ValueError("nested recovery")
            if p["action"] not in {"switch_case", "advance_window"}:
                raise ValueError("invalid recovery action")
            recovery = {"span_id": row["span_id"], **p}
            continue
        if kind == "recovery_result":
            if recovery is None or row["parent_span_id"] != recovery["span_id"]:
                raise ValueError("recovery result without scheduling event")
            result = p.get("result")
            if not p.get("error_type"):
                if recovery["action"] == "advance_window" and result is None:
                    raise ValueError("window recovery requires an actual tool result")
                if recovery["action"] == "switch_case" and (
                    result is not None
                    or not p.get("next_case_id")
                    or p["next_case_id"] != recovery["next_case_id"]
                ):
                    raise ValueError("case recovery must match the scheduled case")
            if result:
                if result["tool_name"] != "advance_time" or any(
                    result.get(k)
                    for k in (
                        "evidence_card_ids",
                        "anomaly_card_ids",
                        "knowledge_card_ids",
                    )
                ):
                    raise ValueError("recovery must not fabricate investigation facts")
                if (
                    last_time is not None
                    and result["visible_until_exclusive"] < last_time
                ):
                    raise ValueError("recovery time moved backward")
                last_time = result["visible_until_exclusive"]
            recovery = None
            continue
        if kind == "decision_start":
            if pending is not None or recovery is not None:
                raise ValueError("nested decision")
            pending = row["span_id"]
            current = {
                "start": p,
                "operations": [],
                "cards": {"evidence": [], "anomalies": [], "knowledge": []},
                "wake": {},
                "valid": False,
            }
            continue
        if pending is None or row["parent_span_id"] != pending:
            raise ValueError("span outside decision boundary")
        if kind == "llm":
            if "llm" in current:
                raise ValueError("multiple policy invocations per decision")
            current["llm"] = p
        elif kind == "memory_transaction":
            if "transaction" in current:
                raise ValueError("multiple transactions")
            context = current["start"].get("context", current["llm"].get("context"))
            raw = current["llm"]["response"]
            if raw.get("schema_version") == "5":
                from types import SimpleNamespace
                from apt_agent.validation import ActionValidator
                from env.tools.registry import default_registry

                inputs = p["harness_inputs"]
                limits = inputs["tool_limits"]
                l0 = context["body"]["L0"]
                if limits != l0["tool_limits"]:
                    raise ValueError("harness limits differ from serialized context")
                replay_env = SimpleNamespace(
                    decisions=inputs["decision_number"],
                    registry=default_registry(limits),
                    task=SimpleNamespace(
                        tool_limits=limits,
                        start_ns=l0["history_start_ns"],
                        short_horizon_ns=l0["short_horizon_ns"],
                    ),
                )
                supplied = (
                    ActionValidator().resolve(raw, context, replay_env).model_dump()
                )
                if supplied != p["resolved_decision"]:
                    raise ValueError(
                        "harness resolution differs from policy and context"
                    )
                current["resolved_decision"] = supplied
                operations = supplied["memory_ops"]
            else:
                operations = _decision_operations(raw)
            if operations != p["operations"]:
                raise ValueError("transaction differs from policy output")
            context_ids = set(context["included_record_ids"])
            for op in p["operations"]:
                if (
                    not (
                        set(op["evidence_refs"])
                        | set(op["anomaly_refs"])
                        | set(op.get("knowledge_refs", []))
                    )
                    <= context_ids
                ):
                    raise ValueError("memory reference outside serialized context")
                if (
                    not set(op["evidence_refs"]) <= known_e.keys()
                    or not set(op["anomaly_refs"]) <= known_a.keys()
                    or not set(op.get("knowledge_refs", [])) <= known_k.keys()
                ):
                    raise ValueError("unobserved memory reference")
            current["transaction"] = p
            current["operations"] = p["operations"]
            current["valid"] = True
        elif kind == "validation_error":
            current["validation_error"] = p
        elif kind == "execution_error":
            current["execution_error"] = p
        elif kind == "tool":
            if "result" in current:
                raise ValueError("multiple tools in one decision")
            if last_time is not None and p["visible_until_exclusive"] < last_time:
                raise ValueError("time moved backward")
            last_time = p["visible_until_exclusive"]
            current["result"] = p
            if p["status"] == "ok" and not current["valid"]:
                raise ValueError("tool executed without validated transaction")
            if (
                current["valid"]
                and p["tool_name"]
                != current.get("resolved_decision", current["llm"]["response"])[
                    "next_action"
                ]["tool_name"]
            ):
                raise ValueError("executed tool differs from policy")
        elif kind == "cards":
            result = current.get("result", {})
            if result.get("status") != "ok" and (
                p["evidence"] or p["anomalies"] or p.get("knowledge")
            ):
                raise ValueError("failed tool produced facts")
            for name, key, store, payload_key in [
                ("evidence", "evidence_id", known_e, "evidence"),
                ("anomalies", "anomaly_id", known_a, "anomalies"),
                ("knowledge", "knowledge_id", known_k, "knowledge_cards"),
            ]:
                if [c[key] for c in p.get(name, [])] != result.get(
                    {
                        "evidence": "evidence_card_ids",
                        "anomalies": "anomaly_card_ids",
                        "knowledge": "knowledge_card_ids",
                    }[name],
                    [],
                ):
                    raise ValueError("card IDs disagree with tool")
                payload_cards = {
                    c[key]: c for c in result.get("payload", {}).get(payload_key, [])
                }
                for card in p.get(name, []):
                    if name != "knowledge" and (
                        (
                            card["event_time_max"] is not None
                            and card["event_time_max"]
                            >= card["visible_until_exclusive"]
                        )
                        or card["visible_until_exclusive"]
                        > result["visible_until_exclusive"]
                    ):
                        raise ValueError("future evidence")
                    if (
                        card[key] not in payload_cards
                        or payload_cards[card[key]] != card
                    ):
                        raise ValueError("fabricated card span")
                    if card[key] in store:
                        if store[card[key]] != card:
                            raise ValueError("immutable card changed")
                    elif card["produced_by_call_id"] != result["call_id"]:
                        raise ValueError("new card has wrong producer")
                    if name == "knowledge":
                        from env.schemas import KnowledgeCard

                        KnowledgeCard.model_validate(card)
                        if not resources.get("knowledge_manifest_hash"):
                            raise ValueError("knowledge trace lacks frozen manifest")
                        if card[key] not in store and result["tool_name"] not in (
                            "search_attack_knowledge",
                            "get_attack_object",
                            "expand_attack_relations",
                        ):
                            raise ValueError(
                                "knowledge cannot originate from an environment evidence tool"
                            )
                    store.setdefault(card[key], card)
            current["cards"] = p
        elif kind == "wake":
            current["wake"] = p
        elif kind == "decision_end":
            current["end"] = p
            if p.get("result") != current.get("result"):
                raise ValueError("end observation differs from executed tool")
            if (
                current.get("llm")
                and p["decision"] != current["llm"]["response"]
                and current["valid"]
            ):
                supplied = (
                    current.get("resolved_decision")
                    or _trace_decision(current["llm"]["response"]).model_dump()
                )
                executed = _trace_decision(p["decision"]).model_dump()
                for key in ("decision_id", "focus_case_id"):
                    if not supplied[key]:
                        supplied[key] = executed[key]
                for key in (
                    "workflow_phase",
                    "target_level",
                    "temporal_scope",
                    "knowledge_level",
                ):
                    if supplied["next_action"][key] is None:
                        supplied["next_action"][key] = executed["next_action"][key]
                if supplied != executed:
                    raise ValueError("decision output changed")
            calls.append(current)
            pending = None
    if pending is not None or recovery is not None or not calls:
        raise ValueError("incomplete or empty trace")
    return calls
