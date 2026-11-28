"""当前轨迹读取、检查点关联和执行证据核验。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

from apt_detection_agent.agent.interface import InternalDecisionEnvelope
from apt_detection_agent.agent.memory.records import evidence_view
from apt_detection_agent.agent.validation import ActionValidator
from apt_detection_agent.environment.event_store import read_events
from apt_detection_agent.environment.tools.registry import default_registry
from apt_detection_agent.utils.storage import atomic_json, digest
from apt_detection_agent.utils.configuration import MethodPaths


def investigation_completed(metadata):
    """判断调查是否完整处理了数据流。"""
    return (
        metadata.get("done") is True
        and metadata.get("termination_reason") == "stream_exhausted"
        and metadata.get("status") != "failed"
    )


def trace_path(root):
    """定位追加式执行事件文件。"""
    return MethodPaths(Path(root), "agent").traces / "events.jsonl"


def run_metadata_path(root):
    """定位运行元数据文件。"""
    return MethodPaths(Path(root), "agent").runtime / "run.json"


def read_trace_document(path):
    """读取原始事件或当前格式的可读导出；不转换历史合同。"""
    path = Path(path)
    if path.suffix == ".jsonl":
        return {"events": read_events(path)}
    document = json.loads(path.read_text())
    return {"events": [event for step in document["steps"] for event in step["events"]]}


def iter_artifact_records(path, record=None):
    """逐条读取产物或选取指定序号，避免整体载入 JSONL。"""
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
    """读取最终调查报告。"""
    return json.loads(
        (
            MethodPaths(Path(root), "agent").predictions / "investigation.json"
        ).read_text()
    )


def public_identity(environment, memory):
    """计算排除运行标识和额度后的环境及记忆身份。"""
    env = copy.deepcopy(environment)
    mem = copy.deepcopy(memory)
    task = env.get("task", {})
    for key in ("run_id", "budgets"):
        task.pop(key, None)
    mem.pop("run_id", None)
    return digest(env), digest(mem)


def export_checkpoint(run_root, state_hash, output):
    """导出已提交检查点及其对应执行证据。"""
    root = Path(run_root)
    if (
        not state_hash.startswith("sha256:")
        or len(state_hash) != 71
        or any(c not in "0123456789abcdef" for c in state_hash[7:])
    ):
        raise ValueError("invalid checkpoint hash")
    latest = MethodPaths(root, "agent").runtime / "checkpoint.json"
    state = json.loads(latest.read_text()) if latest.exists() else None
    if state is None or digest(state) != state_hash:
        archive = (
            MethodPaths(root, "agent").runtime
            / "checkpoints"
            / (state_hash[7:] + ".json")
        )
        state = json.loads(archive.read_text())
    if digest(state) != state_hash:
        raise ValueError("checkpoint content changed")
    manifest = json.loads(run_metadata_path(root).read_text())
    prefix = read_trace_document(trace_path(root))["events"][: state["trace_sequence"]]
    validate_trace(prefix)
    env_hash, memory_hash = public_identity(state["environment"], state["memory"])
    bundle = {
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
    """核验检查点内容与提交边界后返回恢复包。"""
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


def validate_trace(records):
    """核验决策顺序、工具执行及证据可见性并返回逐决策记录。"""
    previous = None
    known_e = {}
    known_a = {}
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
        if kind == "context_compaction":
            if pending is not None or recovery is not None:
                raise ValueError("compaction must precede a decision")
            if p["accepted"] and not isinstance(p["response"].get("summary"), str):
                raise ValueError("invalid compaction response")
            continue
        if kind == "local_recovery":
            if (
                pending is not None
                or recovery is not None
                or row["parent_span_id"] is not None
            ):
                raise ValueError("nested recovery")
            if p["action"] != "advance_window":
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
            if result:
                if result["tool_name"] != "advance_time" or any(
                    result.get(k)
                    for k in (
                        "evidence_card_ids",
                        "anomaly_card_ids",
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
        if kind == "window_opened":
            if pending is not None or recovery is not None:
                raise ValueError("window opened inside a decision")
            boundary = p["window"]["visible_until_exclusive"]
            if last_time is not None and boundary < last_time:
                raise ValueError("window time moved backward")
            last_time = boundary
            continue
        if kind == "decision_start":
            if pending is not None or recovery is not None:
                raise ValueError("nested decision")
            pending = row["span_id"]
            current = {
                "start": p,
                "operations": [],
                "cards": {"evidence": [], "anomalies": []},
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
            context = current["start"]["context"]
            raw = current["llm"]["response"]
            inputs = p["harness_inputs"]
            limits = inputs["tool_limits"]
            l0 = context["body"]["environment"]
            if limits != context["tool_limits"]:
                raise ValueError("harness limits differ from serialized context")
            replay_env = SimpleNamespace(
                decisions=inputs["decision_number"],
                visible_until=context["visible_until_exclusive"],
                registry=default_registry(limits),
                task=SimpleNamespace(
                    tool_limits=limits,
                    start_ns=l0["history_start_ns"],
                ),
            )
            supplied = ActionValidator().resolve(raw, context, replay_env).model_dump()
            if supplied != p["resolved_decision"]:
                raise ValueError("harness resolution differs from policy and context")
            current["resolved_decision"] = supplied
            operations = supplied["memory_ops"]
            if operations != p["operations"]:
                raise ValueError("transaction differs from policy output")
            context_ids = set(context["included_record_ids"]) | set(
                context.get("read_record_ids", [])
            )
            for op in p["operations"]:
                if (
                    not (set(op["evidence_refs"]) | set(op["anomaly_refs"]))
                    <= context_ids
                ):
                    raise ValueError("memory reference outside serialized context")
                if (
                    not set(op["evidence_refs"]) <= known_e.keys()
                    or not set(op["anomaly_refs"]) <= known_a.keys()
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
                    "action"
                ]["tool_name"]
            ):
                raise ValueError("executed tool differs from policy")
        elif kind == "cards":
            result = current.get("result", {})
            if result.get("status") != "ok" and (p["evidence"] or p["anomalies"]):
                raise ValueError("failed tool produced facts")
            for name, key, store, payload_key in [
                ("evidence", "record_id", known_e, "records"),
                ("anomalies", "record_id", known_a, "records"),
            ]:
                if [c[key] for c in p.get(name, [])] != result.get(
                    {
                        "evidence": "evidence_card_ids",
                        "anomalies": "anomaly_card_ids",
                    }[name],
                    [],
                ):
                    raise ValueError("card IDs disagree with tool")
                payload_cards = {
                    c[key]: c for c in result.get("payload", {}).get(payload_key, [])
                }
                for card in p.get(name, []):
                    if (
                        card["event_time_max"] is not None
                        and card["event_time_max"] >= card["visible_until_exclusive"]
                    ) or card["visible_until_exclusive"] > result[
                        "visible_until_exclusive"
                    ]:
                        raise ValueError("future evidence")
                    shown = payload_cards.get(card[key])
                    if shown != card:
                        if not shown:
                            raise ValueError("fabricated card span")
                        page = shown.get("page", {})
                        if name == "anomalies":
                            stable = set(card) - {
                                "node_uuids",
                                "edge_ids",
                                "raw_refs",
                                "query_id",
                                "artifact_hash",
                                "query_hash",
                            }
                            if any(shown.get(k) != card[k] for k in stable):
                                raise ValueError(
                                    "card metadata differs from immutable source"
                                )
                            offset, limit = page["offset"], page["limit"]
                            if (
                                shown["edge_ids"]
                                != card["edge_ids"][offset : offset + limit]
                            ):
                                raise ValueError(
                                    "card event page differs from immutable source"
                                )
                            endpoints = {
                                n
                                for e in shown.get("events", [])
                                for n in (e["src_uuid"], e["dst_uuid"])
                            }
                            if not endpoints <= set(shown["node_uuids"]):
                                raise ValueError("event page lacks endpoint properties")
                        else:
                            expected = evidence_view(
                                card, page.get("offset", 0), page.get("limit")
                            )
                            actual = {
                                k: v
                                for k, v in shown.items()
                                if k not in {"entities", "events"}
                            }
                            if "page" in actual:
                                actual["page"] = {
                                    k: v
                                    for k, v in actual["page"].items()
                                    if k != "next_page_token"
                                }
                            if actual != expected:
                                raise ValueError(
                                    "card view differs from immutable source"
                                )
                        if any(
                            n["node_uuid"]
                            not in set(card["node_uuids"])
                            | {
                                uid
                                for event in shown.get("events", [])
                                for uid in (event["src_uuid"], event["dst_uuid"])
                            }
                            for n in shown.get("entities", [])
                        ) or any(
                            e["event_id"] not in card["edge_ids"]
                            or e["event_ns"] >= card["visible_until_exclusive"]
                            for e in shown.get("events", [])
                        ):
                            raise ValueError("semantic detail outside card members")
                    if card[key] in store:
                        if store[card[key]] != card:
                            raise ValueError("immutable card changed")
                    elif card["produced_by_call_id"] != result["call_id"]:
                        raise ValueError("new card has wrong producer")
                    store.setdefault(card[key], card)
            current["cards"] = p
        elif kind == "wake":
            current["wake"] = p
        elif kind == "decision_end":
            current["end"] = p
            if p.get("result") != current.get("result"):
                raise ValueError("end observation differs from executed tool")
            if current["valid"]:
                executed = InternalDecisionEnvelope.model_validate(
                    p["decision"]
                ).model_dump()
                if current["resolved_decision"] != executed:
                    raise ValueError("decision output changed")
            calls.append(current)
            pending = None
    if pending is not None or recovery is not None or not calls:
        raise ValueError("incomplete or empty trace")
    return calls
