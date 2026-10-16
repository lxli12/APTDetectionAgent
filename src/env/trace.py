"""持久化调查调用与决策，校验和恢复执行轨迹。"""

from __future__ import annotations

from pathlib import Path
import copy
import json
import os

from storage import atomic_json, canonical, digest

# 导出并校验可用于真实续跑的公开调查检查点。


# 提取检查点允许公开的运行与资源身份。
def public_identity(environment, memory):
    env = copy.deepcopy(environment)
    mem = copy.deepcopy(memory)
    task = env.get("task", {})
    for key in ("run_id", "seed", "budgets"):
        task.pop(key, None)
    mem.pop("run_id", None)
    env.pop("worker_state_ref", None)
    return digest(env), digest(mem)


# 绑定状态、轨迹前缀与身份后发布检查点。
def export_checkpoint(run_root, state_hash, output):

    root = Path(run_root)
    if (
        not state_hash.startswith("sha256:")
        or len(state_hash) != 71
        or any(c not in "0123456789abcdef" for c in state_hash[7:])
    ):
        raise ValueError("invalid checkpoint hash")
    state = json.loads((root / "checkpoints" / (state_hash[7:] + ".json")).read_text())
    if digest(state) != state_hash:
        raise ValueError("checkpoint content changed")
    manifest = json.loads((root / "manifest.json").read_text())
    recorder = TraceRecorder(
        root, manifest["task"]["run_id"], manifest["task"]["resource_hashes"]
    )
    prefix = recorder.read()[: state["trace_sequence"]]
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


# 核验检查点完整性及公开状态后返回续跑数据。
def load_checkpoint(path, expected_hash=None):

    bundle = json.loads(Path(path).read_text())
    if expected_hash and digest(bundle) != expected_hash:
        raise ValueError("source checkpoint differs from task")
    state = bundle["state"]
    if digest(state) != bundle["state_hash"]:
        raise ValueError("source checkpoint state corrupt")
    calls = validate_trace(bundle["source_spans"])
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
    if calls[-1]["end"]["memory_hash"] != digest(state["memory"]):
        raise ValueError("checkpoint memory differs from executed trace")
    return bundle


# 记录可验证的调查轨迹、决策顺序与追加式运行产物。


# 维护运行轨迹文件和跨度记录。
class TraceRecorder:
    def __init__(self, root, run_id, resource_refs, recover_sequence=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.resources = resource_refs
        self.sequence = 0
        self.previous = None
        self.path = self.root / "spans.jsonl"
        if self.path.exists() and recover_sequence is not None:
            lines = self.path.read_text().splitlines(keepends=True)
            if len(lines) < recover_sequence:
                raise ValueError("checkpoint ahead of durable trace")
            if len(lines) > recover_sequence:
                # Keep the uncommitted tail as diagnostic evidence; accepted trace
                # is restored to its atomic checkpoint before deterministic replay.
                orphan = self.root / ("orphaned-spans-" + str(os.getpid()) + ".jsonl")
                orphan.write_text("".join(lines[recover_sequence:]))
                temp = self.root / "spans.recovery.tmp"
                temp.write_text("".join(lines[:recover_sequence]))
                os.replace(temp, self.path)
        if self.path.exists():
            for record in self.read():
                self.sequence = record["sequence_id"]
                self.previous = record["span_hash"]

    # 读取已有轨迹记录以支持校验与续跑。
    def read(self):
        if not self.path.exists():
            return []
        records = []
        previous = None
        for line in self.path.read_text().splitlines():
            record = json.loads(line)
            checksum = record.pop("span_hash")
            if (
                record["sequence_id"] != len(records) + 1
                or record["previous_hash"] != previous
                or digest(record) != checksum
            ):
                raise ValueError("trace order or integrity mismatch")
            record["span_hash"] = checksum
            records.append(record)
            previous = checksum
        return records

    # 追加带公共资源引用的轨迹跨度。
    def append(self, kind, payload, parent=None):
        self.sequence += 1
        record = {
            "rollout_id": self.run_id,
            "attempt_id": self.run_id + "-attempt-1",
            "sequence_id": self.sequence,
            "span_id": f"SPAN-{self.sequence:08}",
            "parent_span_id": parent,
            "kind": kind,
            "resource_refs": self.resources,
            "previous_hash": self.previous,
            "payload": payload,
        }
        record["span_hash"] = digest(record)
        with self.path.open("a") as f:
            f.write(canonical(record) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.previous = record["span_hash"]
        return record["span_id"]

    # 写入指定运行产物文件。
    def write(self, name, value):
        atomic_json(self.root / name, value)

    # 向指定运行文件追加一条序列化记录。
    def append_file(self, name, value):
        with (self.root / name).open("a") as f:
            f.write(canonical(value) + "\n")
            f.flush()
            os.fsync(f.fileno())


# 校验轨迹身份、跨度顺序及实际执行的决策链。
def validate_trace(records):
    from env.schemas import DecisionEnvelope

    previous = None
    known_e = {}
    known_a = {}
    known_k = {}
    resources = records[0]["resource_refs"] if records else {}
    pending = None
    calls = []
    current = None
    last_time = None
    # 逐跨度检查哈希链、调用顺序与卡片生产来源。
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
        if kind == "decision_start":
            if pending is not None:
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
            decision = DecisionEnvelope.model_validate(current["llm"]["response"])
            if [o.model_dump() for o in decision.memory_ops] != p["operations"]:
                raise ValueError("transaction differs from policy output")
            context_ids = set(current["llm"]["context"]["included_record_ids"])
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
                != current["llm"]["response"]["next_action"]["tool_name"]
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
                # Pydantic inserts declared defaults; compare normalized forms.
                if DecisionEnvelope.model_validate(
                    p["decision"]
                ) != DecisionEnvelope.model_validate(current["llm"]["response"]):
                    raise ValueError("decision output changed")
            calls.append(current)
            pending = None
    if pending is not None or not calls:
        raise ValueError("incomplete or empty trace")
    return calls
