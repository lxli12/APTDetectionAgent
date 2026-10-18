"""持久化调查调用与决策，校验和恢复执行轨迹。"""

from __future__ import annotations

from pathlib import Path
import copy
import json
import os

from storage import atomic_json, canonical, digest


# 定位新产物，旧名称仅用于读取既有实验。
def run_metadata_path(root):
    root = Path(root)
    return root / ("run.json" if (root / "run.json").exists() else "manifest.json")


# 统一读取新轨迹及历史 JSONL，恢复时保留尚未提交的尾部。
def read_trace_document(path, recover=False):
    path = Path(path)
    text = path.read_text()
    if path.suffix == ".jsonl":
        return {
            "interrupted_attempts": [],
            "events": [json.loads(x) for x in text.splitlines() if x.strip()],
        }
    try:
        document = json.loads(text)
        if not isinstance(document, dict) or not isinstance(
            document.get("events"), list
        ):
            raise ValueError("invalid trace document")
        return document
    except json.JSONDecodeError:
        if not recover:
            raise
        # 仅续跑允许读取完整事件前缀；损坏尾部作为同文件的中断记录保留。
        marker = '\n  "events": ['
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
        header["events"] = events
        header.setdefault("interrupted_attempts", []).append(
            {"incomplete_tail": text[position:]}
        )
        return header


# 展示可读 JSON 或旧 JSONL；单条选择以事件序号计数。
def iter_artifact_records(path, record=None):
    path = Path(path)
    if record is not None and record < 1:
        raise ValueError("record must be a positive one-based index")
    if path.suffix == ".json":
        value = json.loads(path.read_text())
        if record is None:
            yield value
            return
        rows = value.get("events") if isinstance(value, dict) else value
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


# 将旧分散产物读成统一调查摘要，供评价及历史实验使用。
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
        self.path = self.root / "trace.json"
        legacy = self.root / "spans.jsonl"
        if not self.path.exists() and legacy.exists():
            self.path = legacy
        if self.path.exists() and recover_sequence is not None:
            document = read_trace_document(self.path, recover=True)
            events = document["events"]
            if len(events) < recover_sequence:
                raise ValueError("checkpoint ahead of durable trace")
            self._verify(events[:recover_sequence])
            if len(events) > recover_sequence:
                document["interrupted_attempts"].append(
                    {
                        "after_sequence": recover_sequence,
                        "events": events[recover_sequence:],
                    }
                )
            document["events"] = events[:recover_sequence]
            # 历史续跑迁移为单份新轨迹；成功发布后移除旧轨迹文件。
            old = self.path
            self.path = self.root / "trace.json"
            atomic_json(self.path, document)
            if old != self.path:
                old.unlink()
        if self.path.exists():
            for record in self.read():
                self.sequence = record["sequence_id"]
                self.previous = record["span_hash"]

    # 核验事件前缀的顺序和内容指纹。
    @staticmethod
    def _verify(records):
        previous = None
        for index, record in enumerate(records):
            body = {k: v for k, v in record.items() if k != "span_hash"}
            if (
                record["sequence_id"] != index + 1
                or record["previous_hash"] != previous
                or digest(body) != record["span_hash"]
            ):
                raise ValueError("trace order or integrity mismatch")
            previous = record["span_hash"]
        return records

    # 单份轨迹保存所有事件；中断尝试仍保留在同一文件。
    def read(self):
        if not self.path.exists():
            return []
        return self._verify(read_trace_document(self.path)["events"])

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
        if not self.path.exists():
            atomic_json(self.path, {"interrupted_attempts": [], "events": []})
        # 原位追加数组尾部，避免每次重写已有的大型上下文。
        with self.path.open("r+b") as handle:
            handle.seek(0, os.SEEK_END)
            end = handle.tell()
            handle.seek(max(0, end - 64))
            tail = handle.read()
            closing = tail.rfind(b"]")
            if closing < 0:
                raise ValueError("trace missing array terminator")
            position = max(0, end - 64) + closing
            handle.seek(position)
            # 去掉闭括号前的排版空白，保留上一条事件的末尾。
            while position > 0:
                handle.seek(position - 1)
                if handle.read(1) not in b" \t\r\n":
                    break
                position -= 1
            handle.seek(position)
            formatted = json.dumps(
                json.loads(canonical(record)), ensure_ascii=False, indent=2
            )
            body = "\n".join("    " + line for line in formatted.splitlines())
            handle.write(
                (
                    ("," if self.sequence > 1 else "") + "\n" + body + "\n  ]\n}\n"
                ).encode()
            )
            handle.truncate()
            handle.flush()
            os.fsync(handle.fileno())
        self.previous = record["span_hash"]
        return record["span_id"]

    # 写入指定运行产物文件。
    def write(self, name, value):
        atomic_json(self.root / name, value)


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
            context = current["start"].get("context", current["llm"].get("context"))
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
