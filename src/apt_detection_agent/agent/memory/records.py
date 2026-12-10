"""版本化调查记录及其可重建读视图；原始观察由不可变卡片仓库保存。"""

import copy
from collections.abc import MutableMapping
from typing import Literal

from pydantic import Field, model_validator

from apt_detection_agent.environment.tools.feedback import ContractError
from apt_detection_agent.preprocessing.events import Edge
from apt_detection_agent.utils.configuration import Contract, agent_defaults
from apt_detection_agent.utils.storage import digest, utc_time

CLOSED_CASE_STATUSES = frozenset({"closed_benign", "closed_inconclusive", "closed_malicious"})
RECORD_COLLECTIONS = ("cases", "alerts", "notes", "tasks")


class RecordChanges(MutableMapping):
    """叠加本次新增、替换和删除的记录，读取其余记录时沿用原对象。"""

    def __init__(self, base):
        """绑定底层字典，暂存区初始为空。"""
        self.base = base
        self.writes = {}
        self.removed = set()

    def __getitem__(self, key):
        """优先返回本次写入，隐藏已删除的键。"""
        if key in self.removed:
            raise KeyError(key)
        if key in self.writes:
            return self.writes[key]
        if key not in self.base:
            raise KeyError(key)
        return self.base[key]

    def __setitem__(self, key, value):
        """暂存整条记录。"""
        self.removed.discard(key)
        self.writes[key] = value

    def __delitem__(self, key):
        """撤销暂存记录或标记底层记录待删除。"""
        if key not in self:
            raise KeyError(key)
        self.writes.pop(key, None)
        if key in self.base:
            self.removed.add(key)

    def __iter__(self):
        """沿用原字典顺序，再列出本次新增的键。"""
        yield from (key for key in self.base if key not in self.removed)
        yield from (key for key in self.writes if key not in self.base)

    def __len__(self):
        """按本批新增和删除的键计算长度。"""
        return len(self.base) - len(self.removed) + sum(key not in self.base for key in self.writes)

    def publish(self, undo):
        """合并变更，并为提交中途失败保留被替换记录的原引用。"""
        for key in self.removed:
            undo.callback(self.base.__setitem__, key, self.base[key])
            del self.base[key]
        for key, value in self.writes.items():
            if key in self.base:
                undo.callback(self.base.__setitem__, key, self.base[key])
            else:
                undo.callback(self.base.pop, key, None)
            self.base[key] = value


class EvidenceCard(Contract):
    """保存原始观察、证据成员和实际查询覆盖范围。"""

    record_id: str
    kind: Literal["evidence"] = "evidence"
    query_id: str
    produced_by_call_id: str
    event_time_min: int | None
    event_time_max: int | None
    visible_until_exclusive: int
    source: str
    node_uuids: list[str]
    edge_ids: list[str]
    observation: dict
    raw_refs: list[str]
    coverage: dict
    data_quality: str = "complete"

    @model_validator(mode="after")
    def visible_event_bounds(self):
        """验证原始事件有真实时间范围且早于可见边界。"""
        lo, hi = self.event_time_min, self.event_time_max
        if (lo is None) != (hi is None):
            raise ContractError("empty_event_bounds_must_both_be_null")
        if lo is not None and not lo <= hi < self.visible_until_exclusive:
            raise ContractError("evidence_event_lies_outside_exclusive_visibility")
        if self.edge_ids and lo is None:
            raise ContractError("raw_edge_evidence_requires_actual_event_bounds")
        return self


class AnomalyCard(Contract):
    """保存冻结检测器产生的异常线索及其事件来源。"""

    record_id: str
    kind: Literal["anomaly"] = "anomaly"
    produced_by_call_id: str
    detector_id: str
    template_id: str
    granularity: Literal["edge", "node", "local_subgraph", "entity_window"]
    anomaly_view: str
    event_time_min: int
    event_time_max: int
    visible_until_exclusive: int
    raw_score: float
    is_anomalous: bool = True
    calibrated_percentile: float | None = Field(ge=0, le=1)
    threshold: float | None
    node_uuids: list[str]
    edge_ids: list[str]
    raw_refs: list[str]
    observation: str
    known_limits: list[str] = ["Anomaly score is not maliciousness."]
    artifact_hash: str

    @model_validator(mode="after")
    def visible_event_bounds(self):
        """约束异常依据的时间范围早于可见边界。"""
        if not self.event_time_min <= self.event_time_max < self.visible_until_exclusive:
            raise ContractError("anomaly_event_lies_outside_exclusive_visibility")
        return self


class IncidentAlert(Contract):
    """保存 Agent 正式告警、预测节点及对应原始证据。"""

    alert_id: str
    case_id: str
    # retracted 仅用于读取历史运行与 baseline 产物；当前 Agent 不产生撤回操作。
    status: Literal["active", "retracted"] = "active"
    dataset: str
    emitted_at: int
    updated_at: int
    predicted_malicious_nodes: list[str]
    evidence_edges: list[Edge]
    anchor_nodes: list[str]
    evidence_refs: list[str] = Field(default_factory=list)
    affected_host: str
    summary: str
    techniques: list[str] = Field(default_factory=list)
    version: int = 1


class Trigger(Contract):
    """定义已观察实体活动或未来时间条件。"""

    type: Literal["entity_activity", "time_deadline"]
    node_uuid: str | None = None
    review_at: int | None = None


class PublicMemoryArgs(Contract):
    """承载已解析的案件归属、操作和领域参数。"""

    case_id: str
    operation: str
    data: dict


class MemoryOp(Contract):
    """记录内部记忆事务及其原始证据、异常来源。"""

    op: Literal["manage_case", "update_investigation", "manage_alert"]
    arguments: PublicMemoryArgs
    evidence_refs: list[str] = Field(default_factory=list)
    anomaly_refs: list[str] = Field(default_factory=list)


def append_versions(records, state, *, source, event_time, case_ids, offset=0):
    """只检查被写入案件的记录；缓存内容摘要，不重复扫描历史或维护哈希链。"""
    for collection in RECORD_COLLECTIONS:
        current = getattr(state, collection)
        selected = {key for key, value in current.items() if (key if collection == "cases" else value["case_id"]) in case_ids}
        selected.update(key for (name, key), head in state._record_heads.items() if name == collection and head["case_id"] in case_ids)
        for key in sorted(selected):
            value = current.get(key)
            previous = state._record_heads.get((collection, key))
            value_hash = digest(value)
            if previous and previous["value_hash"] == value_hash:
                continue
            version = previous["version"] + 1 if previous else 1
            records.append(
                {
                    "sequence": offset + len(records) + 1,
                    "collection": collection,
                    "record_id": key,
                    "version": version,
                    "source": source,
                    "event_time": event_time,
                    "value": copy.deepcopy(value),
                    "value_hash": value_hash,
                }
            )
            state._record_heads[collection, key] = {
                "version": version,
                "value_hash": value_hash,
                "case_id": ((key if collection == "cases" else value["case_id"]) if value is not None else previous["case_id"]),
            }


def record_heads(records):
    """从已有版本记录恢复轻量索引，不把缓存重复写入检查点。"""
    heads = {}
    for row in records:
        key = row["collection"], row["record_id"]
        value = row["value"]
        case_id = (row["record_id"] if row["collection"] == "cases" else value["case_id"]) if value is not None else heads[key]["case_id"]
        heads[key] = {"version": row["version"], "value_hash": row["value_hash"], "case_id": case_id}
    return heads


def rebuild_views(records):
    """按版本顺序重建当前调查读视图，删除已撤除记录。"""
    views = {name: {} for name in RECORD_COLLECTIONS}
    for row in records:
        store = views[row["collection"]]
        if row["value"] is None:
            store.pop(row["record_id"], None)
        else:
            store[row["record_id"]] = copy.deepcopy(row["value"])
    return views


def evidence_view(card, offset=0, limit=None):
    """证据按邻居、事件或实体分页；原始记录保持不变。"""
    limit = agent_defaults()["tool_limits"]["read_detail"]["record_members_per_page"] if limit is None else limit
    if type(offset) is not int or type(limit) is not int or offset < 0 or limit < 1:
        raise ContractError("invalid_card_page")
    view = copy.deepcopy(card)
    for key in ("raw_refs", "query_id", "artifact_hash", "query_hash"):
        view.pop(key, None)
    observation = view["observation"]
    observation.pop("profile_hash", None)
    if "neighbors" in observation:
        unit, records = "neighbors", observation["neighbors"]
        selected = records[offset : offset + limit]
        ids = {e for item in selected for e in item["event_ids"]}
        edges = [e for e in observation.get("events", []) if e["event_id"] in ids]
        observation["neighbors"] = selected
    elif observation.get("events"):
        unit, records = "events", observation["events"]
        edges = records[offset : offset + limit]
    else:
        unit, records = "entities", observation.get("entities", [])
        edges = []
    if offset > len(records):
        raise ContractError("card_offset_exceeds_member_count")
    if unit == "entities":
        nodes = records[offset : offset + limit]
    else:
        endpoints = {n for e in edges for n in (e["src_uuid"], e["dst_uuid"])}
        nodes = [n for n in observation.get("entities", []) if n["node_uuid"] in endpoints]
    observation["entities"] = nodes
    if "events" in observation:
        observation["events"] = edges
    view["node_uuids"] = [n["node_uuid"] for n in nodes]
    view["edge_ids"] = [e["event_id"] for e in edges]
    # 覆盖元数据也只描述展示成员，不能残留整张卡的UUID列表。
    for key in ("node_uuids", "edge_ids"):
        if key in observation:
            observation[key] = view[key]
    view["page"] = {
        "query_id": card["record_id"] + ":members",
        "offset": offset,
        "limit": limit,
        "unit": unit,
        "total": len(records),
        "start": offset + 1 if records[offset : offset + limit] else 0,
        "end": min(offset + limit, len(records)),
        "next_offset": offset + limit if offset + limit < len(records) else None,
    }
    coverage = card.get("coverage", {})
    if coverage.get("unit") == unit and coverage.get("query_id"):
        # 成员来自原查询页；沿原查询坐标记展示范围，避免把第二次读取算成新集合。
        base = max(0, coverage.get("start", 1) - 1)
        view["page"].update(
            query_id=coverage["query_id"],
            total=coverage["total"],
            start=base + offset + 1 if records[offset : offset + limit] else 0,
            end=base + min(offset + limit, len(records)),
        )
    view.pop("coverage", None)
    return view


def material_member(record, selector):
    """按一个已展示成员提取原文及其必要端点。"""
    body = record["observation"] if record["kind"] == "evidence" else record
    field, value = next(iter(selector.items()))
    events, neighbors = [], []
    if field == "event_id":
        events = [e for e in body.get("events", []) if e["event_id"] == value]
        if not events:
            return None
    elif field == "neighbor_uuid":
        neighbors = [n for n in body.get("neighbors", []) if n["entity"]["node_uuid"] == value]
        if not neighbors:
            return None
        ids = set(neighbors[0].get("event_ids", []))
        events = [e for e in body.get("events", []) if e["event_id"] in ids]
    nodes = {n for e in events for n in (e["src_uuid"], e["dst_uuid"])}
    if field != "event_id":
        nodes.add(value)
    entities = [n for n in body.get("entities", []) if n["node_uuid"] in nodes]
    if neighbors and not any(n["node_uuid"] == value for n in entities):
        entities.append(neighbors[0]["entity"])
    if field == "node_uuid" and not entities:
        return None
    view = {k: copy.deepcopy(v) for k, v in record.items()
            if k not in {"events", "entities", "neighbors", "page", "coverage", "raw_refs", "observation", "previously_displayed"}}
    selected = {"entities": copy.deepcopy(entities)}
    if events:
        selected["events"] = copy.deepcopy(events)
    if neighbors:
        selected["neighbors"] = copy.deepcopy(neighbors)
    view.update(node_uuids=sorted(nodes), edge_ids=[e["event_id"] for e in events])
    if record["kind"] == "evidence":
        view["observation"] = selected
    else:
        view.update(selected, observation=record["observation"])
    return view


def case_view(case):
    """案件目录只提供保留材料的计数与回读入口，不携带工作集正文。"""
    result = {key: copy.deepcopy(value) for key, value in case.items() if key != "retained_materials"}
    materials = case.get("retained_materials", {})
    if materials:
        result["retained_materials"] = {
            "record_count": len(materials),
            "member_count": sum(len(pages) for pages in materials.values()),
            "read": {"tool_name": "read_memory", "arguments": {"operation": "materials", "case_id": case["case_id"]}},
        }
    return result


def model_view(value):
    """只投影模型所需语义字段；原记录与执行审计不改写。"""
    if isinstance(value, list):
        return [model_view(item) for item in value]
    if not isinstance(value, dict):
        return value
    hidden = {
        "dataset",
        "campaign_id",
        "partition",
        "supported_partitions",
        "run_id",
        "affected_host",
        "content_hash",
        "raw_refs",
        "source_row_key",
        "query_id",
        "artifact_hash",
        "query_hash",
        "produced_by_call_id",
        "state_version_before",
        "state_version_after",
        "requested_action",
    }
    result = {key: model_view(item) for key, item in value.items() if key not in hidden and item is not None}
    # 只转换有时间语义的字段；持久原文和Validator内部仍用整数纳秒。
    time_fields = {
        "event_ns",
        "event_time",
        "event_time_min",
        "event_time_max",
        "visible_until_exclusive",
        "window_start",
        "window_end",
        "event_time_start",
        "opened_at",
        "last_review",
        "updated_at",
        "emitted_at",
        "first_seen",
        "last_seen",
        "start_ns",
        "end_ns",
        "history_start_ns",
        "review_at",
        "activated_at",
        "ended_at",
        "created_at",
        "resolved_at",
        "required_until",
    }
    for key in time_fields & result.keys():
        if type(result[key]) is int:
            result[key] = utc_time(result[key])
    # 已补全的历史动作使用 time_range.start/end；不能把分页 start/end 当作时间。
    if isinstance(result.get("time_range"), dict):
        for key in ("start", "end"):
            if type(result["time_range"].get(key)) is int:
                result["time_range"][key] = utc_time(result["time_range"][key])
    for old, new in {"event_ns": "event_time", "history_start_ns": "history_start", "start_ns": "start", "end_ns": "end"}.items():
        if old in result:
            result[new] = result.pop(old)
    if "event_fields" in result:
        result["event_fields"] = {
            ({"edge_id": "event_id", "event_ns": "event_time"}).get(k, k): v for k, v in result["event_fields"].items()
        }
    if "event_fields" in result and "event_time" in result["event_fields"]:
        result["event_fields"]["event_time"] = "UTC event time, up to nine fractional digits"
    if result.get("entities"):
        result.pop("node_uuids", None)
    if result.get("events"):
        result.pop("edge_ids", None)
    if result.get("kind") == "anomaly":
        if result.get("template_id") == result.get("detector_id"):
            result.pop("template_id", None)
        target = result.get("score_target")
        if isinstance(target, dict) and result.get("entities") and target.get("granularity") == result.get("granularity"):
            entity_ids = {row.get("node_uuid") for row in result["entities"] if isinstance(row, dict)}
            if isinstance(target.get("members"), list) and set(target["members"]) == entity_ids:
                result.pop("score_target", None)
    # read_detail 的证据包装层与 observation 重复保存同一成员目录。
    # 模型已收到完整实体/事件行时，不再重复列出完全相同的成员 ID；
    # 原始卡、分页、引用资格和持久化记录保持不变。
    observation = value.get("observation")
    if isinstance(observation, dict):
        for ids, rows, identifier in (("node_uuids", "entities", "node_uuid"), ("edge_ids", "events", "event_id")):
            members = value.get(ids)
            details = observation.get(rows)
            if (
                isinstance(members, list)
                and members == observation.get(ids)
                and isinstance(details, list)
                and set(members) == {row.get(identifier) for row in details if isinstance(row, dict)}
            ):
                result.pop(ids, None)
    if "page" in result:
        result["page"] = {k: v for k, v in result["page"].items() if k not in {"offset", "limit", "next_offset", "truncated"}}
        result["page"]["has_more"] = bool(value["page"].get("next_page_token") or value["page"].get("next_offset") is not None)
        if value["page"].get("truncated") and not result["page"]["has_more"]:
            result["page"]["incomplete"] = True
    return result
