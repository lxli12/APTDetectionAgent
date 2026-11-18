"""上下文视图：组合检索记录、保护必要依据并控制输入预算。"""

# 模块关系：观察与持久记忆 → 案件／任务选择 → 最新完整工具页与连续历史 → 去重与消息序列化 → token 预算校验；超限交回 Agent 压缩，原证据不覆盖。

from __future__ import annotations

from collections.abc import Mapping
import copy
from datetime import datetime, timezone
import json
import os
import urllib.request


from apt_agent.interfaces import Formatter
from apt_agent.memory.retrieval import Scheduler
from env.schemas import model_schema
from env.tools.registry import model_tools
from env.event_store import hydrate
from storage import agent_defaults, canonical, digest, resource_root


# 输入：value：待转换、校验或计算的输入值。
# 返回：模型展示用的递归副本；保留语义字段，将纳秒时间转为 UTC 文本，隐藏内部哈希和审计字段。
def model_view(value):
    """只投影模型所需语义字段；原记录与执行审计不改写。"""
    if isinstance(value, list):
        return [model_view(item) for item in value]
    if not isinstance(value, dict):
        return value
    hidden = {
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
    names = {
        "evidence_id": "record_id",
        "anomaly_id": "record_id",
        "payload": "data",
        "cards": "records",
        "anomalies": "records",
        "evidence": "records",
    }
    result = {
        names.get(key, key): model_view(item)
        for key, item in value.items()
        if key not in hidden and item is not None
    }
    if "edges" in value and "node_uuids" in value:
        result["events"] = result.pop("edges")
    if "nodes" in value and "node_uuids" in value:
        result["entities"] = result.pop("nodes")
    if "edge_id" in value and "event_ns" in value:
        result["event_id"] = result.pop("edge_id")
    # 只转换有时间语义的字段；持久原文和Validator内部仍用整数纳秒。
    time_fields = {
        "event_ns",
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
    }
    for key in time_fields & result.keys():
        if type(result[key]) is int:
            seconds, nanos = divmod(result[key], 10**9)
            result[key] = (
                datetime.fromtimestamp(seconds, timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%S"
                )
                + (f".{nanos:09d}" if nanos else "")
                + "Z"
            )
    for old, new in {
        "event_ns": "event_time",
        "history_start_ns": "history_start",
        "start_ns": "start",
        "end_ns": "end",
    }.items():
        if old in result:
            result[new] = result.pop(old)
    if "event_fields" in result:
        result["event_fields"] = {
            ({"edge_id": "event_id", "event_ns": "event_time"}).get(k, k): v
            for k, v in result["event_fields"].items()
        }
    if "event_fields" in result and "event_time" in result["event_fields"]:
        result["event_fields"][
            "event_time"
        ] = "UTC event time, up to nine fractional digits"
    if isinstance(result.get("records"), dict):
        result["records"] = list(result["records"].values())
    if result.get("entities"):
        result.pop("node_uuids", None)
    if result.get("events"):
        result.pop("edge_ids", None)
    # read_records 的证据包装层与 observation 重复保存同一成员目录。
    # 模型已收到完整实体/事件行时，不再重复列出完全相同的成员 ID；
    # 原始卡、分页、引用资格和持久化记录保持不变。
    observation = value.get("observation")
    if isinstance(observation, dict):
        for ids, rows, identifier in (
            ("node_uuids", "nodes", "node_uuid"),
            ("edge_ids", "edges", "edge_id"),
        ):
            members = value.get(ids)
            details = observation.get(rows)
            if (
                isinstance(members, list)
                and members == observation.get(ids)
                and isinstance(details, list)
                and set(members)
                == {row.get(identifier) for row in details if isinstance(row, dict)}
            ):
                result.pop(ids, None)
    if "evidence_id" in value:
        result["kind"] = "evidence"
    elif "anomaly_id" in value:
        result["kind"] = "anomaly"
        result.pop("template_id", None)
        if not result.get("events"):
            result.pop("edge_ids", None)
    if "page" in result:
        result["page"] = {
            k: v
            for k, v in result["page"].items()
            if k not in {"offset", "limit", "next_offset", "truncated"}
        }
        result["page"]["has_more"] = bool(
            value["page"].get("next_page_token")
            or value["page"].get("next_offset") is not None
        )
        if value["page"].get("truncated") and not result["page"]["has_more"]:
            result["page"]["incomplete"] = True
    return result


# 类型职责：只负责模型展示投影与去重；原始反馈及持久数据不改写。
class JSONFormatter:

    # 用途：把上下文和工具合同格式化成模型消息，保持系统指令与用户数据分离。
    # 输入：context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
    #       tools：本轮实际允许使用的模型工具合同列表。
    #       system：系统提示词文本。
    # 返回：system 指令和 user 数据两条消息；user 中包含去重后的 context 与同轮 tools。
    def format(self, context, tools, system):
        return [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": canonical(
                    {
                        "context": share_entity_attributes(
                            deduplicate_records(model_view(reuse_memory_hits(context)))
                        ),
                        "tools": tools,
                    }
                ),
            },
        ]


# 输入：context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
# 返回：上下文深拷贝；相同 ID 且相同内容哈希的检索片段改用 content_ref。
def reuse_memory_hits(context):
    """只复用同版本的完整记忆；旧查询快照不能伪装成当前版本。"""
    body = copy.deepcopy(context)
    known = {}
    investigation = body.get("L1", {})
    for field in ("notes", "current_task"):
        values = investigation.get(field) or []
        for i, item in enumerate(values if isinstance(values, list) else [values]):
            identity = item.get("note_id", item.get("task_id"))
            if identity:
                known[(identity, digest(item))] = (
                    "/context/L1/"
                    + field
                    + ("/" + str(i) if isinstance(values, list) else "")
                )

    # 用途：递归处理当前嵌套列表／字典，按外层函数的规则收集或投影字段。
    # 输入：value：待转换、校验或计算的输入值。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def visit(value):
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            key = (value.get("record_id"), value.get("content_hash"))
            if "snippet" in value and key in known:
                value.pop("snippet")
                value["content_ref"] = known[key]
            for item in value.values():
                visit(item)

    visit(body)
    return body


# 输入：view：已投影的数据视图，不能从中推断未展示成员。
#       root：所属组件的根目录或产物存储对象；默认 '/context'。
# 返回：递归投影视图；完全相同的记录正文只出现一次，重复位置保留身份和 JSON Pointer。
def deduplicate_records(view, root="/context"):
    """相同正文只展示一次，重复位置用 JSON Pointer 定位原对象。"""
    seen = {}

    # 用途：递归处理当前嵌套列表／字典，按外层函数的规则收集或投影字段。
    # 输入：value：待转换、校验或计算的输入值。
    #       path：待读取、写入或核验的路径。
    # 返回：按推导式筛选／映射后的列表；或 value；或 字典（content_ref）；或 其他分支见函数内 return。
    def project(value, path):
        if isinstance(value, list):
            return [project(item, path + "/" + str(i)) for i, item in enumerate(value)]
        if not isinstance(value, dict):
            return value
        identity = next(
            (
                key
                for key in (
                    "record_id",
                    "note_id",
                    "task_id",
                    "alert_id",
                    "event_id",
                    "node_uuid",
                )
                if isinstance(value.get(key), str)
            ),
            None,
        )
        if identity and len(value) > 1:
            signature = canonical(
                {
                    k: v
                    for k, v in value.items()
                    if not (k == "kind" and identity in {"task_id", "alert_id"})
                }
            )
            if signature in seen:
                return {identity: value[identity], "content_ref": seen[signature]}
            seen[signature] = path
        return {
            key: project(item, path + "/" + key.replace("~", "~0").replace("/", "~1"))
            for key, item in value.items()
        }

    return project(view, root)


# 输入：view：已投影的数据视图，不能从中推断未展示成员。
# 返回：较短的共享属性视图；若不能减少序列化长度则原样返回输入视图。
def share_entity_attributes(view):
    """模型页内共享完全相同的实体属性；身份、完整属性和原始页均保留。"""
    if not isinstance(view, dict) or "shared_entity_attributes" in view:
        return view
    projected = copy.deepcopy(view)
    groups = {}

    # 用途：递归处理当前嵌套列表／字典，按外层函数的规则收集或投影字段。
    # 输入：value：待转换、校验或计算的输入值。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def visit(value):
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            if (
                isinstance(value.get("node_uuid"), str)
                and isinstance(value.get("node_type"), str)
                and isinstance(value.get("attributes"), dict)
                and "attributes_ref" not in value
            ):
                groups.setdefault(canonical(value["attributes"]), []).append(value)
            for item in value.values():
                visit(item)

    visit(projected)
    shared = {}
    for entities in groups.values():
        if len(entities) < 2:
            continue
        key = f"EA-{len(shared) + 1}"
        shared[key] = entities[0]["attributes"]
        for entity in entities:
            entity.pop("attributes")
            entity["attributes_ref"] = key
    if not shared:
        return view
    projected["shared_entity_attributes"] = shared
    projected["entity_attribute_reference_rule"] = (
        "An entity's attributes_ref names its complete attributes dictionary in "
        "shared_entity_attributes. Entity UUIDs, types and record membership are unchanged."
    )
    return projected if len(canonical(projected)) < len(canonical(view)) else view


# 输入：name：当前对象、资源或字段的名称。
# 返回：去掉末尾换行的版本控制提示词文本。
def load_prompt(name):
    """从版本控制的文本模板读取提示词，安装后也不依赖当前目录。"""
    return (resource_root() / "prompts" / f"{name}.txt").read_text().rstrip("\n")


# 类型职责：必需上下文超过预算；与实现错误分开处理。
class ContextBudgetExceeded(ValueError):
    """必需上下文超过预算；与实现错误分开处理。"""


# 输入：value：待转换、校验或计算的输入值。
# 返回：不含展示 title 的 schema 副本；字段类型、说明和校验约束保留。
def compact_schema(value):
    """去掉 schema 自动生成的展示标题；保留类型、说明和所有校验约束。"""
    if isinstance(value, dict):
        return {
            k: (
                {name: compact_schema(schema) for name, schema in v.items()}
                if k in ("properties", "$defs")
                else compact_schema(v)
            )
            for k, v in value.items()
            if k != "title"
        }
    if isinstance(value, list):
        return [compact_schema(v) for v in value]
    return value


# 类型职责：组装实际模型上下文并检查输入预算，维护压缩依赖和已展示成员覆盖。
class ContextBuilder:
    # 用途：初始化 ContextBuilder 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：token_budget：max_input_tokens 对应的本次模型输入 token 上限；默认 None。
    #       token_counter：计算文本或完整聊天消息 token 数的回调；默认 None。
    #       message_counter：计算文本或完整聊天消息 token 数的回调；默认 None。
    #       model_context：实际模型容量、计数方式与生成预算元数据；默认 None。
    #       scheduler：实际选择焦点案件／任务的调度器；默认 None。
    #       formatter：将上下文与工具合同转换为模型消息的实现；默认 None。
    #       disable_memory：关闭跨窗调查记忆的上下文使用与记忆工具入口；默认 False。
    #       disable_detector：关闭检测器工具及其上下文目录；默认 False。
    #       disable_history：不把连续动作历史和历史摘要放入模型上下文；默认 False。
    #       disable_compaction：禁止调用模型压缩历史，超预算时明确停止；默认 False。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(
        self,
        token_budget=None,
        token_counter=None,
        message_counter=None,
        model_context=None,
        scheduler=None,
        formatter: Formatter | None = None,
        disable_memory=False,
        disable_detector=False,
        disable_history=False,
        disable_compaction=False,
    ):
        self.disable_memory = disable_memory
        self.disable_detector = disable_detector
        self.disable_history = disable_history
        self.disable_compaction = disable_compaction
        self.compaction_max_output_tokens = (model_context or {}).get(
            "compaction_max_output_tokens",
            agent_defaults()["context"]["compaction_max_output_tokens"],
        )
        if token_budget is None:
            limits = agent_defaults()["context"]
            token_budget = (
                limits["context_window_tokens"]
                - limits["max_output_tokens"]
                - limits["safety_margin_tokens"]
            )
        self.compaction_token_budget = (model_context or {}).get(
            "compaction_input_tokens", token_budget
        )
        self.scheduler = scheduler or Scheduler()
        self.formatter = formatter or JSONFormatter()
        if type(token_budget) is not int or token_budget <= 0:
            raise ValueError("context token budget must be a positive integer")
        self.token_budget = token_budget
        self.model_context = model_context or {
            "count_method": "utf8_bytes_fixture_only"
        }
        self.message_counter = message_counter
        self.count = token_counter or (lambda text: len(text.encode("utf-8")))

    # 用途：按实际可用工具、焦点案件、完整最新页和连续历史组装本轮输入，并在调用模型前检查预算。
    # 输入：observation：环境当前公开观察，包含窗口、最新反馈及可用能力。
    #       memory：调查记忆控制器或其受限视图。
    #       registry：当前工具或检测器注册表。
    # 返回：上下文字典：messages 供模型，decision_schema／引用集合供校验；超预算或摘要失效抛 ContextBudgetExceeded。
    # 状态：更新实例字段 retained_context, retained_memory, summary_stale。
    def build(self, observation, memory, registry):
        # 1. 先选择消融视图与实际工具集合；不能只在提示词中隐藏工具。
        persisted_memory = memory
        if self.disable_memory:
            start = (observation.get("window") or {}).get(
                "window_start", observation["visible_until_exclusive"]
            )
            memory = memory.context_view(start)
        registry = registry.filtered(observation.get("available_tools", registry.specs))
        now = observation["visible_until_exclusive"]
        focus = self.scheduler.select(memory, now)
        all_tools = model_tools(registry)
        control = observation.get("loop_control", {})
        tools = model_tools(registry, bool(control.get("submission_required")))
        window = observation.get("window") or {}
        needs_detector = (
            bool(control)
            and bool(observation.get("catalog"))
            and not self.disable_detector
            and not control.get("submission_required")
            and not any(
                q.get("tool") == "query_detector"
                and q.get("status") == "ok"
                and q.get("visible_until_exclusive") == now
                and not (q.get("resolved_action") or {})
                .get("arguments", q.get("arguments", {}))
                .get("page_token")
                and (q.get("resolved_action") or {})
                .get("arguments", q.get("arguments", {}))
                .get("time_range")
                == {
                    "start": window.get("window_start"),
                    "end": window.get("window_end"),
                }
                for q in memory.queries
            )
        )
        if needs_detector:
            tools = [t for t in tools if t["name"] == "query_detector"]
        registry.model_tools = tools
        # 2. 选择焦点案件与当前问题，接入最新工具返回的完整页。
        case = memory.cases.get(focus)
        cards = {}
        for field in ("cards", "evidence", "anomalies"):
            for card in (
                (observation.get("last_result") or {}).get("payload", {}).get(field, [])
            ):
                key = card.get("evidence_id", card.get("anomaly_id"))
                if key:
                    cards[key] = copy.deepcopy(card)
        from apt_agent.memory.retrieval import current_task

        task = current_task(memory, focus, now) if focus else None
        notes = [
            copy.deepcopy(n) for n in memory.notes.values() if n["case_id"] == focus
        ]
        if task and task.get("hypothesis_ids"):
            wanted = set(task["hypothesis_ids"])
            notes = [
                n
                for n in notes
                if n["kind"] == "finding"
                or n["note_id"] in wanted
                or n["note_id"] == task.get("completion_note_id")
            ]
        observation_view = {
            k: copy.deepcopy(observation[k])
            for k in (
                "window",
                "visible_until_exclusive",
                "done",
                "last_result",
                "loop_control",
            )
            if k in observation
        }
        last = observation_view.get("last_result")
        if last:
            for key in (
                "artifact_refs",
                "state_version_before",
                "state_version_after",
                "usage",
                "evidence_card_ids",
                "anomaly_card_ids",
            ):
                last.pop(key, None)
            if cards:
                last["payload"] = {
                    k: v
                    for k, v in last.get("payload", {}).items()
                    if k not in {"cards", "anomalies", "evidence"}
                }
        if needs_detector:
            observation_view["loop_control"]["current_detector_query_required"] = True
        # 3. L0 放公开数据／检测能力，L1 放本轮调查状态与结果，内部校验信息在返回对象外层。
        body = {
            "L0": {
                "time_standard": "UTC; ranges are [start,end), end excluded",
                "history_start_ns": observation.get("history_start_ns"),
                "schema": observation.get("schema", {}),
                "detector_catalog": (
                    [] if self.disable_detector else observation.get("catalog", [])
                ),
                "detector_processing": (
                    {}
                    if self.disable_detector
                    else observation.get("detector_processing", {})
                ),
            },
            "L1": {
                "observation": observation_view,
                "focus_case": (
                    {
                        k: copy.deepcopy(case[k])
                        for k in (
                            "case_id",
                            "question",
                            "status",
                            "event_time_start",
                            "source_refs",
                            "seed_entities",
                            "links",
                        )
                        if k in case
                    }
                    if case
                    else None
                ),
                "notes": notes,
                "current_task": copy.deepcopy(task),
                "cards": cards,
            },
        }
        # 只使用本窗实际返回且已展示的成员；不把原始子图未读成员泄露给模型。
        navigation, queries = {}, []
        for query in memory.queries:
            if (
                query.get("visible_until_exclusive") != now
                or query.get("tool") != "query_detector"
            ):
                continue
            action = query.get("resolved_action") or {}
            args = action.get("arguments", query.get("arguments", {}))
            refs = [
                key
                for key in query.get("card_refs", [])
                if key in persisted_memory.presented_records or key in cards
            ]
            queries.append(
                {
                    "decision_id": query.get("decision_id"),
                    "detector_id": args.get("detector_id"),
                    "time_range": args.get("time_range"),
                    "status": query.get("status"),
                    "record_ids": refs,
                    "page": query.get("page"),
                    "error": query.get("error"),
                }
            )
            for key in refs:
                shown = cards.get(key, persisted_memory.presented_members.get(key, {}))
                for member in set(shown.get("node_uuids", [])) | set(
                    shown.get("edge_ids", [])
                ):
                    navigation.setdefault(member, []).append(key)
        # 当前最新页尚未写入 presented_members，也参与精确重叠导航。
        for key, card in cards.items():
            for member in set(card.get("node_uuids", [])) | set(
                card.get("edge_ids", [])
            ):
                navigation.setdefault(member, []).append(key)
        shared = [
            {"shared_ref": key, "record_ids": sorted(set(refs))}
            for key, refs in navigation.items()
            if len(set(refs)) > 1
        ]
        if shared:
            body["L1"]["related_leads"] = shared
        if queries and not self.disable_detector:
            body["L1"]["detector_queries"] = queries
        alerts = [
            a
            for a in memory.alerts.values()
            if a["case_id"] == focus and a["status"] == "active"
        ]
        if alerts:
            body["L1"]["alerts"] = [
                {k: a[k] for k in ("alert_id", "summary", "nodes") if k in a}
                for a in alerts
            ]
        # 旧结果不再伪装成新卡；按真实动作顺序恢复历史，并复用原工具产物。
        # 4. 已覆盖前缀用带来源哈希的摘要，未覆盖动作按真实顺序保留；最新结果不再重复复制。
        summary = None if self.disable_history else memory.summaries.get("history")
        covered = summary["count"] if summary else 0
        if summary and digest(memory.queries[:covered]) != summary["source_hash"]:
            raise ValueError("history summary source mismatch")
        history = []
        for index, query in enumerate(
            [] if self.disable_history else memory.queries[covered:], covered
        ):
            item = {
                k: copy.deepcopy(query.get(k))
                for k in (
                    "decision_id",
                    "case_id",
                    "tool",
                    "arguments",
                    "status",
                    "error",
                    "feedback",
                    "card_refs",
                    "page",
                    "visible_until_exclusive",
                    "memory_changes",
                )
                if query.get(k) is not None
            }
            item["decision_summary"] = (query.get("requested_decision") or {}).get(
                "decision_summary"
            )
            if query.get("result_ref") and index < len(memory.queries) - 1:
                result = hydrate(self.artifact_root, {"$artifact": query["result_ref"]})
                item["result"] = result["payload"]
            else:
                item["result_location"] = (
                    "latest observation"
                    if index == len(memory.queries) - 1
                    else "saved record IDs"
                )
            history.append(item)
        body["L1"]["history"] = history
        if summary and summary["text"]:
            body["L1"]["history_summary"] = {
                k: summary[k] for k in ("text", "first_decision_id", "last_decision_id")
            }
        body["L1"]["open_questions"] = [
            {
                k: copy.deepcopy(t[k])
                for k in (
                    "task_id",
                    "case_id",
                    "question",
                    "state",
                    "wake",
                )
                if k in t
            }
            for t in memory.tasks.values()
            if t["state"] not in {"done", "cancelled"}
            and (not task or t["task_id"] != task["task_id"])
        ]
        body["L1"]["cases"] = [
            {
                k: copy.deepcopy(c[k])
                for k in ("case_id", "question", "status", "priority")
            }
            for c in memory.cases.values()
            if not c["status"].startswith("closed_") and c["case_id"] != focus
        ]
        members = {n for c in cards.values() for n in c.get("node_uuids", [])}
        related = [
            {
                "case_id": c["case_id"],
                "question": c["question"],
                "shared_entities": sorted(members & set(c["seed_entities"])),
            }
            for c in memory.cases.values()
            if c["case_id"] != focus and members & set(c["seed_entities"])
        ]
        if related:
            body["L1"]["related_cases"] = related
        if control.get("submission_required"):
            involved = {
                q.get("case_id")
                for q in memory.queries
                if q["visible_until_exclusive"] == now
            }
            body["L1"]["notes"] = [
                copy.deepcopy(n)
                for n in memory.notes.values()
                if n["case_id"] in involved or n["case_id"] == focus
            ]
            body["L1"]["alerts"] = [
                copy.deepcopy(a)
                for a in memory.alerts.values()
                if a["status"] == "active"
                and (a["case_id"] in involved or a["case_id"] == focus)
            ]
        # 相同记录正文只展示一次；顺序、状态和引用保留。
        shown = {digest(card) for card in cards.values()}
        for item in reversed(history):
            result = item.get("result", {})
            for field in ("cards", "evidence", "anomalies"):
                if field in result:
                    unique = []
                    for card in result[field]:
                        key = digest(card)
                        if key not in shown:
                            unique.append(card)
                            shown.add(key)
                    result[field] = unique
        system = (
            load_prompt("agent")
            + "\nDecision schema: "
            + canonical(compact_schema(model_schema(tools, prompt_view=True)))
        )

        # 用途：用当前 body、工具目录和系统指令生成候选消息。
        # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
        # 返回：system／user 消息列表；不调用模型。
        def messages():
            return self.formatter.format(body, tools, system)

        # 用途：对包含系统指令、工具 schema 和完整正文的候选消息计数。
        # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
        # 返回：本次候选消息的 token 数；夹具无分词器时使用注入计数器。
        def count():
            return (
                self.message_counter(messages())
                if self.message_counter
                else self.count(canonical(messages()))
            )

        # 超预算交回 Agent 压缩连续历史；不能先静默删除证据正文。
        self.retained_context = model_view(
            copy.deepcopy(
                {
                    k: v
                    for k, v in body["L1"].items()
                    if k not in {"history", "history_summary"}
                }
            )
        )
        retained_memory = {}
        for field in (
            "focus_case",
            "notes",
            "current_task",
            "open_questions",
            "alerts",
        ):
            values = body["L1"].get(field) or []
            for value in values if isinstance(values, list) else [values]:
                key = next(
                    (
                        value[k]
                        for k in ("note_id", "task_id", "alert_id", "case_id")
                        if k in value
                    ),
                    None,
                )
                if key:
                    retained_memory[key] = digest(value)
        self.retained_memory = retained_memory
        self.summary_stale = bool(summary) and any(
            retained_memory.get(key) != version
            for key, version in summary.get("retained_memory", {}).items()
        )
        if self.summary_stale and not self.disable_compaction:
            raise ContextBudgetExceeded(
                "summary dependencies changed; rebuild from original history"
            )
        # 5. 对最终消息而非局部正文计数，已为有效输出和安全余量预留空间。
        actual = count()
        if actual > self.token_budget:
            raise ContextBudgetExceeded(
                "current investigation state and complete result page exceed input budget; reduce configured tool page size"
            )
        included = set(cards)
        for card in cards.values():
            if card:
                included.update(card.get("node_uuids", []))
                included.update(card.get("edge_ids", []))
        if focus:
            included.add(focus)
        # 展示覆盖累积保存，后续裁剪不使已读取记录失去引用资格。
        # 6. 只有能放进本轮输入的卡片才登记展示覆盖，随后生成供执行层校验的引用集合。
        persisted_memory.presented_records.update(set(cards))
        for key, card in cards.items():
            coverage = persisted_memory.presented_members.setdefault(
                key, {"node_uuids": [], "edge_ids": []}
            )
            for field in coverage:
                coverage[field] = sorted(
                    set(coverage[field]) | set(card.get(field, []))
                )
        context = {
            "available_tool_names": sorted(t["name"] for t in tools),
            "current_detector_query_required": needs_detector,
            "decision_schema": model_schema(tools),
            "memory_decision_schema": model_schema(
                [
                    t
                    for t in all_tools
                    if t["name"] in {"update_investigation", "manage_alert"}
                ]
            ),
            "memory_version": memory.version,
            "visible_until_exclusive": now,
            "focus_case_id": focus,
            "included_record_ids": sorted(included),
            "addressable_record_ids": sorted(
                memory.evidence.keys() | memory.anomalies.keys() | memory.cases.keys()
            ),
            "body": body,
            "messages": messages(),
            "serialized_token_count": actual,
            "token_budget": self.token_budget,
            "model_context": self.model_context,
            "omitted_record_counts": {"cards": 0},
        }
        context["read_record_ids"] = sorted(memory.presented_records)
        context["tool_limits"] = observation.get("tool_limits", {})
        context["resolution_state"] = {
            "cases": {
                k: {"event_time_start": c["event_time_start"]}
                for k, c in memory.cases.items()
            },
            "notes": {k: {"case_id": n["case_id"]} for k, n in memory.notes.items()},
            "tasks": {k: {"case_id": n["case_id"]} for k, n in memory.tasks.items()},
            "alerts": {k: {"case_id": n["case_id"]} for k, n in memory.alerts.items()},
            "evidence": {
                k: {
                    "event_time_min": c["event_time_min"],
                    "event_time_max": c["event_time_max"],
                }
                for k, c in memory.evidence.items()
            },
            "anomalies": {
                k: {
                    "event_time_min": c["event_time_min"],
                    "event_time_max": c["event_time_max"],
                }
                for k, c in memory.anomalies.items()
            },
        }
        context["context_hash"] = digest(context)
        context["context_id"] = "CTX-" + context["context_hash"][7:27]
        return context


# 用途：读取实际模型容量与分词器能力，结合配置计算普通调用和摘要调用的预算并装配 ContextBuilder。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       policy_config：模型供应商或本地生成配置。
#       tokenizer：实际聊天模型的分词器，供模板与 token 计数使用；默认 None。
#       model：神经网络模型或服务端模型标识；具体类型由当前适配器决定；默认 None。
#       components：注入的上下文组件与消融参数。
# 返回：(builder, output_limit)：上下文构建器及普通动作输出上限；容量无法确定时拒绝猜测。
def resolve_context(config, policy_config, tokenizer=None, model=None, **components):
    """解析模型元数据与实验覆盖值，返回 builder 和实际输出上限。

    API /models 不保证提供容量字段；缺失时要求配置 model_info，绝不猜容量。
    本地按实际 chat template 计数；API 可使用独立 tokenizer 并记录计数方式。
    """
    if config.keys() & {"context_budget", "context_limits"}:
        raise ValueError("use context.max_input_tokens, not top-level context aliases")
    options = dict(config.get("context", {}))
    defaults = agent_defaults()["context"]
    allowed = {
        "context_window_tokens",
        "compaction_max_output_tokens",
        "max_input_tokens",
        "max_output_tokens",
        "model_info",
        "tokenizer",
        "safety_margin_tokens",
        "model_info_timeout_seconds",
        "estimated_message_overhead_tokens",
        "estimated_reply_overhead_tokens",
    }
    if set(options) - allowed:
        raise ValueError("unknown context configuration fields")
    model_info_timeout = options.get(
        "model_info_timeout_seconds", defaults["model_info_timeout_seconds"]
    )
    if type(model_info_timeout) not in (
        int,
        float,
    ) or not 0 < model_info_timeout < float("inf"):
        raise ValueError("model_info_timeout_seconds must be finite and positive")
    message_overhead = options.get(
        "estimated_message_overhead_tokens",
        defaults["estimated_message_overhead_tokens"],
    )
    reply_overhead = options.get(
        "estimated_reply_overhead_tokens", defaults["estimated_reply_overhead_tokens"]
    )
    if any(type(v) is not int or v < 0 for v in (message_overhead, reply_overhead)):
        raise ValueError("estimated token overheads must be nonnegative integers")
    info = dict(options.get("model_info") or {})
    source = "config.model_info"
    if not info:
        if model is not None:
            model_config = model.config
            text_config = getattr(model_config, "text_config", model_config)
            info = {
                "context_window": getattr(text_config, "max_position_embeddings", None)
            }
            source = "model.config"
        else:
            url = policy_config["base_url"].rstrip("/") + "/models"
            request = urllib.request.Request(
                url,
                headers={
                    "Authorization": "Bearer "
                    + os.environ[policy_config["api_key_env"]]
                },
            )
            with urllib.request.urlopen(
                request, timeout=model_info_timeout
            ) as response:
                records = json.load(response)["data"]
            name = (
                policy_config.get("wire_model")
                or policy_config.get("snapshot")
                or policy_config["model"]
            )
            info = next((row for row in records if row["id"] == name), {})
            source = url
    capacity = info.get("context_window")
    output = options.get("max_output_tokens")
    if output is None:
        output = policy_config.get("max_tokens", policy_config.get("max_new_tokens"))
    if output is None:
        output = info.get("max_output_tokens")
    margin = options.get("safety_margin_tokens", defaults["safety_margin_tokens"])
    if type(capacity) is not int or capacity <= 0:
        raise ValueError(
            "model context window unavailable; configure context.model_info.context_window"
        )
    if type(output) is not int or output <= 0:
        raise ValueError(
            "model output limit unavailable; configure context.max_output_tokens"
        )
    if type(margin) is not int or margin < 0:
        raise ValueError("safety_margin_tokens must be nonnegative")
    if info.get("max_output_tokens") and output > info["max_output_tokens"]:
        raise ValueError("output override exceeds model limit")
    configured_capacity = options.get(
        "context_window_tokens", defaults["context_window_tokens"]
    )
    if type(configured_capacity) is not int or configured_capacity <= 0:
        raise ValueError("context_window_tokens must be a positive integer")
    capacity = min(capacity, configured_capacity)
    compaction_output = options.get(
        "compaction_max_output_tokens", defaults["compaction_max_output_tokens"]
    )
    if (
        type(compaction_output) is not int
        or not 0 < compaction_output < capacity - margin
    ):
        raise ValueError(
            "compaction_max_output_tokens must fit the model context with its safety margin"
        )
    available = capacity - output - margin
    input_limit = options.get("max_input_tokens")
    if input_limit is None:
        input_limit = available
    if type(input_limit) is not int or not 0 < input_limit <= available:
        raise ValueError("input + output + safety margin exceeds model context window")
    token_options = dict(options.get("tokenizer") or {})
    backend = token_options.get("backend", "huggingface")
    if set(token_options) - {"backend", "name", "revision", "chat_template_kwargs"}:
        raise ValueError("unknown tokenizer configuration fields")
    if model is not None and (
        backend != "huggingface"
        or (
            token_options.get("name")
            and token_options["name"] != getattr(tokenizer, "name_or_path", None)
        )
    ):
        raise ValueError("local context must use the actual policy/training tokenizer")
    if backend == "huggingface":
        if tokenizer is None or (model is None and token_options.get("name")):
            from transformers import AutoTokenizer

            name = token_options.get("name") or policy_config.get("model_path")
            if not name:
                raise ValueError("API context requires an explicit tokenizer.name")
            tokenizer = AutoTokenizer.from_pretrained(
                name,
                revision=token_options.get("revision"),
                trust_remote_code=False,
            )
        name = getattr(tokenizer, "name_or_path", token_options.get("name", "local"))
        kwargs = token_options.get("chat_template_kwargs", {"enable_thinking": False})
        if model is not None and (
            set(kwargs) != {"enable_thinking"}
            or type(kwargs["enable_thinking"]) is not bool
        ):
            raise ValueError("local context template requires boolean enable_thinking")
        if getattr(tokenizer, "chat_template", None):

            # 用途：使用当前分词器或已声明估算规则计算完整聊天消息的 token 数。
            # 输入：messages：完整聊天消息序列，含系统指令与用户数据。
            # 返回：len(encoded['input_ids'] if isinstance(encoded, Mapping) else
            # encoded)。
            def counter(messages):
                encoded = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    **kwargs,
                )
                # 新版分词器可能返回 BatchEncoding；计数输入 token，不能计数字段数。
                return len(
                    encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
                )

            method = "huggingface_chat_template"
        else:
            if model is not None:
                raise ValueError("local tokenizer has no chat template")

            # 用途：使用当前分词器或已声明估算规则计算完整聊天消息的 token 数。
            # 输入：messages：完整聊天消息序列，含系统指令与用户数据。
            # 返回：sum((len(tokenizer.encode(m['content'], add_special_tokens=False)) +
            # message_overhead for m in messages)) + reply_overhead。
            def counter(messages):
                return (
                    sum(
                        len(tokenizer.encode(m["content"], add_special_tokens=False))
                        + message_overhead
                        for m in messages
                    )
                    + reply_overhead
                )

            method = "huggingface_content_estimate"
    elif backend == "tiktoken":
        import tiktoken

        name = token_options.get("name")
        if not name:
            raise ValueError("tiktoken requires an explicit encoding name")
        encoder = tiktoken.get_encoding(name)

        # 用途：使用当前分词器或已声明估算规则计算完整聊天消息的 token 数。
        # 输入：messages：完整聊天消息序列，含系统指令与用户数据。
        # 返回：sum((len(encoder.encode(m['content'], disallowed_special=())) +
        # message_overhead for m in messages)) + reply_overhead。
        def counter(messages):
            return (
                sum(
                    len(encoder.encode(m["content"], disallowed_special=()))
                    + message_overhead
                    for m in messages
                )
                + reply_overhead
            )

        method = "tiktoken_content_estimate"
    else:
        raise ValueError("tokenizer backend must be huggingface or tiktoken")
    resolved = {
        "context_window": capacity,
        "compaction_max_output_tokens": compaction_output,
        "compaction_input_tokens": min(
            input_limit, capacity - compaction_output - margin
        ),
        "max_input_tokens": input_limit,
        "max_output_tokens": output,
        "safety_margin_tokens": margin,
        "metadata_source": source,
        "model_info_timeout_seconds": model_info_timeout,
        "estimated_message_overhead_tokens": message_overhead,
        "estimated_reply_overhead_tokens": reply_overhead,
        "tokenizer": name,
        "tokenizer_revision": token_options.get("revision"),
        "count_method": method,
        "chat_template_kwargs": token_options.get(
            "chat_template_kwargs",
            {"enable_thinking": False},
        ),
    }
    return (
        ContextBuilder(
            input_limit,
            message_counter=counter,
            model_context=resolved,
            **components,
        ),
        output,
    )
