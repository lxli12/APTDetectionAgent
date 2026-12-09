"""保留 ProvSeek 的 smolagents 调查、跟进和安全复核，输出统一 UUID 告警。

方法来源：Kunal Mukherjee、Murat Kantarcioglu，provseek-anonymous-DDDD。
角色提示和跟进条件来自该发布代码；数据、模型与输出适配见 docs/comparisons.md。
"""

import json
import re

from smolagents import CodeAgent, Tool, ToolCallingAgent

from apt_detection_agent.baselines.model import smolagents_model

REPORT_CONTRACT = """Return a JSON object with keys report (string) and alerts (array).
Each alert has alert_id (stable string), predicted_malicious_nodes (array of exact node: UUIDs),
evidence_edges (array of exact edge: IDs), and conclusion (string).
Return the COMPLETE currently supported active alert set, retaining prior alerts unless evidence refutes them.
Only explicit malicious judgments are predictions; queried nodes and contextual neighbors are not predictions.
Use only IDs observed in tool evidence or prior active alerts. Do not invent IDs or use campaign labels.
Use [] when no attack is supported. Keep inconclusive hypotheses in report, not alerts.
"""
# smolagents 1.6.0 代码沙箱的 final_answer 形参名为 value，与工具 schema 的 answer 不一致。
CODE_AGENT_CONVENTION = (
    "When the final result is ready, call final_answer(value) with one positional argument; "
    "the sandbox parameter is named value, so do not use keyword arguments such as answer=."
)
PATH_PATTERN = re.compile(r"(?P<path>(?:/|[A-Za-z]:\\\\)[^\s,'\"]+)")
IP_PATTERN = re.compile(r"\b(?P<ip>(?:\d{1,3}\.){3}\d{1,3})(?::(?P<port>\d{1,5}))?\b")
PROCESS_PATTERN = re.compile(r"\bProcesses?\s*:\s*\[(?P<plist>[^\]]+)\]", re.IGNORECASE)


class ProvSeekTool(Tool):
    """将作者字符串工具协议接到已发布事件和角色子 Agent。"""

    skip_forward_signature_validation = True

    def __init__(self, name, description, function, record):
        """绑定单职责工具，调用记录只保存实际输入和返回。"""
        super().__init__()
        self.name, self.description = name, description
        self.inputs = {"command": {"type": "string", "description": "Tool command in the documented format."}}
        self.output_type = "string"
        self.function, self.record = function, record

    def forward(self, command):
        """执行一次工具并返回原文，失败交由作者框架处理。"""
        try:
            result = self.function(command)
        except Exception as error:
            self.record(self.name, command, str(error), failed=True)
            raise
        text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        self.record(self.name, command, text)
        return text


class ProvSeek:
    """使用作者框架执行每个发布窗口的取证，不调用项目调查循环。"""

    def __init__(self, policy, builder, evidence, retriever, options, model_record, tool_record, step_record):
        """所有角色复用用户所选模型，CTI 禁用时不创建检索工具。"""
        self.model = smolagents_model(policy, builder, model_record)
        self.evidence, self.retriever, self.options = evidence, retriever, options
        self.tool_record = tool_record
        self.step_record = step_record
        self.primary = self.reasoner = self.investigator = self.safety = None
        self.start_ns = None

    def investigate(self, window, previous):
        """重置窗口内角色历史，以上一窗结构化结论继续调查并保留历史证据查询。"""
        self.start_ns = window["window_start"]
        steps = self.options["max_steps"]
        self.reasoner = self._agent(CodeAgent, [], steps)
        self.investigator = self._agent(CodeAgent, [], steps)
        self.safety = self._agent(CodeAgent, [], steps)
        self.primary = self._agent(ToolCallingAgent, self._tools(True), steps)
        task = (
            "You are a Digital Forensics and Incident Response investigator. Determine whether the currently released "
            "system evidence supports an attack. Query process/file/IP artifacts; do not assume an attack or a known campaign. "
            "Use check_artifacts_in_postgres with an empty artifact_label to discover current-window candidates without known IoCs. "
            "If evidence is incomplete, use auto_followup_investigation before your final answer. "
            "Use safety_check and create_attack_summary, then return the summary JSON unchanged.\n" + REPORT_CONTRACT
            + "\nWindow: " + json.dumps(window) + "\nPrior active findings: " + json.dumps(previous, ensure_ascii=False)
        )
        result = self.primary.run(task, reset=True)
        if isinstance(result, dict):
            return result
        text = str(result)
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
        try:
            value = json.loads(text, strict=False)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"ProvSeek final answer is not valid JSON: line {exc.lineno} column {exc.colno} ({exc.msg})"
            ) from exc
        if not isinstance(value, dict):
            raise ValueError("ProvSeek final answer must be a JSON object")
        return value

    def _agent(self, kind, tools, steps):
        """为作者原生循环注册实际执行回调，计入内置 final_answer 和代码动作。"""
        options = {"additional_authorized_imports": ["json"]} if kind is CodeAgent else {}
        return kind(tools=tools, model=self.model, add_base_tools=False, max_steps=steps, step_callbacks=[self.step_record], **options)

    def _tools(self, followup):
        """保留作者检索、证据关联、总结和安全职责，避免跟进 Agent 递归调用自身。"""
        values = [
            ("check_artifacts_in_postgres", "Type-aware artifact lookup. JSON command: artifact_type (process/file/ip), artifact_label (empty to discover current window), after (edge cursor, default empty). Known artifacts search all published windows.", self._lookup),
            ("get_events_for_node", "Resolve published provenance around an exact node UUID. JSON command: node_id and optional after.", self._related),
            ("get_source_labels_from_edge_ids", "Resolve source and destination labels, operation and UUIDs for one exact edge ID. Command is the edge ID.", self.evidence.event),
            ("create_attack_summary", "Synthesize a grounded assessment and COMPLETE active alert JSON. Command is all evidence and prior findings.", self._summary),
            ("safety_check", "Audit assessment for unsupported evidence, overconfidence and missing event IDs. Command is the draft assessment.", self._safety),
        ]
        if self.retriever is not None and followup:
            values.append(("rag_with_reasoner", "Retrieve allowed threat reports and extract precise process/file/IP artifacts. Command is the intelligence question.", self._rag))
        if followup:
            values.append(("auto_followup_investigation", "Follow a draft with incomplete evidence using targeted provenance tools. Command is the draft and its missing evidence.", self._followup))
        return [ProvSeekTool(name, description, function, self.tool_record) for name, description, function in values]

    def _lookup(self, command):
        """空属性用于无已知 IoC 的当前窗发现，已知属性可查全部已发布历史。"""
        values = json.loads(command)
        label = values["artifact_label"]
        return self.evidence.lookup(values["artifact_type"], label, values.get("after", ""), self.start_ns if not label else None)

    def _related(self, command):
        """从已有 UUID 扩展已发布事件。"""
        values = json.loads(command)
        return self.evidence.related(values["node_id"], values.get("after", ""))

    def _summary(self, context):
        """用作者 Investigation 角色整理证据，只改变最终机器可读格式。"""
        prompt = "You are a cyber security and system security expert with experience in data forensic. Include exact node/event IDs as evidence. " + REPORT_CONTRACT + "\n" + CODE_AGENT_CONVENTION + "\nContext:\n" + context
        return response_text(self.investigator.run(prompt, reset=False))

    def _safety(self, context):
        """保留作者安全复核角色；它是 LLM 证据复核，不新增逐记录程序检查。"""
        return response_text(self.safety.run(
            'You are a safety auditor for incident-response reports. Flag unsupported conclusions, speculative attributions, missing caveats and absent event IDs. Return JSON: {"status":"safe|flagged","concerns":[],"suggested_rewrite":""}.\n'
            + CODE_AGENT_CONVENTION + "\nText:\n" + context,
            reset=False,
        ))

    def _rag(self, query):
        """检索作者 CTI 后执行角色化提取，不包含原始测试攻击 few-shot。"""
        retrieved = self.retriever.search(query)
        self.tool_record("cti_embedding", query, json.dumps(retrieved["embedding_usage"]))
        return response_text(self.reasoner.run(
            "You are a cyber security and system security expert. Extract precise artifacts from the supplied reports. "
            "Return Summary, OS, Processes, Files, IP Address. If insufficient, suggest a better query.\n"
            + CODE_AGENT_CONVENTION + "\n"
            + json.dumps({"question": query, "context": retrieved["documents"]}, ensure_ascii=False), reset=False,
        ))

    def _followup(self, draft):
        """保留作者新建更大步数 Agent 的跟进与安全复核，不引入项目案件机制。"""
        artifacts = extract_artifacts(draft)
        if not any(artifacts.values()):
            return "Follow-up triggered, but no files/processes/IPs were extracted from the draft."
        plan = []
        for kind, labels in artifacts.items():
            for label in labels:
                command = json.dumps({"artifact_type": kind, "artifact_label": label})
                plan.append("- check_artifacts_in_postgres with command " + command)
        plan.append("- Resolve collected edge IDs, then use safety_check and create_attack_summary.")
        followup = self._agent(ToolCallingAgent, self._tools(False), self.options["followup_steps"])
        answer = response_text(followup.run(
            "You are a DFIR follow-up investigator. Execute this targeted plan, avoid redundant queries, and include all collected evidence.\n"
            + "\n".join(plan) + "\nDraft:\n" + draft,
            reset=True,
        ))
        audit = self._safety(answer)
        try:
            decision = json.loads(audit)
        except json.JSONDecodeError:
            return answer + "\nSafety audit returned non-JSON:\n" + audit
        if decision.get("status", "").lower() == "flagged":
            return decision.get("suggested_rewrite") or answer + "\nSafety concerns: " + "; ".join(decision.get("concerns", []))
        return answer


def extract_artifacts(text):
    """沿用作者正则草稿提取及 Firefox 排除规则，生成确定性的跟进查询计划。"""
    files = {match.group("path").rstrip(".,)") for match in PATH_PATTERN.finditer(text)}
    ips = {match.group("ip") + (":" + match.group("port") if match.group("port") else "") for match in IP_PATTERN.finditer(text)}
    processes = set()
    match = PROCESS_PATTERN.search(text)
    if match:
        for token in match.group("plist").split(","):
            token = token.strip().strip("'\"")
            if token and token.lower() != "firefox":
                processes.add(token)
    return {"process": sorted(processes), "file": sorted(files), "ip": sorted(ips)}


def response_text(value):
    """保留作者框架返回的文本或结构化最终答案，不用 Python repr 代替 JSON。"""
    return json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
