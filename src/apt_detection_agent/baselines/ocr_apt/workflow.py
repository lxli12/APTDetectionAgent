"""保留 OCR-APT 的 IoC 提取、子图总结、综合报告及关键 IoC 上下文补查。

来源：CoDS-GCS/OCR-APT，d927daf；作者 Ahmed Aly、Essam Mansour、Amr Youssef；Apache-2.0。
"""

import ast
import json
import re

from apt_detection_agent.baselines.model import baseline_generate
from apt_detection_agent.models.messages import parse_json_object
from apt_detection_agent.baselines.ocr_apt.prompts import get_llm_prompts
from apt_detection_agent.baselines.retrieval import Documents

STAGES = ("Initial Compromise", "Internal Reconnaissance", "Command and Control", "Privilege Escalation", "Lateral Movement", "Maintain Persistence", "Data Exfiltration", "Covering Tracks")


class OCRInvestigator:
    """执行作者固定报告流程，不套用本项目 Agent 的调查循环。"""

    def __init__(self, policy, builder, evidence, options, callbacks):
        """复用项目模型接入和预算，保留原作者提示词。"""
        self.policy, self.builder, self.evidence = policy, builder, evidence
        self.options, self.callbacks = options, callbacks
        self.prompts = get_llm_prompts()

    def investigate(self, groups, previous):
        """从异常子图生成报告，再按 IP、进程和文件顺序补查一跳上下文。"""
        logs = Documents(self.options["retrieval"], self.builder, self.callbacks["tool"])
        self.sessions = {}
        reports = Documents(self.options["retrieval"], self.builder, self.callbacks["tool"])
        materials, generated, all_iocs = [], [], []
        for index, group in enumerate(groups):
            name = f"subgraph-{index}"
            material = self.evidence.document(group["edge_ids"])
            if not material["text"]:
                continue
            materials.append(material)
            logs.insert(name, material["text"])
            prompt = self.prompts["retrieve_ioc"].replace("{DOC_ID}", name)
            iocs = self._iocs(prompt, logs, [name], material["text"])
            all_iocs.extend(iocs)
            prompt = self.prompts["summarize_report"].replace("{DOC_ID}", name).replace("{IOC_LIST}", json.dumps(iocs))
            text = self._ask(self.prompts["instructions"], prompt, logs.context(prompt, [name]), name)
            reports.insert(name, text)
            generated.append(text)
        if not generated:
            return previous
        selected = []
        for stage in STAGES:
            prompt = self.prompts["retrieve_ioc_multiStage_comp"].replace("{STAGE}", stage).replace("{REPORTS}", ", ".join(reports.documents))
            selected.extend(self._iocs(prompt, reports))
        prompt = self.prompts["summarize_comp_report_iocs"].replace("{IOC_LIST}", json.dumps(selected))
        comprehensive = self._ask(self.prompts["instructions"], prompt, reports.context(prompt), "comprehensive")
        visited = []
        for ioc_type in ("IP", "process", "file"):
            for attempt in range(self.options["investigation"]["context_attempts"]):
                prompt = (self.prompts["key_ioc"] if not attempt else self.prompts["following_key_ioc"]).replace("{IOC_TYPE}", ioc_type).replace("{VISITED_IOC}", json.dumps(visited))
                choices = parse_iocs(self._ask(self.prompts["judge_instructions"], prompt, comprehensive))
                if not choices:
                    break
                choice = choices[0]
                if choice in visited:
                    continue
                visited.append(choice)
                contexts = [self.evidence.context(choice, kind) for kind in (("netflow",) if ioc_type == "IP" else ("subject", "file"))]
                ids = list(dict.fromkeys(edge for values in contexts for edge in values))
                self.callbacks["tool"]("ioc_context", json.dumps({"ioc": choice, "type": ioc_type}), json.dumps({"edge_ids": ids}))
                if not ids:
                    continue
                material = self.evidence.document(ids)
                materials.append(material)
                name = "context-" + str(len(materials))
                logs.insert(name, material["text"])
                iocs = self._iocs(self.prompts["retrieve_ioc"].replace("{DOC_ID}", name), logs, [name], material["text"])
                all_iocs.extend(iocs)
                prompt = self.prompts["summarize_report"].replace("{DOC_ID}", name).replace("{IOC_LIST}", json.dumps(iocs))
                text = self._ask(self.prompts["instructions"], prompt, logs.context(prompt, [name]), name)
                prompt = self.prompts["augment_comp_report"].replace("{COMP}", "previous comprehensive report").replace("{REPORT}", name)
                comprehensive = self._ask(self.prompts["instructions"], prompt, comprehensive + "\n" + text)
                break
        nodes = self.evidence.catalog([*all_iocs, *selected])
        edge_ids = list(dict.fromkeys(edge for material in materials for edge in material["edge_ids"]))
        contract = 'Convert ONLY explicit malicious judgments in the report into JSON: {"report":"Markdown report","alerts":[{"alert_id":"stable finding ID","predicted_malicious_nodes":["exact node: UUID"],"evidence_edges":["exact edge: ID"],"conclusion":"judgment"}]}. Contextual mentions and unverified IoCs are not malicious predictions. Return the complete active alert set, retaining prior alerts unless refuted. Do not infer IDs or campaign labels.'
        text = self._ask(contract, json.dumps({"report": comprehensive, "previous": previous, "observed_nodes": nodes, "observed_edges": edge_ids}), "")
        result = parse_json_object(text)
        result["report"] = comprehensive
        return result

    def _ask(self, system, prompt, context, session=None):
        """调用项目模型适配器，所有原始提示、响应和用量进入同一产物。"""
        body = prompt + "\nEvidence/context:\n" + context
        history = self.sessions.setdefault(session, []) if session is not None else []
        response = baseline_generate(self.policy, self.builder, system, body, self.callbacks["model"], history)
        if session is not None:
            history.extend(({"role": "user", "content": body}, {"role": "assistant", "content": response}))
        return response

    def _iocs(self, prompt, documents, names=None, source=None):
        """保留作者对文档 IoC 的原生文本存在性过滤，不新增身份检查。"""
        session = names[0] if names is not None and len(names) == 1 else "comprehensive"
        values = parse_iocs(self._ask(self.prompts["instructions"], prompt, documents.context(prompt, names), session))
        return [value for value in values if value.lower() in source.lower()] if source is not None else values


def parse_iocs(text):
    """沿用作者方括号列表与 literal_eval 提取规则。"""
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return []
    try:
        return ast.literal_eval(match.group(0))
    except (SyntaxError, ValueError):
        return []
