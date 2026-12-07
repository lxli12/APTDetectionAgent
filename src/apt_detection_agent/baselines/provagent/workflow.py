"""按 ProvAgent §5 重实现 Analyst、Investigator、Leader、Reporter 的假设验证闭环。

原作者代码不可得；提示词根据论文职责重写，完整差异见 comparisons.md。
"""

import json

from apt_detection_agent.baselines.model import baseline_generate
from apt_detection_agent.models.messages import parse_json_object


class Investigation:
    """领域固定流程围绕共享 IoC 表协作，不替换项目 Agent 框架。"""

    def __init__(self, policy, builder, evidence, profiles, options, callbacks):
        """绑定冻结正常参照、取证索引及统一模型计费。"""
        self.policy, self.builder = policy, builder
        self.evidence, self.profiles = evidence, profiles
        self.options, self.callbacks = options, callbacks

    def investigate(self, alerts, previous, daily=False):
        """先验证 EPD 线索，再调查关联对象并由 Leader 提出可证伪假设。"""
        pending = {row["uuid"]: row for row in alerts}
        admitted, rejected, explored = {}, set(), set()
        hypotheses = []
        for round_index in range(self.options["max_rounds"]):
            for uuid, clue in list(pending.items()):
                if uuid in rejected or uuid in admitted:
                    continue
                context = self.evidence.context_uuid(uuid)
                reference = self.profiles.peer_context(uuid, clue)
                self.callbacks["tool"]("published_context", uuid, json.dumps(context))
                self.callbacks["tool"]("benign_peers", uuid, json.dumps(reference))
                result = self._ask("analyst", "Judge this entity using both attribute-matched benign peers and the closest normal behavior. Differences alone do not establish maliciousness. Cite exact events. Return JSON with malicious (boolean), reason (string), confidence (number), evidence_edges (array of observed IDs).", {"clue": clue, "events": context, "normal_references": reference})
                if result["malicious"]:
                    admitted[uuid] = {"uuid": uuid, **result}
                else:
                    rejected.add(uuid)
            pending = {}
            for uuid in sorted(admitted.keys() - explored):
                events = self.evidence.context_uuid(uuid)
                self.callbacks["tool"]("published_context", uuid, json.dumps(events))
                result = self._ask("investigator", "Reconstruct the concrete operation and its attack-stage significance. Propose only observed neighboring entities as leads, with a falsifiable reason. Return JSON with event_summary, stage, evidence_edges, leads (array of {uuid,reason}).", {"ioc": admitted[uuid], "events": events})
                admitted[uuid]["event_summary"] = result["event_summary"]
                admitted[uuid]["stage"] = result["stage"]
                admitted[uuid]["evidence_edges"] = list(dict.fromkeys([*admitted[uuid]["evidence_edges"], *result["evidence_edges"]]))
                pending.update({row["uuid"]: row for row in result["leads"] if row["uuid"] not in admitted and row["uuid"] not in rejected})
                explored.add(uuid)
            decision = self._ask("leader", "Review the shared IoC/event table. Check attack-stage coherence, identify false positives, and propose concrete observed UUID leads for missing steps. Never invent evidence. If leads are exhausted without a coherent supported chain, retract unsupported IOC conclusions. Apply the single-campaign hypothesis only in daily mode. Return JSON with remove_iocs (UUID array), leads (array of {uuid,reason}), hypotheses (array), stop (boolean), rationale (string). stop means coherent narrative or exhausted hypotheses.", {"iocs": list(admitted.values()), "pending": list(pending.values()), "previous": previous, "prior_hypotheses": hypotheses, "daily_mode": daily})
            for uuid in decision["remove_iocs"]:
                admitted.pop(uuid, None)
                rejected.add(uuid)
            hypotheses = decision["hypotheses"]
            pending.update({row["uuid"]: row for row in decision["leads"] if row["uuid"] not in admitted and row["uuid"] not in rejected})
            if decision["stop"] and not pending:
                break
        else:
            raise RuntimeError("ProvAgent hypothesis loop exhausted its configured bound; investigation is incomplete")
        report = self._ask("reporter", "Organize only validated findings into an evidence-grounded Markdown report and explicit UUID alerts. Return JSON with report (Markdown) and alerts (array of {alert_id, predicted_malicious_nodes, evidence_edges, conclusion}). Use the paper's single-campaign assumption only in daily mode. Retain prior supported alerts unless refuted. Do not convert contextual neighbors or hypotheses into malicious nodes.", {"validated_iocs": list(admitted.values()), "previous": previous, "leader_decision": decision, "daily_mode": daily})
        return report

    def _ask(self, role, instruction, data):
        """调用统一模型并保存角色职责及真实输入，安全和反证由原生角色判断完成。"""
        text = baseline_generate(self.policy, self.builder, f"You perform the ProvAgent {role} role. {instruction}", json.dumps(data, ensure_ascii=False), self.callbacks["model"])
        return parse_json_object(text)
