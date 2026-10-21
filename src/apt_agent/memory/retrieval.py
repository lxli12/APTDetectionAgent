"""确定性检索：选择记录及来源集合；不修改调查状态。"""

import copy

from apt_agent.interfaces import RetrievalResult


class CaseRetriever:
    def retrieve(self, observation, memory, case, limits) -> RetrievalResult:
        fresh = observation.get("last_result") or {}
        fetched_refs = []
        required_retrieval_refs = set()
        fetched_cards = fresh.get("payload", {}).get("cards", [])
        for card in fetched_cards:
            for key in ("anomaly_id", "evidence_id", "knowledge_id"):
                if key in card:
                    fetched_refs.append(card[key])
                    if key != "anomaly_id":
                        required_retrieval_refs.add(card[key])
        refs = set(
            fetched_refs
            + fresh.get("evidence_card_ids", [])
            + fresh.get("anomaly_card_ids", [])
            + fresh.get("knowledge_card_ids", [])
        )
        case_refs = set()
        if case:
            case_refs.update(
                case["supporting_evidence"]
                + case["refuting_evidence"]
                + case["conflicting_evidence"]
                + case["anomaly_refs"]
                + case["knowledge_refs"]
            )
        refs.update(case_refs)
        fresh_refs = list(
            dict.fromkeys(
                fetched_refs
                + fresh.get("anomaly_card_ids", [])
                + fresh.get("evidence_card_ids", [])
                + fresh.get("knowledge_card_ids", [])
            )
        )
        selected_refs = (
            sorted(case_refs)
            + [key for key in fresh_refs if key not in case_refs][: limits["cards"]]
        )
        cards = {
            key: copy.deepcopy(
                memory.evidence.get(
                    key,
                    memory.anomalies.get(key, memory.knowledge.get(key)),
                )
            )
            for key in selected_refs
        }
        return RetrievalResult(
            cards=cards,
            refs=refs,
            fresh_refs=fresh_refs,
            case_refs=case_refs,
            required_refs=required_retrieval_refs,
        )
