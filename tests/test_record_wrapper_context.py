"""记录包装层去重须完整保留事件页、实体、分页及原始卡。"""
from copy import deepcopy

from apt_agent.context import model_view


def test_record_wrapper_repeated_members_leave_complete_page_and_original():
    observation = {
        "node_uuids": ["node:a", "node:b"],
        "nodes": [{"node_uuid": n, "node_type": "subject"} for n in ["node:a", "node:b"]],
        "edge_ids": ["edge:1", "edge:2"],
        "edges": [
            {"edge_id": "edge:1", "event_ns": 1, "src_uuid": "node:a", "dst_uuid": "node:b", "relation": "EVENT_CONNECT"},
            {"edge_id": "edge:2", "event_ns": 2, "src_uuid": "node:a", "dst_uuid": "node:b", "relation": "EVENT_SENDTO"},
        ],
    }
    card = {"evidence_id": "EV-one", "node_uuids": observation["node_uuids"], "edge_ids": observation["edge_ids"], "observation": observation, "coverage": {"truncated": True, "next_page_token": "next"}}
    original = deepcopy(card)
    view = model_view(card)
    assert card == original
    assert "edge_ids" not in view and "node_uuids" not in view
    assert [e["event_id"] for e in view["observation"]["events"]] == ["edge:1", "edge:2"]
    assert [n["node_uuid"] for n in view["observation"]["entities"]] == ["node:a", "node:b"]
    assert view["coverage"] == card["coverage"]
    assert view["record_id"] == "EV-one"


def test_record_wrapper_preserves_members_missing_from_detail_page():
    card = {"evidence_id": "EV-one", "edge_ids": ["edge:1", "edge:2"], "observation": {"edge_ids": ["edge:1", "edge:2"], "edges": [{"edge_id": "edge:1", "event_ns": 1}]}}
    assert model_view(card)["edge_ids"] == ["edge:1", "edge:2"]
    card["observation"]["edge_ids"] = ["edge:1"]
    assert model_view(card)["edge_ids"] == ["edge:1", "edge:2"]
