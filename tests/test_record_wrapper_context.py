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


def test_shared_attributes_roundtrip_preserves_all_25_scored_entities():
    from apt_agent.context import share_entity_attributes
    attrs = {"cmd": "firefox -contentproc " + "long-option|" * 180, "path": "/home/admin/Downloads/firefox/firefox"}
    view = {"L1": {"records": [{"record_id": f"ANOM-{i}", "score": i / 10, "entities": [{"node_uuid": f"node:{i}", "node_type": "subject", "attributes": deepcopy(attrs)}]} for i in range(25)]}}
    original = deepcopy(view)
    result = share_entity_attributes(view)
    assert view == original
    records = result["L1"]["records"]
    assert len(records) == 25
    assert [r["score"] for r in records] == [r["score"] for r in original["L1"]["records"]]
    for i, record in enumerate(records):
        entity = record["entities"][0]
        assert entity["node_uuid"] == f"node:{i}"
        assert result["shared_entity_attributes"][entity["attributes_ref"]] == attrs
    restored = deepcopy(result)
    for record in restored["L1"]["records"]:
        entity = record["entities"][0]
        entity["attributes"] = restored["shared_entity_attributes"][entity.pop("attributes_ref")]
    restored.pop("shared_entity_attributes")
    restored.pop("entity_attribute_reference_rule")
    assert restored == original


def test_unique_attributes_and_non_entity_mappings_unchanged():
    from apt_agent.context import share_entity_attributes
    view = {"entities": [{"node_uuid": f"node:{i}", "node_type": "subject", "attributes": {"cmd": str(i)}} for i in range(3)], "other": [{"attributes": {"cmd": "same"}}, {"attributes": {"cmd": "same"}}]}
    assert share_entity_attributes(view) == view


def test_formatter_preserves_duplicate_attributes_as_complete_references():
    import json
    from apt_agent.context import JSONFormatter
    attrs = {"cmd": "long " * 400}
    context = {"nodes": [{"node_uuid": f"node:{i}", "node_type": "subject", "attributes": deepcopy(attrs)} for i in range(3)]}
    rendered = json.loads(JSONFormatter().format(context, [], "system")[1]["content"])["context"]
    assert len(rendered["nodes"]) == 3
    assert rendered["shared_entity_attributes"][rendered["nodes"][0]["attributes_ref"]] == attrs
    assert context["nodes"][0]["attributes"] == attrs
