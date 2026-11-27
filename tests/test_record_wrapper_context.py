"""记录包装层去重须完整保留事件页、实体、分页及原始卡。"""

# 模块关系：夹具与模拟输入 → 调用真实实现 → 核验状态、边界和返回合同；通过检查不代表真实攻击检测效果。
from copy import deepcopy

from apt_detection_agent.agent.context import model_view


# 用途：验证重复成员包装去重后完整页与原记录均保留。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_record_wrapper_repeated_members_leave_complete_page_and_original():
    observation = {
        "node_uuids": ["node:a", "node:b"],
        "nodes": [
            {"node_uuid": n, "node_type": "subject"} for n in ["node:a", "node:b"]
        ],
        "edge_ids": ["edge:1", "edge:2"],
        "edges": [
            {
                "edge_id": "edge:1",
                "event_ns": 1,
                "src_uuid": "node:a",
                "dst_uuid": "node:b",
                "relation": "EVENT_CONNECT",
            },
            {
                "edge_id": "edge:2",
                "event_ns": 2,
                "src_uuid": "node:a",
                "dst_uuid": "node:b",
                "relation": "EVENT_SENDTO",
            },
        ],
    }
    card = {
        "evidence_id": "EV-one",
        "node_uuids": observation["node_uuids"],
        "edge_ids": observation["edge_ids"],
        "observation": observation,
        "coverage": {"truncated": True, "next_page_token": "next"},
    }
    original = deepcopy(card)
    view = model_view(card)
    assert card == original
    assert "edge_ids" not in view and "node_uuids" not in view
    assert [e["event_id"] for e in view["observation"]["events"]] == [
        "edge:1",
        "edge:2",
    ]
    assert [n["node_uuid"] for n in view["observation"]["entities"]] == [
        "node:a",
        "node:b",
    ]
    assert view["coverage"] == card["coverage"]
    assert view["record_id"] == "EV-one"


# 用途：验证细节页未覆盖的成员 ID 不被错误删除。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_record_wrapper_preserves_members_missing_from_detail_page():
    card = {
        "evidence_id": "EV-one",
        "edge_ids": ["edge:1", "edge:2"],
        "observation": {
            "edge_ids": ["edge:1", "edge:2"],
            "edges": [{"edge_id": "edge:1", "event_ns": 1}],
        },
    }
    assert model_view(card)["edge_ids"] == ["edge:1", "edge:2"]
    card["observation"]["edge_ids"] = ["edge:1"]
    assert model_view(card)["edge_ids"] == ["edge:1", "edge:2"]


# 用途：验证共享属性投影保留全部 25 个被评分实体。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_shared_attributes_roundtrip_preserves_all_25_scored_entities():
    from apt_detection_agent.agent.context import share_entity_attributes

    attrs = {
        "cmd": "firefox -contentproc " + "long-option|" * 180,
        "path": "/home/admin/Downloads/firefox/firefox",
    }
    view = {
        "L1": {
            "records": [
                {
                    "record_id": f"ANOM-{i}",
                    "score": i / 10,
                    "entities": [
                        {
                            "node_uuid": f"node:{i}",
                            "node_type": "subject",
                            "attributes": deepcopy(attrs),
                        }
                    ],
                }
                for i in range(25)
            ]
        }
    }
    original = deepcopy(view)
    result = share_entity_attributes(view)
    assert view == original
    records = result["L1"]["records"]
    assert len(records) == 25
    assert [r["score"] for r in records] == [
        r["score"] for r in original["L1"]["records"]
    ]
    for i, record in enumerate(records):
        entity = record["entities"][0]
        assert entity["node_uuid"] == f"node:{i}"
        assert result["shared_entity_attributes"][entity["attributes_ref"]] == attrs
    restored = deepcopy(result)
    for record in restored["L1"]["records"]:
        entity = record["entities"][0]
        entity["attributes"] = restored["shared_entity_attributes"][
            entity.pop("attributes_ref")
        ]
    restored.pop("shared_entity_attributes")
    restored.pop("entity_attribute_reference_rule")
    assert restored == original


# 用途：验证唯一属性及非实体映射不被共享属性逻辑改变。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_unique_attributes_and_non_entity_mappings_unchanged():
    from apt_detection_agent.agent.context import share_entity_attributes

    view = {
        "entities": [
            {
                "node_uuid": f"node:{i}",
                "node_type": "subject",
                "attributes": {"cmd": str(i)},
            }
            for i in range(3)
        ],
        "other": [{"attributes": {"cmd": "same"}}, {"attributes": {"cmd": "same"}}],
    }
    assert share_entity_attributes(view) == view


# 用途：验证消息格式器将重复属性转为可完整还原的引用。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_formatter_preserves_duplicate_attributes_as_complete_references():
    import json
    from apt_detection_agent.agent.context import JSONFormatter

    attrs = {"cmd": "long " * 400}
    context = {
        "nodes": [
            {
                "node_uuid": f"node:{i}",
                "node_type": "subject",
                "attributes": deepcopy(attrs),
            }
            for i in range(3)
        ]
    }
    rendered = json.loads(JSONFormatter().format(context, [], "system")[1]["content"])[
        "context"
    ]
    assert len(rendered["nodes"]) == 3
    assert (
        rendered["shared_entity_attributes"][rendered["nodes"][0]["attributes_ref"]]
        == attrs
    )
    assert context["nodes"][0]["attributes"] == attrs
