"""模型合同回归：只使用合成上下文，不加载数据、权重或正式实验目录。"""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from env.schemas import model_schema
from env.tools.registry import model_tools
from apt_agent.validation import resolve_proposal
from env.tools.feedback import PublicValidationError
from env.tools.registry import default_registry
from storage import agent_defaults


def context_and_environment():
    """固定合成可见窗口，用于检验格式边界及机械补全。"""
    defaults = agent_defaults()
    registry = default_registry(defaults["tool_limits"])
    tools = model_tools(registry, defaults["context"]["tool_exposure"], None, False)
    context = {
        "decision_schema": model_schema(tools),
        "body": {
            "L1": {"observation": {"window": {"window_start": 10, "window_end": 20}}}
        },
    }
    env = SimpleNamespace(
        decisions=1,
        registry=registry,
        task=SimpleNamespace(tool_limits=defaults["tool_limits"]),
    )
    return context, env, tools


def test_original_proposal_is_preserved_and_only_mechanical_fields_are_filled():
    context, env, _ = context_and_environment()
    proposal = {
        "decision_summary": "Read the synthetic window",
        "memory_ops": [
            {
                "operation": "open_case",
                "arguments": {
                    "seed_entities": ["node:test"],
                    "question": "Inspect events",
                    "anomaly_refs": ["ANOM-test"],
                },
            }
        ],
        "next_action": {"tool_name": "read_audit_events", "arguments": {}},
    }
    original = deepcopy(proposal)
    resolved = resolve_proposal(proposal, context, env)
    assert proposal == original
    assert resolved["memory_ops"][0]["arguments"]["case_id"] == "CASE-000001-0"
    assert resolved["memory_ops"][0]["anomaly_refs"] == ["ANOM-test"]
    assert resolved["next_action"]["tool_name"] == "sample_background"
    assert resolved["next_action"]["arguments"] == {
        "time_range": {"start": 10, "end": 20},
        "sample_size": env.task.tool_limits["sample_background"]["sample_size"],
    }


def test_hidden_tools_and_old_reference_shape_are_rejected():
    context, env, tools = context_and_environment()
    assert "query_attack_knowledge" not in {tool["name"] for tool in tools}
    proposal = {
        "decision_summary": "Invalid format",
        "memory_ops": [
            {
                "operation": "open_case",
                "arguments": {
                    "seed_entities": ["node:test"],
                    "question": "Inspect events",
                },
                "anomaly_refs": ["ANOM-test"],
            }
        ],
        "next_action": {
            "tool_name": "describe_detector",
            "arguments": {"template_id": "test"},
        },
    }
    with pytest.raises(PublicValidationError):
        resolve_proposal(proposal, context, env)


def test_historical_scope_cannot_silently_default_to_current_window():
    context, env, _ = context_and_environment()
    proposal = {
        "decision_summary": "Historical query missing boundaries",
        "memory_ops": [],
        "next_action": {
            "tool_name": "query_entity_events",
            "arguments": {
                "view": "attributes",
                "node_uuid": "node:test",
                "time_scope": "released_history",
            },
        },
    }
    with pytest.raises(PublicValidationError, match="time_range_required"):
        resolve_proposal(proposal, context, env)


def test_published_context_configuration_reaches_model_factory():
    # 使用实际发布配置验证装配入口；合成分词器不加载任何模型权重。
    from apt_agent.context import resolve_context

    class Tokenizer:
        name_or_path = "synthetic-contract-tokenizer"
        chat_template = "synthetic"

        def apply_chat_template(self, messages, **kwargs):
            return [1]

    options = agent_defaults()["context"]
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=65536))
    builder, limit = resolve_context({"context": options}, {}, Tokenizer(), model)
    assert builder.tool_exposure == options["tool_exposure"]
    assert limit == options["max_output_tokens"]


def test_unknown_saved_id_is_a_request_error_before_any_execution():
    # 不存在的示例 ID 必须在执行前拒绝，不能流入字典索引成为工程 KeyError。
    from env.environment import APTStreamEnv
    from env.schemas import ToolCall

    env = object.__new__(APTStreamEnv)
    env.registry = default_registry()
    env.replay = SimpleNamespace(visible=SimpleNamespace(event_ns=20))
    env.evidence, env.anomalies, env.knowledge = {}, {}, {}
    with pytest.raises(PublicValidationError, match="unknown_retrieval_record"):
        env.validate(
            ToolCall(
                tool_name="fetch_anomalies", arguments={"anomaly_ids": ["<anomaly_id>"]}
            )
        )


def test_empty_state_exposes_no_entity_or_saved_record_tools():
    # 空状态保留初始取证与推进出口，不展示尚无目标的取回/实体查询。
    defaults = agent_defaults()
    tools = model_tools(
        default_registry(),
        defaults["context"]["tool_exposure"],
        None,
        False,
        {
            "query_entity_events": False,
            "compare_baseline": False,
            "search_observed_entities": False,
            "read_records": False,
            "fetch_case_digest": False,
        },
    )
    assert {tool["name"] for tool in tools} == {
        "query_detector",
        "read_audit_events",
        "advance_time",
    }
