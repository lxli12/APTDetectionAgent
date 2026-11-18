"""模型合同回归：只使用合成上下文，不加载数据、权重或正式实验目录。"""

# 模块关系：夹具与模拟输入 → 调用真实实现 → 核验状态、边界和返回合同；通过检查不代表真实攻击检测效果。

from copy import deepcopy
from types import SimpleNamespace

import pytest

from env.schemas import model_schema
from env.tools.registry import model_tools
from apt_agent.validation import ActionValidator
from env.tools.feedback import PublicValidationError
from env.tools.registry import default_registry
from storage import agent_defaults


# 用途：构造合成上下文与工具环境，供参数补全和格式拒绝检查。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：(context, env, tools)。
def context_and_environment():
    """固定合成可见窗口，用于检验格式边界及机械补全。"""
    defaults = agent_defaults()
    registry = default_registry(defaults["tool_limits"])
    tools = model_tools(registry)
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


# 用途：验证模型原提议不改写，执行层只补时间和配置页大小。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_original_proposal_is_preserved_and_only_mechanical_fields_are_filled():
    context, env, _ = context_and_environment()
    proposal = {
        "decision_summary": "Read the synthetic window",
        "action": {"tool_name": "read_audit_events", "arguments": {}},
    }
    original = deepcopy(proposal)
    resolved = ActionValidator().resolve(proposal, context, env).model_dump()
    assert proposal == original
    assert resolved["memory_ops"] == []
    assert resolved["action"]["tool_name"] == "read_audit_events"
    assert resolved["action"]["arguments"] == {
        "time_range": {"start": 10, "end": 20},
        "audit_events_per_page": env.task.tool_limits["read_audit_events"][
            "audit_events_per_page"
        ],
    }


# 用途：验证已移除工具和旧 memory_ops 请求不能通过新合同。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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
        "action": {
            "tool_name": "describe_detector",
            "arguments": {"template_id": "test"},
        },
    }
    with pytest.raises(PublicValidationError):
        ActionValidator().resolve(proposal, context, env)


# 用途：验证旧时间字段不能被静默解释为当前窗口。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_historical_scope_cannot_silently_default_to_current_window():
    context, env, _ = context_and_environment()
    proposal = {
        "decision_summary": "Historical query missing boundaries",
        "memory_ops": [],
        "action": {
            "tool_name": "query_entity_events",
            "arguments": {
                "view": "attributes",
                "node_uuid": "node:test",
                "time_scope": "released_history",
            },
        },
    }
    with pytest.raises(PublicValidationError, match="Required shape"):
        ActionValidator().resolve(proposal, context, env)


# 用途：验证发布配置的上下文预算实际进入模型装配。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_published_context_configuration_reaches_model_factory():
    # 使用实际发布配置验证装配入口；合成分词器不加载任何模型权重。
    from apt_agent.factory import resolve_context

    class Tokenizer:
        name_or_path = "synthetic-contract-tokenizer"
        chat_template = "synthetic"

        # 用途：以可预测的合成模板返回 token 序列，隔离模型依赖。
        # 输入：messages：完整聊天消息序列，含系统指令与用户数据。
        #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
        # 返回：[1]。
        def apply_chat_template(self, messages, **kwargs):
            return [1]

    options = agent_defaults()["context"]
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=65536))
    builder, limit = resolve_context({"context": options}, {}, Tokenizer(), model)
    assert builder.token_budget > 0
    assert limit == options["max_output_tokens"]


# 用途：验证不存在的记录 ID 在工具执行前被准确拒绝。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_unknown_saved_id_is_a_request_error_before_any_execution():
    # 不存在的示例 ID 必须在执行前拒绝，不能流入字典索引成为工程 KeyError。
    from env.environment import APTStreamEnv
    from env.schemas import ToolCall

    env = object.__new__(APTStreamEnv)
    env.registry = default_registry()
    env.replay = SimpleNamespace(visible=SimpleNamespace(event_ns=20))
    env.evidence, env.anomalies = {}, {}
    with pytest.raises(PublicValidationError, match="unknown_retrieval_record"):
        env.validate(
            ToolCall(
                tool_name="read_records", arguments={"record_ids": ["<anomaly_id>"]}
            )
        )


# 用途：验证结束提交时实际工具目录只开放 advance_time。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_submission_exposes_only_finish_contract():
    tools = model_tools(default_registry(), submission_required=True)
    assert [tool["name"] for tool in tools] == ["advance_time"]
    assert "updates" in tools[0]["parameters"]["properties"]


# 用途：验证无完整聊天模板时的消息包装估算取配置值。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_context_estimated_overhead_uses_configuration():
    from apt_agent.factory import resolve_context

    class Tokenizer:
        name_or_path = "fixture"
        chat_template = None

        # 用途：把测试文本转成可预测序列，供 token 包装开销断言。
        # 输入：text：待解析、切分或生成摘要的文本。
        #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
        # 返回：list(text)。
        def encode(self, text, **kwargs):
            return list(text)

    builder, _ = resolve_context(
        {
            "context": {
                "model_info": {"context_window": 65536},
                "max_output_tokens": 100,
                "estimated_message_overhead_tokens": 9,
                "estimated_reply_overhead_tokens": 7,
            }
        },
        {},
        Tokenizer(),
    )
    assert builder.message_counter([{"role": "user", "content": "abc"}]) == 19
    assert builder.model_context["estimated_message_overhead_tokens"] == 9


# 用途：验证准备阶段的参数覆盖会进入模型、记忆和工具运行配置。
# 输入：tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
#       profile：方法配置、执行配置或正常统计参照，按当前组件区分。
#       output_key：当前模型适配器使用的输出上限字段名。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
@pytest.mark.parametrize(
    "profile,output_key",
    [("local", "max_new_tokens"), ("deepseek-v4-pro", "max_tokens")],
)
def test_prepare_overrides_reach_runtime_settings(tmp_path, profile, output_key):
    import yaml
    from experiments import resolve_settings
    from storage import resource_root
    from env.schemas import ToolExecution
    from apt_agent.memory import MemoryController

    config = yaml.safe_load((resource_root() / "configs/agent.yaml").read_text())
    args = SimpleNamespace(
        model=profile,
        overrides=[
            "tool_execution.neighbor_query_events_per_read=7",
            "memory.retrieval.snippet_after_chars=12",
            "generation.temperature=0.35",
            "context.max_output_tokens=200",
        ],
        seed=1,
        detector_seed=None,
        data_root=str(tmp_path),
        partition="THEIA_E3",
        run_id="config-check",
        detector_run="prepared",
        detector_config=tmp_path / "detectors.yaml",
    )
    settings = resolve_settings(config, args)
    assert (
        ToolExecution.model_validate(
            settings["tool_execution"]
        ).neighbor_query_events_per_read
        == 7
    )
    memory = MemoryController("config-check", "THEIA_E3", **settings["memory"])
    assert memory.retrieval["snippet_after_chars"] == 12
    assert settings["policy"]["temperature"] == 0.35
    assert settings["policy"][output_key] == 200
