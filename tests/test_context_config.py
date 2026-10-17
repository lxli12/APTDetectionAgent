"""上下文预算、分页与真实推理/SFT格式一致性的回归（均为离线fixture）。"""

import copy
from types import SimpleNamespace

import pytest

from apt_agent.context import ContextBuilder, resolve_context
from apt_agent.memory import MemoryController
from env.schemas import card_view
from tests.test_runtime import environment, call


class Tokenizer:
    name_or_path = "fixture-tokenizer"
    chat_template = "fixture"

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["tokenize"] and kwargs["add_generation_prompt"]
        return list(range(sum(len(m["content"]) for m in messages) // 4 + 7))


def test_model_defaults_overrides_and_output_reservation():
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=32768))
    builder, output = resolve_context({}, {"max_new_tokens": 4096}, Tokenizer(), model)
    assert output == 4096
    assert builder.token_budget == 32768 - 4096 - 256
    assert builder.model_context["count_method"] == "huggingface_chat_template"
    configured = {"context": {"max_input_tokens": 8000, "max_output_tokens": 2000}}
    builder, output = resolve_context(configured, {}, Tokenizer(), model)
    assert (builder.token_budget, output) == (8000, 2000)
    configured["context"]["max_input_tokens"] = 32768
    with pytest.raises(ValueError, match="exceeds"):
        resolve_context(configured, {}, Tokenizer(), model)


def test_api_metadata_and_explicit_limits(monkeypatch):
    import json
    from io import BytesIO
    import apt_agent.context as module

    monkeypatch.setenv("FIXTURE_API_KEY", "not-a-real-key")
    monkeypatch.setattr(
        module.urllib.request,
        "urlopen",
        lambda *a, **k: BytesIO(
            json.dumps(
                {
                    "data": [
                        {
                            "id": "fixture",
                            "context_window": 10000,
                            "max_output_tokens": 2000,
                        }
                    ]
                }
            ).encode()
        ),
    )
    provider = {
        "base_url": "https://example.invalid",
        "wire_model": "fixture",
        "model": "fixture",
        "api_key_env": "FIXTURE_API_KEY",
    }
    builder, output = resolve_context({}, provider, Tokenizer())
    assert output == 2000 and builder.token_budget == 7744
    with pytest.raises(ValueError, match="output override"):
        resolve_context({"context": {"max_output_tokens": 3000}}, provider, Tokenizer())


def test_card_pages_roundtrip_and_no_mutation():
    env, task = environment()
    call(
        env,
        "sample_background",
        {"time_range": {"start": 0, "end": 6}, "sample_size": 100},
    )
    key = next(iter(env.evidence))
    original = env.evidence[key].model_dump()
    before = copy.deepcopy(original)
    seen = []
    memory = MemoryController(task.run_id, task.partition)
    memory.ingest(env)
    for offset in range(3):
        call(
            env, "fetch_evidence", {"evidence_ids": [key], "offset": offset, "limit": 1}
        )
        assert env.last_result.status == "ok"
        context = ContextBuilder(100000).build(env.observe(), memory, env.registry)
        page = context["body"]["L1"]["cards"][key]
        assert len(page["observation"]["edges"]) == 1
        assert page["page"]["offset"] == offset
        assert page["page"]["next_offset"] == (offset + 1 if offset < 2 else None)
        seen.extend(page["edge_ids"])
    assert seen == before["edge_ids"]
    assert env.evidence[key].model_dump() == before
    assert original == before
    with pytest.raises(ValueError, match="exceeds"):
        card_view(original, 999, 1)


def test_oldest_actions_trimmed_latest_error_retained():
    env, task = environment()
    memory = MemoryController(task.run_id, task.partition)
    memory.queries = [
        {"decision_id": str(i), "arguments": {"q": "x" * 500}, "error": "correct this"}
        for i in range(5)
    ]

    # 只让动作数量决定预算，以精确检验裁剪顺序，不依赖提示词文字长度。
    def count(messages):
        import json

        return (
            len(json.loads(messages[1]["content"])["context"]["L1"]["recent_actions"])
            * 10
        )

    context = ContextBuilder(20, message_counter=count).build(
        env.observe(), memory, env.registry
    )
    actions = context["body"]["L1"]["recent_actions"]
    assert [a["decision_id"] for a in actions] == ["3", "4"]
    assert actions[-1]["error"] == "correct this"
    assert len(memory.queries) == 5


def test_sft_uses_each_executed_context_not_accumulated_history(monkeypatch):
    import learning.sft_dataset as module

    monkeypatch.setattr(
        module,
        "assess",
        lambda _: {
            "accepted": True,
            "effective_mask": [True, True],
            "primary_type": "fixture",
        },
    )
    messages = [[{"role": "user", "content": str(i)}] for i in range(2)]
    spans = [
        {
            "kind": "decision_end",
            "span_id": str(i),
            "resource_refs": {},
            "payload": {
                "context": {"messages": messages[i]},
                "decision": {"next_action": {"tool_name": "trace_provenance"}},
                "result": {"status": "ok"},
            },
        }
        for i in range(2)
    ]
    samples = module.trace_to_decisions(
        {
            "spans": spans,
            "trajectory_id": "fixture",
            "task_family_id": "fixture",
            "partition": "CADETS_E3",
            "teacher": "fixture",
        }
    )
    assert [s["messages"] for s in samples] == messages
