# 回归测试：任务族、训练掩码及策略 API 协议。
import pytest
from learning.dec_grpo import evidence_credit
from learning.trajectory_generation.generate import task_family
from learning.sft_dataset import tokenize_target


# 验证异常线索信用不重复分配。
def test_no_duplicate_lead_credit():
    credit = evidence_credit(
        [0, 0, 0, 1],
        [set(), {"e1"}, {"e2"}, set()],
        [set(), set(), set(), {"e1", "e2"}],
        [{"a"}, set(), set(), set()],
        [set(), {"a"}, {"a"}, set()],
    )
    assert credit["lead"][0] == pytest.approx(0.8**3)
    assert len(credit["anomaly_lead_links"]) == 1


# 验证任务族身份独立于采样种子且不允许测试任务。
def test_family_not_sampling_seed_and_no_test_tasks():
    a = task_family("CADETS_E3", 0, 10, 0, "env", "mem")
    assert a == task_family("CADETS_E3", 0, 10, 0, "env", "mem")
    with pytest.raises(ValueError):
        task_family("CADETS_E5", 0, 10, 0, "env", "mem")


# 提供确定性的最小分词器以验证训练掩码。
class TinyTokenizer:
    eos_token = "!"

    # 返回固定对话前缀以隔离模板行为。
    def apply_chat_template(self, messages, **kwargs):
        return "".join(m["content"] for m in messages) + "ASSISTANT:"

    # 将文本确定性编码为测试令牌。
    def encode(self, text, **kwargs):
        return list(text.encode())


# 验证SFT 屏蔽完整输入前缀且不静默截断。
def test_mask_entire_prefix_and_no_truncation():
    sample = {
        "messages": [
            {"role": "system", "content": "SYSTEM"},
            {"role": "tool", "content": "SECRET_OBSERVATION"},
        ],
        "target": {"decision_summary": "check"},
        "weight": 0.2,
    }
    row = tokenize_target(sample, TinyTokenizer(), 1000)
    first = next(i for i, l in enumerate(row["labels"]) if l != -100)
    assert bytes(row["input_ids"][:first]).endswith(b"ASSISTANT:")
    assert "SECRET_OBSERVATION" not in bytes(row["labels"][first:]).decode()
    with pytest.raises(ValueError):
        tokenize_target(sample, TinyTokenizer(), 10)


# 验证API 请求固定模型并记录响应模型不一致。
def test_api_pins_wire_model_and_accounts_mismatch(monkeypatch):
    import io, json
    from apt_agent.policy import APIClient

    requests = []

    # 返回指定模型身份的模拟 API 响应。
    def response(request, timeout):
        requests.append(json.loads(request.data))
        return io.StringIO(
            json.dumps(
                {
                    "id": "reply",
                    "model": "dated-snapshot",
                    "choices": [
                        {"message": {"content": "{}"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 17, "completion_tokens": 2},
                }
            )
        )

    monkeypatch.setenv("TEST_API_KEY", "fixture-key")
    monkeypatch.setattr("urllib.request.urlopen", response)
    policy = APIClient(
        "https://fixture.invalid",
        "teacher-name",
        "dated-snapshot",
        "TEST_API_KEY",
        seed=7,
        supports_seed=True,
    )
    result = policy.act({"messages": []}, [])
    assert requests[-1]["model"] == "dated-snapshot" and requests[-1]["seed"] == 7
    assert result["usage"]["input_tokens"] == 17
    other = APIClient(
        "https://fixture.invalid", "teacher-name", "other-snapshot", "TEST_API_KEY"
    )
    invalid = other.act({"messages": []}, [])
    assert "seed" not in requests[-1]
    assert invalid["decision"]["invalid_provider_model"] == "dated-snapshot"
    assert invalid["usage"]["input_tokens"] == 17


# 验证含恢复路径的工作任务计划仍不产生副作用。
def test_worker_plan_is_pure_even_with_resume_path():
    from learning.rl import planned_worker_tasks

    episodes = [
        {
            "task": {
                "run_id": "source",
                "seed": 41,
                "partition": "CADETS_E3",
                "host": "fixture",
                "split_role": "agent_train",
                "start_ns": 0,
                "end_ns": 1_800_000_000_000,
                "interval_ns": 900_000_000_000,
                "resource_hashes": {},
            }
        }
    ]
    result = planned_worker_tasks({"resume_from": "/nonexistent/weights"}, episodes)
    assert len(result) == 8
    assert len({t["run_id"] for t in result}) == 8
    assert {t["seed"] for t in result} == {41}


# 验证API 正确处理思考输出、截断与缓存计量。
def test_api_thinking_truncation_and_cache(monkeypatch):
    import io
    import json
    from apt_agent.policy import APIClient

    requests = []

    # 返回包含思考、截断或缓存计量的模拟 API 响应。
    def response(request, timeout):
        requests.append(json.loads(request.data))
        return io.StringIO(
            json.dumps(
                {
                    "model": "fixture-snapshot",
                    "choices": [
                        {"message": {"content": "{}"}, "finish_reason": "length"}
                    ],
                    "usage": {"prompt_tokens": 20, "prompt_cache_hit_tokens": 12},
                }
            )
        )

    monkeypatch.setenv("TEST_API_KEY", "fixture-key")
    monkeypatch.setattr("urllib.request.urlopen", response)
    args = ("https://fixture.invalid", "teacher", "fixture-snapshot", "TEST_API_KEY")
    options = {
        "thinking": {"type": "enabled"},
        "reasoning_effort": "high",
        "top_p": 0.95,
    }
    policy = APIClient(*args, generation_options=options)
    result = policy.act({"messages": []}, [])
    assert "temperature" not in requests[0]
    assert requests[0]["thinking"] == {"type": "enabled"}
    assert result["decision"] == {"invalid_truncated_response": True}
    assert result["usage"]["cached_input_tokens"] == 12
    assert result["usage"]["input_tokens"] == 20
    assert policy.policy_hash != APIClient(*args).policy_hash
    with pytest.raises(ValueError):
        APIClient(*args, generation_options={"messages": []})
