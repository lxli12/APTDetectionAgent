"""调查循环的失败边界；不调用 API 或真实检测模型。"""

import json

import pytest

from apt_agent.context import ContextBuilder
from apt_agent.loop import AgentRunner
from apt_agent.policy import APIClient
from env.trace import validate_trace
from evaluation.system_metrics import read_completed_run
from tests.test_runtime import WaitPolicy, environment


def run(env, task, policy, output):
    return AgentRunner(env, policy, output, ContextBuilder(100000)).run(task)


def test_policy_service_failure_is_not_invalid_action_or_stale_result(tmp_path):
    class BrokenPolicy(WaitPolicy):
        def act(self, context, tools):
            if self.n:
                raise OSError("sensitive URL must not enter trace")
            return super().act(context, tools)

    env, task = environment()
    result = run(env, task, BrokenPolicy(), tmp_path)
    counters = result["environment"]["counters"]
    assert counters["reason"] == "policy_error"
    assert counters["calls"] == 1
    assert counters["invalid_streak"] == 0
    calls = validate_trace(result["spans"])
    assert len(calls) == 2
    assert calls[-1]["end"]["result"] is None
    assert "result" not in calls[-1]
    assert "sensitive URL" not in (tmp_path / "spans.jsonl").read_text()
    assert json.loads((tmp_path / "manifest.json").read_text())["status"] == "failed"
    with pytest.raises(ValueError, match="failed execution"):
        read_completed_run(tmp_path)


def test_invalid_decision_can_recover_without_executing_tool(tmp_path):
    class InvalidOnce(WaitPolicy):
        def act(self, context, tools):
            if self.n == 0:
                self.n += 1
                return {"not_a_decision": True}
            return super().act(context, tools)

    env, task = environment()
    result = run(env, task, InvalidOnce(), tmp_path)
    assert result["environment"]["counters"]["reason"] == "stream_exhausted"
    calls = validate_trace(result["spans"])
    assert calls[0]["result"]["status"] == "invalid"
    assert (
        calls[0]["result"]["state_version_before"]
        == calls[0]["result"]["state_version_after"]
    )


def test_backend_failure_stops_and_rolls_back_window(tmp_path, monkeypatch):
    env, task = environment()
    original = env.detectors.advance_window

    def broken(start, end, edges):
        if start > task.start_ns:
            raise RuntimeError("model failure")
        return original(start, end, edges)

    monkeypatch.setattr(env.detectors, "advance_window", broken)
    result = run(env, task, WaitPolicy(), tmp_path)
    assert result["environment"]["counters"]["reason"] == "tool_error"
    assert env.replay.visible.event_ns == task.interval_ns
    assert validate_trace(result["spans"])[-1]["result"]["status"] == "tool_error"


def test_resume_missing_checkpoint_does_not_reset_environment(tmp_path, monkeypatch):
    env, task = environment()

    def forbidden(*args):
        pytest.fail("reset must not run for an invalid resume")

    monkeypatch.setattr(env, "reset", forbidden)
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        AgentRunner(env, WaitPolicy(), tmp_path).run(task, resume=True)


def test_context_implementation_error_is_not_budget_exhaustion(tmp_path):
    class BrokenContext(ContextBuilder):
        def build(self, *args):
            raise ValueError("internal context bug")

    env, task = environment()
    with pytest.raises(ValueError, match="internal context bug"):
        AgentRunner(env, WaitPolicy(), tmp_path, BrokenContext()).run(task)
    assert env.reason != "context_budget"


def test_api_seed_is_part_of_sampling_identity():
    kwargs = dict(
        base_url="https://example.invalid",
        model="fixture",
        snapshot="fixture",
        api_key_env="UNUSED",
    )
    assert (
        APIClient(**kwargs, supports_seed=True, seed=42).policy_hash
        != APIClient(**kwargs, supports_seed=True, seed=2026).policy_hash
    )
    assert (
        APIClient(**kwargs, seed=42).policy_hash
        == APIClient(**kwargs, seed=2026).policy_hash
    )


def test_runner_finalizes_policy_after_context_failure(tmp_path):
    class Policy(WaitPolicy):
        finalized = False

        def finalize(self):
            self.finalized = True

    class BrokenContext(ContextBuilder):
        def build(self, *args):
            raise RuntimeError("context implementation failure")

    env, task = environment()
    policy = Policy()
    with pytest.raises(RuntimeError):
        AgentRunner(env, policy, tmp_path, BrokenContext()).run(task)
    assert policy.finalized


def test_context_limits_are_configurable_and_validated():
    from apt_agent.memory import MemoryController

    env, task = environment()
    builder = ContextBuilder(100000, limits={"hypotheses": 2, "recent_actions": 1})
    context = builder.build(
        env.observe(), MemoryController(task.run_id, task.partition), env.registry
    )
    assert context["selection_limits"]["hypotheses"] == 2
    with pytest.raises(ValueError, match="limits"):
        ContextBuilder(limits={"typo": 10})
    with pytest.raises(ValueError, match="limits"):
        ContextBuilder(limits={"cards": 0})


def test_resume_rejects_changed_settings_before_reset(tmp_path, monkeypatch):
    env, task = environment()
    run(env, task, WaitPolicy(), tmp_path)

    def forbidden(*args):
        pytest.fail("must reject before database/model work")

    monkeypatch.setattr(env, "reset", forbidden)
    with pytest.raises(ValueError, match="context or memory"):
        AgentRunner(env, WaitPolicy(), tmp_path, ContextBuilder(99999)).run(
            task, resume=True
        )


def test_memory_residency_can_be_disabled_without_deleting_memory(
    tmp_path, monkeypatch
):
    from apt_agent.memory import MemoryController

    def forbidden(*args, **kwargs):
        pytest.fail("unapproved TTL must not be applied")

    monkeypatch.setattr(MemoryController, "maintain_lifecycle", forbidden)
    env, task = environment()
    result = AgentRunner(
        env,
        WaitPolicy(),
        tmp_path,
        ContextBuilder(100000),
        memory_lifecycle={"cold_after_ns": None, "archive_after_ns": None},
    ).run(task)
    assert result["environment"]["counters"]["reason"] == "stream_exhausted"


def test_read_only_tools_do_not_copy_detector_state(monkeypatch):
    from tests.test_runtime import call

    env, task = environment()
    before = env.detectors.snapshot()

    def forbidden():
        pytest.fail("read-only tools must not copy all historical scores/model state")

    with monkeypatch.context() as patch:
        patch.setattr(env.detectors, "snapshot", forbidden)
        call(env, "describe_detector", {"template_id": "velox_edge_semantic"})
        assert env.last_result.status == "ok"
        call(
            env,
            "query_detector",
            {
                "detector_id": "velox_edge_semantic",
                "target_scope": task.partition,
                "time_range": {"start": 0, "end": task.interval_ns},
                "top_k": 1,
            },
        )
        assert env.last_result.status == "ok"
    assert env.detectors.snapshot() == before


def test_explicit_resume_after_policy_outage_preserves_prior_attempt(tmp_path):
    class Outage(WaitPolicy):
        def act(self, context, tools):
            raise TimeoutError("temporary outage")

    env, task = environment()
    failed = run(env, task, Outage(), tmp_path)
    assert failed["environment"]["counters"]["decisions"] == 1
    resumed = AgentRunner(env, WaitPolicy(), tmp_path, ContextBuilder(100000)).run(
        task, resume=True
    )
    assert resumed["environment"]["counters"]["reason"] == "stream_exhausted"
    calls = validate_trace(resumed["spans"])
    assert calls[0]["execution_error"]["stage"] == "policy"
    assert len(calls) > 1


@pytest.mark.parametrize(
    "reason,expected_done",
    [("policy_error", False), ("token_budget", True), ("stream_exhausted", True)],
)
def test_worker_retry_uses_authoritative_state_without_resetting_budget(
    tmp_path, reason, expected_done
):
    from env.tool_server import ToolWorker

    env, task = environment()
    worker = ToolWorker(env, task, tmp_path)
    env.invocation(input_tokens=17)
    env.stop(reason)
    state = worker.dispatch("snapshot", {})["result"]
    worker.dispatch("restore", {"state": state, "retry_policy_error": True})
    assert env.done is expected_done
    assert env.decisions == 1 and env.input_tokens == 17


def test_runtime_records_separate_measured_phases(tmp_path):
    from evaluation.system_metrics import summarize_usage

    env, task = environment()
    run(env, task, WaitPolicy(), tmp_path)
    usage = json.loads((tmp_path / "resource_usage.json").read_text())
    _, timing = summarize_usage(usage)
    assert timing["phase_seconds"]["policy"]["count"] == env.decisions
    assert timing["phase_seconds"]["source_read"]["count"] > 0
    assert timing["raw_log_to_graph_seconds"] is None
    assert timing["asynchronous_end_to_end_delay_seconds"] is None
    assert timing["measurement_scope"] == "full_run"


def test_training_diagnostic_is_explicit_and_cannot_enter_test(tmp_path):
    from unittest.mock import patch
    from env.environment import execution_resources
    from env.schemas import EpisodeTask
    from storage import digest

    artifact = {
        "production_data": True,
        "partition": "CADETS_E3",
        "runtime_backend": {"kind": "fixture"},
    }
    path = tmp_path / "artifact.json"
    path.write_text(json.dumps(artifact))
    execution = {
        "profile": "cold_integrated",
        "training_diagnostic": True,
        "timing_evidence": None,
        "hardware_profile": {"fixture": True},
        "concurrency_profile": {"workers": 1, "order": ["fixture"]},
    }
    cfg = {
        "execution": execution,
        "detector_registry": "unused",
        "detector_artifacts": {"fixture": str(path)},
    }
    task = EpisodeTask(
        run_id="r",
        partition="CADETS_E3",
        host="h",
        split_role="agent_train",
        start_ns=0,
        end_ns=900_000_000_000,
        resource_hashes={
            "execution_profile": digest(
                {
                    **execution,
                    "backend_descriptors": {"fixture": artifact["runtime_backend"]},
                }
            )
        },
    )
    with (
        patch("detectors.service.load_public_registry", return_value={"fixture": {}}),
        patch("runtime_metrics.verify_timing_evidence") as verify,
    ):
        assert execution_resources(cfg, task)[0]["timing_evidence"] is None
        verify.assert_not_called()
        with pytest.raises(ValueError, match="Agent-Train"):
            execution_resources(
                cfg, task.model_copy(update={"split_role": "agent_test"})
            )
        with pytest.raises(ValueError, match="Agent-Train"):
            execution_resources(cfg, task.model_copy(update={"partition": "CADETS_E5"}))
        with pytest.raises(ValueError, match="real inference"):
            execution_resources(
                {**cfg, "execution": {**execution, "profile": "warm_cached"}}, task
            )


def test_phase_summary_does_not_sum_parallel_detector_times_as_wall():
    from evaluation.system_metrics import summarize_usage

    _, timing = summarize_usage(
        {
            "detector_window_timings": [
                {
                    "all_detectors_ms": 1000,
                    "source_read_ms": 50,
                    "detectors": [
                        {"detector_id": "a", "total_ms": 800},
                        {"detector_id": "b", "total_ms": 900},
                    ],
                }
            ]
        }
    )
    phases = timing["phase_seconds"]
    assert phases["all_detectors"]["total_seconds"] == 1
    assert phases["a.total"]["total_seconds"] == 0.8
    assert phases["b.total"]["total_seconds"] == 0.9
    assert phases["policy"]["total_seconds"] is None


@pytest.mark.parametrize("snapshot", [None, "provider-version"])
def test_api_model_version_does_not_shadow_checkpoint_method(
    tmp_path, monkeypatch, snapshot
):
    policy = APIClient(
        base_url="https://example.invalid",
        model="fixture",
        snapshot=snapshot,
        api_key_env="UNUSED",
        wire_model="fixture",
        reported_model="fixture",
        version_kind="rolling_api" if snapshot is None else "provider_snapshot",
    )
    monkeypatch.setattr(policy, "act", WaitPolicy().act)
    env, task = environment()
    result = run(env, task, policy, tmp_path)
    assert result["environment"]["counters"]["reason"] == "stream_exhausted"
    assert (
        json.loads((tmp_path / "checkpoint.json").read_text())["policy_state"] is None
    )
    assert policy.model_snapshot == snapshot


def test_bulk_anomaly_cards_remain_retrievable_without_exhausting_context():
    from apt_agent.memory import MemoryController

    env, task = environment()
    memory = MemoryController(task.run_id, task.partition)
    ids = [f"A-{i:03}" for i in range(100)]
    for key in ids:
        memory.anomalies[key] = {
            "anomaly_id": key,
            "node_uuids": ["node-a"],
            "edge_ids": ["edge-" + str(i) for i in range(300)],
        }
    observation = env.observe()
    observation["last_result"] = {
        "anomaly_card_ids": ids,
        "payload": {"cards": list(memory.anomalies.values())},
    }
    context = ContextBuilder(65536, limits={"cards": 3}).build(
        observation, memory, env.registry
    )
    assert 97 <= context["omitted_record_counts"]["cards"] < 100
    assert context["serialized_token_count"] <= 65536
    assert len(memory.anomalies) == 100
    assert observation["last_result"]["payload"]["cards"]


@pytest.mark.parametrize("kind", ["anomalies", "evidence"])
def test_fetched_cards_survive_payload_compaction(kind):
    from apt_agent.memory import MemoryController
    from env.schemas import AnomalyCard
    from tests.test_runtime import call

    env, task = environment()
    if kind == "anomalies":
        card = AnomalyCard(
            anomaly_id="A-1",
            produced_by_call_id="original",
            detector_id="velox_edge_semantic",
            template_id="velox_edge_semantic",
            granularity="node",
            anomaly_view="semantic",
            event_time_min=5,
            event_time_max=5,
            visible_until_exclusive=6,
            raw_score=2,
            calibrated_percentile=1,
            threshold=1,
            node_uuids=["node:a"],
            edge_ids=["edge:0"],
            raw_refs=["edge:0"],
            observation="lead",
            artifact_hash="fixture",
        )
        env.anomalies[card.anomaly_id] = card
        ids = [card.anomaly_id]
        args = {"anomaly_ids": ids}
    else:
        call(
            env,
            "sample_background",
            {"time_range": {"start": 0, "end": 6}, "sample_size": 100},
        )
        ids = list(env.evidence)
        args = {"evidence_ids": ids}
    call(env, "fetch_" + kind, args)
    assert env.last_result.status == "ok"
    memory = MemoryController(task.run_id, task.partition)
    memory.ingest(env)
    observation = env.observe()
    observation["last_result"]["payload"]["padding"] = "x" * 200000
    context = ContextBuilder(100000).build(observation, memory, env.registry)
    assert set(ids) <= context["body"]["L1"]["cards"].keys()
    assert context["body"]["L1"]["observation"]["last_result"]["payload"] == {
        "retrievable_by_id": True
    }
    if kind == "anomalies":
        assert env.anomalies[ids[0]].produced_by_call_id == "original"
    else:
        for key in ids:
            for field in ("nodes", "edges"):
                assert context["body"]["L1"]["cards"][key]["observation"][field] == (
                    memory.evidence[key]["observation"][field]
                )
            assert (
                "retrievable_by_id"
                not in context["body"]["L1"]["cards"][key]["observation"]
            )


def test_background_boundary_is_visible_before_invocation_and_recoverable():
    from env.schemas import ToolCall

    env, task = environment()
    env.decisions = task.background_interval_decisions - 1
    assert env.observe()["background_due"]
    env.invocation()
    env.step(
        ToolCall(
            tool_name="describe_detector",
            arguments={"template_id": "velox_edge_semantic"},
        )
    )
    assert env.last_result.error.startswith("background_monitoring_due:")
    assert env.invalid_streak == 1
    env.invocation()
    env.step(
        ToolCall(
            tool_name="sample_background",
            arguments={"time_range": {"start": 0, "end": 6}, "sample_size": 100},
        )
    )
    assert env.last_result.status == "ok"
    assert env.invalid_streak == 0
    assert not env.observe()["background_due"]


def test_safe_validation_feedback_survives_rejection_without_leaking_details():
    from env.tools import public_validation_error

    env, task = environment()
    action = {"tool_name": "fetch_anomalies", "arguments": {"anomaly_ids": []}}
    message = public_validation_error(ValueError("duplicate decision id"))
    env.reject(action, message)
    assert env.last_result.error == message
    assert "use a new decision_id" in message
    assert (
        public_validation_error(ValueError("secret SQL password=example"))
        == "invalid tool request"
    )


@pytest.mark.parametrize(
    "arguments,message",
    [
        ({"anomaly_ids": ["A-1"], "target_refs": []}, "invalid_target_refs:"),
        ({"anomaly_ids": ["A-1"], "basis_refs": ["A-1"]}, "basis_refs_mismatch:"),
    ],
)
def test_tool_contract_errors_give_correction(arguments, message):
    from env.schemas import ToolCall

    env, task = environment()
    env.invocation()
    env.step(ToolCall(tool_name="fetch_anomalies", arguments=arguments))
    assert env.last_result.status == "invalid"
    assert env.last_result.error.startswith(message)


def test_nonknowledge_level_rejection_has_corrective_feedback():
    from apt_agent.loop import ActionValidator
    from apt_agent.memory import MemoryController
    from env.tools import public_validation_error

    env, task = environment()
    memory = MemoryController(task.run_id, task.partition)
    context = ContextBuilder(100000).build(env.observe(), memory, env.registry)
    response = WaitPolicy().act(context, env.registry)
    response["next_action"]["knowledge_level"] = "observable"
    with pytest.raises(ValueError, match="non-knowledge action") as error:
        ActionValidator().validate(response, context, memory, env)
    assert public_validation_error(error.value).startswith("knowledge_level_mismatch:")
    response["next_action"]["knowledge_level"] = "none"
    ActionValidator().validate(response, context, memory, env)


@pytest.mark.parametrize(
    "internal,prefix",
    [
        ("memory operation unavailable in requested phase", "memory_phase_mismatch:"),
        ("phase requires a focus case", "focus_case_required:"),
    ],
)
def test_phase_feedback_is_specific_and_survives_rpc(internal, prefix):
    from env.tools import public_validation_error

    message = public_validation_error(ValueError(internal))
    assert message.startswith(prefix)
    assert public_validation_error(ValueError(message)) == message


def test_misplaced_target_refs_feedback_omits_untrusted_values():
    from env.schemas import DecisionEnvelope
    from env.tools import public_validation_error
    from pydantic import ValidationError

    response = {
        "decision_id": "d-1",
        "decision_summary": "Query visible anomalies",
        "memory_ops": [],
        "next_action": {
            "tool_name": "query_detector",
            "arguments": {},
            "workflow_phase": "bootstrap",
            "target_level": "window",
            "temporal_scope": "current_window",
            "knowledge_level": "none",
            "target_refs": ["private-value-must-stay-local"],
        },
    }
    with pytest.raises(ValidationError) as error:
        DecisionEnvelope.model_validate(response)
    message = public_validation_error(error.value)
    assert message.startswith("target_refs_location:")
    assert "next_action.arguments" in message
    assert "private-value" not in message


def test_wrapped_contract_error_retains_fixed_public_feedback():
    from pydantic import ValidationError
    from env.tools import public_validation_error

    error = ValidationError.from_exception_data(
        "DecisionEnvelope",
        [
            {
                "type": "value_error",
                "loc": ("next_action",),
                "input": {"secret": "private-value"},
                "ctx": {
                    "error": ValueError(
                        "non-knowledge action must use knowledge_level none"
                    )
                },
            }
        ],
    )
    message = public_validation_error(error)
    assert message.startswith("knowledge_level_mismatch:")
    assert "private-value" not in message


def test_http_failure_records_status_without_request_or_response_secrets(tmp_path):
    from io import BytesIO
    from urllib.error import HTTPError

    class Unavailable(WaitPolicy):
        def act(self, context, tools):
            raise HTTPError(
                "https://private.example/?key=private-secret",
                503,
                "private-response-message",
                {},
                BytesIO(b"private-response-body"),
            )

    env, task = environment()
    failed = run(env, task, Unavailable(), tmp_path)
    assert failed["environment"]["counters"]["reason"] == "policy_error"
    errors = [x["payload"] for x in failed["spans"] if x["kind"] == "execution_error"]
    assert errors == [
        {"stage": "policy", "error_type": "HTTPError", "http_status": 503}
    ]
    assert "private-" not in (tmp_path / "spans.jsonl").read_text()
    resumed = AgentRunner(env, WaitPolicy(), tmp_path, ContextBuilder(100000)).run(
        task, resume=True
    )
    assert resumed["environment"]["counters"]["reason"] == "stream_exhausted"


@pytest.mark.parametrize(
    "phase", ["monitor", "triage", "investigate", "corroborate", "decide"]
)
def test_time_advance_registry_rejects_nonwait_phases(phase):
    from env.tools import PHASE_TOOLS

    env, _ = environment()
    assert "advance_time" not in PHASE_TOOLS[phase.upper()]
    assert env.registry.specs["advance_time"].allowed_phases == ["WAIT"]


def test_time_advance_wait_contract_and_fixed_feedback():
    from apt_agent.loop import ActionValidator
    from apt_agent.memory import MemoryController
    from env.tools import public_validation_error

    env, task = environment()
    memory = MemoryController(task.run_id, task.partition)
    context = ContextBuilder(100000).build(env.observe(), memory, env.registry)
    response = WaitPolicy().act(context, env.registry)
    ActionValidator().validate(response, context, memory, env)
    response["next_action"]["workflow_phase"] = "decide"
    with pytest.raises(ValueError) as error:
        ActionValidator().validate(response, context, memory, env)
    assert public_validation_error(error.value).startswith("tool_phase_mismatch:")
    message = public_validation_error(ValueError("time advance must declare WAIT"))
    assert "workflow_phase=wait" in message
    assert public_validation_error(ValueError(message)) == message
    assert public_validation_error(ValueError("invalid cursor")).startswith(
        "invalid_cursor:"
    )
