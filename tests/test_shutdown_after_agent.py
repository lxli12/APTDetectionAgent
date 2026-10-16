import json

from ops.autodl.shutdown_after_agent import completion_reason


def test_shutdown_requires_full_stream_and_successful_evaluation(tmp_path):
    job = tmp_path / "job"
    output = tmp_path / "result"
    (job / "logs").mkdir(parents=True)
    output.mkdir()
    for name in ("agent.exit", "evaluation.exit"):
        (job / "logs" / name).write_text("0")
    (output / "metrics.json").write_text('{"node": {}}')
    (output / "final_alerts.json").write_text("[]")
    for reason in ("context_budget", "protocol_invalid_limit", "policy_error"):
        (output / "manifest.json").write_text(
            json.dumps(
                {"done": True, "status": "stopped", "termination_reason": reason}
            )
        )
        assert completion_reason(job, output) == "stream_not_completed"
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "done": True,
                "status": "completed",
                "termination_reason": "stream_exhausted",
            }
        )
    )
    assert completion_reason(job, output) is None
    (job / "logs/evaluation.exit").write_text("1")
    assert completion_reason(job, output) == "execution_or_evaluation_failed"
