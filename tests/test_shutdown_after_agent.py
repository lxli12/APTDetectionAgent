# 检查只有完整调查与独立评价成功才允许自动关机。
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


def test_shutdown_executes_platform_shell_script_only_when_ready(monkeypatch, tmp_path):
    import sys
    from ops.autodl import shutdown_after_agent as module

    calls = []
    monkeypatch.setattr(
        sys,
        "argv",
        ["shutdown", "--job", str(tmp_path), "--output", str(tmp_path), "--execute"],
    )
    monkeypatch.setattr(
        module, "completion_reason", lambda *args: "stream_not_completed"
    )
    monkeypatch.setattr(module.os, "sync", lambda: calls.append("sync"))
    monkeypatch.setattr(
        module.subprocess, "run", lambda argv, check: calls.append(argv)
    )
    assert module.main() == 2
    assert calls == []
    monkeypatch.setattr(module, "completion_reason", lambda *args: None)
    assert module.main() == 0
    assert calls == ["sync", ["/bin/bash", "/usr/bin/shutdown"]]
