import importlib.util
import json
from pathlib import Path
import threading
import time
import pytest


@pytest.fixture
def m(tmp_path, monkeypatch):
    s = importlib.util.spec_from_file_location(
        "matrix",
        str(Path(__file__).resolve().parents[1] / "scripts/run_detectors.py"),
    )
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    m.ROOT = tmp_path
    m.BASE = tmp_path
    monkeypatch.setattr(
        m.shutil, "disk_usage", lambda p: type("Disk", (), {"free": 100 * 1024**3})()
    )
    monkeypatch.setattr(m, "parallel_capacity", lambda: True)
    real_sleep = time.sleep
    monkeypatch.setattr(m.time, "sleep", lambda n: real_sleep(0.002))
    return m


def jobs():
    return [
        {"template": t, "config": f"{t}-{i}.json"}
        for t in ["ocr", "nod"]
        for i in range(3)
    ]


def test_pause_never_dispatches(m):
    (m.ROOT / "pause-request.json").write_text("{}")
    m.run_jobs = lambda *a: pytest.fail("dispatched while paused")
    assert m.run_parallel(jobs(), 2) == 0
    assert (
        json.loads((m.ROOT / "status.json").read_text())["status"]
        == "paused_for_user_review"
    )


def test_round_robin_and_two_worker_limit(m):
    seen = []
    active = 0
    peak = 0
    lock = threading.Lock()
    wait = threading.Event()

    def run(js, state):
        nonlocal active, peak
        with lock:
            seen.append(js[0]["template"])
            active += 1
            peak = max(peak, active)
        wait.wait(0.03)
        with lock:
            active -= 1
        return 0

    m.run_jobs = run
    assert m.run_parallel(jobs(), 2) == 0
    assert peak == 2 and seen[:2] == ["ocr", "nod"] and len(seen) == 6


def test_failure_stops_dispatch(m):
    seen = []

    def run(js, state):
        seen.extend(js)
        return 1

    m.run_jobs = run
    assert m.run_parallel(jobs(), 2) == 1
    assert len(seen) == 1


def test_resource_gate_serializes(m):
    m.parallel_capacity = lambda: False
    seen = []
    m.run_jobs = lambda js, state: seen.extend(js) or 0
    assert m.run_parallel(jobs(), 2) == 0
    assert len(seen) == 6


def test_capacity_recovery_before_dispatch(m, monkeypatch):
    free = [40]
    calls = []
    monkeypatch.setattr(
        m.shutil,
        "disk_usage",
        lambda p: type("Disk", (), {"free": free[0] * 1024**3})(),
    )

    def maintain():
        calls.append("maintenance")
        free[0] = 100

    m.maintain_capacity = maintain
    m.run_jobs = lambda js, state: calls.append("job") or 0
    assert m.run_parallel(jobs(), 2) == 0
    assert calls[0] == "maintenance" and calls.count("maintenance") == 1


def test_capacity_stops_when_recovery_insufficient(m, monkeypatch):
    monkeypatch.setattr(
        m.shutil, "disk_usage", lambda p: type("Disk", (), {"free": 40 * 1024**3})()
    )
    calls = []
    m.maintain_capacity = lambda: calls.append("maintenance")
    m.run_jobs = lambda *a: pytest.fail("launched without capacity")
    assert m.run_parallel(jobs(), 2) == 2
    assert calls == ["maintenance"]


@pytest.mark.parametrize("valid", [True, False])
def test_resume_verifies_once_without_retraining(m, monkeypatch, valid):
    from types import SimpleNamespace

    run = m.BASE / "completed"
    run.mkdir()
    (run / "run.json").write_text('{"status": "prepared"}')
    cfg = SimpleNamespace(experiment="test", output_root=m.BASE)
    monkeypatch.setattr(m, "load_config", lambda path: cfg)
    monkeypatch.setattr(m, "detector_result_root", lambda *a, **k: run)
    calls = []

    def verify(config, command, split):
        calls.append(command)
        assert config is cfg and split == "agent_train"
        if not valid:
            raise ValueError("corrupt artifact")

    monkeypatch.setattr(m, "execute", verify)
    monkeypatch.setattr(
        m, "load_deployment", lambda *a: pytest.fail("duplicate verification")
    )
    monkeypatch.setattr(m, "evaluate", lambda path: calls.append("evaluate"))
    monkeypatch.setattr(
        m.subprocess, "Popen", lambda *a, **k: pytest.fail("retraining")
    )
    job = {
        "config": "test.yaml",
        "partition": "CADETS_E3",
        "template": "velox",
        "seed": 2026,
    }
    if valid:
        assert m.run_jobs([job]) == 0
        assert calls == ["verify", "evaluate"]
    else:
        with pytest.raises(ValueError, match="corrupt artifact"):
            m.run_jobs([job])
        assert calls == ["verify"]
