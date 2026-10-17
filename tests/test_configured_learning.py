"""验证配置改变确实传到任务展开与 DEC 信用计算，避免 YAML 参数失效。"""

from learning.rl import planned_worker_tasks
from learning.dec_grpo import trace_credit


def test_rl_worker_grid_uses_configured_epochs_and_group_size():
    task = {
        "run_id": "source",
        "seed": 42,
        "partition": "CADETS_E3",
        "host": "fixture",
        "split_role": "agent_train",
        "start_ns": 0,
        "end_ns": 1800000000000,
        "interval_ns": 900000000000,
        "resource_hashes": {},
    }
    rows = planned_worker_tasks({"epochs": 3, "num_generations": 2}, [{"task": task}])
    assert len(rows) == 6
    assert {r["run_id"] for r in rows} == {
        f"rl-e{e}-p0-g{g}" for e in range(3) for g in range(2)
    }
    assert all(r["seed"] == 42 for r in rows)


def test_dec_parameters_reach_credit_calculation(monkeypatch):
    import learning.dec_grpo

    monkeypatch.setattr(learning.dec_grpo, "validate_trace", lambda spans: None)
    run = {
        "spans": [
            {"kind": "decision_end", "payload": {"result": {}, "decision": {}}}
            for _ in range(2)
        ]
    }
    immediate = trace_credit(run, {"deltas": [0, 1]}, H=0, alpha=0, gamma=0)
    lookback = trace_credit(run, {"deltas": [0, 1]}, H=1, kappa=0.5, alpha=0, gamma=0)
    assert immediate["combined"] == [0, 1]
    assert lookback["combined"] == [0.5, 1]
