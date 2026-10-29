"""The diagnostic handoff must retain every value except the explicit stop."""

import copy
import unittest
from unittest.mock import patch

from ops import continue_validation239 as migration
from storage import digest


class DiagnosticContinuationChecks(unittest.TestCase):
    def fixture(self):
        counters = {
            "done": True,
            "reason": "validation_window_limit",
            "manifest": {"release_sequence": 239, "window_end": 1523547900000000000},
            "exhaustion": {"token": False},
            "calls": 926,
            "input_tokens": 26529837,
        }
        task = {
            "run_id": "cadets-qwen3-8b-cont-20261027",
            "end_ns": 1523678400000000000,
        }
        worker = {
            "format": "shared_worker_state_v3",
            "state": {"counters": counters, "task": task, "evidence": ["all", 123]},
            "ticket": {"signature": "unchanged", "token": "unchanged"},
        }
        checkpoint = {
            "trace_sequence": 839,
            "visible_until_exclusive": 1523547900000000000,
            "environment": {
                "counters": counters,
                "task": task,
                "worker_state_ref": digest(worker),
            },
            "memory": {"cases": ["preserved"]},
            "policy_state": {"rng": [1, 2, 3]},
        }
        return checkpoint, worker

    def apply(self, checkpoint, worker):
        checkpoint["environment"]["worker_state_ref"] = digest(worker)
        with patch.multiple(
            migration, SOURCE_HASH=digest(checkpoint), WORKER_HASH=digest(worker)
        ):
            return migration.release_stop(checkpoint, worker)

    def test_lossless_stop_release(self):
        checkpoint, worker = self.fixture()
        originals = copy.deepcopy((checkpoint, worker))
        active, active_worker = self.apply(checkpoint, worker)
        self.assertEqual((checkpoint, worker), originals)
        self.assertFalse(active["environment"]["counters"]["done"])
        self.assertIsNone(active_worker["state"]["counters"]["reason"])
        restored_worker = copy.deepcopy(active_worker)
        restored_worker["state"]["counters"] = worker["state"]["counters"]
        self.assertEqual(restored_worker, worker)
        restored = copy.deepcopy(active)
        restored["environment"]["counters"] = checkpoint["environment"]["counters"]
        restored["environment"]["worker_state_ref"] = digest(worker)
        self.assertEqual(restored, checkpoint)
        self.assertEqual(
            active["environment"]["worker_state_ref"], digest(active_worker)
        )

    def test_other_stops_or_exhaustion_refused(self):
        for reason in ["stream_exhausted", "context_budget", "policy_error"]:
            checkpoint, worker = self.fixture()
            checkpoint["environment"]["counters"]["reason"] = reason
            with self.assertRaises(ValueError):
                self.apply(checkpoint, worker)
        checkpoint, worker = self.fixture()
        checkpoint["environment"]["counters"]["exhaustion"]["token"] = True
        with self.assertRaises(ValueError):
            self.apply(checkpoint, worker)
        checkpoint, worker = self.fixture()
        with self.assertRaises(ValueError):
            migration.release_stop(checkpoint, worker)


if __name__ == "__main__":
    unittest.main()
