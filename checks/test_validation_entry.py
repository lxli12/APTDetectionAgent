"""Check the diagnostic entry point without loading model weights or data."""

import json
import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import validation_entry


class EntryPointChecks(unittest.TestCase):
    def test_output_path_and_bounded_runner_setup(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            config = root / "agent.yaml"
            config.write_text(json.dumps({"task": {}, "environment": {}}))
            frontier = {"window": 238}
            env = SimpleNamespace(
                done=False,
                reason=None,
                observe=lambda: {"window": {"release_sequence": frontier["window"]}},
            )

            def stop(reason):
                env.done, env.reason = True, reason

            env.stop = stop
            agent = Mock()
            agent.step.side_effect = lambda: frontier.update(window=239)
            agent.finish.return_value = {}

            def get_agent(*args, **kwargs):
                self.assertIsInstance(kwargs["output"], pathlib.Path)
                return agent

            task_type = Mock()
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "validate",
                        "--config",
                        str(config),
                        "--output",
                        str(root / "out"),
                        "--window-goal",
                        "239",
                    ],
                ),
                patch.multiple(
                    validation_entry,
                    get_model=Mock(
                        return_value=(None, SimpleNamespace(token_budget=23552))
                    ),
                    get_environment=Mock(return_value=env),
                    get_agent=get_agent,
                    EpisodeTask=task_type,
                    attach_file_handler=Mock(),
                    detach_file_handler=Mock(),
                ),
            ):
                validation_entry.main()
            agent.reset.assert_called_once()
            self.assertTrue(agent.reset.call_args.kwargs["resume"])
            self.assertEqual(
                json.loads((root / "out/validation-result.json").read_text())[
                    "termination_reason"
                ],
                "validation_window_limit",
            )
            agent.close.assert_called_once()
            result = json.loads((root / "out/validation-result.json").read_text())
            self.assertEqual(result["window_advance_goal"], 239)
            self.assertFalse((root / "validation-result.json").exists())
            agent.step.assert_called_once()
            agent._save_checkpoint.assert_called_once_with(agent.state)


if __name__ == "__main__":
    unittest.main()
