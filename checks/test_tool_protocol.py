"""Published protocol checks; no private datasets, fixtures or model downloads."""

import json
import unittest

import jsonschema

from apt_agent.memory.operations import compile_decision
from apt_agent.policy import parse_decision
from apt_agent.tool_protocol import model_tools, normalize_calls, validation_feedback
from env.tools.feedback import PublicValidationError
from env.tools.registry import default_registry
from env.trace import _trace_decision


class ToolProtocolChecks(unittest.TestCase):
    def setUp(self):
        self.registry = default_registry()
        self.tools = {t["name"]: t for t in model_tools(self.registry)}
        self.context = {"available_tool_names": list(self.tools)}

    def test_memory_and_query_share_call_format(self):
        raw = {
            "decision_summary": "Open from observed evidence",
            "tool_calls": [
                {
                    "name": "open_case",
                    "arguments": {
                        "case_id": "case",
                        "seed_entities": ["node:a"],
                        "evidence_refs": ["EV-a"],
                    },
                },
                {"name": "fetch_evidence", "arguments": {"evidence_ids": ["EV-b"]}},
            ],
        }
        domain, memory_only = normalize_calls(raw, self.context, self.registry)
        decision = compile_decision(domain, self.registry)
        self.assertFalse(memory_only)
        self.assertEqual(decision.memory_ops[0].evidence_refs, ["EV-a"])
        self.assertEqual(decision.next_action.arguments, {"evidence_ids": ["EV-b"]})

    def test_no_forced_query_after_memory(self):
        raw = {
            "tool_calls": [
                {
                    "name": "open_case",
                    "arguments": {
                        "case_id": "case",
                        "seed_entities": ["node:a"],
                        "evidence_refs": ["EV-a"],
                    },
                }
            ]
        }
        domain, memory_only = normalize_calls(raw, self.context, self.registry)
        self.assertTrue(memory_only)
        self.assertEqual(
            compile_decision(domain).next_action.tool_name, "memory_commit"
        )
        self.assertEqual(_trace_decision(raw).next_action.tool_name, "memory_commit")

    def test_new_observations_cannot_support_same_response_memory(self):
        raw = {
            "tool_calls": [
                {"name": "fetch_evidence", "arguments": {}},
                {"name": "close_case", "arguments": {}},
            ]
        }
        with self.assertRaises(PublicValidationError):
            normalize_calls(raw, self.context, self.registry)

    def test_unavailable_and_malformed_tool_selection_is_rejected(self):
        for name in ("invented", [], None):
            with self.subTest(name=name), self.assertRaises(PublicValidationError):
                normalize_calls(
                    {"tool_calls": [{"name": name, "arguments": {}}]},
                    self.context,
                    self.registry,
                )

    def test_memory_input_contract_keeps_required_support(self):
        parameters = self.tools["open_case"]["parameters"]
        jsonschema.validate(
            {"case_id": "c", "seed_entities": ["node:a"], "evidence_refs": ["EV-a"]},
            parameters,
        )
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(
                {"case_id": "c", "seed_entities": ["node:a"]}, parameters
            )

    def test_text_and_qwen_call_tags_keep_same_arguments(self):
        call = {"name": "fetch_evidence", "arguments": {"evidence_ids": ["EV-a"]}}
        plain = parse_decision(json.dumps({"tool_calls": [call]}))
        tagged = parse_decision("<tool_call>" + json.dumps(call) + "</tool_call>")
        self.assertEqual(plain["tool_calls"], tagged["tool_calls"])
        self.assertIn("invalid_raw_response", parse_decision("<tool_call>{}"))

    def test_feedback_uses_model_field_names(self):
        raw = {"tool_calls": [{"name": "open_case", "arguments": {}}]}
        message = validation_feedback(
            PublicValidationError("Invalid field memory_ops.0.evidence_refs"), raw
        )
        self.assertIn("tool_calls.0.arguments.evidence_refs", message)
        self.assertNotIn("memory_ops", message)


if __name__ == "__main__":
    unittest.main()
