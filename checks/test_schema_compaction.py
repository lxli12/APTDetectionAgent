"""Schema compaction must preserve accepted values and all evidence values."""

import copy
import unittest

import jsonschema

from apt_agent.context import compact_schema
from apt_agent.tool_protocol import model_tools
from env.tools.registry import default_registry


class SchemaCompactionChecks(unittest.TestCase):
    def test_string_enum_acceptance_is_identical(self):
        schema = {"type": "string", "enum": ["open", "边", ""], "minLength": 1}
        original = copy.deepcopy(schema)
        compact = compact_schema(schema)
        self.assertNotIn("type", compact)
        self.assertEqual(schema, original)
        for value in ["open", "边", "", "closed", None, True, 1, [], {}]:
            before = jsonschema.Draft202012Validator(schema).is_valid(value)
            after = jsonschema.Draft202012Validator(compact).is_valid(value)
            self.assertEqual(before, after, repr(value))

    def test_only_redundant_string_types_are_removed(self):
        for schema in [
            {"type": "string", "enum": ["a", 1]},
            {"type": "integer", "enum": [1, 2]},
            {"type": "string", "pattern": "^a"},
        ]:
            self.assertEqual(compact_schema(schema), schema)
        tools = model_tools(default_registry())
        compact = compact_schema(tools)

        # Every removed field is precisely the redundant string enum type.
        def compare(old, new):
            if isinstance(old, dict):
                for key in old.keys() - new.keys():
                    self.assertIn(key, {"title", "type"})
                    if key == "type":
                        self.assertEqual(old[key], "string")
                        self.assertTrue(all(isinstance(x, str) for x in old["enum"]))
                for key in new:
                    compare(old[key], new[key])
            elif isinstance(old, list):
                self.assertEqual(len(old), len(new))
                for left, right in zip(old, new):
                    compare(left, right)
            else:
                self.assertEqual(old, new)

        compare(tools, compact)
