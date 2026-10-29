"""Lossless checkpoint restoration with repeated scorer input IDs."""

import tempfile
import unittest
from pathlib import Path

from env.checkpoint_store import BinaryState, BlockStore
from storage import digest
from env.runtime_compat import compatible_settings, receipt


class CheckpointStringTests(unittest.TestCase):
    def test_restore_shares_strings_without_aliasing_containers(self):
        edge = "edge:" + "0123456789abcdef" * 4
        value = {
            "inputs": [[edge, {"edge_id": edge}]],
            "other": [[edge, {"edge_id": edge}]],
            "rows": [{"required": [edge]}, {"required": [edge]}],
        }
        with tempfile.TemporaryDirectory() as folder:
            store = BlockStore(Path(folder), list_items=1)
            ref, _ = store.save(value)
            restored = store.load(ref)
            self.assertEqual(restored, value)
            self.assertEqual(digest(restored), digest(value))
            left, right = restored["inputs"][0], restored["other"][0]
            self.assertIs(left[0], right[0])
            self.assertIs(left[0], left[1]["edge_id"])
            self.assertIsNot(left, right)
            self.assertIsNot(left[1], right[1])
            left[1]["edge_id"] = "changed"
            left.append("new")
            self.assertEqual(right, [edge, {"edge_id": edge}])
            self.assertIsNot(restored["rows"][0], restored["rows"][1])
            self.assertIsNot(
                restored["rows"][0]["required"], restored["rows"][1]["required"]
            )

    def test_prior_unified_journal_settings_validate_before_rollback(self):
        audited = receipt()
        self.assertIsNotNone(audited)
        previous = audited["compatible_runner_commits"][
            "1571bfedabd102f4a475f3b084531aabb91a7535"
        ]
        old = {
            "implementation_hash": previous,
            "formatter_version": "json-tool-calls-v1",
            "model_context": {"max_input_tokens": 23552, "max_output_tokens": 16384},
        }
        new = {**old, "implementation_hash": audited["target_runner_hash"]}
        self.assertTrue(compatible_settings(old, new))
        self.assertFalse(
            compatible_settings({**old, "implementation_hash": "unreviewed"}, new)
        )
        self.assertFalse(
            compatible_settings(
                old, {**new, "model_context": {"max_input_tokens": 20000}}
            )
        )
        self.assertFalse(
            compatible_settings(old, {**new, "formatter_version": "other"})
        )

    def test_binary_unicode_and_independent_loads(self):
        value = {"ids": ["边\u0000é", "边\u0000é"], "blob": BinaryState(b"raw\0bytes")}
        with tempfile.TemporaryDirectory() as folder:
            store = BlockStore(Path(folder), binary_chunk_bytes=3, list_items=1)
            ref, _ = store.save(value)
            first, second = store.load(ref), store.load(ref)
            self.assertEqual(first["ids"], value["ids"])
            self.assertIs(first["ids"][0], first["ids"][1])
            self.assertEqual(first["blob"].data, value["blob"].data)
            first["ids"].clear()
            self.assertEqual(second["ids"], value["ids"])
            self.assertEqual(store.save(second)[0], ref)


if __name__ == "__main__":
    unittest.main()
