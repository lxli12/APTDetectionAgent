# 回归测试：候选特征来源和原始关系度数变换。
"""Feature lineage and original relation-degree transform on tiny public data."""

import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from preprocessing.features import validate_view, nodlink_label


import ast


def upstream_function(path, name, namespace):
    """Reuse a pinned function without running its raw-log/label CLI imports."""
    path = Path(path)
    tree = ast.parse(path.read_text())
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    if len(functions) != 1:
        raise ValueError("pinned upstream function changed")
    scope = dict(namespace)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


# 构造含进程、邻居与方向关系的小型公开特征视图。
def tiny_view():
    return {
        "partition": "CADETS_E3",
        "split": "train",
        "start_ns": 0,
        "end_ns": 20,
        "source_snapshot_hash": "sha256:fixture",
        "relation_vocabulary": ["EVENT_READ", "EVENT_WRITE"],
        "nodes": [
            {
                "node_uuid": "node:p",
                "node_type": "subject",
                "attributes": {"cmd": "program --flag\n$$$true"},
            },
            {
                "node_uuid": "node:f",
                "node_type": "file",
                "attributes": {"path": "/data/input"},
            },
            {
                "node_uuid": "node:q",
                "node_type": "subject",
                "attributes": {"cmd": "peer"},
            },
        ],
        "edges": [
            {
                "edge_id": "edge:1",
                "src_uuid": "node:p",
                "dst_uuid": "node:f",
                "relation": "EVENT_WRITE",
                "event_ns": 10,
                "source_row_key": "1",
            },
            {
                "edge_id": "edge:2",
                "src_uuid": "node:q",
                "dst_uuid": "node:p",
                "relation": "EVENT_READ",
                "event_ns": 15,
                "source_row_key": "2",
            },
        ],
    }


# 验证候选特征的源 UUID 与时间可见性。
@unittest.skipUnless(importlib.util.find_spec("pydantic"), "pydantic unavailable")
class FeatureLineageAcceptance(unittest.TestCase):
    def test_nodlink_keeps_pidsmaker_label_fields(self):
        from env.schemas import Node

        node = Node(
            node_uuid="node:n",
            node_type="netflow",
            attributes={
                "src_addr": "unused",
                "dst_addr": "::ffff:192.0.2.1",
                "dst_port": "443",
            },
        )
        self.assertEqual(nodlink_label(node), "::ffff:192.0.2.1 443")

    # 验证候选视图拒绝测试分区与未来事件。
    def test_candidate_view_rejects_test_partition_and_future_edges(self):
        view = tiny_view()
        view["partition"] = "CADETS_E5"
        with self.assertRaises(ValueError):
            validate_view(view)
        view = tiny_view()
        view["edges"][0]["event_ns"] = 21
        with self.assertRaises(ValueError):
            validate_view(view)


# 用手算参照验证原始关系度数特征变换。
class OCRReferenceOracle(unittest.TestCase):
    # 验证原始度数变换符合手工计算的边方向。
    def test_original_degree_transform_matches_hand_counted_direction(self):
        source = Path(
            os.environ.get("APT_OCR_SOURCE", "/private/tmp/apt-reference/OCR-APT")
        )
        if (
            not (source / "src/encode_to_PyG.py").exists()
            or not importlib.util.find_spec("pandas")
            or not importlib.util.find_spec("sklearn")
        ):
            self.skipTest("pinned OCR source and pandas/sklearn required")
        import pandas as pd
        from sklearn.preprocessing import normalize

        args = SimpleNamespace(
            host="fixed_source_vocabulary",
            dataset="tc3",
            get_timestamps_features=False,
            timestamps_in_minutes=False,
            get_idle_time=False,
            get_cumulative_active_time=False,
            get_lifespan=False,
            fill_with_mean=False,
            normalize_features=True,
        )
        order = upstream_function(
            source / "src/database_config.py", "order_x_features", {}
        )
        extract = upstream_function(
            source / "src/encode_to_PyG.py",
            "feature_engineering",
            {"pd": pd, "normalize": normalize, "args": args, "order_x_features": order},
        )
        frame = pd.DataFrame(
            [
                {
                    "source-id": "p",
                    "destination-id": "f",
                    "edge-type": "EVENT_WRITE",
                    "timestamp": 1,
                },
                {
                    "source-id": "p",
                    "destination-id": "q",
                    "edge-type": "EVENT_READ",
                    "timestamp": 2,
                },
            ]
        )
        result = extract(frame, ["EVENT_READ", "EVENT_WRITE"]).set_index("node_uuid")
        self.assertAlmostEqual(result.loc["p", "out_read"], 2**-0.5)
        self.assertAlmostEqual(result.loc["p", "out_write"], 2**-0.5)
        self.assertEqual(result.loc["f", "in_write"], 1)
        self.assertEqual(result.loc["q", "in_read"], 1)


# 直接运行本文件时启动命令行入口。
if __name__ == "__main__":
    unittest.main()
