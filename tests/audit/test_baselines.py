# 回归测试：检测器节点预测转换与无模型协议。
import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from tests.fixtures import fixture_environment
from storage import digest
from detectors.inference import deployed_node_predictions
from tests.helpers.protocol import run_protocol_check


# 检查检测分数转换与无模型工具协议的合同。
class DetectorConversionAndProtocolChecks(unittest.TestCase):
    # 验证超阈值判断严格且必须具有完整输入。
    def test_deployed_threshold_is_strict_and_requires_complete_input(self):
        rows = [
            {
                "node_uuids": ["node:equal"],
                "required_edge_ids": ["edge:a"],
                "event_ns": 1,
                "available_ns": 5,
                "score": 2,
            },
            {
                "node_uuids": ["node:hit"],
                "required_edge_ids": ["edge:b"],
                "event_ns": 2,
                "available_ns": 10,
                "score": 3,
            },
        ]
        artifact = {
            "template_id": "velox_edge_semantic",
            "partition": "fixture",
            "rows": rows,
            "score_hash": digest(rows),
            "weights_hash": "fixture",
            "calibration_hash": "fixture",
            "threshold": 2,
        }
        self.assertEqual(deployed_node_predictions(artifact, 9)["predicted_nodes"], [])
        self.assertEqual(
            deployed_node_predictions(artifact, 10, {"edge:a"})["predicted_nodes"], []
        )
        result = deployed_node_predictions(artifact, 10, {"edge:a", "edge:b"})
        self.assertEqual(result["predicted_nodes"], ["node:hit"])
        self.assertEqual(result["first_available_detection_ns"], {"node:hit": 10})
        self.assertNotIn("alerts", result)

    # 验证无模型协议检查完成相同事件流并遵守预算。
    def test_no_llm_checks_finish_same_stream_and_respect_budget(self):
        for mode in ("scripted", "random"):
            env, task = fixture_environment()
            result = run_protocol_check(env, task, mode, 5)
            self.assertEqual(result["termination_reason"], "stream_exhausted")
            self.assertLessEqual(
                result["counters"]["decisions"], task.budgets.max_policy_decisions
            )
            self.assertTrue(result["node_only"])
            self.assertFalse(result["production_data"])
            self.assertTrue(
                all(
                    row["status"] in {"ok", "not_ready"}
                    for row in result["tool_results"]
                )
            )


# 直接运行本文件时启动命令行入口。
if __name__ == "__main__":
    unittest.main()
