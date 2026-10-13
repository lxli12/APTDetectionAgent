# 回归测试：报告网格完整性与跨种子统计隔离。
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from storage import atomic_json
from evaluation.system_metrics import evaluate_node_submission
from evaluation.system_metrics import build_report


# 检查报告种子网格完整性与预测隔离。
class ReportAcceptance(unittest.TestCase):
    # 验证种子网格完整且不跨种子合并预测。
    def test_seed_grid_is_complete_and_never_unions_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {
                "partitions": ["p"],
                "seeds": [1, 2],
                "freeze_hash": "frozen",
                "runs": [],
            }
            for seed, prediction in [(1, ["node:a"]), (2, ["node:b"])]:
                result = evaluate_node_submission(
                    ["node:a", "node:b"], {"g": {"node:a"}}, prediction
                )
                result["metadata"] = {
                    "partition": "p",
                    "seed": seed,
                    "freeze_hash": "frozen",
                    "node_only": True,
                    "execution_profile": "cold_integrated",
                    "warm_cached": False,
                    "hardware_profile": {"id": "fixture"},
                    "concurrency_profile": {"workers": 1},
                }
                path = Path(directory) / f"{seed}.json"
                atomic_json(path, result)
                config["runs"].append(
                    {
                        "configuration": "deployed",
                        "execution_profile": "cold_integrated",
                        "partition": "p",
                        "seed": seed,
                        "metrics": str(path),
                    }
                )
            result = build_report(config)["cold_integrated"][0]["across_seeds"]
            self.assertEqual(result["metrics"]["attack_micro.recall"]["mean"], 0.5)
            self.assertEqual(result["metrics"]["attack_micro.recall"]["std"], 0.5)
            config["runs"].pop()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                build_report(config)


# 直接运行本文件时启动命令行入口。
if __name__ == "__main__":
    unittest.main()
