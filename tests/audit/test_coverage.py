# 回归测试：真实标签在固定图总体中的完整覆盖。
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from storage import atomic_json, file_hash
from preprocessing.datasets import source_TRAIN as TRAIN
from evaluation.ground_truth import coverage_report


# 验证真实标签在完整图总体中的覆盖要求。
class CoverageAcceptance(unittest.TestCase):
    # 验证缺失标签 UUID 时直接失败而不丢弃标签。
    def test_missing_gt_uuid_fails_without_dropping_label(self):
        with tempfile.TemporaryDirectory() as directory:
            universe = Path(directory).resolve() / "universe.json"
            atomic_json(universe, ["node:a", "node:b"])
            inputs = {
                name: {"path": str(universe), "hash": file_hash(universe)}
                for name in TRAIN
            }
            with patch(
                "evaluation.ground_truth.load_ground_truth",
                return_value=({"attack": {"node:a", "node:missing"}}, {}),
            ):
                report = coverage_report("/not-read", {}, inputs)
            self.assertFalse(report["ok"])
            self.assertFalse(report["complete_agent_train"])
            self.assertTrue(
                all(
                    row["gt_nodes"] == 2 and row["unmapped_gt_nodes"] == 1
                    for row in report["partitions"]
                )
            )
            inputs.pop(next(iter(inputs)))
            with self.assertRaises(ValueError):
                coverage_report("/not-read", {}, inputs)


# 直接运行本文件时启动命令行入口。
if __name__ == "__main__":
    unittest.main()
