# 回归测试：证据信用分配与裁剪策略损失。
"""Hand-derived DEC examples, independent of the trace adapter implementation."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from learning.dec_grpo import evidence_credit, advantages
from learning.rl import clipped_objective


# 以手工推导示例验证 DEC 信用和裁剪目标。
class CreditAcceptance(unittest.TestCase):
    # 逐项比较向量长度与近似数值。
    def assertVector(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for left, right in zip(actual, expected):
            self.assertAlmostEqual(left, right)

    # 验证异常线索与证据更新链正确分配信用。
    def test_explicit_anomaly_evidence_update_chain(self):
        result = evidence_credit(
            [0, 0, 1],
            [[], ["EV-1"], []],
            [[], [], ["EV-1"]],
            [["ANOM-1"], [], []],
            [[], ["ANOM-1"], []],
        )
        self.assertVector(result["temporal"], [0.64, 0.8, 1])
        self.assertVector(result["evidence"], [0, 0.8, 0])
        self.assertVector(result["lead"], [0.64, 0, 0])
        self.assertVector(result["combined"], [0.384, 0.56, 0.3])
        self.assertAlmostEqual(sum(result["normalized"]), 0)

    # 验证生产者共享信用且重复获取不成为新生产者。
    def test_producer_credit_is_shared_and_fetch_does_not_become_a_producer(self):
        result = evidence_credit(
            [0, 0, 0, 1],
            [["EV-1"], ["EV-2"], [], []],
            [[], [], [], ["EV-1", "EV-2"]],
            [[], [], [], []],
            [[], [], ["EV-1"], []],
        )
        self.assertVector(result["evidence"], [0.8**3 / 2, 0.8**2 / 2, 0, 0])
        self.assertFalse(
            any(link["producer"] == 2 for link in result["evidence_links"])
        )

    # 验证同一异常的多条引用路径每次更新只奖励一次。
    def test_same_anomaly_multiple_paths_is_rewarded_only_once_per_update(self):
        result = evidence_credit(
            [0, 0, 0, 1],
            [[], ["EV-1"], ["EV-2"], []],
            [[], [], [], ["EV-1", "EV-2"]],
            [["ANOM-1"], [], [], []],
            [[], ["ANOM-1"], ["ANOM-1"], []],
        )
        self.assertVector(result["lead"], [0.8**3, 0, 0, 0])
        matching = [
            link for link in result["anomaly_lead_links"] if link["update"] == 3
        ]
        self.assertEqual(len(matching), 1)
        self.assertEqual(matching[0]["via"], [1, 2])

    # 验证缺少原始证据时不分配异常线索信用。
    def test_missing_raw_evidence_has_no_anomaly_lead_credit(self):
        result = evidence_credit(
            [0, 1], [[], []], [[], []], [["ANOM-1"], []], [[], ["ANOM-1"]]
        )
        self.assertVector(result["lead"], [0, 0])

    # 验证信用时间范围排除过早生产者并保留负增量。
    def test_horizon_excludes_older_producer_and_negative_delta_remains_negative(self):
        result = evidence_credit(
            [0, 0, 0, -1],
            [["EV-1"], [], [], []],
            [[], [], [], ["EV-1"]],
            [[], [], [], []],
            [[], [], [], []],
            H=2,
        )
        self.assertVector(result["temporal"], [0, -0.64, -0.8, -1])
        self.assertVector(result["evidence"], [0, 0, 0, 0])

    # 验证零证据信用退化为标准组内优势。
    def test_zero_credit_reduces_to_standard_group_advantage(self):
        result = evidence_credit([0, 0], [[], []], [[], []], [[], []], [[], []])
        self.assertVector(result["normalized"], [0, 0])
        actual = advantages([0, 1], [result["normalized"], result["normalized"]])
        self.assertVector(actual[0], [-1, -1])
        self.assertVector(actual[1], [1, 1])
        self.assertEqual(advantages([1, 1], [[0], [0]]), [[0], [0]])

    # 验证信用中心化只使用可训练调用。
    def test_centering_uses_only_trainable_calls(self):
        result = evidence_credit(
            [0, 0, 1],
            [[], [], []],
            [[], [], []],
            [[], [], []],
            [[], [], []],
            trainable=[True, False, True],
        )
        self.assertEqual(result["normalized"][1], 0)
        self.assertAlmostEqual(result["normalized"][0] + result["normalized"][2], 0)

    # 验证PPO 屏蔽上下文令牌且裁剪梯度正确。
    def test_ppo_masks_context_tokens_and_has_correct_clipping_gradient(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable in this development interpreter")
        current = torch.tensor([0.0, 0.5, -0.5, 0.7], requires_grad=True)
        old = torch.zeros(4)
        reference = current.detach().clone()
        advantage = torch.tensor([1.0, 1.0, -1.0, 4.0])
        mask = torch.tensor([True, True, True, False])
        loss = clipped_objective(current, old, reference, advantage, mask, beta=0)
        self.assertAlmostEqual(loss.item(), -(1 + 1.2 - 0.8) / 3, places=6)
        loss.backward()
        self.assertAlmostEqual(current.grad[0].item(), -1 / 3, places=6)
        self.assertEqual(current.grad[1].item(), 0)
        self.assertEqual(current.grad[2].item(), 0)
        self.assertEqual(current.grad[3].item(), 0)


# 直接运行本文件时启动命令行入口。
if __name__ == "__main__":
    unittest.main()
