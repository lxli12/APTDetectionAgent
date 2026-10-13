# 回归测试：失败动作和伪造卡片的轨迹质量边界。
import copy
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
for directory in ("src",):
    sys.path.insert(0, str(ROOT / directory))
from tests.fixtures import fixture_environment
from storage import digest
from apt_agent.loop import AgentRunner
from apt_agent.context import ContextBuilder
from learning.trajectory_generation.filter import assess
from env.trace import validate_trace


# 依次产生恢复场景动作以测试轨迹质量边界。
class RecoveryPolicy:
    policy_hash = "quality-fixture"

    # 初始化 RecoveryPolicy 的依赖与内部状态。
    def __init__(self):
        self.index = 0

    # 按测试进度返回预设的错误恢复决策。
    def act(self, context, tools):
        self.index += 1
        now = context["visible_until_exclusive"]
        operations = []
        if self.index == 1:
            name, arguments = "describe_detector", {
                "template_id": "velox_edge_semantic"
            }
        elif self.index == 2:
            name, arguments = "describe_detector", {
                "template_id": "velox_edge_semantic",
            }
        elif self.index in (3, 5):
            name, arguments = "sample_background", {
                "time_range": {"start": 0, "end": now},
                "sample_size": 3,
            }
        else:
            name, arguments = "advance_time", {}
        if self.index == 4:
            # This is an attempted invalid update, never a successful defer/wake.
            operations = [
                {
                    "op": "defer_case",
                    "arguments": {
                        "case_id": "nonexistent",
                        "reason": "wait",
                        "review_at": now + 1,
                    },
                },
                {
                    "op": "resume_case",
                    "arguments": {"case_id": "nonexistent", "reason": "claim wake"},
                },
            ]
        return {
            "decision_id": f"d-{self.index}",
            "decision_summary": "fixture",
            "memory_ops": operations,
            "next_action": {
                "tool_name": name,
                "arguments": arguments,
                "workflow_phase": (
                    "bootstrap"
                    if name in ("describe_detector", "describe_detector")
                    else "wait" if name == "advance_time" else "monitor"
                ),
                "target_level": "window",
                "temporal_scope": "current_window",
                "knowledge_level": "none",
            },
        }


# 检验失败动作与伪造卡片不会获得有效质量认定。
class QualityAcceptance(unittest.TestCase):
    # 运行合成恢复策略并返回真实执行轨迹。
    def trace(self):
        with tempfile.TemporaryDirectory() as path:
            env, task = fixture_environment()
            result = AgentRunner(
                env, RecoveryPolicy(), path, ContextBuilder(token_budget=100000)
            ).run(task)
            return result["spans"]

    # 验证失败的延后恢复动作不计为长期调查能力。
    def test_failed_defer_resume_does_not_claim_long_horizon_skill(self):
        quality = assess(self.trace())
        self.assertEqual(quality["primary_type"], "error_recovery")
        self.assertNotIn("defer_case", quality["skill_tags"])
        self.assertNotIn("resume_case", quality["skill_tags"])
        self.assertFalse(quality["accepted"])
        self.assertEqual(quality["effective_decisions"], 1)

    # 验证重新计算哈希的伪造卡片仍无法通过工具来源检查。
    def test_rehashed_fabricated_card_still_fails_tool_origin_check(self):
        rows = copy.deepcopy(self.trace())
        target = next(
            row for row in rows if row["kind"] == "cards" and row["payload"]["evidence"]
        )
        target["payload"]["evidence"][0]["produced_by_call_id"] = "forged-producer"
        previous = None
        for row in rows:
            row["previous_hash"] = previous
            row["span_hash"] = digest(
                {key: value for key, value in row.items() if key != "span_hash"}
            )
            previous = row["span_hash"]
        with self.assertRaises(ValueError):
            validate_trace(rows)


# 直接运行本文件时启动命令行入口。
if __name__ == "__main__":
    unittest.main()
