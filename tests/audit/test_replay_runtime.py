# 回归测试：时间前缀、预算、分页及快照恢复。
"""Adversarial time-prefix, budget and pagination/resume contract tests."""

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from env.schemas import Budgets, Edge, EpisodeTask, Node, ToolCall
from tests.fixtures import FixtureDatasetAdapter
from detectors.service import FrozenDetectorRegistry
from env.environment import APTStreamEnv

WINDOW = 900_000_000_000


# 构建带预算与同时间戳事件的测试回放环境。
def environment(budgets=None):
    nodes = [Node(node_uuid=f"node:{i}", node_type="subject") for i in range(5)]
    edges = [
        Edge(
            edge_id=f"edge:{i}",
            src_uuid="node:0",
            dst_uuid=f"node:{i}",
            relation="EVENT_WRITE",
            event_ns=1,
            source_row_key=str(i),
        )
        for i in range(1, 5)
    ]
    env = APTStreamEnv(
        FixtureDatasetAdapter("fixture", nodes, edges),
        FrozenDetectorRegistry("fixture", {}),
    )
    task = EpisodeTask(
        run_id="audit-run",
        partition="fixture",
        host="host",
        split_role="agent_train",
        start_ns=0,
        end_ns=2 * WINDOW,
        budgets=budgets or Budgets(),
        resource_hashes={},
    )
    env.reset(task)
    return env, task


# 登记策略调用后执行工具，并返回最后结果。
def call(env, name, arguments):
    env.invocation()
    env.step(ToolCall(tool_name=name, arguments=arguments))
    return env.last_result


# 验证时间前缀、预算、分页与恢复的对抗场景。
class RuntimeAcceptance(unittest.TestCase):
    # 验证相同时间戳的事件一起释放。
    def test_equal_timestamps_release_together(self):
        env, _ = environment()
        result = call(
            env,
            "sample_background",
            {"time_range": {"start": 0, "end": WINDOW}, "sample_size": 100},
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(
            env.evidence[result.evidence_card_ids[0]].edge_ids,
            ["edge:1", "edge:2", "edge:3", "edge:4"],
        )
        self.assertEqual(env.replay.visible.event_ns, WINDOW)
        call(env, "advance_time", {})
        self.assertEqual(env.replay.visible.event_ns, 2 * WINDOW)
        self.assertEqual(env.replay.batch, [])

    # 验证未来时间和未观察节点查询被拒绝。
    def test_future_time_and_unobserved_node_are_rejected(self):
        env, _ = environment()
        result = call(
            env,
            "sample_background",
            {"time_range": {"start": 0, "end": WINDOW + 1}, "sample_size": 1},
        )
        self.assertEqual(result.status, "invalid")
        self.assertEqual(env.observed_nodes, set())
        result = call(
            env,
            "inspect_entity",
            {"node_uuid": "node:2", "time_range": {"start": 0, "end": WINDOW}},
        )
        self.assertEqual(result.status, "invalid")

    # 验证检索超预算在暴露卡片前被拒绝。
    def test_retrieval_budget_rejects_before_exposing_cards(self):
        env, _ = environment(budgets=Budgets(max_unique_edges_retrieved=1))
        result = call(
            env,
            "sample_background",
            {"time_range": {"start": 0, "end": 2}, "sample_size": 4},
        )
        self.assertEqual(result.status, "budget_exceeded")
        self.assertEqual(result.payload, {})
        self.assertEqual(env.evidence, {})
        self.assertEqual(env.observed_edges, set())
        self.assertTrue(env.done)

    # 验证参数合同错误计为无效尝试。
    def test_argument_schema_failure_is_an_invalid_attempt(self):
        env, _ = environment()
        result = call(env, "query_detector", {"top_k": 1000})
        self.assertEqual(result.status, "invalid")
        self.assertEqual(env.calls, 1)
        self.assertEqual(env.failed, 1)

    # 验证分页游标在快照恢复后仍可使用。
    def test_pagination_cursor_survives_snapshot_resume(self):
        env, task = environment()
        call(
            env,
            "sample_background",
            {"time_range": {"start": 0, "end": 2}, "sample_size": 1},
        )
        args = {"node_uuid": "node:0", "time_range": {"start": 0, "end": 2}, "limit": 1}
        first = call(env, "get_entity_timeline", args)
        self.assertTrue(first.page["truncated"])
        snapshot = env.snapshot()
        resumed, _ = environment()
        resumed.restore(snapshot)
        second = call(
            resumed, "get_entity_timeline", {**args, "cursor": first.page["cursor"]}
        )
        self.assertEqual(second.status, "ok")
        self.assertEqual(
            resumed.evidence[second.evidence_card_ids[0]].edge_ids, ["edge:2"]
        )

    # 验证重复获取事实保留原始生产者。
    def test_repeated_fact_fetch_preserves_original_producer(self):
        env, _ = environment()
        first = call(
            env,
            "sample_background",
            {"time_range": {"start": 0, "end": 2}, "sample_size": 1},
        )
        evidence_id = first.evidence_card_ids[0]
        result = call(env, "fetch_evidence", {"evidence_ids": [evidence_id]})
        self.assertEqual(result.evidence_card_ids, [])
        self.assertEqual(
            result.payload["cards"][0]["produced_by_call_id"], first.call_id
        )
        self.assertEqual(len(env.evidence), 1)


# 直接运行本文件时启动命令行入口。
if __name__ == "__main__":
    unittest.main()
