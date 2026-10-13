# 回归测试：独立匹配、告警生命周期与评估指标。
"""Independent tiny exhaustive oracles for v3 matching, lifecycle and reporting."""

from itertools import permutations, product
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from evaluation.system_metrics import (
    evaluate_run,
    evaluate_node_submission,
    incident_reward,
)
from evaluation.system_metrics import maximum_weight_matching, graph_matching
from evaluation.system_metrics import distribution
from evaluation.system_metrics import aggregate_partitions, aggregate_seeds
from evaluation.system_metrics import summarize_usage
from evaluation.system_metrics import score_provisional_snapshots


# 穷举列排列以获得小型匹配问题的独立最优值。
def exhaustive_assignment(matrix):
    if len(matrix) > len(matrix[0]):
        matrix = list(zip(*matrix))
    return max(
        sum(matrix[i][column] for i, column in enumerate(columns))
        for columns in permutations(range(len(matrix[0])), len(matrix))
    )


# 构造带版本和生命周期时间的测试告警。
def alert(identifier, nodes, time, version=1, emitted=None, status="active", edges=()):
    return {
        "alert_id": identifier,
        "case_id": "case-a",
        "status": status,
        "predicted_malicious_nodes": list(nodes),
        "evidence_edges": list(edges),
        "anchor_nodes": [],
        "version": version,
        "emitted_at": time if emitted is None else emitted,
        "updated_at": time,
        "evidence_refs": ["EV-1"],
    }


# 以穷举结果检验匹配算法与奖励边界。
class MatchingOracle(unittest.TestCase):
    # 验证全部三阶二值权重矩阵的最优匹配正确。
    def test_all_binary_three_by_three_matrices(self):
        for bits in product((0, 1), repeat=9):
            matrix = [bits[i : i + 3] for i in (0, 3, 6)]
            pairs = maximum_weight_matching(matrix)
            self.assertEqual(
                sum(matrix[i][j] for i, j in pairs), exhaustive_assignment(matrix)
            )
            self.assertEqual(len({i for i, _ in pairs}), len(pairs))
            self.assertEqual(len({j for _, j in pairs}), len(pairs))

    # 验证随机矩形匹配与穷举参照结果一致。
    def test_random_rectangular_weights_against_exhaustive_oracle(self):
        randomizer = random.Random(415)
        for rows, columns in ((2, 4), (4, 2), (3, 4), (4, 3)):
            for _ in range(25):
                matrix = [
                    [randomizer.uniform(-2, 3) for _ in range(columns)]
                    for _ in range(rows)
                ]
                pairs = maximum_weight_matching(matrix)
                self.assertAlmostEqual(
                    sum(matrix[i][j] for i, j in pairs), exhaustive_assignment(matrix)
                )

    # 验证图匹配优先最大化数量再比较交集。
    def test_graph_cardinality_dominates_large_overlap(self):
        big_attack = set(range(100))
        second_attack = {101}
        # Greedy overlap would consume first alert for the large attack and
        # lose the second match. Maximum cardinality must still return two.
        predictions = [big_attack | second_attack, {0}]
        self.assertEqual(
            graph_matching(predictions, [big_attack, second_attack]), [(0, 1), (1, 0)]
        )

    # 验证软奖励边界与重复告警惩罚符合公式。
    def test_soft_reward_boundaries_and_duplicate_alert_penalty(self):
        self.assertEqual(incident_reward([], []), 1)
        self.assertEqual(incident_reward([{"a"}], []), 0)
        self.assertEqual(incident_reward([], [{"a"}]), 0)
        self.assertEqual(incident_reward([{"a"}], [{"a"}]), 1)
        self.assertAlmostEqual(incident_reward([{"a"}, {"a"}], [{"a"}]), 2 / 3)
        self.assertAlmostEqual(incident_reward([{"a", "b"}], [{"a"}, {"b"}]), 4 / 9)


# 验证告警生命周期、检测延迟和指标汇总协议。
class EvaluationAcceptance(unittest.TestCase):
    # 验证稀疏判断变更向前填充且不重复产生奖励。
    def test_sparse_provisional_mutations_forward_fill_without_new_reward(self):
        snapshots = [
            {"decision_index": 1, "predicted_incidents": [{"a"}]},
            {"decision_index": 3, "predicted_incidents": []},
        ]
        result = score_provisional_snapshots([{"a"}], snapshots, 5)
        self.assertEqual(result["potentials"], [0, 0, 1, 1, 0, 0])
        self.assertEqual(result["deltas"], [0, 1, 0, -1, 0])

    # 验证热启动已有预测不被再次奖励。
    def test_warm_initial_prediction_is_not_rewarded_again(self):
        result = score_provisional_snapshots(
            [{"a"}],
            [{"decision_index": 1, "predicted_incidents": []}],
            3,
            initial_incidents=[{"a"}],
        )
        self.assertEqual(result["potentials"], [1, 1, 0, 0])
        self.assertEqual(result["deltas"], [0, -1, 0])

    # 验证理想预测与空提交的评估边界正确。
    def test_oracle_and_empty_submissions(self):
        universe, attacks = {"a", "b", "c"}, {"attack": {"a"}}
        history = [alert("A", {"a"}, 2 * 900_000_000_000)]
        scored = evaluate_run(
            universe, attacks, history, history, {"attack": 1 * 900_000_000_000}
        )
        self.assertEqual(
            [scored["node"][k] for k in ("tp", "fp", "tn", "fn")], [1, 0, 2, 0]
        )
        self.assertEqual(scored["node"]["mcc"], 1)
        self.assertEqual(scored["streaming"]["ttd_median_seconds"], 900)
        empty = evaluate_run(universe, attacks, [], [], {"attack": 1 * 900_000_000_000})
        self.assertIsNone(empty["node"]["precision"])
        self.assertIsNone(empty["node"]["mcc"])
        self.assertEqual(empty["node"]["f1"], 0)
        self.assertEqual(empty["streaming"]["missed_attacks"], 1)
        self.assertIsNone(empty["streaming"]["ttd_p90_seconds"])

    # 验证覆盖两个攻击的大告警最多匹配一个攻击。
    def test_one_large_alert_hits_two_attacks_but_matches_only_one(self):
        history = [alert("A", {"a", "b", "c"}, 5 * 900_000_000_000)]
        result = evaluate_run(
            {"a", "b", "c"},
            {"g1": {"a"}, "g2": {"b"}},
            history,
            history,
            {"g1": 0, "g2": 0},
        )
        self.assertEqual(result["attack"]["detected"], 2)
        self.assertEqual(result["alert_graph"]["agtp"], 1)
        self.assertEqual(result["alert_graph"]["agfn"], 1)
        self.assertEqual(result["node"]["fp"], 1)

    # 验证删除后重新命中的检测延迟从较晚时间计算。
    def test_ttd_hit_removed_then_readded_starts_later(self):
        history = [
            alert("A", {"a"}, 2 * 900_000_000_000),
            alert("A", {"b"}, 4 * 900_000_000_000, 2, 2 * 900_000_000_000),
            alert("A", {"a"}, 7 * 900_000_000_000, 3, 2 * 900_000_000_000),
        ]
        result = evaluate_run(
            {"a", "b"}, {"g": {"a"}}, [history[-1]], history, {"g": 1 * 900_000_000_000}
        )
        self.assertEqual(result["streaming"]["ttd_min_seconds"], 5400)
        self.assertEqual(result["per_attack_ttd"][0]["alert_version"], 3)

    # 验证撤回告警后不保留旧命中时间。
    def test_retracted_lineage_does_not_preserve_old_detection(self):
        history = [
            alert("A", {"a"}, 2 * 900_000_000_000),
            alert("A", {"a"}, 3 * 900_000_000_000, 2, 2 * 900_000_000_000, "retracted"),
            alert("B", {"a"}, 9 * 900_000_000_000),
        ]
        result = evaluate_run(
            {"a", "b"}, {"g": {"a"}}, [history[-1]], history, {"g": 1 * 900_000_000_000}
        )
        self.assertEqual(result["streaming"]["ttd_min_seconds"], 7200)
        self.assertEqual(result["diagnostics"]["alert_retractions"], 1)

    # 验证持续获得支持的更新告警保留原命中时间。
    def test_continuously_supported_updated_alert_keeps_original_detection(self):
        history = [
            alert("A", {"a", "b"}, 2 * 900_000_000_000),
            alert("A", {"a"}, 4 * 900_000_000_000, 2, 2 * 900_000_000_000),
        ]
        result = evaluate_run(
            {"a", "b"}, {"g": {"a"}}, [history[-1]], history, {"g": 1 * 900_000_000_000}
        )
        self.assertEqual(result["streaming"]["ttd_min_seconds"], 900)

    # 验证不完整或伪造的告警历史被拒绝。
    def test_incomplete_or_forged_history_fails(self):
        latest = alert("A", {"a"}, 4, 2, 2)
        with self.assertRaises(ValueError):
            evaluate_run({"a"}, {"g": {"a"}}, [latest], [latest], {"g": 0})
        history = [alert("A", {"a"}, 2)]
        with self.assertRaises(ValueError):
            evaluate_run(
                {"a", "b"}, {"g": {"a"}}, [alert("A", {"b"}, 2)], history, {"g": 0}
            )

    # 验证未知节点与空真实攻击集合被拒绝。
    def test_unknown_node_and_empty_ground_truth_attack_fail(self):
        with self.assertRaises(ValueError):
            evaluate_node_submission({"a"}, {"g": {"a"}}, {"missing"})
        with self.assertRaises(ValueError):
            evaluate_node_submission({"a"}, {"g": set()}, {"a"})

    # 验证最近秩百分位与证据去重统计正确。
    def test_nearest_rank_percentile_and_evidence_deduplication(self):
        self.assertEqual(distribution(list(range(1, 11)))["p90"], 9)
        edge = {"edge_id": "edge:1", "src_uuid": "a", "dst_uuid": "b"}
        history = [
            alert("A", {"a"}, 900_000_000_000, edges=[edge]),
            alert("B", {"a"}, 900_000_000_000, edges=[edge]),
        ]
        result = evaluate_run({"a", "b"}, {"g": {"a"}}, history, history, {"g": 0})
        self.assertEqual(result["alert_graph"]["total_unique_evidence_nodes"], 2)
        self.assertEqual(result["alert_graph"]["total_unique_evidence_edges"], 1)
        self.assertEqual(result["alert_graph"]["agfp"], 1)

    # 验证节点基线评估不虚构告警分组。
    def test_baseline_does_not_invent_alert_groups(self):
        result = evaluate_node_submission({"a", "b"}, {"g": {"a"}}, {"a"})
        self.assertNotIn("alert_graph", result)
        self.assertNotIn("streaming", result)

    # 验证分区微平均与独立种子聚合正确。
    def test_partition_micro_and_separate_seed_aggregation(self):
        first = evaluate_node_submission({"a", "b"}, {"g": {"a"}}, {"a"})
        second = evaluate_node_submission({"x", "y", "z"}, {"h": {"x", "y"}}, {"z"})
        result = aggregate_partitions([first, second])
        self.assertEqual(
            [result["node_micro"][k] for k in ("tp", "fp", "tn", "fn")], [1, 1, 1, 2]
        )
        seeds = aggregate_seeds({1: first, 2: second})
        self.assertEqual(seeds["metrics"]["node.tp"]["mean"], 0.5)
        self.assertEqual(seeds["metrics"]["node.tp"]["std"], 0.5)

    # 验证不可测 GPU 与 API 成本保留为空值。
    def test_unavailable_gpu_and_api_cost_stay_null(self):
        cost, resource = summarize_usage(
            {
                "policy_decisions": 4,
                "tool_calls_attempted": 3,
                "tool_calls_failed_or_invalid": 1,
                "active_seconds": 2,
                "released_unique_edges": 10,
                "replayed_span_seconds": 900,
                "window_latency_seconds": [2],
            }
        )
        self.assertIsNone(cost["gpu_seconds"])
        self.assertIsNone(cost["api_cost_usd"])
        self.assertEqual(cost["tool_error_rate"], 1 / 3)
        self.assertEqual(resource["effective_edges_per_second"], 5)
        self.assertEqual(resource["real_time_factor"], 2 / 900)


# 直接运行本文件时启动命令行入口。
if __name__ == "__main__":
    unittest.main()
