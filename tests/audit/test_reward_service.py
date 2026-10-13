# 回归测试：调查结束后的奖励服务与公开冻结回执。
"""Tiny post-rollout integration fixtures; no model, API, GT or database calls."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
for directory in ("src",):
    sys.path.insert(0, str(ROOT / directory))
from tests.fixtures import fixture_environment
from storage import atomic_json, digest, file_hash
from evaluation.system_metrics import read_completed_run, training_signals
from evaluation.system_metrics import RewardService, _confined_path
from env.tool_server import issue_public_freeze_receipt, verify_public_receipt
from apt_agent.loop import AgentRunner
from apt_agent.context import ContextBuilder


# 提供仅推进时间的合成奖励测试策略。
class WaitPolicy:
    policy_hash = "fixture-policy"

    # 返回无记忆操作的时间推进决策。
    def act(self, context, tools):
        return {
            "decision_id": "d" + str(context["memory_version"]),
            "decision_summary": "No pending case",
            "memory_ops": [],
            "next_action": {
                "tool_name": "advance_time",
                "arguments": {},
                "workflow_phase": "wait",
                "target_level": "window",
                "temporal_scope": "current_window",
                "knowledge_level": "none",
            },
        }


# 验证已完成调查的独立奖励服务合同。
class RewardAcceptance(unittest.TestCase):
    # 在临时目录执行完整合成调查供奖励测试读取。
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="apt-reward-audit-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        env, self.task = fixture_environment()
        self.run_path = self.root / "runs" / self.task.run_id
        AgentRunner(
            env, WaitPolicy(), self.run_path, ContextBuilder(token_budget=100000)
        ).run(self.task)

    # 验证调查轨迹仅在完整结束后评分。
    def test_completed_harness_trace_scores_only_after_end(self):
        run = read_completed_run(self.run_path)
        result = training_signals(
            run, {"attack_elsewhere": {"node:elsewhere"}}, ["node:0", "node:1"]
        )
        self.assertEqual(result["terminal_reward"], 1)
        self.assertEqual(result["deltas"], [0] * len(run["decisions"]))
        self.assertEqual(result["potentials"], [1] * (len(run["decisions"]) + 1))
        self.assertNotIn("attack_elsewhere", json.dumps(result))
        manifest = run["manifest"]
        manifest["done"] = False
        atomic_json(self.run_path / "manifest.json", manifest)
        with self.assertRaises(ValueError):
            read_completed_run(self.run_path)

    # 验证奖励服务拒绝测试划分和无轨迹快照。
    def test_test_split_and_untraced_snapshots_are_rejected(self):
        manifest = json.loads((self.run_path / "manifest.json").read_text())
        manifest["task"]["split_role"] = "agent_test"
        atomic_json(self.run_path / "manifest.json", manifest)
        with self.assertRaises(ValueError):
            read_completed_run(self.run_path)
        manifest["task"]["split_role"] = "agent_train"
        atomic_json(self.run_path / "manifest.json", manifest)
        (self.run_path / "provisional_snapshots.jsonl").write_text(
            json.dumps({"decision_index": 0, "predicted_incidents": []})
        )
        with self.assertRaises(ValueError):
            read_completed_run(self.run_path)

    # 验证奖励服务严格匹配任务并拒绝夹具和越界路径。
    def test_worker_exact_tasks_fixture_rejection_and_no_path_escape(self):
        universe = self.root / "universe.json"
        private = self.root / "private.json"
        atomic_json(universe, ["node:0", "node:1"])
        atomic_json(private, {"fixture_only": True})
        service = RewardService(
            {
                "run_root": str(self.root / "runs"),
                "expected_manifest": str(private),
                "upstream": "/not-read",
                "authorized_tasks": [
                    {
                        "task": self.task.model_dump(),
                        "universe_path": str(universe),
                        "universe_hash": file_hash(universe),
                    }
                ],
            }
        )
        with self.assertRaisesRegex(ValueError, "fixture"):
            service.score(self.run_path)
        service.tasks = {}
        with self.assertRaisesRegex(ValueError, "preregistered"):
            service.score(self.run_path)
        with self.assertRaises(ValueError):
            _confined_path(self.root, self.root / "runs")
        link = self.root / "runs" / "alias"
        link.symlink_to(self.run_path, target_is_directory=True)
        with self.assertRaises(ValueError):
            _confined_path(link, self.root / "runs")

    # 验证修改后的轨迹跨度链被拒绝。
    def test_modified_span_chain_is_rejected(self):
        path = self.run_path / "spans.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[-1]["payload"]["memory_version"] += 1
        path.write_text("\n".join(json.dumps(row) for row in rows))
        with self.assertRaises(ValueError):
            read_completed_run(self.run_path)


# 检查公开冻结回执的身份绑定和私有信息边界。
class PublicReceiptAcceptance(unittest.TestCase):
    # 验证公开回执不含私有路径并绑定运行 UID。
    def test_receipt_contains_no_private_paths_and_binds_uid(self):
        with tempfile.TemporaryDirectory(prefix="apt-receipt-audit-") as directory:
            root = Path(directory).resolve()
            inventory, output = root / "private.json", root / "receipt.json"
            owner, runtime = os.geteuid(), os.geteuid() + 1
            atomic_json(
                inventory,
                {
                    "resources": {
                        "policy_base": {
                            "path": "/secret/model",
                            "files": {"weights": "abc"},
                        },
                        "agent_split_manifest": {
                            "path": "/secret/gt",
                            "files": {"attack": "def"},
                        },
                    }
                },
            )
            with patch(
                "env.tool_server.verify_input_manifest",
                return_value="sha256:fixture",
            ):
                receipt = issue_public_freeze_receipt(inventory, output, runtime)
            self.assertNotIn("/secret", output.read_text())
            self.assertNotIn("agent_split_manifest", receipt["resource_hashes"])
            with patch("env.tool_server.os.geteuid", return_value=runtime):
                self.assertEqual(
                    verify_public_receipt(output, "sha256:fixture", owner), receipt
                )
                with self.assertRaises(ValueError):
                    verify_public_receipt(output, "sha256:other", owner)
                output.chmod(0o666)
                with self.assertRaises(ValueError):
                    verify_public_receipt(output, "sha256:fixture", owner)
                output.chmod(0o644)
                changed = dict(receipt, runtime_uid=runtime + 1)
                changed["receipt_hash"] = digest(
                    {k: v for k, v in changed.items() if k != "receipt_hash"}
                )
                atomic_json(output, changed)
                with self.assertRaises(ValueError):
                    verify_public_receipt(output, "sha256:fixture", owner)


# 直接运行本文件时启动命令行入口。
if __name__ == "__main__":
    unittest.main()


# 验证已完成运行拒绝伪造知识产物。
def test_completed_run_rejects_fabricated_knowledge_artifact(tmp_path):
    env, task = fixture_environment()
    AgentRunner(env, WaitPolicy(), tmp_path, ContextBuilder(token_budget=100000)).run(
        task
    )
    (tmp_path / "knowledge_cards.jsonl").write_text('{"knowledge_id":"fabricated"}\n')
    import pytest

    with pytest.raises(ValueError, match="knowledge artifact"):
        read_completed_run(tmp_path)


# 验证已完成运行拒绝消融身份漂移。
def test_completed_run_rejects_ablation_identity_drift(tmp_path):
    env, task = fixture_environment()
    AgentRunner(env, WaitPolicy(), tmp_path, ContextBuilder(token_budget=100000)).run(
        task
    )
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["ablations"]["disable_memory"] = True
    atomic_json(tmp_path / "manifest.json", manifest)
    import pytest

    with pytest.raises(ValueError, match="resource identity"):
        read_completed_run(tmp_path)
