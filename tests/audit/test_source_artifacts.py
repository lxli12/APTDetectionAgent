# 回归测试：官方来源元数据与原子产物发布。
"""Independent v3 acceptance checks; no data download, model, or hidden UUID output."""

import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PRIVATE_SOURCE = Path(os.environ.get("APT_PRIVATE_SOURCE_METADATA", ROOT / "PIDSMaker"))
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.datasets import (
    build_split_manifest,
    date_bounds,
    public_partition,
    public_dataset,
)
from preprocessing.datasets import prepare
from storage import ArtifactStore


# 在竞争进程中尝试发布同一产物并回报是否复用。
def publish_once(root, queue):
    store = ArtifactStore(root)
    try:
        with store.build("shared", {"seed": 7}, {}) as (_, work):
            (work / "weights").write_bytes(b"complete payload")
        queue.put("published")
    except FileExistsError:
        queue.put("reused")


# 写入部分载荷后立即退出，模拟发布前进程崩溃。
def crash_before_ready(root):
    store = ArtifactStore(root)
    with store.build("interrupted", {}, {}) as (_, work):
        (work / "partial").write_bytes(b"not a completed artifact")
        os._exit(17)


# 验证固定官方来源、有效划分与公开元数据边界。
class SourceAcceptance(unittest.TestCase):
    # 仅在可选私有来源存在时加载官方划分清单。
    @classmethod
    def setUpClass(cls):
        if not (PRIVATE_SOURCE / "pidsmaker/config/config.py").is_file():
            raise unittest.SkipTest(
                "optional verified official private source metadata is unavailable"
            )
        cls.manifest = build_split_manifest(PRIVATE_SOURCE)

    # 验证有效攻击活动数量符合训练十七个和测试六个的声明。
    def test_effective_campaigns_are_seventeen_and_six(self):
        partitions = self.manifest["partitions"]
        train = [p for p in partitions if p["split_role"] == "agent_train"]
        test = [p for p in partitions if p["split_role"] == "agent_test"]
        self.assertEqual((len(train), len(test)), (8, 4))
        self.assertEqual(sum(len(p["campaigns"]) for p in train), 17)
        self.assertEqual(sum(len(p["campaigns"]) for p in test), 6)
        for field in ("campaign_id", "file_hash"):
            left = {c[field] for p in train for c in p["campaigns"]}
            right = {c[field] for p in test for c in p["campaigns"]}
            self.assertFalse(left & right)

    # 验证公开分区信息不含攻击元数据。
    def test_public_partition_excludes_attack_metadata(self):
        for partition in self.manifest["partitions"]:
            public = public_partition(partition)
            text = json.dumps(public)
            self.assertNotIn("campaigns", public)
            self.assertNotIn("unselected_attack_windows", public)
            self.assertNotIn("attack_start", text)
            self.assertNotIn("attack_end", text)
            self.assertNotIn("Ground_Truth", text)

    # 验证官方美东日期边界按时区正确换算。
    def test_official_eastern_day_boundary_is_not_utc_midnight(self):
        # 2018-04-02 is EDT (UTC-4), fixed by pinned upstream conversion.
        start, end = date_bounds("2018-04-02")
        self.assertEqual(start, 1522641600 * 10**9)
        self.assertEqual(end - start, 86400 * 10**9)

    # 验证元数据归档无需导入上游代码或 Git 检出。
    def test_metadata_archive_needs_no_import_or_git_checkout(self):
        with tempfile.TemporaryDirectory(prefix="apt-private-metadata-") as directory:
            destination = Path(directory) / "private"
            manifest = prepare(
                destination,
                lambda relative: (PRIVATE_SOURCE / relative).read_bytes(),
            )
            self.assertEqual(manifest, self.manifest)
            self.assertFalse((destination / ".git").exists())
            self.assertFalse((destination / "pidsmaker/__init__.py").exists())
            self.assertEqual(destination.stat().st_mode & 0o777, 0o700)
            config = destination / "pidsmaker/config/config.py"
            config.write_text(config.read_text() + "\n# modified local metadata\n")
            with self.assertRaisesRegex(ValueError, "verified official source"):
                build_split_manifest(destination)

    # 验证内置公开元数据匹配官方来源且不泄露标签。
    def test_bundled_public_metadata_matches_official_and_cannot_leak_gt(self):
        for partition in self.manifest["partitions"]:
            data = public_dataset(partition["partition"])
            self.assertNotIn("ground_truth_relative_path", data)
            self.assertNotIn("attack_to_time_window", data)
            self.assertEqual(data["train_dates"], partition["train_dates"])
            self.assertEqual(data["val_dates"], partition["validation_dates"])
            self.assertEqual(data["test_dates"], partition["test_dates"])


# 检验产物损坏、失败恢复、并发发布和依赖失效。
class ArtifactAcceptance(unittest.TestCase):
    # 为每项测试创建独立临时产物仓库。
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="apt-artifact-audit-")
        self.addCleanup(self.tmp.cleanup)
        self.store = ArtifactStore(self.tmp.name)

    # 验证产物读取拒绝损坏内容。
    def test_read_rejects_corrupted_content(self):
        with self.store.build("detector", {"seed": 1}, {}) as (key, work):
            (work / "weights").write_bytes(b"good")
        self.assertEqual(self.store.state(key), "COMPLETE")
        (self.store.path(key) / "weights").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            self.store.read(key)

    # 验证构建失败不发布完成标记且允许重试。
    def test_failure_does_not_publish_ready_and_can_retry(self):
        key = self.store.key("scores", {}, {})
        with self.assertRaises(RuntimeError):
            with self.store.build("scores", {}, {}) as (_, work):
                (work / "part").write_bytes(b"partial")
                raise RuntimeError("simulated scoring failure")
        self.assertEqual(self.store.state(key), "FAILED")
        with self.assertRaises(FileNotFoundError):
            self.store.read(key)
        with self.store.build("scores", {}, {}) as (_, work):
            (work / "part").write_bytes(b"full")
        self.assertEqual(self.store.state(key), "COMPLETE")

    # 验证两个进程竞争时产物只发布一次。
    def test_two_processes_publish_only_once(self):
        context = multiprocessing.get_context("spawn")
        queue = context.Queue()
        workers = [
            context.Process(target=publish_once, args=(self.tmp.name, queue))
            for _ in range(2)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=10)
            if worker.is_alive():
                worker.terminate()
                self.fail("artifact writer did not finish within timeout")
            self.assertEqual(worker.exitcode, 0)
        self.assertCountEqual(
            [queue.get(timeout=2), queue.get(timeout=2)], ["published", "reused"]
        )
        key = self.store.key("shared", {"seed": 7}, {})
        path, _ = self.store.read(key)
        self.assertEqual((path / "weights").read_bytes(), b"complete payload")

    # 验证进程崩溃不发布不完整产物。
    def test_process_crash_never_publishes_partial_artifact(self):
        context = multiprocessing.get_context("spawn")
        worker = context.Process(target=crash_before_ready, args=(self.tmp.name,))
        worker.start()
        worker.join(timeout=10)
        if worker.is_alive():
            worker.terminate()
            self.fail("crash fixture did not exit")
        self.assertEqual(worker.exitcode, 17)
        key = self.store.key("interrupted", {}, {})
        with self.assertRaises(FileNotFoundError):
            self.store.read(key)
        with self.store.build("interrupted", {}, {}) as (_, work):
            (work / "recovered").write_bytes(b"complete")
        path, _ = self.store.read(key)
        self.assertFalse((path / "partial").exists())
        self.assertTrue((path / "recovered").exists())

    # 验证依赖变化只使下游缓存失效。
    def test_dependency_changes_invalidate_only_downstream(self):
        with self.store.build("features", {"version": 1}, {}) as (dep1, work):
            (work / "rows").write_bytes(b"a")
        with self.store.build("features", {"version": 2}, {}) as (dep2, work):
            (work / "rows").write_bytes(b"b")
        self.assertNotEqual(
            self.store.key("detector", {}, {"features": dep1}),
            self.store.key("detector", {}, {"features": dep2}),
        )
        self.store.read(dep1)
        self.store.read(dep2)


# 直接运行本文件时启动命令行入口。
if __name__ == "__main__":
    unittest.main()
