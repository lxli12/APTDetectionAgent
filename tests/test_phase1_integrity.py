# 回归测试：产物发布、计时证据与来源完整性。
"""Phase 1 integrity regressions, using no actual dataset or model inference."""

from copy import deepcopy
import pytest
from storage import digest
from storage import ArtifactStore
from runtime_metrics import verify_timing_evidence, WINDOW_NS


# 发布包含单个普通载荷文件的最小产物。
def publish(store):
    with store.build("example", {}, {}) as (key, work):
        (work / "payload").write_text("verified")
    return key


# 验证产物拒绝未列明载荷与符号链接。
def test_unlisted_payload_and_symlinks_are_rejected(tmp_path):
    store = ArtifactStore(tmp_path / "store")
    key = publish(store)
    path = store.path(key)
    (path / "extra").write_text("unregistered")
    with pytest.raises(ValueError, match="inventory"):
        store.read(key)
    (path / "extra").unlink()
    original = (path / "payload").read_text()
    (tmp_path / "external").write_text(original)
    (path / "payload").unlink()
    (path / "payload").symlink_to(tmp_path / "external")
    with pytest.raises(ValueError, match="symbolic"):
        store.read(key)


# 验证已中断发布可被识别并恢复。
def test_abandoned_publication_is_failed_and_recovered(tmp_path):
    store = ArtifactStore(tmp_path)
    key = store.key("example", {}, {})
    store.path(key).with_suffix(".building").touch()
    abandoned = tmp_path / (".building-" + key[7:] + "-dead")
    abandoned.mkdir()
    (abandoned / "partial").write_text("incomplete")
    assert store.state(key) == "FAILED"
    publish(store)
    assert store.state(key) == "COMPLETE"
    assert not abandoned.exists()


# 验证已发布但损坏的元数据不被静默覆盖。
def test_published_but_broken_metadata_is_not_silently_overwritten(tmp_path):
    store = ArtifactStore(tmp_path)
    key = publish(store)
    (store.path(key) / "manifest.json").unlink()
    with pytest.raises(ValueError, match="metadata"):
        publish(store)


# 验证写入者不能发布链接或保留名称的元数据。
def test_writer_cannot_publish_links_or_reserved_metadata(tmp_path):
    store = ArtifactStore(tmp_path / "store")
    external = tmp_path / "external"
    external.write_text("data")
    with pytest.raises(ValueError, match="symbolic"):
        with store.build("link", {}, {}) as (_, work):
            (work / "linked").symlink_to(external)
    with pytest.raises(ValueError, match="reserved"):
        with store.build("metadata", {}, {}) as (_, work):
            (work / "manifest.json").write_text("{}")


# 生成绑定硬件、并发及窗口覆盖的测试计时报告。
def timing_report():
    hardware = {"cpu": "fixture"}
    concurrency = {"workers": 1, "order": ["detector"]}
    hashes = {"detector": "sha256:fixture"}
    report = {
        "schema_version": 1,
        "profile": "cold_integrated",
        "cold_start": True,
        "complete": True,
        "production_data": True,
        "partition": "CLEARSCOPE_E3",
        "hardware_profile": hardware,
        "concurrency_profile": concurrency,
        "artifact_hashes": hashes,
        "expected_windows": [[0, WINDOW_NS]],
        "windows": [
            {
                "window_start_ns": 0,
                "window_end_ns": WINDOW_NS,
                "profile": "cold_integrated",
                "warm_cached": False,
                "all_detectors_ms": 5,
                "detectors": [
                    {
                        "detector_id": "detector",
                        "feature_update_ms": 1,
                        "inference_ms": 1,
                        "state_update_ms": 1,
                        "materialization_ms": 1,
                        "total_ms": 4,
                        "edge_count": 0,
                        "peak_cpu_rss_bytes": 0,
                    }
                ],
            }
        ],
        "equivalence": [
            {
                "window_start_ns": 0,
                "detectors": {
                    "detector": {"passed": True, "cold_rows": 0, "cached_rows": 0}
                },
            }
        ],
    }
    return report, hardware, concurrency, hashes


# 重新计算报告指纹后调用正式计时校验。
def checked(report, hardware, concurrency, hashes, production=False):
    report = deepcopy(report)
    report["report_hash"] = digest(report)
    return verify_timing_evidence(
        report,
        "CLEARSCOPE_E3",
        hashes,
        hardware,
        concurrency,
        require_production=production,
    )


# 验证自报窗口子集不能通过正式计时资格。
def test_self_declared_subset_cannot_pass_production_timing():
    report, hardware, concurrency, hashes = timing_report()
    assert checked(report, hardware, concurrency, hashes)
    with pytest.raises(ValueError, match="every official"):
        checked(report, hardware, concurrency, hashes, True)


# 验证负资源测量值被拒绝。
def test_negative_resource_measurements_are_rejected():
    report, hardware, concurrency, hashes = timing_report()
    report["windows"][0]["detectors"][0]["peak_cpu_rss_bytes"] = -1
    with pytest.raises(ValueError, match="RAM"):
        checked(report, hardware, concurrency, hashes)


# 验证缺失转储不会使部分覆盖被重新标记为完整。
def test_explicit_missing_dumps_do_not_relabel_partial_coverage(tmp_path, monkeypatch):
    from storage import atomic_json, file_hash
    from preprocessing.datasets import source_TRAIN as TRAIN
    from evaluation.ground_truth import coverage_report

    path = tmp_path / "universe.json"
    atomic_json(path, ["node:a"])
    excluded = {"TRACE_E3": "missing dump", "FIVEDIRECTIONS_E5": "missing dump"}
    universes = {
        name: {"path": str(path), "hash": file_hash(path)}
        for name in TRAIN
        if name not in excluded
    }
    monkeypatch.setattr(
        "evaluation.ground_truth.load_ground_truth",
        lambda *args: ({"campaign": {"node:a"}}, {}),
    )
    report = coverage_report("/unused", {}, universes, excluded_partitions=excluded)
    assert report["ok"] and report["verified_partition_count"] == 6
    assert report["declared_partition_count"] == 8
    assert not report["full_split_coverage"] and not report["complete_agent_train"]
    assert report["excluded_partitions"] == excluded
    with pytest.raises(ValueError):
        coverage_report("/unused", {}, universes)
    with pytest.raises(ValueError):
        coverage_report("/unused", {}, universes, split_role="invalid")


# 验证OCR 校准使用有效上游默认值且不缺少键。
def test_ocr_calibration_uses_effective_upstream_default_without_keyerror():
    from types import SimpleNamespace
    from detectors.training import (
        ReconstructionTrainer as ExternalDetectorAdapter,
    )

    adapter = object.__new__(ExternalDetectorAdapter)
    adapter.partition = "CADETS_E3"
    adapter.template = "ocrapt_local_subgraph"
    adapter.profile = {}
    adapter.model = SimpleNamespace(contamination=0.1)
    adapter.score = lambda *args: [1.0, 2.0, 3.0]
    manifest = {
        "partition": "CADETS_E3",
        "split": "validation",
        "feature_extractor_hash": "fixture",
        "feature_view_hash": "fixture",
        "source_snapshot_hash": "fixture",
        "node_uuids": ["node:a"],
    }
    result = adapter.calibrate(None, manifest)
    assert result["threshold"] == pytest.approx(2.8)


# 验证快照审计区分缺失节点与图外节点。
def test_snapshot_audit_distinguishes_absent_and_outside_graph(tmp_path, monkeypatch):
    import evaluation.ground_truth as audit
    from storage import atomic_json, file_hash
    from preprocessing.datasets import (
        source_PIN as PIN,
        source_SOURCE_CONFIG_HASH as SOURCE_CONFIG_HASH,
    )

    dump = tmp_path / "data.dump"
    dump.write_bytes(b"test-only dump")
    source = tmp_path / "source.json"
    atomic_json(
        source,
        {
            "partition": "CADETS_E3",
            "status": "RESTORED_VERIFIED",
            "upstream_commit": PIN,
            "source_config_hash": SOURCE_CONFIG_HASH,
            "database": "fixture",
            "snapshot_id": "fixture",
            "dump_path": str(dump),
            "dump_hash": file_hash(dump),
            "schema": "event_table|timestamp_rec|bigint",
        },
    )
    auth = tmp_path / "credentials.json"
    atomic_json(auth, {"user": "fixture", "password": "fixture"})
    auth.chmod(0o600)
    monkeypatch.setattr(audit, "build_split_manifest", lambda *args: {})
    monkeypatch.setattr(
        audit,
        "load_ground_truth",
        lambda *args: ({"campaign": {"node:a", "node:b", "node:c"}}, {}),
    )
    calls = []

    # 模拟可区分图内、图外与缺失节点的数据库连接。
    class Connection:
        # 检查审计 SQL 并返回预设节点覆盖结果。
        def execute(self, sql, params=None):
            if params is None:
                rows = [("event_table", "timestamp_rec", "bigint")]
            else:
                assert params[-1] == ["a", "b", "c"]
                assert "e.operation=ANY" in sql and "timestamp_rec <" in sql
                rows = [("a", True), ("b", False)]
            from types import SimpleNamespace

            return SimpleNamespace(fetchall=lambda: rows)

    # 向快照审计提供模拟连接与原始查询模板。
    class Adapter:
        SOURCE_DAY_SQL = audit.DatasetAdapter.SOURCE_DAY_SQL
        NODE_SQL = "SELECT fixture"

        # 初始化 Adapter 的依赖与内部状态。
        def __init__(self, *args):
            self.connection = Connection()

        # 记录适配器关闭动作以检查资源清理。
        def close(self):
            calls.append("closed")

    monkeypatch.setattr(audit, "DatasetAdapter", Adapter)
    result = audit.audit(source, auth, "/unused")
    assert result["gt_nodes"] == 3 and result["unmapped_nodes"] == 1
    assert result["outside_mixed_graph"] == 2 and not result["ok"]
    assert calls == ["closed"]
    dump.write_bytes(b"changed")
    with pytest.raises(ValueError, match="dump differs"):
        audit.audit(source, auth, "/unused")


# 验证Agent 与基线使用相同冻结图总体。
def test_agent_and_baseline_share_frozen_graph_population():
    from evaluation.system_metrics import (
        evaluate_run,
        evaluate_node_submission,
    )

    universe = {"node:a", "node:benign"}
    attacks = {
        "visible_campaign": {"node:a", "node:filtered"},
        "filtered_campaign": {"node:other_filtered"},
    }
    agent = evaluate_run(
        universe, attacks, [], [], {"visible_campaign": 0, "filtered_campaign": 0}
    )
    baseline = evaluate_node_submission(universe, attacks, [])
    assert agent["node"] == baseline["node"]
    assert agent["evaluation_scope"] == baseline["evaluation_scope"]
    assert agent["node"]["fn"] == 1
    assert baseline["evaluation_scope"]["original_gt_nodes"] == 3
    assert baseline["evaluation_scope"]["excluded_gt_nodes"] == 2
    assert agent["attack"]["total"] == baseline["attack"]["total"] == 2
    oracle = evaluate_node_submission(universe, attacks, ["node:a"])
    assert oracle["node"]["recall"] == 1
    assert oracle["attack"]["recall"] == 0.5
    with pytest.raises(ValueError, match="outside"):
        evaluate_node_submission(universe, attacks, ["node:filtered"])


# 验证原子写入失败保留旧回执并清理临时文件。
@pytest.mark.parametrize("failure", ["serialization", "sync", "replace"])
def test_atomic_json_failure_preserves_receipt_and_removes_temporary(
    tmp_path, monkeypatch, failure
):
    import storage as common

    destination = tmp_path / "receipt.json"
    common.atomic_json(destination, {"verified": True})
    original = destination.read_bytes()

    # 在发布步骤抛出错误以模拟写入中断。
    def interrupted(*args):
        raise OSError("publication interrupted")

    value = (
        {"value": float("nan")} if failure == "serialization" else {"verified": False}
    )
    if failure == "sync":
        monkeypatch.setattr(common.os, "fsync", interrupted)
    elif failure == "replace":
        monkeypatch.setattr(common.os, "replace", interrupted)
    with pytest.raises(ValueError if failure == "serialization" else OSError):
        common.atomic_json(destination, value)
    assert destination.read_bytes() == original
    assert list(tmp_path.iterdir()) == [destination]


# 验证检测器命令在执行前拒绝非法输出参数。
@pytest.mark.parametrize("command", ["prepare", "verify", "status"])
def test_detector_cli_rejects_output_before_executing(command, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import main as detectorctl

    config = SimpleNamespace(data_root=tmp_path / "data", registry_hash="unused")
    monkeypatch.setattr(detectorctl, "detectorctl_load_config", lambda path: config)
    execute = Mock()
    monkeypatch.setattr(detectorctl, "execute", execute)
    with pytest.raises(SystemExit) as error:
        detectorctl.detectorctl_main(
            [
                command,
                "--config",
                "unused.yaml",
                "--output",
                str(tmp_path / "outside.json"),
            ]
        )
    assert error.value.code == 2
    execute.assert_not_called()
    assert not (tmp_path / "outside.json").exists()


# 验证部署与产物缓存根据活锁而非旧标记报告运行状态。
@pytest.mark.parametrize("existing_failure", [False, True])
def test_deployment_and_cas_report_live_lock_not_stale_marker(
    tmp_path, existing_failure
):
    import fcntl
    from types import SimpleNamespace
    from detectors.training import state

    store = ArtifactStore(tmp_path)
    key = store.key("status-check", {}, {})
    root = store.path(key)
    job = (SimpleNamespace(template_id="fixture"), "CADETS_E3", 12, key, {})
    from storage import detector_result_root, update_run

    config = SimpleNamespace(
        data_root=tmp_path,
        output_root=tmp_path / "result/detectors",
        experiment="fixture",
    )
    run = detector_result_root(tmp_path, "CADETS_E3", "fixture", 12, "fixture")
    update_run(run, status="failed" if existing_failure else "running")
    root.with_suffix(".building").touch()
    if existing_failure:
        root.with_suffix(".failed.json").write_text("{}")
    with (
        root.with_suffix(".lock").open("a") as lock,
        (run / ".prepare.lock").open("a") as preparation_lock,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX)
        fcntl.flock(preparation_lock, fcntl.LOCK_EX)
        assert store.state(key) == "BUILDING"
        assert state(config, job)["status"] == "BUILDING"
    assert store.state(key) == "FAILED"
    assert state(config, job)["status"] == "FAILED"


# 验证PostgreSQL 节点解析严格遵守已可见原始身份。
def test_visible_node_identity_postgres():
    import os
    import pytest

    dsn = os.environ.get("APT_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("native PostgreSQL required")
    import psycopg
    from preprocessing.datasets import DatasetAdapter, Visibility
    from detectors.service import CoreNodeResolver

    with psycopg.connect(dsn) as conn:
        conn.execute(
            "CREATE TEMP TABLE file_node_table (node_uuid text, hash_id text, index_id bigint, path text) ON COMMIT DROP"
        )
        conn.execute(
            "CREATE TEMP TABLE subject_node_table (node_uuid text, hash_id text, index_id bigint, path text, cmd text) ON COMMIT DROP"
        )
        conn.execute(
            "CREATE TEMP TABLE netflow_node_table (node_uuid text, hash_id text, index_id bigint, src_addr text, src_port text, dst_addr text, dst_port text) ON COMMIT DROP"
        )
        conn.execute(
            "CREATE TEMP TABLE event_table (src_index_id text, dst_index_id text, timestamp_rec bigint, operation text) ON COMMIT DROP"
        )
        conn.execute(
            "INSERT INTO subject_node_table VALUES ('dup','h',1,'/process','cmd')"
        )
        conn.execute(
            "INSERT INTO netflow_node_table VALUES ('dup','h',2,'a','1','b','2')"
        )
        conn.execute("INSERT INTO file_node_table VALUES ('f','f',3,'/file')")
        conn.execute(
            "INSERT INTO event_table VALUES ('1','3',0,'read'),('1','3',10,'read'),('2','3',11,'excluded'),('2','3',30,'read')"
        )
        adapter = DatasetAdapter.__new__(DatasetAdapter)
        adapter.connection = conn
        adapter.date_intervals = [(0, 100)]
        adapter.relations = ["read"]
        with pytest.raises(ValueError, match="not visible"):
            adapter.node("node:dup", Visibility(10))
        assert adapter.node("node:dup", Visibility(20)).node_type == "subject"
        assert CoreNodeResolver(adapter)("node:dup", 20)[0] == 1
        assert adapter.node_record("node:dup", Visibility(30))[0] == 1
        with pytest.raises(ValueError, match="ambiguous visible"):
            adapter.node("node:dup", Visibility(31))
        conn.rollback()
