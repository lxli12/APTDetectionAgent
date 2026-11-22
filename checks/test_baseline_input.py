"""共享 baseline 输入只用合成图验证身份和目录边界。"""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import sqlite3

from baseline.common import (
    WINDOW_NS,
    baseline_root,
    build_graph_store,
    prepare_shared_store,
    readonly_store,
)
from storage import file_hash
from baseline.native_io import SnapshotConnection, verify_upstream, materialize_graphs
from baseline.native_runtime import (
    freeze_checkpoint,
    check_frozen_checkpoint,
    last_checkpoint,
)


def public_run(tmp_path, partition="CADETS_E3"):
    origin = tmp_path / "source"
    origin.mkdir()
    index = {
        "partition": partition,
        "graph_mode": "fixed",
        "window_ns": WINDOW_NS,
        "source_snapshot_hash": "sha256:" + "1" * 64,
        "frozen_config_hash": "sha256:" + "2" * 64,
        "views": {},
    }
    for number, split in enumerate(("train", "validation", "test")):
        begin = number * WINDOW_NS
        view = {
            "partition": partition,
            "split": split,
            "source_snapshot_hash": index["source_snapshot_hash"],
            "frozen_config_hash": index["frozen_config_hash"],
            "relation_vocabulary": ["EVENT_READ"],
            "start_ns": begin,
            "end_ns": begin + WINDOW_NS,
            "nodes": [
                {
                    "node_uuid": "node:process",
                    "node_type": "subject",
                    "attributes": {
                        "path": "/synthetic/tool",
                        "cmd": "synthetic command",
                    },
                },
                {
                    "node_uuid": "node:file",
                    "node_type": "file",
                    "attributes": {"path": "/synthetic/input"},
                },
            ],
            "edges": [
                {
                    "edge_id": f"edge:{split}",
                    "source_row_key": f"synthetic:{split}",
                    "src_uuid": "node:process",
                    "dst_uuid": "node:file",
                    "relation": "EVENT_READ",
                    "event_ns": begin + 1,
                }
            ],
        }
        path = origin / f"{split}.json"
        path.write_text(json.dumps(view))
        index["views"][split] = [{"path": path.name, "hash": file_hash(path)}]
    path = origin / "feature_views.json"
    path.write_text(json.dumps(index))
    run = tmp_path / "run.json"
    run.write_text(
        json.dumps(
            {
                "artifacts": {
                    "public": {"kind": "feature_source_views", "path": str(origin)},
                }
            }
        )
    )
    return run, path


@pytest.mark.parametrize("partition", ["CADETS_E3", "THEIA_E3"])
def test_shared_input_retains_uuid_events_windows_and_native_bijection(
    tmp_path, partition
):
    run, _ = public_run(tmp_path, partition)
    store = prepare_shared_store(run, partition, tmp_path / "baseline" / partition)
    with readonly_store(store) as db:
        assert db.execute("SELECT uuid,roles FROM nodes ORDER BY uuid").fetchall() == [
            ("node:file", 7),
            ("node:process", 7),
        ]
        assert db.execute(
            "SELECT split,start_ns,end_ns FROM windows ORDER BY id"
        ).fetchall() == [
            (s, n * WINDOW_NS, (n + 1) * WINDOW_NS)
            for n, s in enumerate(("train", "validation", "test"))
        ]
        assert db.execute("SELECT id,uuid FROM native_ids ORDER BY id").fetchall() == [
            (0, "node:file"),
            (1, "node:process"),
        ]
        assert db.execute("SELECT * FROM subject_node_table").fetchone() == (
            "process",
            "process",
            "/synthetic/tool",
            "synthetic command",
            1,
        )
        assert db.execute(
            "SELECT event_uuid,src_index_id,dst_index_id FROM event_table ORDER BY timestamp_rec"
        ).fetchall() == [(f"edge:{s}", 1, 0) for s in ("train", "validation", "test")]
        with pytest.raises(Exception, match="readonly"):
            db.execute("DELETE FROM edges")
    before = store.stat().st_mtime_ns
    assert prepare_shared_store(run, partition, store.parent.parent) == store
    assert store.stat().st_mtime_ns == before


def test_changed_source_and_wrong_partition_are_rejected(tmp_path):
    run, path = public_run(tmp_path)
    with pytest.raises(ValueError, match="partition"):
        prepare_shared_store(run, "THEIA_E3", tmp_path / "baseline")
    (path.parent / "test.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed source"):
        build_graph_store(path, tmp_path / "corrupted.sqlite")


def test_baseline_cannot_write_into_detector_results(tmp_path):
    args = SimpleNamespace(
        data_root=tmp_path,
        output_root=tmp_path / "result/detectors/nested",
        dataset="CADETS_E3",
        system="orthrus",
    )
    with pytest.raises(ValueError, match="detector result tree"):
        baseline_root(args, {})


def test_native_database_bridge_is_readonly_and_preserves_cursor_rows(tmp_path):
    run, _ = public_run(tmp_path)
    store = prepare_shared_store(run, "CADETS_E3", tmp_path / "baseline")
    connection = SnapshotConnection(store)
    try:
        with connection.cursor("native_stream", cursor_factory=object()) as cursor:
            cursor.execute(
                "SELECT node_uuid::text,path FROM file_node_table WHERE index_id=%s",
                (0,),
            )
            assert cursor.fetchone() == {
                "node_uuid": "file",
                "path": "/synthetic/input",
            }
            assert cursor.fetchone() is None
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            connection.cursor().execute("DELETE FROM nodes")
    finally:
        connection.close()


def test_changed_shared_store_is_rejected(tmp_path):
    run, _ = public_run(tmp_path)
    root = tmp_path / "baseline"
    store = prepare_shared_store(run, "CADETS_E3", root)
    with sqlite3.connect(store) as db:
        db.execute("UPDATE nodes SET roles=1")
    with pytest.raises(ValueError, match="store changed"):
        prepare_shared_store(run, "CADETS_E3", root)


def test_final_epoch_selection_and_frozen_weights_are_independent_of_test_metrics(
    tmp_path,
):
    for number in (2, 9, 10):
        checkpoint = tmp_path / "models" / f"model_epoch_{number}"
        checkpoint.mkdir(parents=True)
        (checkpoint / "state_dict.pkl").write_bytes(f"synthetic-{number}".encode())
    epoch, checkpoint = last_checkpoint(tmp_path / "models")
    assert epoch == 10
    frozen = freeze_checkpoint(
        tmp_path, checkpoint, rule="preregistered_last_native_epoch", epoch=epoch
    )
    assert frozen["test_metrics_used_for_selection"] is False
    assert check_frozen_checkpoint(tmp_path) == frozen
    (checkpoint / "state_dict.pkl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed after freezing"):
        check_frozen_checkpoint(tmp_path)


@pytest.mark.parametrize("system", ["orthrus", "velox", "nodlink"])
def test_pinned_upstream_source_inventory(system):
    root = Path(__file__).resolve().parents[1] / "baseline" / system
    manifest = json.loads((root / "SOURCE.json").read_text())
    identity = verify_upstream(root, manifest["revision"])
    assert identity["verified_files"] == len(manifest["files_sha256"])


def test_velox_argument_definitions_load_with_feature_descriptions():
    """直接执行原生参数定义，确保导入成功且说明属于参数而非候选值列表。"""
    root = Path(__file__).resolve().parents[1] / "baseline" / "velox"
    definitions = runpy.run_path(str(root / "pidsmaker/config/config.py"))
    features = definitions["TASK_ARGS"]["preprocessing"]["build_graphs"][
        "node_label_features"
    ]
    for kind, values in {
        "subject": ["type", "path", "cmd_line"],
        "file": ["type", "path"],
        "netflow": ["type", "remote_ip", "remote_port"],
    }.items():
        assert features[kind].type is str
        assert features[kind].vals == values
        assert features[kind].desc


def test_native_graph_conversion_keeps_actual_events_and_separate_roles(tmp_path):
    import datetime
    import torch

    run, index_path = public_run(tmp_path)
    index = json.loads(index_path.read_text())
    for day, split in enumerate(("train", "validation", "test")):
        path = index_path.parent / f"{split}.json"
        view = json.loads(path.read_text())
        begin = day * 86400 * 10**9
        view.update(start_ns=begin, end_ns=begin + WINDOW_NS)
        view["edges"][0]["event_ns"] = begin + 1
        path.write_text(json.dumps(view))
        index["views"][split][0]["hash"] = file_hash(path)
    index_path.write_text(json.dumps(index))
    store = prepare_shared_store(run, "CADETS_E3", tmp_path / "baseline")
    formatter = lambda ns: datetime.datetime.fromtimestamp(
        ns / 1e9, datetime.timezone.utc
    ).isoformat()
    dates = materialize_graphs(
        store,
        tmp_path / "native/graphs",
        {"0": ["file", "/synthetic/input"], "1": ["subject", "synthetic command"]},
        formatter,
        full_dates=True,
        fuse=True,
    )
    assert dates == {
        "train": ["1970-01-01"],
        "validation": ["1970-01-02"],
        "test": ["1970-01-03"],
    }
    manifest = json.loads((tmp_path / "native/public-native-graphs.json").read_text())
    for row in manifest["graphs"]:
        graph = torch.load(row["native_path"], weights_only=False)
        assert list(graph.nodes) == ["1", "0"]
        assert list(graph.edges(data="event_uuid")) == [
            ("1", "0", f"edge:{row['split']}")
        ]
        assert file_hash(row["native_path"]) == row["native_hash"]
