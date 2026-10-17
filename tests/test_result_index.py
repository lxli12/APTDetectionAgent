"""结果实体路径、共享特征与索引回归；不运行模型。"""

import json
import pytest
from storage import ResultStore, detector_result_root, refresh_result_index, update_run


def test_readable_paths_and_reuse(tmp_path):
    first = detector_result_root(tmp_path, "CADETS_E3", "velox_edge_semantic", 12, "p5")
    second = detector_result_root(
        tmp_path, "CADETS_E3", "velox_edge_semantic", 42, "p5"
    )
    assert first == tmp_path / "result/detectors/CADETS_E3/velox/seed-12/p5"
    store = ResultStore(tmp_path / "data/processed", first, "CADETS_E3")
    calls = []

    def build(path):
        calls.append(path)
        (path / "data.bin").write_bytes(b"features")

    key, path = store.materialize("features", {"snapshot": "same"}, {}, build)
    other = ResultStore(store.root, second, "CADETS_E3")
    assert other.materialize("features", {"snapshot": "same"}, {}, build) == (key, path)
    assert len(calls) == 1
    weight, model = store.materialize(
        "detector_weights",
        {"seed": 12},
        {"features": key},
        lambda p: (p / "weights.pt").write_bytes(b"weights"),
    )
    assert model == first / "model/weights"
    assert not any(p.is_symlink() for p in tmp_path.rglob("*"))
    assert not list(first.rglob("manifest.json"))
    (model / "weights.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        store.read(weight)


def test_index_uses_complete_runs(tmp_path):
    run = detector_result_root(tmp_path, "CADETS_E3", "velox", 12, "p5")
    update_run(run, status="prepared", evaluation={"effectiveness": "complete"})
    refresh_result_index(tmp_path)
    index = json.loads((tmp_path / "result/index.json").read_text())
    assert index["prepared_count"] == index["effectiveness_complete_count"] == 1
    assert index["results"][0]["inference_and_realtime"] == "not_measured"


def test_effectiveness_writes_only_one_metric_format(tmp_path):
    from evaluation.detection_metrics import write_effectiveness

    result = {
        "node_metrics": {"TP": 1},
        "false_positive_nodes": ["node:fp"],
        "curve": [{"cards": 0}],
        "first_hit": {},
    }
    write_effectiveness(tmp_path, result)
    assert {p.name for p in tmp_path.iterdir()} == {
        "metrics.json",
        "false-positive-nodes.csv",
    }
    assert "curve" not in json.loads((tmp_path / "metrics.json").read_text())


def test_failed_builder_can_retry_without_partial_model(tmp_path):
    store = ResultStore(tmp_path / "data/processed", tmp_path / "run", "fixture")

    def fail(path):
        (path / "weights.pt").write_bytes(b"partial")
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        store.materialize("detector_weights", {}, {}, fail)
    assert not (tmp_path / "run/model/weights").exists()
    _, model = store.materialize(
        "detector_weights",
        {},
        {},
        lambda p: (p / "weights.pt").write_bytes(b"complete"),
    )
    assert (model / "weights.pt").read_bytes() == b"complete"


# 两个线程同时发布同一路径时，最终文件必须是完整版本且互不删除临时文件。
def test_atomic_json_concurrent_threads_publish_complete_files(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    import storage

    target = tmp_path / "index.json"
    barrier = threading.Barrier(2)
    replace = storage.os.replace
    temporaries = []

    def publish(source, destination):
        temporaries.append(source)
        barrier.wait(timeout=5)
        replace(source, destination)

    monkeypatch.setattr(storage.os, "replace", publish)
    values = [{"writer": i, "rows": list(range(200))} for i in range(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda value: storage.atomic_json(target, value), values))
    assert len(set(temporaries)) == 2
    assert json.loads(target.read_text()) in values
    assert list(tmp_path.iterdir()) == [target]
