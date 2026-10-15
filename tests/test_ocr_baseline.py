"""完整 baseline 的协议隔离、图输入和子图接口回归。"""

from types import SimpleNamespace

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("torch_geometric")
from baseline.ocr_apt.data import masks
from baseline.ocr_apt.features import feature_engineering
from baseline.ocr_apt.subgraphs import SubgraphDetector


def test_normal_validation_does_not_use_evaluation_labels():
    nodes = pd.DataFrame(
        {
            "uuid": ["train", "val", "test", "overlap"],
            "type": ["subject"] * 4,
            "roles": [1, 2, 4, 5],
        }
    )
    a = masks(nodes, "normal_validation", 42, {"test"})
    b = masks(nodes, "normal_validation", 42, {"train", "overlap"})
    assert all(np.array_equal(x.numpy(), y.numpy()) for x, y in zip(a, b))
    assert a[0].tolist() == [True, False, False, False]
    assert a[1].tolist() == [False, True, False, False]
    assert not (a[0] & a[2]).any()


def test_official_split_is_seeded_disjoint_and_stratified():
    nodes = pd.DataFrame(
        {
            "uuid": [str(i) for i in range(200)],
            "type": ["subject"] * 200,
            "roles": [1] * 20 + [4] * 180,
        }
    )
    truth = {str(i) for i in range(20, 60)}
    a = masks(nodes, "official", 42, truth)
    b = masks(nodes, "official", 2026, truth)
    assert a[1].sum() == 27
    assert not (a[0] & a[1]).any() and not (a[1] & a[2]).any()
    assert not np.array_equal(a[1].numpy(), b[1].numpy())
    assert len(set(nodes.loc[a[1].numpy(), "uuid"]) & truth) == 6


def test_relation_features_keep_direction_and_normalization():
    frame = pd.DataFrame(
        [["a", "b", "EVENT_READ", 1000000000], ["a", "c", "EVENT_READ", 3000000000]],
        columns=["source-id", "destination-id", "edge-type", "timestamp"],
    )
    args = SimpleNamespace(
        dataset="tc3",
        host="cadets",
        get_timestamps_features=True,
        get_idle_time=True,
        get_cumulative_active_time=False,
        get_lifespan=False,
        timestamps_in_minutes=False,
        fill_with_mean=False,
        normalize_features=True,
    )
    result = feature_engineering(frame, ["read"], args, ["read"]).set_index("node_uuid")
    assert result.loc["a", "out_read"] == 1
    assert result.loc["b", "in_read"] == 1
    assert np.isfinite(result.to_numpy(dtype=float)).all()


def test_empty_anomalies_produce_no_subgraph(tmp_path):
    import sqlite3

    path = tmp_path / "graph.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript(
            "CREATE TABLE nodes(uuid TEXT,type TEXT,attrs TEXT,roles INTEGER); CREATE TABLE edges(src TEXT,dst TEXT,relation TEXT,ns INTEGER);"
        )
    predictions = pd.DataFrame(
        columns=["node_uuid", "node_type", "prediction", "score", "probability"]
    )
    detector = SubgraphDetector(path, predictions, {"max_edges": 5000}, 42)
    graphs, stats, selected = detector.detect()
    assert not graphs and stats.empty and not selected


def test_actual_model_training_and_independent_test_graph(tmp_path):
    import torch
    from torch_geometric.data import Data
    from baseline.ocr_apt.training import train_models

    n = 24
    generator = torch.Generator().manual_seed(2026)
    graph = Data(
        x=torch.rand(n, 4, generator=generator),
        edge_index=torch.stack([torch.arange(n), torch.roll(torch.arange(n), 1)]),
        edge_attr=torch.zeros(n, dtype=torch.long),
    )
    graph.y = torch.zeros(n, 1, dtype=torch.bool)
    graph.train_mask = torch.arange(n) < 16
    graph.val_mask = torch.arange(n) >= 16
    graph.test_mask = torch.zeros(n, dtype=torch.bool)
    testing = graph.clone()
    testing.test_mask = torch.ones(n, dtype=torch.bool)
    nodes = pd.DataFrame(
        {"uuid": [f"train:{i}" for i in range(n)], "type": ["SUBJECT_PROCESS"] * n}
    )
    testing_nodes = nodes.copy()
    testing_nodes["uuid"] = [f"test:{i}" for i in range(n)]
    config = {
        "min_contamination": 0.001,
        "max_contamination": 0.05,
        "model": {
            "hid_dim": 4,
            "num_layers": 2,
            "epoch": 2,
            "gpu": -1,
            "batch_size": 0,
            "warmup": 2,
        },
    }
    result = train_models(
        graph, nodes, 1, config, 2026, tmp_path, testing, testing_nodes
    )
    assert set(result.node_uuid) == set(testing_nodes.uuid)
    assert graph.active_mask is None if "active_mask" in graph else True
    assert (tmp_path / "model/SUBJECT_PROCESS.pt").exists()
    assert (tmp_path / "training/SUBJECT_PROCESS-loss.png").exists()


def test_missing_investigation_cannot_be_reported_complete(tmp_path):
    import json
    from baseline.ocr_apt.pipeline import completion_status

    (tmp_path / "reports").mkdir()
    status = tmp_path / "reports/status.json"
    status.write_text(json.dumps({"status": "no_investigable_subgraphs"}))
    assert (
        completion_status(tmp_path, "official", 2026)["status"] == "detection_complete"
    )
    status.write_text(json.dumps({"status": "complete"}))
    with pytest.raises(ValueError, match="final report"):
        completion_status(tmp_path, "official", 2026)
    (tmp_path / "reports/final_comprehensive_report.md").write_text("fixture")
    assert completion_status(tmp_path, "official", 2026)["status"] == "complete"
