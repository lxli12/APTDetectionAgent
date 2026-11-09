"""Shared-core numerical and visible-input contracts, without dataset claims."""

from copy import deepcopy
import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch_geometric.data import Batch, Data

from baseline.native_runtime import NativeRun, export_edge_score_stream
from baseline.native_io import materialize_graphs, native_nodes
from baseline.common import build_graph_store
from baseline.ocr_apt.subgraphs import score_window_subgraphs
from detectors.artifacts import iter_visible_rows
from detectors.models.ocr_apt import TypedOCRAPTModel
from detectors.training import OCRAPTTrainer
from preprocessing.features.ocr_apt import ocr_features, fit_time_bounds
from checks.test_baseline_input import public_run


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ocr_independent_training_matches_original_graph_update(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")
    data = Data(
        x=torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
        edge_attr=torch.zeros(3, dtype=torch.long),
        node_type=torch.tensor([0, 0, 1]),
    )
    profile = dict(
        gpu=0 if device == "cuda" else -1,
        hid_dim=2,
        num_layers=1,
        num_relations=1,
        epoch=1,
    )
    metadata = dict(node_uuids=["node:a", "node:b", "node:c"])
    trainer = OCRAPTTrainer(".", "CADETS_E3", profile, 42)
    trainer.fit(
        Batch.from_data_list([data]),
        metadata,
        validation=(Batch.from_data_list([data]), metadata),
    )
    reference = TypedOCRAPTModel(**profile)
    for kind in [0, 1]:
        torch.manual_seed(42)
        reference.prototype.in_dim = 2
        sphere = reference.prototype.init_model(**reference.prototype.kwargs)
        optimizer = torch.optim.Adam(sphere.parameters(), lr=0.005)
        optimizer.zero_grad()
        current = data.clone().to(device)
        embedding = sphere(current.x, current.edge_index, current.edge_attr)
        loss, _ = sphere.loss_func(embedding[current.node_type == kind], train=True)
        loss.backward()
        optimizer.step()
        actual = trainer.model.models[str(kind)]
        for a, b in zip(actual.parameters(), sphere.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(actual.c, sphere.c, rtol=0, atol=0)
        torch.testing.assert_close(actual.r, sphere.r, rtol=0, atol=0)
    restored = TypedOCRAPTModel(**profile)
    restored.restore(trainer.model.snapshot())
    torch.testing.assert_close(
        trainer.model.decision_function(data),
        restored.decision_function(data),
        rtol=0,
        atol=0,
    )


def test_time_scaling_is_train_only_and_reverse_relations_are_distinct(tmp_path):
    _, index = public_run(tmp_path)
    train = json.loads((index.parent / "train.json").read_text())
    edge = deepcopy(train["edges"][0])
    edge.update(
        edge_id="edge:second",
        source_row_key="second",
        event_ns=edge["event_ns"] + 2_000_000_000,
    )
    train["edges"].append(edge)
    bounds = fit_time_bounds([train])
    expected, _ = ocr_features(train, bounds)
    future = deepcopy(train)
    future["edges"][1]["event_ns"] += 100_000_000_000
    ocr_features(future, bounds)
    actual, _ = ocr_features(train, bounds)
    torch.testing.assert_close(expected.x, actual.x, rtol=0, atol=0)
    assert actual.x.shape[1] == 5
    assert actual.edge_attr[0] != actual.edge_attr[2]
    assert torch.equal(actual.edge_index[:, :2].flip(0), actual.edge_index[:, 2:])


def test_original_edge_export_retains_exact_event_identity(tmp_path):
    _, index = public_run(tmp_path)
    store = tmp_path / "graph.sqlite"
    build_graph_store(index, store)
    native = native_nodes(store)
    graphs = tmp_path / "native/graphs"
    # One source day per role, as required by the original date-based split API.
    with sqlite3.connect(store) as db:
        for number in range(3):
            offset = number * (86_400_000_000_000 - 900_000_000_000)
            db.execute(
                "UPDATE edges SET ns=ns+? WHERE window_id=?", (offset, number + 1)
            )
            db.execute(
                "UPDATE windows SET start_ns=start_ns+?,end_ns=end_ns+? WHERE id=?",
                (offset, offset, number + 1),
            )
    # Materialization uses the graph-store events, preserving source UUID IDs.
    materialize_graphs(
        store,
        graphs,
        {k: [v["type"], "observed"] for k, v in native.items()},
        lambda ns: pd.Timestamp(ns, unit="ns", tz="UTC").strftime("%Y-%m-%d %H:%M:%S"),
        full_dates=True,
        fuse=True,
    )
    validation, testing = tmp_path / "val", tmp_path / "test"
    validation.mkdir()
    testing.mkdir()
    pd.DataFrame({"loss": [1.0, 2.0]}).to_csv(validation / "scores.csv", index=False)
    pd.DataFrame(
        [
            dict(
                srcnode=1,
                dstnode=0,
                time=172_800_000_000_001,
                edge_type="EVENT_READ",
                loss=3.0,
            )
        ]
    ).to_csv(testing / "scores.csv", index=False)
    context = NativeRun(
        "velox",
        "CADETS_E3",
        42,
        store,
        tmp_path,
        Path("."),
        {},
        "cpu",
        1,
        "all",
        "detector",
    )
    artifact = export_edge_score_stream(
        context, validation, testing, graphs.parent / "public-native-graphs.json", 2.0
    )
    rows = list(iter_visible_rows(artifact, 2**63 - 1))
    assert len(rows) == 1
    assert rows[0]["edge_ids"] == ["edge:test"]
    assert set(rows[0]["node_uuids"]) == {"node:process", "node:file"}
    assert rows[0]["is_anomalous"] is True
    assert rows[0]["percentile"] == 1.0


def test_subgraph_leads_keep_real_membership_and_event_ids():
    settings = {
        "number_of_hops": 1,
        "min_nodes": 3,
        "max_edges": 5000,
        "top_k": 15,
        "expand_2_hop": False,
        "correlate_anomalous_once": True,
        "remove_duplicated_subgraph": True,
        "abnormality_level": "Moderate",
        "top_k_anomalous_subgraphs": 10,
    }
    edges = [
        {
            "src_uuid": "node:a",
            "dst_uuid": "node:b",
            "relation": "EVENT_READ",
            "event_ns": 1,
            "edge_id": "edge:one",
        },
        {
            "src_uuid": "node:a",
            "dst_uuid": "node:c",
            "relation": "EVENT_WRITE",
            "event_ns": 2,
            "edge_id": "edge:two",
        },
    ]
    metadata = {
        "input_edge_ids": ["edge:one", "edge:two"],
        "event_time_min": 1,
        "event_time_max": 2,
        "available_ns": 900_000_000_000,
    }
    scored = [
        {"node_uuids": [uuid], "node_type": "subject", "score": 10.0}
        for uuid in ("node:a", "node:b", "node:c")
    ]
    rows = score_window_subgraphs(
        scored, metadata, edges, settings, 42, {"subject": 1.0}, {"subject": [0.0, 1.0]}
    )
    assert rows
    for row in rows:
        assert set(row["node_uuids"]) == {"node:a", "node:b", "node:c"}
        assert set(row["edge_ids"]) == {"edge:one", "edge:two"}
        assert row["score"] == 3.0
        assert row["is_anomalous"]
