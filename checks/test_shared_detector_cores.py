"""Shared-core numerical and visible-input contracts, without dataset claims."""

# 模块关系：夹具与模拟输入 → 调用真实实现 → 核验状态、边界和返回合同；通过检查不代表真实攻击检测效果。

from copy import deepcopy
from types import SimpleNamespace
import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch_geometric.data import Batch, Data
from torch_geometric.typing import WITH_PYG_LIB, WITH_TORCH_SPARSE

from baseline.native_runtime import NativeRun, export_edge_score_stream
from baseline.native_io import materialize_graphs, native_nodes
from baseline.common import build_graph_store
from baseline.ocr_apt.data import masks
from baseline.ocr_apt.training import RecordedOCRGCN, train_models
from baseline.ocr_apt.subgraphs import score_window_subgraphs
from config import DetectorSpec, PartitionSource
from detectors import preparation
from detectors.artifacts import iter_visible_rows, verify_score_artifact
from evaluation.detection_metrics import summarize_ranked_scores
from evaluation.system_metrics import comparison_summary
from storage import digest, file_hash
from detectors.models.ocr_apt import OCRAPTModel, TypedOCRAPTModel
from detectors.training import OCRAPTTrainer
from preprocessing.features.ocr_apt import ocr_features, fit_time_bounds
from checks.test_baseline_input import public_run


# 用途：验证 OCR 分类型训练与原生图更新顺序一致。
# 输入：tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
#       device：计算设备或是否强制使用 CPU。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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
        lr=0.005,
        contamination=0.001,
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


# 用途：验证时间缩放仅拟合训练数据且正反关系不混淆。
# 输入：tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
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


# 用途：验证导出的原始边保留精确事件身份。
# 输入：tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_original_edge_export_retains_exact_event_identity(tmp_path):
    _, index = public_run(tmp_path)
    declaration = json.loads(index.read_text())
    origin = int(pd.Timestamp("2018-04-02", tz="UTC").value)
    for number, role in enumerate(("train", "validation", "test")):
        path = index.parent / f"{role}.json"
        view = json.loads(path.read_text())
        begin = origin + number * 86_400_000_000_000
        view.update(start_ns=begin, end_ns=begin + 900_000_000_000)
        view["edges"][0]["event_ns"] = begin + 1
        if role == "test":
            duplicate = {
                **view["edges"][0],
                "event_ns": begin + 2,
                "edge_id": "edge:test-duplicate",
                "source_row_key": "test-duplicate",
            }
            view["edges"].append(duplicate)
        path.write_text(json.dumps(view))
        declaration["views"][role][0]["hash"] = file_hash(path)
    index.write_text(json.dumps(declaration))
    store = tmp_path / "graph.sqlite"
    build_graph_store(index, store)
    native = native_nodes(store)
    graphs = tmp_path / "native/graphs"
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
                time=origin + 2 * 86_400_000_000_000 + 1,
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
    assert rows[0]["required_edge_ids"] == ["edge:test", "edge:test-duplicate"]
    assert rows[0]["event_time_max"] == origin + 2 * 86_400_000_000_000 + 2
    assert set(rows[0]["node_uuids"]) == {"node:process", "node:file"}
    assert rows[0]["is_anomalous"] is True
    assert rows[0]["percentile"] == 1.0


# 用途：生成带真实成员关系的合成局部子图评分记录。
# 输入：reference：只由正常训练数据拟合的参照统计或模型资源。
# 返回：rows。
def subgraph_rows(reference=(0.0, 1.0)):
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
        scored,
        metadata,
        edges,
        settings,
        42,
        {"subject": 1.0},
        {"subject": list(reference)},
    )
    return rows


# 用途：验证子图异常线索保留真实实体成员及事件 ID。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_subgraph_leads_keep_real_membership_and_event_ids():
    rows = subgraph_rows()
    assert rows
    for row in rows:
        assert set(row["node_uuids"]) == {"node:a", "node:b", "node:c"}
        assert set(row["edge_ids"]) == {"edge:one", "edge:two"}
        assert row["score"] == 3.0
        assert row["is_anomalous"]


# 用途：验证子图选择保留原生节点阈值，不伪造校准百分位。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_native_subgraph_decisions_preserve_node_cutoffs_without_fake_ecdf():
    rows = subgraph_rows()
    for row in rows:
        assert row["percentile"] is None
        assert row["threshold"] is None
    artifact = {
        "template_id": "ocr_apt",
        "rows": rows,
        "score_hash": digest(rows),
        "threshold": {"subject": 1.0},
        "fit_split": "train",
        "calibration_split": "validation",
        "weights_hash": "fixture",
        "calibration_hash": "fixture",
    }
    assert verify_score_artifact(artifact)["row_count"] == len(rows)
    report = summarize_ranked_scores(
        [artifact], {"node:a", "node:b", "node:c"}, {"attack": {"node:a"}}
    )
    assert report["node_metrics"]["tp"] == 1
    assert report["node_metrics"]["fp"] == 2
    comparison = comparison_summary(
        rows, rows, threshold=artifact["threshold"], calibration={"subject": [0.0, 1.0]}
    )
    assert comparison["passed"]
    assert comparison["alarm_decisions_equal"]
    assert comparison["max_absolute_error"]["percentile"] is None


# 用途：验证正常训练的时间角色不会按未来测试 UUID 删除节点。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_normal_temporal_roles_do_not_remove_future_test_uuids():
    nodes = pd.DataFrame({"roles": [1 | 4, 2 | 4, 1 | 2 | 4]})
    train, validation, testing = masks(nodes, "normal_validation", 42)
    assert train.tolist() == [True, False, True]
    assert validation.tolist() == [False, True, True]
    assert testing.tolist() == [True, True, True]


# 用途：验证独立验证使用原生 TNR 且不更新模型权重。
# 输入：device：计算设备或是否强制使用 CPU。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_independent_validation_uses_original_tnr_without_updating_weights(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")
    train = Data(
        x=torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
        edge_attr=torch.zeros(3, dtype=torch.long),
        active_mask=torch.ones(3, dtype=torch.bool),
        y=torch.zeros((3, 1), dtype=torch.bool),
    )
    validation = train.clone()
    validation.x = validation.x * 2
    torch.manual_seed(42)
    wrapper = RecordedOCRGCN(
        validation_data=validation,
        gpu=0 if device == "cuda" else -1,
        hid_dim=2,
        num_layers=1,
        num_relations=1,
        contamination=0.001,
    )
    wrapper.in_dim = 2
    wrapper.model = wrapper.init_model(**wrapper.kwargs)
    current = train.clone().to(device)
    with torch.no_grad():
        embedding = wrapper.model(current.x, current.edge_index, current.edge_attr)
        wrapper.model.loss_func(embedding, train=True)
    reference = deepcopy(wrapper.model)
    weights = deepcopy(wrapper.model.state_dict())
    train_embedding = reference(current.x, current.edge_index, current.edge_attr)
    _, scores = reference.loss_func(train_embedding, train=False)
    threshold = float(torch.quantile(scores.detach(), 0.999))
    other = validation.clone().to(device)
    val_embedding = reference(other.x, other.edge_index, other.edge_attr)
    expected = reference.loss_func_val(val_embedding, validation.y, threshold)
    assert wrapper.validate_model(train) == expected
    assert wrapper.model.max_validation_TNR == reference.max_validation_TNR
    assert wrapper.model.counter == reference.counter
    for name, value in weights.items():
        torch.testing.assert_close(
            wrapper.model.state_dict()[name], value, rtol=0, atol=0
        )


def test_whole_graph_baseline_keeps_temporal_uuid_overlap(tmp_path):
    if not (WITH_PYG_LIB or WITH_TORCH_SPARSE):
        pytest.skip("Native NeighborLoader extension required")
    nodes = pd.DataFrame(
        {
            "uuid": [f"node:{i}" for i in range(9)],
            "type": [
                kind
                for kind in ("FILE_OBJECT_FILE", "NetFlowObject", "SUBJECT_PROCESS")
                for _ in range(3)
            ],
        }
    )
    graph = Data(
        x=torch.randn(9, 3, generator=torch.Generator().manual_seed(7)),
        edge_index=torch.tensor([list(range(9)), list(range(1, 9)) + [0]]),
        edge_attr=torch.zeros(9, dtype=torch.long),
        train_mask=torch.ones(9, dtype=torch.bool),
        val_mask=torch.zeros(9, dtype=torch.bool),
        test_mask=torch.zeros(9, dtype=torch.bool),
        y=torch.zeros((9, 1), dtype=torch.bool),
    )
    validation = graph.clone()
    validation.x *= 1.3
    validation.val_mask = torch.ones(9, dtype=torch.bool)
    testing = graph.clone()
    testing.x *= 0.8
    testing.test_mask = torch.ones(9, dtype=torch.bool)
    configuration = {
        "min_contamination": 0.001,
        "max_contamination": 0.05,
        "model": {
            "gpu": -1,
            "hid_dim": 4,
            "num_layers": 1,
            "epoch": 1,
            "visualize": False,
        },
    }
    predictions = train_models(
        graph, nodes, 1, configuration, 42, tmp_path, testing, nodes, validation, nodes
    )
    assert len(predictions) == 9
    for kind in nodes.type.unique():
        record = json.loads((tmp_path / "training" / f"{kind}.json").read_text())
        assert record["training_nodes"] == 3
        assert record["validation_nodes"] == 3
        assert record["train_validation_uuid_overlap"] == 3
        assert record["threshold_source"] == "native_last_training_epoch_scores"
        saved = torch.load(tmp_path / "model" / f"{kind}.pt", weights_only=False)
        assert saved.validation_data is None


# 用途：验证原生推理关闭梯度但不改变实际评分。
# 输入：device：计算设备或是否强制使用 CPU。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_native_prediction_discards_gradients_without_changing_scores(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA runtime required")
    if not (WITH_PYG_LIB or WITH_TORCH_SPARSE):
        pytest.skip("Native NeighborLoader extension required")
    torch.manual_seed(42)
    data = Data(
        x=torch.randn(9, 3),
        edge_index=torch.tensor([list(range(9)), list(range(1, 9)) + [0]]),
        edge_attr=torch.zeros(9, dtype=torch.long),
        active_mask=torch.ones(9, dtype=torch.bool),
    )
    model = RecordedOCRGCN(
        gpu=0 if device == "cuda" else -1,
        hid_dim=4,
        num_layers=1,
        num_relations=1,
        batch_size=9,
        dropout=0,
    )
    model.in_dim = 3
    model.model = model.init_model(**model.kwargs)
    graph = data.clone().to(device)
    with torch.no_grad():
        embedding = model.model(graph.x, graph.edge_index, graph.edge_attr)
        model.model.loss_func(embedding, train=True)
    weights = deepcopy(model.model.state_dict())
    grad_modes = []
    hook = model.model.register_forward_pre_hook(
        lambda *_: grad_modes.append(torch.is_grad_enabled())
    )
    reference = OCRAPTModel.decision_function(model, data.clone())
    assert grad_modes and all(grad_modes)
    grad_modes.clear()
    actual = model.decision_function(data.clone())
    hook.remove()
    assert grad_modes and not any(grad_modes)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for name, value in weights.items():
        torch.testing.assert_close(
            model.model.state_dict()[name], value, rtol=0, atol=0
        )


# 用途：验证常量训练范围的概率尾部处理与原生规则一致。
# 输入：无外部参数，使用函数内明确构造的测试数据。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_constant_train_range_matches_native_positive_tail_probability():
    native = OCRAPTModel(gpu=-1)
    native.decision_score_ = torch.zeros(3)
    assert native._predict_prob(torch.full((3,), 10.0)).tolist() == [1.0, 1.0, 1.0]
    rows = subgraph_rows((0.0, 0.0))
    assert rows
    assert all(row["score"] == 3.0 for row in rows)


# 用途：验证 OCR 准备流程保留明确子图参数。
# 输入：tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
#       monkeypatch：pytest 替换依赖的夹具，测试结束自动还原。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
def test_ocr_preparation_preserves_explicit_subgraph_configuration(
    tmp_path, monkeypatch
):
    spec = DetectorSpec(
        template_id="ocr_apt",
        adapter="detectors.preparation:ReconstructionPreparation",
        supported_partitions=["THEIA_E3"],
        feature_view="source_features",
        seeds=[42],
        output_granularity="local_subgraph",
        parameters={"subgraphs": {"max_edges": 17}},
    )
    source = PartitionSource(
        snapshot_id="test-snapshot",
        dump_hash="sha256:" + "a" * 64,
        source_config_hash="sha256:" + "b" * 64,
    )
    config = SimpleNamespace(
        offline_scoring=False,
        artifact_store=tmp_path,
        data_root=tmp_path,
        output_root=tmp_path,
        experiment="test",
        frozen_inventory=None,
    )
    monkeypatch.setattr(
        preparation, "prepare_source", lambda *args: tmp_path / "index.json"
    )
    monkeypatch.setattr(
        preparation, "prepare_reconstruction_detector", lambda value: value
    )
    selected = preparation.ReconstructionPreparation().prepare(
        spec, "THEIA_E3", 42, source, config, tmp_path / "work"
    )
    assert selected["subgraphs"]["max_edges"] == 17
    assert selected["subgraphs"]["min_nodes"] == 3
    assert spec.parameters["subgraphs"] == {"max_edges": 17}


# 用途：验证原生 ORTHRUS 的准备路径只校准验证图，显式离线模式才推理测试图。
# 输入：score_test 为两种实际执行模式；monkeypatch 省去外部模型与数据库依赖。
# 返回：None；测试图在默认准备时进入 native.test 即失败。
@pytest.mark.parametrize("score_test", [False, True])
def test_native_calibration_does_not_score_test_windows_by_default(
    tmp_path, score_test
):
    from baseline.backends.orthrus import score_detector

    calls = []
    graph = SimpleNamespace(to=lambda device: None)
    cfg = SimpleNamespace(
        detection=SimpleNamespace(
            gnn_testing=SimpleNamespace(_edge_losses_dir=str(tmp_path)),
            evaluation=SimpleNamespace(
                node_evaluation=SimpleNamespace(threshold_method="max")
            ),
        )
    )
    native = SimpleNamespace(
        load_all_datasets=lambda config: ([], [graph], [graph], None, 1),
        get_device=lambda config: "cpu",
        build_model=lambda *args: object(),
        load_model=lambda model, path: model,
        init_database_connection=lambda config: (
            None,
            SimpleNamespace(close=lambda: None),
        ),
        gen_nodeid2msg=lambda cur: {},
        test=lambda graph, data, model, messages, split, *args: calls.append(split),
    )
    evaluation = SimpleNamespace(get_threshold=lambda *args: 2.5)
    assert (
        score_detector(
            cfg, native, evaluation, tmp_path / "model", score_test=score_test
        )
        == 2.5
    )
    assert calls == (["val", "test"] if score_test else ["val"])
