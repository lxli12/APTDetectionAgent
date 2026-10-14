"""验证统一早停边界、最佳权重恢复及验证随机状态隔离；不是模型实验。"""

import json
import random
import pytest

from detectors.training import (
    early_stopping_config,
    ValidationStop,
    validation_rng,
)


def test_patience_five_restores_best_weights_and_ocr_state(tmp_path):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(1, 1)
    stopper = ValidationStop(
        tmp_path, early_stopping_config({"patience": 5}), "fixture"
    )
    for epoch, loss in enumerate([5, 4, 4, 3, 3, 3, 3, 3, 3], 1):
        with torch.no_grad():
            model.weight.fill_(epoch)
        model.c = torch.tensor([epoch])
        model.r = epoch
        stop = stopper.update(epoch, loss, model, {"c": model.c, "r": model.r})
        assert stop == (epoch == 9)
    report = stopper.restore(model, 9, stop)
    assert model.weight.item() == 4
    assert model.c.item() == 4 and model.r == 4
    assert report["best_epoch"] == 4 and report["stop_reason"] == "patience"
    assert (
        json.loads((tmp_path / "early-stopping.json").read_text())["epochs_completed"]
        == 9
    )


def test_nonfinite_validation_fails_instead_of_becoming_early_stop(tmp_path):
    torch = pytest.importorskip("torch")
    stopper = ValidationStop(
        tmp_path, early_stopping_config({"patience": 5}), "fixture"
    )
    with pytest.raises(FloatingPointError):
        stopper.update(1, float("nan"), torch.nn.Linear(1, 1))


def test_validation_rng_is_repeatable_and_preserves_training_rng():
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    state = torch.get_rng_state().clone()
    random_state, numpy_state = random.getstate(), np.random.get_state()
    with validation_rng(12):
        first = (torch.rand(5), random.random(), np.random.rand())
    with validation_rng(12):
        second = (torch.rand(5), random.random(), np.random.rand())
    assert torch.equal(first[0], second[0]) and first[1:] == second[1:]
    assert torch.equal(state, torch.get_rng_state())
    assert random.getstate() == random_state
    assert np.array_equal(np.random.get_state()[1], numpy_state[1])


def test_invalid_patience_rejected():
    with pytest.raises(ValueError):
        early_stopping_config({"patience": 0})


@pytest.mark.parametrize(
    "template", ["velox_edge_semantic", "orthrus_ano_temporal_node"]
)
def test_real_core_fit_records_and_restores_validation_checkpoint(tmp_path, template):
    torch = pytest.importorskip("torch")
    Data = pytest.importorskip("torch_geometric.data").Data
    from detectors.training import DetectorTrainer as BaseDetectorAdapter

    adapter = BaseDetectorAdapter(
        template,
        "CADETS_E3",
        tmp_path,
        {},
        use_cpu=True,
        fit_config={"epochs": 2, "early_stopping": {"patience": 5}},
    )
    e, n, d, relations = 6, 4, 131, adapter.cfg.dataset.num_edge_types
    x = torch.randn(n, d)
    edges = torch.tensor([[0, 1, 2, 3, 0, 2], [1, 2, 3, 0, 2, 1]])
    types = torch.eye(relations)[torch.arange(e) % relations]
    batch = Data(
        x=x,
        x_src=x[edges[0]],
        x_dst=x[edges[1]],
        edge_index=edges,
        original_edge_index=edges,
        t=torch.arange(e),
        msg=torch.randn(e, 2 * d + relations),
        edge_feats=types,
        edge_type=types,
        node_type_src=torch.eye(3)[torch.arange(e) % 3],
        node_type_dst=torch.eye(3)[torch.arange(e) % 3],
        y=torch.zeros(e, dtype=torch.long),
    )
    for name, value in {
        "n_id_tgn": torch.arange(n),
        "edge_index_tgn": edges,
        "x_tgn": x,
        "x_from_tgn": x,
        "x_to_tgn": x,
        "edge_type_tgn": types,
        "node_type_tgn": torch.eye(3)[torch.arange(n) % 3],
        "reindexed_edge_index_tgn": edges,
        "reindexed_original_n_id_tgn": torch.arange(n),
    }.items():
        setattr(batch, name, value)
    adapter.data = ([[batch]], [[batch.clone()]], [], n)
    adapter.fit()
    report = json.loads((adapter.work / "early-stopping.json").read_text())
    assert report["epochs_completed"] == 2 and report["stop_reason"] == "epoch_limit"
    best = torch.load(adapter.work / "best_validation.pt", weights_only=False)[
        "state_dict"
    ]
    assert all(
        torch.equal(value, best[key])
        for key, value in adapter.model.state_dict().items()
    )


@pytest.mark.parametrize("method", ["ocr", "nodlink"])
def test_real_candidate_validation_fit(tmp_path, method):
    import os
    from pathlib import Path

    torch = pytest.importorskip("torch")
    root = os.environ.get("APT_REAL_DETECTOR_ROOT")
    if not root or not torch.cuda.is_available():
        pytest.skip("real pinned candidate sources and CUDA required")
    from detectors.training import (
        OCRAPTTrainer as OCRAPTTrainer,
        NODLINKTrainer as NODLINKTrainer,
    )

    nodes = [f"node:{n}" for n in range(4)]
    base = {
        "partition": "CADETS_E3",
        "node_uuids": nodes,
        "feature_extractor_hash": "fixture",
        "feature_view_hash": "sha256:00000012",
        "source_snapshot_hash": "fixture",
    }
    train = {**base, "split": "train", "contained_splits": ["train"]}
    val = {**base, "split": "validation", "contained_splits": ["validation"]}
    prior = torch.are_deterministic_algorithms_enabled()
    try:
        if method == "ocr":
            Data = pytest.importorskip("torch_geometric.data").Data
            adapter = OCRAPTTrainer(
                Path(root) / "ocr_apt",
                "CADETS_E3",
                {"gpu": 0, "epoch": 2, "num_relations": 2},
                12,
            )
            data = Data(
                x=torch.rand(4, 4),
                edge_index=torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]]),
                edge_attr=torch.tensor([0, 1, 0, 1]),
                active_mask=torch.ones(4, dtype=torch.bool),
            )
            validation = data.clone()
        else:
            adapter = NODLINKTrainer(
                Path(root) / "nodlink", "CADETS_E3", {"epochs": 2}, 12
            )
            from torch_geometric.data import Data, Batch

            data = Batch.from_data_list(
                [
                    Data(
                        x=torch.rand(4, 256),
                        edge_index=torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]]),
                    )
                ]
            )
            validation = data.clone()
        adapter.fit(
            data,
            train,
            output=tmp_path,
            validation=(validation, val),
            early_stopping=early_stopping_config({"patience": 5}),
        )
        report = json.loads((tmp_path / "early-stopping.json").read_text())
        assert report["epochs_completed"] == 2
        model = adapter.model.model if method == "ocr" else adapter.model
        best = torch.load(tmp_path / "best_validation.pt", weights_only=False)
        assert all(
            torch.equal(v, best["state_dict"][k]) for k, v in model.state_dict().items()
        )
        if method == "ocr":
            assert torch.equal(model.c, best["extras"]["c"])
            assert torch.equal(model.r, best["extras"]["r"])
    finally:
        torch.use_deterministic_algorithms(prior)


@pytest.mark.parametrize("profile", ["velox", "orthrus_non_snooped"])
def test_experiment_seed_overrides_training_and_text_defaults(tmp_path, profile):
    from config import build_config

    cfg = build_config(profile, "CADETS_E3", tmp_path, {}, seed=2026, use_cpu=True)
    assert cfg.training.seed == 2026
    assert cfg.featurization.seed == 2026


def test_reconstruction_seed_controls_all_three_random_generators(tmp_path):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    from detectors.training import ReconstructionTrainer

    def draw(seed):
        ReconstructionTrainer(tmp_path, "fixture", "CADETS_E3", {}, seed)
        return random.random(), float(np.random.rand()), float(torch.rand(()))

    first = draw(2026)
    assert draw(2026) == first
    assert draw(2027) != first


def test_ocr_entry_profile_reaches_model_without_class_default_fallback(tmp_path):
    """生产 YAML 必须传到实际构造器，防止再次悄悄使用不同的类默认值。"""
    from pathlib import Path
    import yaml

    pytest.importorskip("torch_geometric")
    from detectors.training import OCRAPTTrainer

    config = yaml.safe_load(
        (
            Path(__file__).resolve().parents[1] / "configs/detectors/registry.yaml"
        ).read_text()
    )
    spec = next(
        x for x in config["detectors"] if x["template_id"] == "ocrapt_local_subgraph"
    )
    profile = dict(spec["fit"])
    assert profile.pop("early_stopping") == {"patience": 5}
    assert profile["gpu"] == 0
    profile["gpu"] = -1  # 单元检查不要求本地 GPU，也不执行正式训练。
    import torch

    previous = torch.are_deterministic_algorithms_enabled()
    try:
        model = OCRAPTTrainer(tmp_path, "CADETS_E3", profile, 2026).model
        assert (model.hid_dim, model.num_layers, model.lr, model.epoch) == (
            32,
            3,
            0.005,
            100,
        )
        assert model.contamination == 0.001
        assert model.beta == 0.5 and model.warmup == 2
    finally:
        torch.use_deterministic_algorithms(previous)
