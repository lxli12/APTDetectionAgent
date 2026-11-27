"""统一组织四种方法的特征拟合、模型训练、正常校准和冻结产物发布。"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
import fcntl
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from itertools import groupby
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import platform
import random
import resource
import shutil
import subprocess
import sys
import tempfile
from threading import Lock
import time
from types import SimpleNamespace

from gensim.models import FastText
import numpy as np
import torch
from torch_geometric.data import Batch
from yacs.config import CfgNode
import yaml

from apt_detection_agent.detectors.artifacts import (
    detector_result_root,
    iter_visible_rows,
    load_deployment,
    verify_prepared_artifact,
    write_score_shards,
)
from apt_detection_agent.detectors.configuration import load_config, resource_root
from apt_detection_agent.detectors.features.nodlink import (
    fit_nodlink_text,
    nodlink_features,
)
from apt_detection_agent.detectors.features.ocr_apt import (
    fit_time_bounds,
    ocr_features,
    typed_relation_vocabulary,
)
from apt_detection_agent.detectors.features.orthrus import (
    OrthrusFeatures,
    extract_msg_from_data,
)
from apt_detection_agent.detectors.features.velox import VeloxFeatures
from apt_detection_agent.detectors.inference import (
    NormalReference,
    reconstruction_rows,
    reconstruction_scores,
    reference_profile,
)
from apt_detection_agent.detectors.models import orthrus
from apt_detection_agent.detectors.models.nodlink import NODLINKModel
from apt_detection_agent.detectors.models.ocr_apt import TypedOCRAPTModel
from apt_detection_agent.detectors.models.ocr_subgraphs import score_window_subgraphs
from apt_detection_agent.detectors.models.velox import VeloxModel
from apt_detection_agent.detectors.native import runtime_descriptor
from apt_detection_agent.environment.windows import Visibility
from apt_detection_agent.preprocessing.dataset import (
    DatasetAdapter,
    date_bounds,
    public_dataset,
    source_TEST as TEST,
    source_TRAIN as TRAIN,
)
from apt_detection_agent.preprocessing.events import (
    DARPA_RELATIONS,
    Edge,
    NODE_TYPES,
    OPTC_RELATIONS,
    input_identity,
    prepare_source,
)
from apt_detection_agent.preprocessing.graph_data import get_rel2id
from apt_detection_agent.preprocessing.graphs import build_graph_store, readonly_store
from apt_detection_agent.preprocessing.runtime import set_seed
from apt_detection_agent.utils.artifacts import ArtifactStore, ResultStore, update_run
from apt_detection_agent.utils.configuration import SEED, load_yaml
from apt_detection_agent.utils.runtime import (
    Progress,
    append_metrics,
    finite_loss,
    log,
    log_tqdm,
    record_run,
)
from apt_detection_agent.utils.storage import (
    ROOT,
    atomic_json,
    digest,
    file_hash,
    load_tensor_artifact,
    require_test_inputs,
)

_TRAIN_LOCK = Lock()


def train_velox(store, output, settings, partition):
    """拟合正常训练文本并训练关系预测网络，以正常验证边损失最大值校准。"""
    set_seed()
    torch.set_num_threads(settings["cpu_threads"])
    output = Path(output)
    cfg = load_yaml(ROOT / "configs/detectors/velox.yaml")["algorithm"]
    cfg["relation_vocabulary"] = list(
        OPTC_RELATIONS if partition.startswith("optc_") else DARPA_RELATIONS
    )
    (output / "native-config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    directory = output / "training"
    directory.mkdir(parents=True, exist_ok=True)
    with readonly_store(store) as db:
        records = list(
            db.execute(
                "SELECT i.id,n.uuid,n.type,n.attrs,n.roles FROM native_ids i JOIN nodes n ON i.uuid=n.uuid ORDER BY i.id"
            )
        )
        ids = {uuid: index for index, uuid, *_ in records}
        nodes = {
            uuid: {
                "node_uuid": uuid,
                "node_type": kind,
                "attributes": json.loads(attrs),
            }
            for _, uuid, kind, attrs, _ in records
        }
        features = VeloxFeatures(cfg, ids, partition)
        text_path = directory / "word2vec.model"
        features.fit(
            [nodes[uuid] for _, uuid, _, _, roles in records if roles & 1],
            text_path,
            settings["embedding_workers"],
        )
        graphs = {"train": [], "validation": []}
        for split, target in graphs.items():
            for (window,) in db.execute(
                "SELECT id FROM windows WHERE split=? ORDER BY start_ns,id", (split,)
            ):
                edges = [
                    Edge(
                        edge_id=row[0],
                        src_uuid=row[1],
                        dst_uuid=row[2],
                        relation=row[3],
                        event_ns=row[4],
                        source_row_key=row[5],
                    )
                    for row in db.execute(
                        "SELECT id,src,dst,relation,ns,source_row_key FROM edges WHERE window_id=? ORDER BY ns,source_order",
                        (window,),
                    )
                ]
                if edges:
                    graph, _ = features.encode(edges, nodes)
                    target.append(graph)
    if not all(graphs.values()):
        raise ValueError("VELOX requires nonempty benign train and validation")
    device = torch.device(settings["device"])
    network = VeloxModel(
        cfg["text"]["dimensions"] + len(NODE_TYPES),
        cfg["model"]["output_dim"],
        len(cfg["relation_vocabulary"]),
        cfg["model"]["projection_factor"],
    ).to(device)
    optimization = cfg["optimization"]
    optimizer = torch.optim.Adam(
        network.parameters(),
        lr=optimization["learning_rate"],
        weight_decay=optimization["weight_decay"],
    )
    for epoch in log_tqdm(range(optimization["epochs"]), "VELOX training"):
        network.train()
        losses = []
        for graph in graphs["train"]:
            for batch in features.batches(graph, device):
                optimizer.zero_grad()
                loss = network(batch)
                losses.append(finite_loss(loss))
                loss.backward()
                optimizer.step()
        append_metrics(
            output,
            {
                "algorithm": "detector",
                "epoch": epoch + 1,
                "step": epoch + 1,
                "loss": float(np.mean(losses)),
            },
        )
    checkpoint = directory / "weights.pt"
    torch.save(network.state_dict(), checkpoint)
    network.eval()
    with torch.no_grad():
        maximum = max(
            network(batch, inference=True).max().item()
            for graph in graphs["validation"]
            for batch in features.batches(graph, device)
        )
    atomic_json(
        output / "scores/calibration.json",
        {
            "threshold": maximum,
            "source": "benign_validation",
            "score_unit": "edge_loss",
            "selection_rule": "max_val_loss",
            "selected_epoch": epoch + 1,
        },
    )
    atomic_json(
        directory / "model-selection.json",
        {
            "selection_rule": "fixed_last_epoch",
            "selected_epoch": epoch + 1,
            "files": [
                {
                    "path": str(path.resolve()),
                    "hash": file_hash(path),
                    "bytes": path.stat().st_size,
                }
                for path in sorted(directory.glob("*"))
                if path.is_file()
            ],
        },
    )


models_PINS = {
    "ocr_apt": (
        "d927daf6057c80a46bdc5e44d7aa373d4a3ad5d3",
        "https://github.com/CoDS-GCS/OCR-APT",
    ),
    "nodlink": (
        "32602734bc9f896be5fc0f03f0a185c967cd6624",
        "https://github.com/ubc-provenance/PIDSMaker",
    ),
}


def check_features(manifest, partition, split):
    if (
        partition not in TRAIN
        and partition not in TEST
        or manifest["partition"] != partition
        or manifest["split"] != split
    ):
        raise ValueError("candidate feature split violation")
    if partition in TEST and not manifest.get("frozen_config_hash"):
        raise ValueError("sealed test FeatureView required")
    if (
        not manifest.get("feature_extractor_hash")
        or not manifest.get("feature_view_hash")
        or not manifest.get("source_snapshot_hash")
    ):
        raise ValueError("feature source identities missing")
    if not manifest["node_uuids"] or not all(
        n.startswith("node:") for n in manifest["node_uuids"]
    ):
        raise ValueError("missing raw UUID lineage")


class ReconstructionTrainer:
    def __init__(
        self,
        root,
        template,
        partition,
        profile,
        frozen_inventory=None,
        frozen_config_hash=None,
    ):
        if partition in TEST:

            if not frozen_inventory or not frozen_config_hash:
                raise ValueError(
                    "candidate test preparation requires verified test inputs"
                )
            require_test_inputs(frozen_inventory, frozen_config_hash)
        elif partition not in TRAIN:
            raise ValueError("partition outside registered split")
        self.root = Path(root).resolve()
        self.template, self.partition, self.profile = (
            template,
            partition,
            profile,
        )
        # 同一实验seed控制Python、NumPy及PyTorch，不留下第三方默认随机状态。

        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        self.implementation_hash = digest(
            {
                str(p.relative_to(Path(__file__).parent)): file_hash(p)
                for p in sorted((Path(__file__).parent / "models").rglob("*.py"))
            }
        )

    # score_unit）。
    def calibrate(self, features, manifest):
        """算法拥有阈值来源：OCR benign val 按类型 Q99.9，NODLINK val Q90。"""

        ocr = self.template == "ocr_apt"
        split = "validation"
        check_features(manifest, self.partition, split)
        values = self.score(features, manifest)
        q = 1 - self.model.contamination if ocr else 0.9
        if ocr:
            self.benign_scores = {
                kind: sorted(
                    value
                    for value, node_type in zip(values, manifest["node_types"])
                    if node_type == kind
                )
                for kind in self.model.type_names
                if kind in manifest["node_types"]
            }
            self.threshold = {
                name: float(np.quantile(scores, q))
                for name, scores in self.benign_scores.items()
            }
        else:
            self.benign_scores = sorted(values)
            self.threshold = float(np.quantile(values, q))
        log(f"Calibration complete: {split} Q{q * 100:g}, threshold {self.threshold}")
        return {
            "threshold": self.threshold,
            "partition": self.partition,
            "split": split,
            "sample_size": (
                sum(len(scores) for scores in self.benign_scores.values())
                if ocr
                else len(values)
            ),
            "quantile": q,
            "quantile_convention": "linear",
            "score_unit": "node_window" if ocr else "node",
        }

    def score_stream(self, features, manifest):
        check_features(manifest, self.partition, "test")
        values = self.score(features, manifest)
        if len(values) != len(manifest["node_uuids"]):
            raise ValueError("candidate output lineage mismatch")
        if not all(math.isfinite(value) for value in values):
            raise ValueError("nonfinite candidate scores")

        rows = reconstruction_rows(values, manifest, self.benign_scores)
        return {
            "partition": self.partition,
            "template_id": self.template,
            "rows": rows,
            "threshold": self.threshold,
            "status": "qualification_candidate",
        }

    def score(self, features, manifest):

        return reconstruction_scores(self.template, self.model, features)


class OCRAPTTrainer(ReconstructionTrainer):
    def __init__(self, root, partition, profile, **freeze):
        defaults = load_yaml(ROOT / "configs/detectors/ocr_apt.yaml")["spec"]["fit"]
        profile = {**defaults, **profile}
        super().__init__(root, "ocr_apt", partition, profile, **freeze)

        torch.manual_seed(SEED)

        self.model = TypedOCRAPTModel(**profile)

    def fit(self, features, manifest, output=None):
        """逐类型独立优化；每个输入图保留原始中心/半径更新顺序。"""
        graphs = features.to_data_list()
        self.model.in_dim = features.x.shape[1]
        self.model.prototype.in_dim = features.x.shape[1]
        self.model.models = torch.nn.ModuleDict()
        for type_id in sorted(features.node_type.unique().tolist()):
            set_seed()
            model = self.model.prototype.init_model(**self.model.prototype.kwargs)
            self.model.models[str(type_id)] = model
            name = self.model.type_names[type_id]
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=self.model.prototype.lr,
                weight_decay=self.model.prototype.weight_decay,
            )
            epochs = log_tqdm(
                None, f"OCR {name} epochs", total=self.model.prototype.epoch
            )
            for epoch in range(self.model.prototype.epoch):
                model.train()
                total, count = 0.0, 0
                for graph in log_tqdm(
                    graphs, f"OCR {name} epoch {epoch + 1} train", leave=False
                ):
                    graph = graph.to(self.model.device)
                    mask = graph.node_type == type_id
                    if mask.any():
                        optimizer.zero_grad()
                        embedding = model(graph.x, graph.edge_index, graph.edge_attr)
                        loss, _ = model.loss_func(embedding[mask], train=True)
                        total += finite_loss(loss)
                        loss.backward()
                        optimizer.step()
                        count += 1
                    graph.to("cpu")
                if output is not None:
                    append_metrics(
                        output,
                        {
                            "algorithm": "detector",
                            "node_type": name,
                            "step": epoch + 1,
                            "epoch": epoch,
                            "loss": total / count,
                            "loss_scope": "independent_type_graph_mean",
                        },
                    )
                epochs.set_postfix(loss=total / count, refresh=False)
                epochs.update(1)
                epochs.refresh()
            epochs.close()
            self.model.freeze_type(type_id)
        self.selection = "fixed_last_epoch"
        return self.model


class NODLINKTrainer(ReconstructionTrainer):
    """PIDSMaker 图级 MSE；固定轮数、最低训练损失选模。"""

    def __init__(self, root, partition, profile, **freeze):
        super().__init__(root, "nodlink", partition, profile, **freeze)

        self.device = profile.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )
        torch.manual_seed(SEED)

        self.model = NODLINKModel(device=self.device).to(self.device)

    def fit(self, features, manifest, output=None):

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.profile.get("learning_rate", 0.001),
            weight_decay=self.profile.get("weight_decay", 1e-5),
        )
        graphs = features.to_data_list()
        best_loss, best_state, best_epoch = float("inf"), None, None
        for epoch in log_tqdm(range(self.profile["epochs"]), "NODLINK epoch"):
            self.model.train()
            total = 0.0
            for graph in graphs:
                graph = graph.to(self.device)
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(self.model(graph), graph.x)
                total += finite_loss(loss)
                loss.backward()
                optimizer.step()
                graph.to("cpu")
            mean_loss = total / len(graphs)
            if not math.isfinite(mean_loss):
                raise FloatingPointError("nonfinite NODLINK training loss")
            if mean_loss < best_loss:
                best_loss, best_epoch = mean_loss, epoch + 1
                best_state = deepcopy(self.model.state_dict())
            if output is not None:
                append_metrics(
                    output,
                    {
                        "algorithm": "detector",
                        "step": epoch + 1,
                        "epoch": epoch,
                        "loss": mean_loss,
                    },
                )
        self.model.load_state_dict(best_state)
        self.selection = {
            "method": "min_train_loss",
            "epoch": best_epoch,
            "loss": best_loss,
        }
        return self.model


def organize_training_output(path, run):
    """发布权重前将训练记录归入实验目录，清除已恢复的最佳权重暂存。"""
    path, run = Path(path), Path(run)
    training = run / "training"
    training.mkdir(parents=True, exist_ok=True)
    for name in ("metrics", "figures", "metadata", "fit.json", "early-stopping.json"):
        source = path / name
        if source.exists():
            target = training / name
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()
            source.rename(target)
    if (path / "weights.pt").exists():
        (path / "best_validation.pt").unlink(missing_ok=True)


def train_orthrus(store, output, settings):
    """训练原生 ORTHRUS，固定末轮并用 benign validation 最大边损失校准。"""

    set_seed()
    torch.set_num_threads(settings["cpu_threads"])
    output = Path(output)
    cfg = CfgNode(load_yaml(ROOT / "configs/detectors/orthrus.yaml")["algorithm"])
    cfg.dataset = CfgNode({"num_node_types": 3, "num_edge_types": 10})
    cfg.edge_featurization.embed_nodes.feature_word2vec.num_workers = settings[
        "embedding_workers"
    ]
    feature_dir = output / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    cfg.edge_featurization.embed_edges._edge_embeds_dir = str(feature_dir.resolve())
    (output / "native-config.yaml").write_text(cfg.dump())
    with readonly_store(store) as db:
        records = list(
            db.execute(
                "SELECT i.id, n.uuid, n.type, n.attrs, n.roles FROM native_ids i JOIN nodes n ON i.uuid=n.uuid ORDER BY i.id"
            )
        )
        ids = {uuid: index for index, uuid, *_ in records}
        nodes = {
            uuid: {
                "node_uuid": uuid,
                "node_type": kind,
                "attributes": json.loads(attrs),
            }
            for _, uuid, kind, attrs, _ in records
        }
        features = OrthrusFeatures(cfg, ids, fuse=settings["fuse_edges"])
        # Preserve the upstream netflow/subject/file corpus insertion order.
        train_nodes = [
            nodes[uuid]
            for kind in ("NetFlowObject", "SUBJECT_PROCESS", "FILE_OBJECT_FILE")
            for _, uuid, node_type, _, roles in records
            if node_type == kind and roles & 1
        ]
        text_path = feature_dir / "feature_word2vec.model"
        features.fit(train_nodes, text_path)
        splits = {"train": [], "val": []}
        for split, target in (("train", "train"), ("validation", "val")):
            directory = feature_dir / target
            directory.mkdir(exist_ok=True)
            windows = list(
                db.execute(
                    "SELECT id FROM windows WHERE split=? ORDER BY start_ns,id",
                    (split,),
                )
            )
            for (window,) in log_tqdm(windows, f"ORTHRUS {split} features"):
                edges = [
                    Edge(
                        edge_id=row[0],
                        src_uuid=row[1],
                        dst_uuid=row[2],
                        relation=row[3],
                        event_ns=row[4],
                        source_row_key=row[5],
                    )
                    for row in db.execute(
                        "SELECT id,src,dst,relation,ns,source_row_key FROM edges WHERE window_id=? ORDER BY ns,source_order",
                        (window,),
                    )
                ]
                if not edges:
                    continue
                graph, _ = features.encode(edges, nodes)
                torch.save(graph, directory / f"{window:012d}.pt")
                splits[target].extend(extract_msg_from_data([graph], cfg))
    if not splits["train"] or not splits["val"]:
        raise ValueError("ORTHRUS requires nonempty benign train and validation")
    device = torch.device(settings["device"])
    train, validation = splits["train"], splits["val"]
    full = SimpleNamespace(
        **{
            name: torch.cat([getattr(g, name) for g in train + validation])
            for name in ("msg", "edge_type")
        }
    )
    model = orthrus.build_model(train[0], device, cfg, len(ids))
    optimizer = orthrus.optimizer_factory(cfg, set(model.parameters()))
    for epoch in log_tqdm(
        range(cfg.detection.gnn_training.num_epochs), "ORTHRUS training"
    ):
        model.encoder.reset_state()
        losses = []
        model.train()
        for graph in train:
            graph.to(device)
            graph_losses = []
            for batch in orthrus.batch_loader_factory(
                cfg, graph, model.graph_reindexer
            ):
                optimizer.zero_grad()
                loss = model(batch, full)
                graph_losses.append(finite_loss(loss))
                loss.backward()
                optimizer.step()
            graph.to("cpu")
            losses.append(float(np.mean(graph_losses)))
        append_metrics(
            output,
            {
                "algorithm": "detector",
                "epoch": epoch + 1,
                "step": epoch + 1,
                "loss": float(np.mean(losses)),
            },
        )
    checkpoint = output / "training" / f"model_epoch_{epoch + 1}"
    orthrus.save_model(model, checkpoint)
    # Match deployment initialization: reload weights/neighbors, then replay validation.
    model = orthrus.load_model(
        orthrus.build_model(train[0], device, cfg, len(ids)), checkpoint
    )
    model.eval()
    maximum = -math.inf
    with torch.no_grad():
        for graph in validation:
            graph.to(device)
            for batch in orthrus.batch_loader_factory(
                cfg, graph, model.graph_reindexer
            ):
                maximum = max(maximum, model(batch, full, inference=True).max().item())
            graph.to("cpu")
    atomic_json(
        output / "scores/calibration.json",
        {
            "threshold": maximum,
            "source": "benign_validation",
            "score_unit": "edge_loss",
            "selection_rule": "max_val_loss",
            "selected_epoch": epoch + 1,
        },
    )
    resources = [*checkpoint.glob("*"), text_path, *feature_dir.glob("*/*.pt")]
    atomic_json(
        output / "training/model-selection.json",
        {
            "selection_rule": "fixed_last_epoch",
            "selected_epoch": epoch + 1,
            "files": [
                {
                    "path": str(path.resolve()),
                    "hash": file_hash(path),
                    "bytes": path.stat().st_size,
                }
                for path in resources
            ],
        },
    )


def train(config, split="agent_train") -> list[dict]:
    """统一安排四种方法的训练、校准和冻结发布。"""

    gate(config, split)
    selected = list(jobs(config, split))
    if not selected:
        raise ValueError("no enabled detector and partition combinations")
    execution = load_yaml(ROOT / "configs/execution.yaml")["detector_training"]
    if execution["workers"] == 1:
        return [prepare_one(config, job) for job in selected]
    executor = (
        ProcessPoolExecutor
        if execution["executor"] == "process"
        else ThreadPoolExecutor
    )
    options = (
        {"mp_context": get_context("spawn")}
        if execution["executor"] == "process"
        else {}
    )
    with executor(max_workers=execution["workers"], **options) as pool:
        return list(pool.map(partial(prepare_one, config), selected))


def materialize_stage(store, kind, parameters, dependencies, builder):
    """准备入口统一显示阶段完成和失败，算法计算留在 trainer。"""
    with Progress(total=1, desc=f"Preparing: {kind}", unit="stage") as progress:
        try:
            result = store.materialize(kind, parameters, dependencies, builder)
        except Exception as exc:
            progress.set_description(f"Failed: {kind} ({type(exc).__name__})")
            raise
        progress.update(1)
    return result


def runtime_versions():
    result = {"python": platform.python_version()}
    for name in ("torch", "torch-geometric", "numpy", "scipy", "pydantic"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def jobs(config, split):
    allowed = set(TRAIN if split == "agent_train" else TEST)
    # 展开已启用检测器的分区和随机种子任务。
    for spec in config.detectors:
        if spec.enabled:
            plugin = preparation_method(spec.template_id)
            for partition in spec.supported_partitions:
                if partition in allowed:
                    inputs = plugin.input_identity(
                        spec, partition, config.partitions[partition]
                    )
                    body = spec.model_dump(
                        mode="json",
                        exclude={
                            "supported_partitions",
                            "enabled",
                            "partition_parameters",
                        },
                    )
                    body["partition_parameters"] = spec.partition_parameters.get(
                        partition, {}
                    )
                    identity = {
                        "detector": body,
                        "offline_scoring": config.offline_scoring,
                        "inputs": inputs,
                        "partition": partition,
                        "source": config.partitions[partition].model_dump(mode="json"),
                    }
                    yield spec, partition, digest(identity), identity


def gate(config, split):
    if split not in ("agent_train", "agent_test"):
        raise ValueError("invalid Agent split")
    if split == "agent_test":

        if not config.frozen_inventory or not config.frozen_config_hash:
            raise ValueError("test preparation requires a verified input manifest")
        require_test_inputs(config.frozen_inventory, config.frozen_config_hash)
        frozen = json.loads(config.frozen_inventory.read_text())
        # Freeze the full detector YAML as a input resource, not only capability names.
        expected = frozen["resources"].get("detector_configuration")
        if not expected:
            raise ValueError("freeze lacks detector_configuration")
        pinned = load_config(expected["path"])
        if (
            pinned.registry_hash != config.registry_hash
            or pinned.partitions != config.partitions
        ):
            raise ValueError("detector configuration changed after freeze")


def state(config, job, verify=False):
    spec, partition, key, identity = job
    root = detector_result_root(
        config.output_root,
        partition,
        spec.template_id,
        config.experiment,
    )
    path = root / "run.json"
    status, error = "MISSING", None
    if path.exists():
        try:
            _, manifest = load_deployment(path)
            if manifest["job_key"] != key or manifest["identity"] != identity:
                raise ValueError(
                    "experiment configuration changed; use another experiment name"
                )
            status = "COMPLETE"
        except FileNotFoundError:
            status = json.loads(path.read_text()).get("status", "MISSING").upper()
        except (ValueError, OSError, KeyError):
            status, error = "FAILED", "integrity_check_failed"
    if status != "COMPLETE" and (root / ".prepare.lock").exists():
        with (root / ".prepare.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                status = "BUILDING"
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)
                if status in {"RUNNING", "BUILDING"}:
                    status = "FAILED"
    if verify and status != "COMPLETE":
        raise ValueError(f"{spec.template_id}/{partition}: {status}")
    return {
        "template_id": spec.template_id,
        "partition": partition,
        "split_role": "agent_train" if partition in TRAIN else "agent_test",
        "key": key,
        "status": status,
        "error": error,
        "manifest": str(path),
    }


def prepare_one(config, job):
    """准备一次实验；大文件由 ResultStore 直接写入最终职责目录。"""
    spec, partition, key, identity = job
    plugin = preparation_method(spec.template_id)
    root = detector_result_root(
        config.output_root,
        partition,
        spec.template_id,
        config.experiment,
    )
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_path = root / "run.json"
        previous = json.loads(run_path.read_text()) if run_path.exists() else {}
        if previous.get("job_key") not in (None, key):
            raise ValueError(
                "experiment configuration changed; use another experiment name"
            )
        if previous.get("deployment"):
            load_deployment(run_path)
            return state(config, job, verify=True)
        if (
            plugin.input_identity(spec, partition, config.partitions[partition])
            != identity["inputs"]
        ):
            raise ValueError("plugin inputs changed after job selection")
        (root / "config.yaml").write_text(
            yaml.safe_dump(
                config.model_dump(mode="json"), allow_unicode=True, sort_keys=False
            )
        )
        update_run(
            root,
            status="running",
            job_key=key,
            identity=identity,
        )
        # 临时模型训练工作区只在本次准备期间存在，不作为第二套结果保留。
        with tempfile.TemporaryDirectory(prefix=".prepare-", dir=root) as scratch:
            started = time.perf_counter()
            try:

                artifact = plugin().prepare(
                    spec,
                    partition,
                    config.partitions[partition],
                    config,
                    Path(scratch),
                )
                if (
                    artifact["partition"],
                    artifact["template_id"],
                ) != (partition, spec.template_id):
                    raise ValueError("adapter output identity mismatch")
                if (
                    plugin.input_identity(spec, partition, config.partitions[partition])
                    != identity["inputs"]
                ):
                    raise ValueError("plugin inputs changed during preparation")
                artifact["deployment_manifest"] = str(run_path)
                verification = verify_prepared_artifact(artifact)
                manifest = {
                    "status": "COMPLETE",
                    "job_key": key,
                    "identity": identity,
                    "split_role": "agent_train" if partition in TRAIN else "agent_test",
                    "registry_hash": config.registry_hash,
                    "artifact": artifact,
                    "artifact_store": str(config.artifact_store),
                    "parents": artifact.get("dependency_hashes", {}),
                    "runtime": runtime_versions(),
                    "preparation_cost": {
                        "wall_seconds": time.perf_counter() - started,
                        "process_peak_rss_bytes": resource.getrusage(
                            resource.RUSAGE_SELF
                        ).ru_maxrss
                        * (1 if platform.system() == "Darwin" else 1024),
                        "gpu_seconds": None,
                        "peak_vram_bytes": None,
                    },
                    "verification": verification,
                }
                manifest["deployment_hash"] = digest(manifest)
                update_run(root, status="prepared", deployment=manifest)
                return state(config, job, verify=True)
            except BaseException as exc:
                update_run(root, status="failed", error_type=type(exc).__name__)
                raise


def execute(config, command, split):
    gate(config, split)
    selected = list(jobs(config, split))
    if not selected:
        raise ValueError("no enabled detector and partition combinations")
    if command in ("status", "verify"):
        return [state(config, job, verify=command == "verify") for job in selected]
    raise ValueError("unsupported operation")


def _parameters(spec, partition, source):
    """按模板、数据来源、分区覆盖的顺序合并；保留原来的浅合并语义。

    每次返回新字典，候选准备阶段移除临时字段时不会修改已加载配置。
    嵌套参数整体替换，不擅自改为递归合并。
    """
    return {
        **spec.parameters,
        **source.parameters,
        **spec.partition_parameters.get(partition, {}),
    }


class CoreAdapter:
    """原始评分核心的独立进程入口；完整系统通过同一方法驱动选择后续阶段。"""

    @staticmethod
    def input_identity(spec, partition, source):
        params = _parameters(spec, partition, source)
        return {
            **input_identity(params, partition, source),
            "method_config": file_hash(
                resource_root() / f"configs/detectors/{spec.template_id}.yaml"
            ),
        }

    # production_data, upstream_commit, stage, runtime_backend, source_identity…。
    def prepare(self, spec, partition, source, config, work):
        params = _parameters(spec, partition, source)
        index_path = prepare_source(params, partition, source, config, work)
        index = json.loads(index_path.read_text())
        root = work.parent
        method = {
            "velox": "velox",
            "orthrus": "orthrus",
            "nodlink": "nodlink",
        }[spec.template_id]
        settings = {
            **load_yaml(resource_root() / f"configs/detectors/{method}.yaml")[
                "training"
            ],
            **load_yaml(resource_root() / "configs/execution.yaml")[
                "detector_training"
            ],
        }
        settings = {**settings, **params.get("method", {})}
        if method in {"orthrus", "velox"}:
            native_source = None
            identity = {
                "repository": "https://github.com/ubc-provenance/orthrus",
                "revision": "e7f25dfee1ddd182a955b88f8a90a8cbd4a8e543",
            }
            if method == "velox":
                identity = {
                    "repository": "https://github.com/ubc-provenance/PIDSMaker",
                    "revision": "91ba9a1ce20be8099dc9afea270b2031ce59607c",
                }
        else:
            native_source = resource_root() / "baseline" / method
            identity = {
                "repository": json.loads((native_source / "SOURCE.json").read_text())[
                    "repository"
                ]
            }
        shared = (
            Path(config.artifact_store)
            / "public_graphs"
            / digest(
                {
                    "snapshot": index["source_snapshot_hash"],
                    "views": index["views"],
                    "window_ns": index["window_ns"],
                }
            )[7:]
        )
        shared.mkdir(parents=True, exist_ok=True)
        graph_store = shared / "graph.sqlite"
        with (shared / ".build.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not graph_store.exists():
                temporary = shared / "graph.building.sqlite"
                temporary.unlink(missing_ok=True)
                build_graph_store(index_path, temporary)
                temporary.replace(graph_store)
                atomic_json(
                    shared / "source.json",
                    {
                        "partition": partition,
                        "source_index_hash": file_hash(index_path),
                        "source_snapshot_hash": index["source_snapshot_hash"],
                    },
                )
        job = root / "native-job.json"
        atomic_json(
            job,
            {
                "system": method,
                "dataset": partition,
                "store": str(graph_store),
                "output": str(root),
                "source_root": str(native_source),
                "source": identity,
                "configuration": settings,
                "pipeline": "detector",
                "stage": "all" if config.offline_scoring else "prepare",
                "device": settings["device"],
                "cpu_threads": settings["cpu_threads"],
            },
        )
        environment = dict(
            os.environ,
            PYTHONHASHSEED=str(SEED),
        )
        if settings.get("blas_coretype"):
            environment["OPENBLAS_CORETYPE"] = settings["blas_coretype"]
        if method in {"orthrus", "velox"}:
            if config.offline_scoring:
                raise ValueError(
                    "ORTHRUS scores are published by window inference; prepare frozen resources first"
                )

            if method == "orthrus":
                train_orthrus(graph_store, root, settings)
            else:
                train_velox(graph_store, root, settings, partition)
        else:
            subprocess.run(
                [sys.executable, "-m", "baseline.native_worker", "--job", str(job)],
                env=environment,
                check=True,
            )
        calibration = json.loads((root / "scores/calibration.json").read_text())
        stream = (
            json.loads((root / "scores/score-stream.json").read_text())
            if config.offline_scoring
            else {"artifact_kind": "runtime_resources"}
        )
        runtime = load_yaml(resource_root() / "configs/execution.yaml")[
            "detector_inference"
        ]
        runtime["device"] = runtime.pop("devices")[method]
        runtime["blas_coretype"] = settings.get("blas_coretype")
        if method == "nodlink":
            runtime.update(
                update_interval_ns=settings["update_interval_ns"],
                graph_top_k=settings["graph_top_k"],
            )
        elif method == "orthrus":
            runtime["fuse_edges"] = settings["fuse_edges"]
        else:
            native = yaml.safe_load((root / "native-config.yaml").read_text())
            runtime["fuse_edges"] = native["fuse_edges"]
        return {
            **stream,
            "partition": partition,
            "template_id": spec.template_id,
            "threshold": calibration["threshold"],
            "fit_split": "train",
            "calibration_split": "validation",
            "production_data": True,
            "upstream_repository": identity["repository"],
            "stage": "native_score" if config.offline_scoring else "runtime_ready",
            "resource_files": [
                *json.loads((root / "training/model-selection.json").read_text())[
                    "files"
                ],
                *[
                    {"path": str(path), "hash": file_hash(path)}
                    for path in (
                        root / "training/model-selection.json",
                        root / "scores/calibration.json",
                        root / "native-config.yaml",
                    )
                    if path.is_file()
                ],
            ],
            "runtime_backend": runtime_descriptor(
                method,
                root,
                native_source,
                graph_store,
                {
                    **runtime,
                    "partition": partition,
                    "threshold": calibration["threshold"],
                    "log_path": str(root / "logs/native-inference.log"),
                },
            ),
            "source_identity": identity,
            "weights_hash": file_hash(root / "training/model-selection.json"),
            "calibration_hash": file_hash(root / "scores/calibration.json"),
        }


class ReconstructionPreparation:
    @staticmethod
    def input_identity(spec, partition, source):

        params = _parameters(spec, partition, source)
        return input_identity(params, partition, source)

    # spec.template_id, 'seed': seed, 'artifact_store': str(config.artifact_s…。
    def prepare(self, spec, partition, source, config, work):
        params = _parameters(spec, partition, source)
        params.setdefault("implementation_root", str(resource_root()))
        if spec.template_id == "ocr_apt":
            defaults = load_yaml(resource_root() / "configs/detectors/ocr_apt.yaml")[
                "subgraphs"
            ]
            params["subgraphs"] = {**defaults, **params.get("subgraphs", {})}
        allowed = {
            "source_index",
            "source_index_hash",
            "source_export",
            "implementation_root",
            "embedding_epochs",
            "embedding_workers",
            "graph_mode",
            "subgraphs",
            "cpu_threads",
        }
        if set(params) - allowed:
            raise ValueError("unsupported candidate adapter parameters")

        torch.set_num_threads(params.get("cpu_threads", 8))
        source_index = prepare_source(params, partition, source, config, work)
        params.pop("source_export", None)
        params.pop("source_index_hash", None)
        params["source_index"] = str(source_index)
        # 在训练锁内执行候选模型准备。
        with _TRAIN_LOCK:
            return prepare_reconstruction_detector(
                {
                    **params,
                    "profile": spec.fit,
                    "template": spec.template_id,
                    "artifact_store": str(config.artifact_store),
                    "result_run": str(
                        detector_result_root(
                            config.output_root,
                            partition,
                            spec.template_id,
                            config.experiment,
                        )
                    ),
                    "output": str(work),
                    "frozen_inventory": config.frozen_inventory,
                    "scoring": spec.scoring.model_dump(),
                    "offline_scoring": config.offline_scoring,
                    "feature_view": spec.feature_view,
                    "source_identity": source.model_dump(
                        mode="json", exclude={"parameters"}
                    ),
                }
            )


def public_source(config):
    partition = config["partition"]
    metadata = public_dataset(partition)
    if partition in TEST:

        require_test_inputs(config["frozen_inventory"], config["frozen_config_hash"])
    elif partition not in TRAIN:
        raise ValueError("partition outside fixed benchmark split")
    relations = sorted(
        k
        for k in get_rel2id(SimpleNamespace(dataset=SimpleNamespace(name=partition)))
        if isinstance(k, str)
    )
    dates = {
        role: sorted(metadata[field])
        for role, field in [
            ("train", "train_dates"),
            ("validation", "val_dates"),
            ("test", "test_dates"),
        ]
    }
    if not config["snapshot_id"]:
        raise ValueError("source snapshot required")
    return {
        "partition": partition,
        "snapshot_id": config["snapshot_id"],
        "dates": dates,
        "relations": relations,
        "frozen_config_hash": config.get("frozen_config_hash"),
    }


def iter_windows(adapter, dates, interval_ns, page_size=10000):
    """Stable prefix order; official date endpoints are excluded by the adapter."""
    for date in dates:
        start, stop = date_bounds(date)
        # Use the same integer-epoch windows as the auxiliary score definition.
        cursor = start
        while cursor < stop:
            end = min((cursor // interval_ns + 1) * interval_ns, stop)
            after = None
            rows = []
            while True:
                page = adapter.query(
                    Visibility(end), cursor, end, after=after, limit=page_size
                )
                rows.extend(page)
                if len(page) < page_size:
                    break
                after = (page[-1].event_ns, page[-1].edge_id)
            yield cursor, end, rows
            cursor = end


def source_adapter(config, source, splits):
    bounds = [date_bounds(date) for split in splits for date in source["dates"][split]]
    return DatasetAdapter(
        source["partition"],
        bounds,
        source["relations"],
        source["snapshot_id"],
    )


def prepare_normal_reference(config, output, adapter=None):
    """Fit only normal training references; do not calibrate or score a detector."""
    source = public_source(config)
    interval = int(config["interval_ns"])
    output = Path(output)
    if interval <= 0 or 900_000_000_000 % interval:
        raise ValueError("reference interval must divide the 900-second agent window")
    owned = adapter is None
    if owned:
        adapter = source_adapter(config, source, ("train",))
    source["production_data"] = adapter.production
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        profile = NormalReference(source["partition"], interval)
        total = len(source["dates"]["train"]) * 86_400_000_000_000 // interval
        windows = log_tqdm(
            iter_windows(adapter, source["dates"]["train"], interval),
            total=total,
            desc="Normal training reference",
            unit="window",
        )
        with tempfile.TemporaryDirectory(
            prefix="normal-fit-", dir=output.parent
        ) as scratch:
            profile.fit_windows(windows, Path(scratch) / "windows.jsonl")
        normal = reference_profile(
            profile.profile, source, profile.feature_distributions
        )
        atomic_json(output, normal)
        return normal["profile_hash"]
    finally:
        if owned:
            adapter.close()


def prepare_reconstruction_detector(config):

    index = json.loads(Path(config["source_index"]).read_text())
    partition, template = index["partition"], config["template"]
    freeze = {}
    if partition in TEST:

        freeze = {
            "frozen_inventory": config["frozen_inventory"],
            "frozen_config_hash": index["frozen_config_hash"],
        }
        require_test_inputs(freeze["frozen_inventory"], freeze["frozen_config_hash"])
        frozen = json.loads(Path(freeze["frozen_inventory"]).read_text())
        registry = json.loads(
            Path(frozen["resources"]["detector_registry"]["path"]).read_text()
        )
        if template not in registry["templates"]:
            raise ValueError(
                "candidate was not admitted before the test input manifest"
            )
    elif partition not in TRAIN:
        raise ValueError("candidate partition outside the fixed split")
    views = {}
    # 为各数据角色构建独立特征并保留来源身份。
    for role in ("train", "validation", "test"):
        views[role] = []
        for item in index["views"][role]:
            if file_hash(item["path"]) != item["hash"]:
                raise ValueError("source FeatureView changed")
            view = json.loads(Path(item["path"]).read_text())
            if (
                view["partition"] != partition
                or view["split"] != role
                or view["source_snapshot_hash"] != index["source_snapshot_hash"]
                or view.get("frozen_config_hash") != index.get("frozen_config_hash")
            ):
                raise ValueError("source FeatureView identity mismatch")
            views[role].append(view)
        if not views[role]:
            raise ValueError("candidate requires all three nonempty source splits")
        views[role].sort(key=lambda view: (view["start_ns"], view["end_ns"]))
    vocabularies = {
        tuple(view["relation_vocabulary"])
        for values in views.values()
        for view in values
    }
    if len(vocabularies) != 1:
        raise ValueError("relation vocabulary must be frozen across source splits")
    profile = dict(config["profile"])
    # 按候选算法选择关系度数或进程文本特征。
    if template == "ocr_apt":

        vocabulary = next(iter(vocabularies))
        profile["num_relations"] = 2 * len(typed_relation_vocabulary(vocabulary))
        adapter = OCRAPTTrainer(
            config["implementation_root"], partition, profile, **freeze
        )
        combine = Batch.from_data_list
    elif template == "nodlink":

        adapter = NODLINKTrainer(
            config["implementation_root"], partition, profile, **freeze
        )
        combine = Batch.from_data_list
    else:
        raise ValueError("unregistered candidate template")
    store = (
        ResultStore(
            config["artifact_store"],
            config["result_run"],
            partition,
        )
        if config.get("result_run")
        else ArtifactStore(config["artifact_store"])
    )
    identity = {
        "template": template,
        "partition": partition,
        "upstream_commit": models_PINS[template][0],
        "adapter_code": digest(
            {
                p.name: file_hash(p)
                for p in (Path(__file__), Path(__file__).with_name("training.py"))
            }
        ),
        "feature_code": digest(
            {
                str(p.relative_to(Path(__file__).parent.parent)): file_hash(p)
                for p in sorted(
                    (Path(__file__).parent.parent / "preprocessing").rglob("*.py")
                )
            }
        ),
        "pipeline_code": file_hash(__file__),
        "feature_view": config.get("feature_view"),
        "source_identity": config.get("source_identity"),
    }

    # builder)。
    def stage(kind, parameters, dependencies, builder):
        external = {
            key: value
            for key, value in dependencies.items()
            if value in sources.values()
        }
        parameters = {**parameters, "source_views": external}
        dependencies = {
            key: value for key, value in dependencies.items() if key not in external
        }
        return materialize_stage(
            store, kind, {**identity, **parameters}, dependencies, builder
        )

    # 来源身份直接进入依赖，不为 hash 列表另造中转产物。
    sources = {role: digest(values) for role, values in views.items()}
    text_key, reference = None, None
    if template == "nodlink":

        text_key, text_path = stage(
            "candidate_text_reference",
            {
                "embedding_epochs": config["embedding_epochs"],
                "workers": config.get("embedding_workers", 1),
            },
            {"source": sources["train"]},
            lambda path: fit_nodlink_text(
                views["train"],
                path,
                config["embedding_epochs"],
                config.get("embedding_workers", 1),
            ),
        )
        reference = {
            "model": FastText.load(str(text_path / "fasttext.pkl")),
            "manifest_hash": file_hash(text_path / "text.json"),
        }
    time_bounds = fit_time_bounds(views["train"]) if template == "ocr_apt" else None
    features = {}
    for role in (
        views if config.get("offline_scoring", False) else ("train", "validation")
    ):
        dependencies = {"source": sources[role]}
        if text_key:
            dependencies["normal_text"] = text_key

        def build_features(path, role=role):
            rows = [
                (
                    ocr_features(view, time_bounds)
                    if reference is None
                    else nodlink_features(view, reference)
                )
                for view in log_tqdm(views[role], f"Features {role}")
            ]
            torch.save(rows, path / "features.pt")

        features[role] = stage(
            "feature_views", {"split": role}, dependencies, build_features
        )

    # weights_only=False)。
    def read_features(role):
        # ArtifactStore checksums were verified; these are trusted local tensors,
        # not externally supplied pickle files. PyG Data needs weights_only=False.
        return load_tensor_artifact(
            features[role][1] / "features.pt", map_location="cpu", weights_only=False
        )

    def combined(role):
        pairs = read_features(role)
        manifests = [manifest for _, manifest in pairs]
        metadata = {
            **manifests[0],
            "node_uuids": [node for m in manifests for node in m["node_uuids"]],
            "node_types": [kind for m in manifests for kind in m["node_types"]],
            "feature_view_hash": digest([m["feature_view_hash"] for m in manifests]),
        }
        return combine([data for data, _ in pairs]), metadata

    def fit(path):
        data, metadata = combined("train")

        record_run(
            path,
            {**config, "profile": profile},
            stage="detector",
            identity={
                "template_id": template,
                "training_features_hash": digest(metadata),
            },
        )
        adapter.fit(
            data,
            metadata,
            output=path,
        )
        weights = (
            adapter.model.snapshot()
            if template == "ocr_apt"
            else {"state_dict": adapter.model.state_dict()}
        )
        torch.save(weights, path / "weights.pt")
        atomic_json(
            path / "fit.json",
            {
                "split": "train",
                "profile": profile,
                "selection": getattr(adapter, "selection", "last"),
            },
        )

        if isinstance(store, ResultStore):
            organize_training_output(path, store.run)

    weights_key, weights_path = stage(
        "candidate_weights",
        {
            "profile": profile,
            "selection": (
                "fixed_last_epoch" if template == "ocr_apt" else "minimum_training_loss"
            ),
        },
        {
            "features": features["train"][0],
        },
        fit,
    )
    weights = load_tensor_artifact(
        weights_path / "weights.pt", map_location="cpu", weights_only=False
    )
    if template == "ocr_apt":
        adapter.model.restore(weights)
    else:
        adapter.model.load_state_dict(weights["state_dict"])

    calibration_split = "validation"

    def calibrate(path):
        torch.manual_seed(SEED)
        data, metadata = combined(calibration_split)
        result = adapter.calibrate(data, metadata)
        atomic_json(
            path / "calibration.json",
            {**result, "sorted_benign_scores": adapter.benign_scores},
        )

    calibration_key, calibration_path = stage(
        "candidate_calibration",
        {"split": calibration_split},
        {"weights": weights_key, "features": features[calibration_split][0]},
        calibrate,
    )
    calibration = json.loads((calibration_path / "calibration.json").read_text())
    adapter.threshold = calibration["threshold"]
    adapter.benign_scores = calibration["sorted_benign_scores"]

    def score(path):
        torch.manual_seed(SEED)

        def raw_rows():
            for data, metadata in log_tqdm(
                read_features("test"), "Scoring test windows"
            ):
                yield from adapter.score_stream(data, metadata)["rows"]

        # config['seed'], adapter.threshold, adapter.benign_scores)。
        def group_rows():
            settings = (
                config.get("subgraphs")
                or load_yaml(resource_root() / "configs/detectors/ocr_apt.yaml")[
                    "subgraphs"
                ]
            )
            windows = groupby(
                iter_visible_rows(raw, 2**63 - 1), key=lambda row: row["available_ns"]
            )
            for view, (_, rows) in log_tqdm(
                zip(views["test"], windows),
                "Constructing OCR anomaly subgraphs",
                total=len(views["test"]),
                unit="window",
            ):
                scored = list(rows)
                first = scored[0]
                metadata = {
                    key: first[key]
                    for key in ("event_time_min", "event_time_max", "available_ns")
                }
                metadata["input_edge_ids"] = first["required_edge_ids"]
                yield from score_window_subgraphs(
                    scored,
                    metadata,
                    view["edges"],
                    settings,
                    SEED,
                    adapter.threshold,
                    adapter.benign_scores,
                )

        if template == "ocr_apt":
            raw = write_score_shards(
                path / "node-scores", raw_rows(), max_rows=10000, shard_by="event_day"
            )
            atomic_json(
                path / "node-score-stream.json",
                {
                    **raw,
                    "score_root": "node-scores",
                    "template_id": template,
                    "partition": partition,
                    "threshold": adapter.threshold,
                    "weights_hash": file_hash(weights_path / "weights.pt"),
                    "calibration_hash": file_hash(
                        calibration_path / "calibration.json"
                    ),
                    "stage": "node_candidates",
                    "fit_split": "train",
                    "calibration_split": calibration_split,
                },
            )
        shards = write_score_shards(
            path / "scores",
            group_rows() if template == "ocr_apt" else raw_rows(),
            max_rows=config.get("scoring", {}).get("max_rows", 10000),
            shard_by=config.get("scoring", {}).get("shard_by", "rows"),
        )
        atomic_json(
            path / "candidate_score_stream.json",
            {
                **shards,
                "score_root": "scores",
                "partition": partition,
                "template_id": template,
                "status": (
                    "frozen_admitted_candidate"
                    if partition in TEST
                    else "qualification_candidate"
                ),
                "frozen_config_hash": index.get("frozen_config_hash"),
                "threshold": adapter.threshold,
                "selection": (
                    "native_subgraph_selection"
                    if template == "ocr_apt"
                    else "node_threshold"
                ),
                "profile": profile,
                "weights_hash": file_hash(weights_path / "weights.pt"),
                "calibration_hash": file_hash(calibration_path / "calibration.json"),
                "fit_split": "train",
                "calibration_split": calibration_split,
                "upstream_commit": models_PINS[template][0],
            },
        )

    if config.get("offline_scoring", False):
        score_key, score_path = stage(
            "candidate_score_stream",
            {"scoring": config.get("scoring", {})},
            {
                "weights": weights_key,
                "calibration": calibration_key,
                "features": features["test"][0],
            },
            score,
        )
        artifact = json.loads((score_path / "candidate_score_stream.json").read_text())
        artifact["production_data"] = True
        artifact["score_root"] = str(score_path / "scores")
        if template == "ocr_apt":
            artifact["stages"] = {
                "node_candidates": str(score_path / "node-score-stream.json")
            }
    else:
        artifact = {
            "artifact_kind": "runtime_resources",
            "partition": partition,
            "template_id": template,
            "threshold": adapter.threshold,
            "fit_split": "train",
            "calibration_split": calibration_split,
            "production_data": True,
            "weights_hash": file_hash(weights_path / "weights.pt"),
            "calibration_hash": file_hash(calibration_path / "calibration.json"),
            "upstream_commit": models_PINS[template][0],
        }
    artifact["dependency_hashes"] = {
        "weights": weights_key,
        "calibration": calibration_key,
        **({"score_stream": score_key} if config.get("offline_scoring", False) else {}),
        **{"features_" + role: value[0] for role, value in features.items()},
    }
    resources = {
        "weights": {
            "path": str(weights_path / "weights.pt"),
            "hash": file_hash(weights_path / "weights.pt"),
        },
        "calibration": {
            "path": str(calibration_path / "calibration.json"),
            "hash": file_hash(calibration_path / "calibration.json"),
        },
    }
    if text_key:
        resources["text"] = {
            "path": str(text_path),
            "files": {f.name: file_hash(f) for f in text_path.iterdir() if f.is_file()},
        }
        artifact["dependency_hashes"]["text"] = text_key
    artifact["runtime_backend"] = {
        "kind": "reconstruction",
        "template_id": template,
        "partition": partition,
        "profile": profile,
        "window_ns": index["window_ns"],
        "graph_mode": index.get("graph_mode", "fixed"),
        "test_dates": index.get("test_dates", []),
        "relation_vocabulary": list(next(iter(vocabularies))),
        "source_snapshot_hash": index["source_snapshot_hash"],
        "frozen_config_hash": index.get("frozen_config_hash"),
        "resources": resources,
        "update_order": "score_before_update",
        "time_bounds": time_bounds,
        "subgraphs": config.get("subgraphs")
        or load_yaml(resource_root() / "configs/detectors/ocr_apt.yaml")["subgraphs"],
    }
    artifact["resource_files"] = [
        {"path": value["path"], "hash": value["hash"]}
        for value in resources.values()
        if "hash" in value
    ]
    if text_key:
        artifact["resource_files"].extend(
            {"path": str(text_path / name), "hash": checksum}
            for name, checksum in resources["text"]["files"].items()
        )
    # 正式发布由 prepare_one 写入 run.json，不在临时目录重复发布同一清单。
    return artifact


def preparation_method(name: str):
    return {
        "velox": CoreAdapter,
        "orthrus": CoreAdapter,
        "nodlink": CoreAdapter,
        "ocr_apt": ReconstructionPreparation,
    }[name]
