"""模型训练、验证、早停、校准及来源追踪。"""

from __future__ import annotations

from copy import deepcopy
from itertools import groupby
from pathlib import Path
from threading import Lock
import math
import random
import shutil

import numpy as np
import torch
import yaml

from config import CORE, build_config, bundled_identity
from detectors.inference import (
    core_score_rows,
    reconstruction_rows,
    reconstruction_scores,
)
from detectors.models.nodlink import NODLINKModel
from detectors.models.ocr_apt import TypedOCRAPTModel
from detectors.models.temporal import build_model, optimizer_factory
from env.schemas import Edge
from preprocessing.datasets import (
    get_rel2id,
    get_split_to_files,
    init_database_connection,
    source_PIN as PIN,
    source_TEST as TEST,
    source_TRAIN as TRAIN,
)
from preprocessing.graph_data import batch_graphs, get_preprocessed_graphs
from preprocessing.runtime import get_device, set_seed
from runtime_metrics import (
    append_metrics,
    finite_loss,
    log,
    log_tqdm,
    record_run,
    resume_metrics,
)
from storage import (
    ROOT,
    atomic_json,
    digest,
    file_hash,
    load_tensor_artifact,
    require_test_inputs,
)
import preprocessing.features.pipeline as features
import preprocessing.graphs as graphs

_TRAIN_LOCK = Lock()


def fit_native_velox(cfg, native, output):
    """原生模型与训练批次；固定末轮选模，训练循环不调用验证或测试。"""
    native.set_seed(cfg)
    device = native.get_device(cfg)
    train, validation, testing, capacity = native.get_preprocessed_graphs(cfg)
    model = native.build_model(train[0][0], device, cfg, capacity)
    optimizer = native.optimizer_factory(cfg, parameters=set(model.parameters()))
    epochs = log_tqdm(
        range(cfg.detection.gnn_training.num_epochs), "VELOX training epochs"
    )
    for epoch in epochs:
        model.reset_state()
        model.to_fine_tuning(False)
        total = count = 0
        for graph_batch in train:
            accumulated = torch.zeros(1, device=device)
            for index, graph in enumerate(
                log_tqdm(graph_batch, f"VELOX epoch {epoch + 1} train", leave=False)
            ):
                graph.to(device)
                model.train()
                optimizer.zero_grad()
                loss = model(graph)["loss"]
                accumulated = accumulated + loss
                total += finite_loss(loss)
                count += 1
                if (index + 1) % cfg.detection.gnn_training.grad_accumulation == 0:
                    accumulated.backward()
                    optimizer.step()
                    accumulated = torch.zeros(1, device=device)
                graph.to("cpu")
            if accumulated.requires_grad:
                accumulated.backward()
                optimizer.step()
        epochs.set_postfix(loss=total / count)
        append_metrics(
            output,
            {
                "algorithm": "detector",
                "epoch": epoch + 1,
                "step": epoch + 1,
                "loss": total / count,
            },
        )
    return model, validation, testing


class DetectorTrainer:
    def __init__(
        self,
        template_id,
        partition,
        work_root,
        db,
        seed=0,
        frozen_config_hash=None,
        frozen_inventory_path=None,
        use_cpu=False,
        fit_config=None,
        scoring_config=None,
        feature_view=None,
    ):

        if not Path(work_root).is_absolute():
            raise ValueError("absolute artifact root required")
        self.root = ROOT
        self.work = Path(work_root).resolve()
        self.template_id, self.partition, self.seed = template_id, partition, seed
        if template_id not in CORE:
            raise ValueError("core adapter template not supported")
        if partition not in TRAIN and not (partition in TEST and frozen_config_hash):
            raise ValueError("test preparation requires frozen config")
        if partition in TEST:

            require_test_inputs(frozen_inventory_path, frozen_config_hash)
        self.work.mkdir(parents=True, exist_ok=True)
        self.cfg_profile = CORE[template_id]["upstream_config"]
        self.database_config = dict(db)
        self.use_cpu = use_cpu
        self.cfg = build_config(
            self.cfg_profile, partition, self.work, db, seed, use_cpu
        )
        self.fit_config = dict(fit_config or {})

        if set(self.fit_config) - {"epochs", "learning_rate"}:
            raise ValueError("core fit supports epochs/learning_rate only")
        if any(
            not isinstance(v, (int, float)) or v <= 0 for v in self.fit_config.values()
        ):
            raise ValueError("positive core fit values required")
        self.scoring_config = scoring_config or {
            "max_rows": 10000,
            "shard_by": "rows",
            "state_policy": "frozen",
        }
        self.feature_view = feature_view or self.cfg_profile
        self.apply_fit_config()
        self.source_identity = bundled_identity()
        self.model = None
        self.data = None

    # 将研究配置应用到核心模型训练参数。
    def apply_fit_config(self):
        if "epochs" in self.fit_config:
            if not isinstance(self.fit_config["epochs"], int):
                raise ValueError("epochs must be integer")
            self.cfg.training.num_epochs = self.fit_config["epochs"]
        if "learning_rate" in self.fit_config:
            self.cfg.training.lr = self.fit_config["learning_rate"]

    # 调用内置图构建和特征准备流程。
    def build_features(self):

        for stage in (
            graphs.main,
            features.transform_graphs,
            features.fit_features,
            features.infer_features,
            batch_graphs,
        ):
            stage(self.cfg)
        self.data = get_preprocessed_graphs(self.cfg)
        return {
            "feature_view": CORE[self.template_id]["upstream_config"],
            "upstream_commit": PIN,
            "fit_split": "train",
            "config_hash": digest(
                {k: v for k, v in self.cfg.items() if k != "database"}
            ),
            "bundled_source": self.source_identity,
        }

    # 在正常训练数据上拟合核心检测模型。
    def fit(self):

        if self.data is None:
            self.build_features()
        train, val, test, max_nodes = self.data
        set_seed(self.cfg, seed=self.seed)
        device = get_device(self.cfg)
        self.model = build_model(
            data_sample=train[0][0], device=device, cfg=self.cfg, max_node_num=max_nodes
        )
        optimizer = optimizer_factory(self.cfg, parameters=set(self.model.parameters()))

        record_run(
            self.work,
            {**dict(self.cfg), "seed": self.seed},
            stage="detector",
            identity={
                "partition": self.partition,
                "template_id": self.template_id,
                "upstream_commit": PIN,
                "source": self.source_identity,
            },
            resolved={
                "optimizer": optimizer.defaults,
                "loss_reduction": "mean_batch_loss_divided_by_grad_accumulation",
            },
        )
        resume_metrics(self.work, 0)
        losses = []

        # 固定轮数，最后一轮；不按测试指标或验证损失选择权重。
        for epoch in log_tqdm(range(self.cfg.training.num_epochs), "Training epochs"):
            self.model.reset_state()
            self.model.to_fine_tuning(False)
            self.model.train()
            optimizer.zero_grad()
            accumulated = 0
            total = 0.0
            count = 0
            for dataset in train:
                for graph in dataset:
                    graph = graph.to(device)
                    loss = (
                        self.model(graph)["loss"] / self.cfg.training.grad_accumulation
                    )
                    if not torch.isfinite(loss).all():
                        raise FloatingPointError(
                            "core detector training loss is not finite"
                        )
                    loss.backward()
                    accumulated += 1
                    count += 1
                    total += float(loss.detach())
                    if accumulated == self.cfg.training.grad_accumulation:
                        optimizer.step()
                        optimizer.zero_grad()
                        accumulated = 0
                    graph.to("cpu")
            if accumulated:
                optimizer.step()
                optimizer.zero_grad()
            losses.append({"epoch": epoch, "loss": total / max(1, count)})
            append_metrics(
                self.work,
                {
                    "algorithm": "detector",
                    "step": epoch + 1,
                    "epoch": epoch,
                    "loss": losses[-1]["loss"],
                },
            )
        torch.save(self.model.state_dict(), self.work / "final_detector.pt")
        atomic_json(
            self.work / "fit.json",
            {
                "partition": self.partition,
                "seed": self.seed,
                "upstream_commit": PIN,
                "template_id": self.template_id,
                "epochs": losses,
                "checkpoint_selection": "last",
                "early_stopping": None,
                "weights_hash": file_hash(self.work / "final_detector.pt"),
            },
        )
        return self.work / "final_detector.pt"

    # 对指定数据划分运行原生模型评分。
    def _score(self, split):

        if self.model is None:
            raise ValueError("fit or load model first")
        device = get_device(self.cfg)
        self.model.eval()
        self.model.reset_state()
        records = []
        batch_index = 0
        # 关闭梯度计算，逐批执行原生模型评分。
        with torch.no_grad():
            for dataset in self.data[{"validation": 1, "test": 2}[split]]:
                for graph in log_tqdm(dataset, f"Scoring {split}"):
                    graph = graph.to(device)
                    result = self.model(
                        graph, inference=True, validation=split == "validation"
                    )
                    if not torch.isfinite(result["loss"]).all():
                        raise FloatingPointError("core detector scores are not finite")
                    values = result["loss"].detach().cpu().tolist()
                    pairs = graph.original_edge_index.detach().cpu().tolist()
                    times = graph.t.detach().cpu().tolist()
                    relations = (
                        (graph.edge_type.argmax(dim=1) + 1).detach().cpu().tolist()
                    )
                    if len(values) != len(times):
                        raise ValueError("upstream score alignment changed")
                    available = max(times)
                    for s, d, t, r, score in zip(
                        pairs[0], pairs[1], times, relations, values
                    ):
                        records.append(
                            {
                                "batch_index": batch_index,
                                "src_index_id": str(s),
                                "dst_index_id": str(d),
                                "event_ns": int(t),
                                "relation_id": int(r),
                                "score": float(score),
                                "available_ns": int(available),
                                "window_start_ns": int(min(times)),
                            }
                        )
                    graph.to("cpu")
                    batch_index += 1
        return records

    # 依据验证损失冻结检测阈值。
    def calibrate(self):
        rows = self._score("validation")
        scores = sorted(r["score"] for r in rows)
        if not scores:
            raise ValueError("empty benign calibration")
        # Matches upstream max_val_loss threshold; empirical percentile is display
        # scale only and never fitted on the mixed stream.
        self.calibration = {
            "threshold": max(scores),
            "sorted_benign_scores": scores,
            "method": "max_val_loss",
            "split": "validation",
            "partition": self.partition,
        }
        log(
            f"Calibration complete: benign validation maximum {self.calibration['threshold']:.6g}"
        )
        atomic_json(self.work / "calibration.json", self.calibration)
        return self.calibration

    # 将原生模型评分转换为可追溯的评分流。
    def score_stream(self, lineage_resolver):
        if not hasattr(self, "calibration"):
            self.calibrate()

        scores = self.calibration["sorted_benign_scores"]
        rows = []
        # 按原生批次组织评分并补齐源输入关联。
        for batch_index, batch in groupby(
            self._score("test"), key=lambda row: row["batch_index"]
        ):
            batch = list(batch)
            sources = [lineage_resolver(raw) for raw in batch]
            meta = sources[0]
            if any(
                source["graph_identity"] != meta["graph_identity"] for source in sources
            ):
                raise ValueError("native model batch crosses graph provenance boundary")
            rows.extend(
                core_score_rows(
                    [source["edge"] for source in sources],
                    [raw["score"] for raw in batch],
                    scores,
                    self.template_id,
                    meta["required_edge_ids"],
                    meta["event_time_max"],
                    meta["available_ns"],
                    batch_index,
                )
            )
        artifact = {
            "partition": self.partition,
            "seed": self.seed,
            "fit_split": "train",
            "calibration_split": "validation",
            "template_id": self.template_id,
            "rows": rows,
            "threshold": self.calibration["threshold"],
            "weights_hash": file_hash(self.work / "final_detector.pt"),
            "calibration_hash": digest(self.calibration),
            "upstream_commit": PIN,
            "bundled_source": self.source_identity,
        }
        return artifact


class SourceLineageResolver:
    """Offline provenance mapping for original graph minibatch score rows."""

    def __init__(self, cfg):

        self.cursor, self.connection = init_database_connection(cfg)
        try:
            self.relations = get_rel2id(cfg)
            self.index_uuid = {}
            for table in [
                "file_node_table",
                "subject_node_table",
                "netflow_node_table",
            ]:
                self.cursor.execute("SELECT node_uuid,index_id FROM " + table)
                for uuid, index in self.cursor.fetchall():
                    key = str(index)
                    if key in self.index_uuid and self.index_uuid[key] != uuid:
                        raise ValueError("ambiguous source index")
                    self.index_uuid[key] = uuid
            self.cfg = cfg
            self.native_edges = None
        except BaseException:
            self.close()
            raise

    # 根据原始事件字段生成稳定边标识。
    @staticmethod
    def edge_id(uuid, row):
        return "edge:" + str(uuid) + ":" + str(row).zfill(20)

    # 查询原生图批次对应的源事件集合。
    def _native_sources(self):

        paths = get_split_to_files(self.cfg, self.cfg.construction._graphs_dir)["test"]
        for path in paths:
            graph = load_tensor_artifact(path, map_location="cpu", weights_only=False)
            meta = graph.graph["native"]
            for item in meta["retained_edges"]:
                edge = Edge(
                    edge_id=item["edge_id"],
                    src_uuid="node:" + self.index_uuid[item["src"]],
                    dst_uuid="node:" + self.index_uuid[item["dst"]],
                    relation=item["relation"],
                    event_ns=item["event_ns"],
                    source_row_key=item["edge_id"],
                )
                yield {
                    **meta,
                    "required_edge_ids": meta["required_edge_ids"],
                    "edge": edge,
                    "graph_identity": str(path),
                    "src_index_id": item["src"],
                    "dst_index_id": item["dst"],
                }

    # 解析模型评分行的原始节点与事件关联。
    def __call__(self, raw):
        if self.native_edges is None:
            self.native_edges = iter(self._native_sources())
        source = next(self.native_edges)
        edge = source["edge"]
        if (
            raw["src_index_id"],
            raw["dst_index_id"],
            raw["event_ns"],
            self.relations[raw["relation_id"]],
        ) != (
            source["src_index_id"],
            source["dst_index_id"],
            edge.event_ns,
            edge.relation,
        ):
            raise ValueError("offline native graph/score sequence differs")
        return source

    # 关闭来源解析使用的数据库资源。
    def close(self):
        self.connection.close()


def early_stopping_config(value):
    if value is None:
        return None
    if (
        set(value) - {"patience", "evaluation_interval", "max_delta"}
        or "patience" not in value
    ):
        raise ValueError(
            "early stopping requires patience and optional evaluation_interval/max_delta"
        )
    for key in ("patience", "evaluation_interval"):
        if key in value and (type(value[key]) is not int or value[key] < 1):
            raise ValueError("early stopping counts must be positive integers")
    if "max_delta" in value and (
        not isinstance(value["max_delta"], (int, float)) or value["max_delta"] < 0
    ):
        raise ValueError("early stopping max_delta must be nonnegative")
    return dict(value)


models_PINS = {
    "ocrapt_local_subgraph": (
        "d927daf6057c80a46bdc5e44d7aa373d4a3ad5d3",
        "https://github.com/CoDS-GCS/OCR-APT",
    ),
    "nodlink_process_reconstruction": (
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


def typed_node_scores(values, manifest, type_names):
    """同一类型和 UUID 的跨窗最高分；供 OCR 早停与最终校准共用。"""
    maxima = {}
    for node, kind, score in zip(
        manifest["node_uuids"], manifest["node_types"], values
    ):
        key = kind, node
        maxima[key] = max(maxima.get(key, -math.inf), score)
    return {
        kind: sorted(score for (name, _), score in maxima.items() if name == kind)
        for kind in type_names
        if kind in manifest["node_types"]
    }


class ReconstructionTrainer:
    def __init__(
        self,
        root,
        template,
        partition,
        profile,
        seed,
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
        self.template, self.partition, self.profile, self.seed = (
            template,
            partition,
            profile,
            seed,
        )
        # 同一实验seed控制Python、NumPy及PyTorch，不留下第三方默认随机状态。

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.implementation_hash = digest(
            {
                str(p.relative_to(Path(__file__).parent)): file_hash(p)
                for p in sorted((Path(__file__).parent / "models").rglob("*.py"))
            }
        )

    def calibrate(self, features, manifest):
        """算法拥有阈值来源：OCR benign val 按类型 Q99.9，NODLINK val Q90。"""

        ocr = self.template == "ocrapt_local_subgraph"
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

    # 将候选模型输出转换为带来源关联的评分流。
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
            "seed": self.seed,
        }

    def score(self, features, manifest):

        return reconstruction_scores(self.template, self.model, features)


class OCRAPTTrainer(ReconstructionTrainer):
    def __init__(self, root, partition, profile, seed, **freeze):
        specifications = yaml.safe_load(
            (ROOT / "configs/detectors/registry.yaml").read_text()
        )["detectors"]
        defaults = next(
            spec["fit"]
            for spec in specifications
            if spec["template_id"] == "ocrapt_local_subgraph"
        )
        profile = {
            **{
                key: value for key, value in defaults.items() if key != "early_stopping"
            },
            **profile,
        }
        super().__init__(
            root, "ocrapt_local_subgraph", partition, profile, seed, **freeze
        )

        torch.manual_seed(seed)
        self.model = TypedOCRAPTModel(**profile)

    def fit(
        self, features, manifest, output=None, validation=None, early_stopping=None
    ):
        """逐类型独立优化；每个输入图保留原始中心/半径更新顺序。"""
        graphs = features.to_data_list()
        validation_features, validation_manifest = validation
        self.model.in_dim = features.x.shape[1]
        self.model.prototype.in_dim = features.x.shape[1]
        self.model.models = torch.nn.ModuleDict()
        for type_id in sorted(features.node_type.unique().tolist()):
            set_seed(seed=self.seed)
            model = self.model.prototype.init_model(**self.model.prototype.kwargs)
            self.model.models[str(type_id)] = model
            name = self.model.type_names[type_id]
            stopping = early_stopping or {}
            model.patience = stopping.get("patience", model.patience)
            model.max_delta = stopping.get("max_delta", model.max_delta)
            evaluation_interval = stopping.get("evaluation_interval", 1)
            model.malicious_percentage = 0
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
                threshold, tnr, stopped = None, None, False
                if (
                    epoch == 0
                    or (epoch + 1) % evaluation_interval == 0
                    or epoch + 1 == self.model.prototype.epoch
                ):
                    train_scores = self._type_scores(features, manifest, type_id)
                    val_scores = self._type_scores(
                        validation_features, validation_manifest, type_id
                    )
                    threshold = float(
                        np.quantile(train_scores, 1 - self.model.contamination)
                    )
                    tnr = float(np.mean(np.asarray(val_scores) <= threshold))
                    stopped = bool(model.early_stop_f1_auc_max(None, None, tnr))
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
                            "val_tnr": tnr,
                            "threshold": threshold,
                            "stopped": stopped,
                        },
                    )
                epochs.set_postfix(
                    loss=total / count, val_tnr=tnr, stopped=stopped, refresh=False
                )
                epochs.update(1)
                epochs.refresh()
                if stopped:
                    break
            epochs.close()
            self.model.freeze_type(type_id)
        self.selection = "independent_per_type_benign_tnr_stop"
        return self.model

    def _type_scores(self, features, manifest, type_id):
        model = self.model.models[str(type_id)]
        model.eval()
        maxima = {}
        offset = 0
        with torch.no_grad():
            for graph in features.to_data_list():
                graph = graph.to(self.model.device)
                mask = graph.node_type == type_id
                if mask.any():
                    embedding = model(graph.x, graph.edge_index, graph.edge_attr)
                    _, scores = model.loss_func(embedding[mask], train=False)
                    ids = mask.nonzero(as_tuple=True)[0].cpu().tolist()
                    for index, score in zip(ids, scores.cpu().tolist()):
                        uuid = manifest["node_uuids"][offset + index]
                        maxima[uuid] = max(maxima.get(uuid, -math.inf), score)
                offset += graph.num_nodes
                graph.to("cpu")
        if not maxima:
            raise ValueError(
                f"OCR {self.model.type_names[type_id]} has no scoring nodes"
            )
        return list(maxima.values())

    def _score_distributions(self, features, manifest):
        return typed_node_scores(
            self.score(features, manifest), manifest, self.model.type_names
        )


class NODLINKTrainer(ReconstructionTrainer):
    """PIDSMaker 图级 MSE；固定轮数、最低训练损失选模。"""

    def __init__(self, root, partition, profile, seed, **freeze):
        super().__init__(
            root, "nodlink_process_reconstruction", partition, profile, seed, **freeze
        )

        self.device = profile.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )
        torch.manual_seed(seed)
        self.model = NODLINKModel(device=self.device).to(self.device)

    def fit(
        self, features, manifest, output=None, validation=None, early_stopping=None
    ):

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
