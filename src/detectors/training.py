"""模型训练、验证、早停、校准及来源追踪。"""

from __future__ import annotations

from contextlib import contextmanager
from itertools import groupby
from pathlib import Path
from threading import Lock
import math
import random
import shutil
import time

from config import CORE
from preprocessing.datasets import (
    source_PIN as PIN,
    source_TEST as TEST,
    source_TRAIN as TRAIN,
)
from storage import atomic_json, digest, file_hash, load_tensor_artifact

_TRAIN_LOCK = Lock()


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
        calibration_config=None,
        scoring_config=None,
        feature_view=None,
        adapter_version=None,
    ):
        from config import build_config, bundled_identity, ROOT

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
            from storage import require_test_inputs

            require_test_inputs(frozen_inventory_path, frozen_config_hash)
        self.work.mkdir(parents=True, exist_ok=True)
        self.cfg_profile = CORE[template_id]["upstream_config"]
        self.database_config = dict(db)
        self.use_cpu = use_cpu
        self.cfg = build_config(
            self.cfg_profile, partition, self.work, db, seed, use_cpu
        )
        self.fit_config = dict(fit_config or {})

        self.early_stopping = early_stopping_config(
            self.fit_config.get("early_stopping")
        )
        if set(self.fit_config) - {"epochs", "learning_rate", "early_stopping"}:
            raise ValueError("core fit supports epochs/learning_rate only")
        if any(
            not isinstance(v, (int, float)) or v <= 0
            for k, v in self.fit_config.items()
            if k != "early_stopping"
        ):
            raise ValueError("positive core fit values required")
        self.calibration_config = calibration_config or {
            "method": "max_val_loss",
            "quantile": 1.0,
        }
        self.scoring_config = scoring_config or {
            "max_rows": 10000,
            "shard_by": "rows",
            "state_policy": "frozen",
        }
        self.feature_view = feature_view or self.cfg_profile
        self.adapter_version = adapter_version or "bundled-v1"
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
        import preprocessing.features.pipeline as features
        import preprocessing.graphs as graphs
        from preprocessing.graph_data import batch_graphs, get_preprocessed_graphs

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
        import torch
        from detectors.models.temporal import build_model, optimizer_factory
        from preprocessing.runtime import get_device, set_seed

        if self.data is None:
            self.build_features()
        train, val, test, max_nodes = self.data
        set_seed(self.cfg, seed=self.seed)
        device = get_device(self.cfg)
        self.model = build_model(
            data_sample=train[0][0], device=device, cfg=self.cfg, max_node_num=max_nodes
        )
        optimizer = optimizer_factory(self.cfg, parameters=set(self.model.parameters()))
        from runtime_metrics import (
            record_run,
            append_metrics,
            plot_metrics,
            resume_metrics,
        )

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

        stopper = (
            ValidationStop(
                self.work, self.early_stopping, "mean_validation_edge_objective"
            )
            if self.early_stopping
            else None
        )
        stopped = False
        # 使用原生自监督目标；新协议按正常验证目标早停，不按测试攻击标签选模。
        for epoch in range(self.cfg.training.num_epochs):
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
            if stopper:
                begin = time.perf_counter()
                self.model.eval()
                self.model.reset_state()
                val_total, val_count = 0.0, 0
                with validation_rng(self.seed), torch.no_grad():
                    for dataset in val:
                        for graph in dataset:
                            graph = graph.to(device)
                            # inference=True返回原生逐边目标；不用带标签的validation指标。
                            values = self.model(
                                graph, inference=True, validation=False
                            )["loss"]
                            if not torch.isfinite(values).all():
                                raise FloatingPointError("nonfinite validation loss")
                            val_total += float(values.sum())
                            val_count += values.numel()
                            graph.to("cpu")
                if not val_count:
                    raise ValueError("empty benign validation split")
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                stopper.validation_seconds += time.perf_counter() - begin
                losses[-1]["val_loss"] = val_total / val_count
                stopped = stopper.update(epoch + 1, losses[-1]["val_loss"], self.model)
            append_metrics(
                self.work,
                {
                    "algorithm": "detector",
                    "step": epoch + 1,
                    "epoch": epoch,
                    "loss": losses[-1]["loss"],
                    **({"val_loss": losses[-1]["val_loss"]} if stopper else {}),
                },
            )
            plot_metrics(self.work)
            if stopped:
                break
        selection = (
            stopper.restore(self.model, len(losses), stopped) if stopper else None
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
                "checkpoint_selection": "benign_validation_loss" if stopper else "last",
                "early_stopping": selection,
                "weights_hash": file_hash(self.work / "final_detector.pt"),
            },
        )
        return self.work / "final_detector.pt"

    # 对指定数据划分运行原生模型评分。
    def _score(self, split):
        import torch
        from preprocessing.runtime import get_device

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
                for graph in dataset:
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
            "threshold": (
                max(scores)
                if self.calibration_config["method"] == "max_val_loss"
                else scores[
                    max(
                        0,
                        math.ceil(self.calibration_config["quantile"] * len(scores))
                        - 1,
                    )
                ]
            ),
            "sorted_benign_scores": scores,
            "method": self.calibration_config["method"],
            "split": "validation",
            "partition": self.partition,
        }
        atomic_json(self.work / "calibration.json", self.calibration)
        return self.calibration

    # 将原生模型评分转换为可追溯的评分流。
    def score_stream(self, lineage_resolver):
        if not hasattr(self, "calibration"):
            self.calibrate()
        from detectors.inference import core_score_rows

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
        from preprocessing.datasets import init_database_connection
        from preprocessing.datasets import get_rel2id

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
        from env.schemas import Edge
        from preprocessing.datasets import get_split_to_files

        required = set()
        paths = get_split_to_files(self.cfg, self.cfg.construction._graphs_dir)["test"]
        for path in paths:
            graph = load_tensor_artifact(path, map_location="cpu", weights_only=False)
            meta = graph.graph["native"]
            required.update(meta["required_edge_ids"])
            inputs = (
                sorted(required)
                if "tgn" in self.cfg.training.encoder.used_methods
                else meta["required_edge_ids"]
            )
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
                    "required_edge_ids": inputs,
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
        set(value) != {"patience"}
        or type(value["patience"]) is not int
        or value["patience"] < 1
    ):
        raise ValueError("early stopping requires a positive integer patience")
    return {
        "patience": value["patience"],
        "mode": "min",
        "min_delta": 0.0,
        "validation_interval": 1,
        "restore_best": True,
        "selection": "benign_validation_loss",
    }


@contextmanager
def validation_rng(seed):
    """固定验证采样且恢复训练随机状态，避免验证改变下一轮训练抽样。"""
    import numpy as np
    import torch

    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng():
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class ValidationStop:
    """只在严格改善时保存；连续配置轮数未改善停止，非有限损失直接报错。"""

    def __init__(self, output, config, metric):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.config, self.metric = config, metric
        self.best, self.best_epoch, self.bad_epochs = math.inf, None, 0
        self.started = time.perf_counter()
        self.validation_seconds = 0.0
        import torch

        self.cuda = torch.cuda.is_available()
        if self.cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

    # 根据当前验证损失更新最佳轮次和停止计数。
    def update(self, epoch, loss, model, extras=None):
        import torch

        if not math.isfinite(loss):
            raise FloatingPointError("nonfinite benign validation loss")
        if loss < self.best:
            self.best, self.best_epoch, self.bad_epochs = loss, epoch, 0
            # torch.save立即序列化，避免后续优化器更新覆盖所谓的最佳权重。
            torch.save(
                {"state_dict": model.state_dict(), "extras": extras or {}},
                self.output / "best_validation.pt",
            )
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.config["patience"]

    # 从已保存状态恢复模型或环境。
    def restore(self, model, epochs_completed, stopped):
        import torch

        if self.best_epoch is None:
            raise ValueError("no valid validation checkpoint")
        saved = load_tensor_artifact(
            self.output / "best_validation.pt", weights_only=False
        )
        model.load_state_dict(saved["state_dict"])
        for key, value in saved["extras"].items():
            setattr(model, key, value)
        if self.cuda:
            torch.cuda.synchronize()
        report = {
            **self.config,
            "metric": self.metric,
            "best_epoch": self.best_epoch,
            "best_validation_loss": self.best,
            "epochs_completed": epochs_completed,
            "stop_reason": "patience" if stopped else "epoch_limit",
            "training_including_validation_seconds": time.perf_counter() - self.started,
            "validation_seconds": self.validation_seconds,
            "gpu_peak_allocated_bytes": (
                torch.cuda.max_memory_allocated() if self.cuda else None
            ),
            "gpu_peak_reserved_bytes": (
                torch.cuda.max_memory_reserved() if self.cuda else None
            ),
            "gpu_measurement": (
                "pytorch_current_device_peak" if self.cuda else "not_used"
            ),
        }
        atomic_json(self.output / "early-stopping.json", report)
        return report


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
        raise ValueError("unversioned features")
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
        seed,
        frozen_inventory=None,
        frozen_config_hash=None,
    ):
        if partition in TEST:
            from storage import require_test_inputs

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
        import numpy as np
        import torch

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

    # 用验证集评分计算固定异常阈值。
    def calibrate(self, features, manifest):
        check_features(manifest, self.partition, "validation")
        scores = sorted(self.score(features, manifest))
        if not scores or not all(math.isfinite(value) for value in scores):
            raise ValueError("empty or invalid benign calibration")
        self.benign_scores = scores
        percentile = (
            0.8
            if self.template == "nodlink_process_reconstruction"
            else 1 - self.model.contamination
        )
        # NODLINK original percentile 80; OCRAPTModel configured contamination; no
        # mixed-test threshold or labels. Linear percentile matches numpy.
        pos = (len(scores) - 1) * percentile
        lo = math.floor(pos)
        hi = math.ceil(pos)
        self.threshold = scores[lo] + (scores[hi] - scores[lo]) * (pos - lo)
        return {
            "threshold": self.threshold,
            "partition": self.partition,
            "split": "validation",
            "sample_size": len(scores),
        }

    # 将候选模型输出转换为带来源关联的评分流。
    def score_stream(self, features, manifest):
        check_features(manifest, self.partition, "test")
        values = self.score(features, manifest)
        if len(values) != len(manifest["node_uuids"]):
            raise ValueError("candidate output lineage mismatch")
        if not all(math.isfinite(value) for value in values):
            raise ValueError("nonfinite candidate scores")
        from detectors.inference import reconstruction_rows

        rows = reconstruction_rows(values, manifest, self.benign_scores)
        return {
            "partition": self.partition,
            "template_id": self.template,
            "rows": rows,
            "threshold": self.threshold,
            "status": "qualification_candidate",
            "seed": self.seed,
        }


class OCRAPTTrainer(ReconstructionTrainer):
    def __init__(self, root, partition, profile, seed, **freeze):
        super().__init__(
            root, "ocrapt_local_subgraph", partition, profile, seed, **freeze
        )
        from detectors.models.ocr_apt import OCRAPTModel
        import torch

        torch.use_deterministic_algorithms(True)

        torch.manual_seed(seed)
        self.model = OCRAPTModel(**profile)

    # 使用正常训练特征拟合局部子图模型。
    def fit(
        self, features, manifest, output=None, validation=None, early_stopping=None
    ):
        import torch

        check_features(manifest, self.partition, "train")

        stopper = None
        stopped = False
        if early_stopping:
            if output is None or validation is None:
                raise ValueError(
                    "early stopping requires output and benign validation features"
                )
            val_features, val_manifest = validation
            check_features(val_manifest, self.partition, "validation")
            if val_manifest.get("contained_splits", ["validation"]) != ["validation"]:
                raise ValueError(
                    "validation must contain only benign validation records"
                )
        if features.x.shape[0] != len(manifest["node_uuids"]):
            raise ValueError("node feature lineage mismatch")
        if not features.active_mask.all():
            raise ValueError("fit graph must contain only normal-train samples")
        if manifest.get("contained_splits") != ["train"]:
            raise ValueError(
                "candidate fitting graph must contain only normal-train records"
            )
        # 保留原模型/采样/损失/优化器；用户批准以正常验证损失早停，
        # 不使用原上游带攻击标签的F1选模及反复调contamination。
        from torch_geometric.loader import NeighborLoader

        detector = self.model
        detector.num_nodes, detector.in_dim = features.x.shape
        detector.process_graph(features)
        detector.batch_size = detector.batch_size or features.x.shape[0]
        detector.model = detector.init_model(**detector.kwargs)
        optimizer = torch.optim.Adam(
            detector.model.parameters(),
            lr=detector.lr,
            weight_decay=detector.weight_decay,
        )
        loader = NeighborLoader(
            features, detector.num_neigh, batch_size=detector.batch_size
        )
        if early_stopping:
            if not val_features.active_mask.all():
                raise ValueError("validation graph contains non-validation samples")
            val_loader = NeighborLoader(
                val_features, detector.num_neigh, batch_size=detector.batch_size
            )
            stopper = ValidationStop(
                output, early_stopping, "mean_validation_ocgnn_objective"
            )
        # 每轮验证不更新中心和半径，也不使用原上游的带标签F1选择。

        for epoch in range(detector.epoch):
            detector.model.train()
            total, count = 0.0, 0
            for sampled in loader:
                loss, _ = detector.forward_model(sampled, train=True)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.detach())
                count += 1
            val_loss = None
            if stopper:
                begin = time.perf_counter()
                detector.model.eval()
                val_total, val_count = 0.0, 0
                with validation_rng(self.seed), torch.no_grad():
                    for sampled in val_loader:
                        loss, _ = detector.forward_model(sampled, train=False)
                        n = int(sampled.active_mask[: sampled.batch_size].sum())
                        val_total += float(loss) * n
                        val_count += n
                if not val_count:
                    raise ValueError("empty benign validation split")
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                stopper.validation_seconds += time.perf_counter() - begin
                val_loss = val_total / val_count
                stopped = stopper.update(
                    epoch + 1,
                    val_loss,
                    detector.model,
                    {"c": detector.model.c, "r": detector.model.r},
                )
            if output is not None:
                from runtime_metrics import append_metrics, plot_metrics

                append_metrics(
                    output,
                    {
                        "algorithm": "detector",
                        "step": epoch + 1,
                        "epoch": epoch,
                        "loss": total / max(1, count),
                        **({"val_loss": val_loss} if stopper else {}),
                    },
                )
                plot_metrics(output)
            if stopped:
                break
        if stopper:
            stopper.restore(detector.model, epoch + 1, stopped)
        return self.model

    # 对给定特征计算模型异常分数。
    def score(self, features, manifest):
        from detectors.inference import reconstruction_scores

        return reconstruction_scores(self.template, self.model, features)


class NODLINKTrainer(ReconstructionTrainer):
    """PIDSMaker 的图级前向与均值 MSE，保留批准的正常验证早停。"""

    def __init__(self, root, partition, profile, seed, **freeze):
        super().__init__(
            root, "nodlink_process_reconstruction", partition, profile, seed, **freeze
        )
        import torch
        from detectors.models.nodlink import NODLINKModel

        if type(profile.get("epochs")) is not int or profile["epochs"] <= 0:
            raise ValueError("NODLINK requires positive fit.epochs")
        if set(profile) - {
            "epochs",
            "learning_rate",
            "weight_decay",
            "device",
        }:
            raise ValueError("unsupported NODLINK fit parameters")
        self.device = profile.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )
        torch.manual_seed(seed)
        self.model = NODLINKModel(device=self.device).to(self.device)

    # 拟合模型并保存评分状态。
    def fit(
        self, features, manifest, output=None, validation=None, early_stopping=None
    ):
        import torch
        from runtime_metrics import append_metrics, plot_metrics

        check_features(manifest, self.partition, "train")
        if len(features.x) != len(manifest["node_uuids"]):
            raise ValueError("NODLINK node feature lineage mismatch")
        stopper, stopped = None, False
        if early_stopping:
            if validation is None or output is None:
                raise ValueError("normal validation and output required")
            check_features(validation[1], self.partition, "validation")
            stopper = ValidationStop(output, early_stopping, "validation_mean_mse")
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.profile.get("learning_rate", 0.001),
            weight_decay=self.profile.get("weight_decay", 1e-5),
        )
        # PIDSMaker 每个图一次优化，不把互不相连的窗口合并为一个训练样本。
        graphs = features.to_data_list()
        for epoch in range(self.profile["epochs"]):
            self.model.train()
            total = 0.0
            for graph in graphs:
                graph = graph.to(self.device)
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(self.model(graph), graph.x)
                loss.backward()
                optimizer.step()
                total += float(loss.detach())
            val_loss = None
            if stopper:
                began = time.perf_counter()
                self.model.eval()
                with validation_rng(self.seed), torch.no_grad():
                    losses = []
                    for graph in validation[0].to_data_list():
                        graph = graph.to(self.device)
                        losses.append(
                            float(
                                torch.nn.functional.mse_loss(self.model(graph), graph.x)
                            )
                        )
                val_loss = sum(losses) / len(losses)
                stopper.validation_seconds += time.perf_counter() - began
                stopped = stopper.update(epoch + 1, val_loss, self.model)
            if output is not None:
                append_metrics(
                    output,
                    {
                        "algorithm": "detector",
                        "step": epoch + 1,
                        "epoch": epoch,
                        "loss": total / len(graphs),
                        **({"val_loss": val_loss} if stopper else {}),
                    },
                )
                plot_metrics(output)
            if stopped:
                break
        if stopper:
            stopper.restore(self.model, epoch + 1, stopped)
        return self.model

    # 对给定特征计算模型异常分数。
    def score(self, features, manifest):
        from detectors.inference import reconstruction_scores

        return reconstruction_scores(self.template, self.model, features)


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
