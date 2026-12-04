"""统一组织检测方法的特征拟合、模型训练、正常校准和冻结产物发布。"""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import json
import math
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import torch
from torch_geometric.data import Batch
import yaml

from apt_detection_agent.detectors.artifacts import load_deployment, publish_deployment
from apt_detection_agent.detectors.configuration import CALIBRATION_SPLITS
from apt_detection_agent.detectors.inference import NormalReference, ocr_scores, reference_profile
from apt_detection_agent.detectors.models import orthrus
from apt_detection_agent.detectors.models.flash import FlashModel, flash_batches, flash_predictions, flash_scores
from apt_detection_agent.detectors.models.magic import MagicKNN, MagicModel
from apt_detection_agent.detectors.models.provfusion import ProvFusionModel, ProvFusionKNN, ProvFusionVoting, provfusion_scores
from apt_detection_agent.detectors.models.nodlink import NodlinkScorer, VariationalAutoencoder
from apt_detection_agent.detectors.models.ocr_apt import TypedOCRAPTModel
from apt_detection_agent.detectors.models.velox import VeloxModel
from apt_detection_agent.detectors.native import capture_rng, runtime_descriptor
from apt_detection_agent.environment.windows import Visibility
from apt_detection_agent.preprocessing.dataset import DatasetAdapter, date_bounds, public_dataset
from apt_detection_agent.preprocessing.events import NODE_TYPES, input_identity, prepare_source
from apt_detection_agent.preprocessing.graph_data import get_rel2id
from apt_detection_agent.preprocessing.featurization import featurize_velox, featurize_orthrus, featurize_nodlink, featurize_flash, featurize_magic, featurize_provfusion, featurize_ocr, prepare_graph
from apt_detection_agent.preprocessing.runtime import set_seed
from apt_detection_agent.utils.artifacts import ResultStore, update_run
from apt_detection_agent.utils.configuration import MethodPaths, SEED, TEST_PARTITIONS, TRAIN_PARTITIONS, load_yaml, resource_root, cuda_device
from apt_detection_agent.utils.runtime import measure_resources, append_metrics, finite_loss, log, log_tqdm, configure_cuda_devices
from apt_detection_agent.utils.storage import ROOT, atomic_json, load_tensor_artifact, temporary_directory


def train(config, datasets_name, detector_name, gpu) -> list[dict]:
    """单次调用只训练指定方法，直接使用服务器 GPU 编号，数据集依次执行。"""
    configure_cuda_devices((f"cuda:{gpu}",))
    torch.cuda.set_device(0)
    selected = list(jobs(config, datasets_name, detector_name))
    if not selected:
        raise ValueError("no enabled detector and partition combinations")
    execution = {**load_yaml(ROOT / "configs/execution.yaml")["detector_training"], "device": f"cuda:{gpu}"}
    return [prepare_one(config, job, execution) for job in selected]


def execute(config, command, datasets_name, detector_name=None):
    """查询所选数据集上已启用检测方法的准备状态。"""
    selected = list(jobs(config, datasets_name, detector_name))
    if not selected:
        raise ValueError("no enabled detector and partition combinations")
    if command == "status":
        return [state(config, job) for job in selected]
    raise ValueError("unsupported operation")


def prepare_normal_reference(config, output, adapter=None):
    """只从正常训练窗口拟合统计参考，不训练或评分检测模型。"""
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
            iter_windows(adapter, source["dates"]["train"], interval), total=total, desc="Normal training reference", unit="window"
        )
        with temporary_directory(output.parent, prefix="normal-fit-") as scratch:
            profile.fit_windows(windows, Path(scratch) / "windows.jsonl")
        normal = reference_profile(profile.profile, source, profile.feature_distributions)
        atomic_json(output, normal)
        return normal["profile_hash"]
    finally:
        if owned:
            adapter.close()


def jobs(config, datasets_name, detector_name=None):
    """按启用方法和指定数据集展开训练任务及输入身份。"""
    allowed = set(datasets_name)
    if not allowed or not allowed <= config.partitions.keys():
        raise ValueError("select registered datasets with --datasets_name")
    for spec in config.detectors:
        if spec.enabled and (detector_name is None or spec.template_id == detector_name):
            plugin = preparation_method(spec.template_id)
            for partition in spec.supported_partitions:
                if partition in allowed:
                    inputs = plugin.input_identity(spec, partition, config.partitions[partition])
                    body = spec.model_dump(mode="json", exclude={"supported_partitions", "enabled", "partition_parameters"})
                    body["partition_parameters"] = spec.partition_parameters.get(partition, {})
                    identity = {
                        "detector": body,
                        "inputs": inputs,
                        "partition": partition,
                        "source": config.partitions[partition].model_dump(mode="json"),
                    }
                    yield (spec, partition, f"{partition}/{config.exp_name}/{spec.template_id}", identity)


def state(config, job):
    """读取任务发布状态与选定资源身份，不扫描文件正文。"""
    spec, partition, key, identity = job
    paths = config.paths(partition, spec.template_id)
    root = paths.artifacts
    path = root / "deployment.json"
    status_file = paths.runtime / "run.json"
    recorded = json.loads(status_file.read_text()) if status_file.exists() else {}
    status, error = recorded.get("status", "missing").upper(), None
    if path.exists():
        try:
            load_deployment(path)
            saved = load_yaml(paths.results / "config.yaml")
            if (
                saved["inputs"] != identity["inputs"]
                or saved["detector"] != spec.model_dump(mode="json")
                or saved["source"] != identity["source"]
            ):
                raise ValueError("experiment configuration changed; use another experiment name")
            status = "COMPLETE"
        except (ValueError, OSError, KeyError):
            status, error = "FAILED", "deployment_unavailable"
    if status != "COMPLETE" and (paths.runtime / ".prepare.lock").exists():
        with (paths.runtime / ".prepare.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                status = "BUILDING"
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)
                if status in {"RUNNING", "BUILDING"}:
                    status = "FAILED"
    return {
        "template_id": spec.template_id,
        "partition": partition,
        "split_role": "agent_train" if partition in TRAIN_PARTITIONS else "agent_test",
        "job": key,
        "status": status,
        "error": error,
        "manifest": str(path),
    }


def prepare_one(config, job, execution):
    """锁定单个方法与分区任务，执行准备、验证并发布运行记录。"""
    spec, partition, key, identity = job
    plugin = preparation_method(spec.template_id)
    paths = config.paths(partition, spec.template_id)
    root = paths.artifacts
    root.mkdir(parents=True, exist_ok=True)
    paths.runtime.mkdir(parents=True, exist_ok=True)
    paths.results.mkdir(parents=True, exist_ok=True)
    with (paths.runtime / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_path = paths.runtime / "run.json"
        previous = json.loads(run_path.read_text()) if run_path.exists() else {}
        if (root / "deployment.json").exists():
            result = state(config, job)
            log(f"Detector {partition}/{spec.template_id}: {result['status']} (existing deployment)")
            return result
        log(f"Detector {partition}/{spec.template_id}: features, training and calibration")
        (paths.results / "config.yaml").write_text(
            yaml.safe_dump(
                {
                    "datasets_name": partition,
                    "exp_name": config.exp_name,
                    "detector": spec.model_dump(mode="json"),
                    "source": config.partitions[partition].model_dump(mode="json"),
                    "inputs": identity["inputs"],
                    "execution": execution,
                },
                allow_unicode=True,
                sort_keys=False,
            )
        )
        update_run(paths.runtime, status="running", started_at=previous.get("started_at") or datetime.now(timezone.utc).isoformat())
        # 临时模型训练工作区只在本次准备期间存在，不作为第二套结果保留。
        with temporary_directory(paths.runtime, prefix=".prepare-") as scratch:
            try:
                artifact = plugin().prepare(spec, partition, config.partitions[partition], config, Path(scratch), execution)
                if (artifact["partition"], artifact["template_id"]) != (partition, spec.template_id):
                    raise ValueError("adapter output identity mismatch")
                artifact["deployment_manifest"] = str(root / "deployment.json")
                manifest = {
                    "status": "COMPLETE",
                    "split_role": ("agent_train" if partition in TRAIN_PARTITIONS else "agent_test"),
                    "artifact": artifact,
                }
                publish_deployment(root / "deployment.json", manifest, paths.results / "config.yaml")
                update_run(paths.runtime, status="prepared")
                return state(config, job)
            except BaseException as exc:
                update_run(paths.runtime, status="failed", error_type=type(exc).__name__)
                raise


def preparation_method(name: str):
    """将唯一的方法名绑定到共享图准备或 OCR 准备入口。"""
    return {
        "velox": GraphPreparation,
        "orthrus": GraphPreparation,
        "nodlink": GraphPreparation,
        "flash": GraphPreparation,
        "magic": GraphPreparation,
        "provfusion": GraphPreparation,
        "ocr_apt": OCRPreparation,
    }[name]


class GraphPreparation:
    """让图方法共用来源准备与冻结发布，各自保留训练和校准规则。"""

    @staticmethod
    def input_identity(spec, partition, source):
        """组合公开来源身份与当前方法配置，供训练任务复用判定。"""
        params = _parameters(spec, partition, source)
        return {
            **input_identity(params, partition, source),
            "method_config": load_yaml(resource_root() / f"configs/detectors/{spec.template_id}.yaml"),
        }

    def prepare(self, spec, partition, source, config, work, execution):
        """准备共享图，执行所选方法训练，再发布冻结装载描述。"""
        params = _parameters(spec, partition, source)
        root = config.paths(partition, spec.template_id).artifacts
        method = spec.template_id
        settings = {**load_yaml(resource_root() / f"configs/detectors/{method}.yaml")["training"], **execution}
        settings["device"] = cuda_device(execution["device"])
        with measure_resources("cpu") as preprocessing_cost:
            index_path = prepare_source(params, partition, source, config, work)
            graph_store = prepare_graph(index_path, config, partition)
            prepared = {
                "velox": lambda: featurize_velox(graph_store, root, settings, partition),
                "orthrus": lambda: featurize_orthrus(graph_store, root, settings, partition),
                "nodlink": lambda: featurize_nodlink(graph_store, root, settings, partition),
                "flash": lambda: featurize_flash(graph_store, root, settings),
                "magic": lambda: featurize_magic(graph_store, root, settings, partition),
                "provfusion": lambda: featurize_provfusion(graph_store, root, settings, partition),
            }[method]()
        with measure_resources(settings["device"]) as training_cost:
            {
                "velox": train_velox,
                "orthrus": train_orthrus,
                "nodlink": train_nodlink,
                "flash": train_flash,
                "magic": train_magic,
                "provfusion": train_provfusion,
            }[method](prepared, root, settings)
        atomic_json(
            config.paths(partition, method).results / "resources.json", {"preprocessing": preprocessing_cost, "training": training_cost}
        )
        calibration = json.loads((root / "calibration.json").read_text())
        log(
            f"{method.upper()} calibration complete: source={calibration['source']}, "
            f"rule={calibration['rule']}, score_unit={calibration['score_unit']}, "
            f"threshold={calibration['threshold']}"
        )
        runtime = load_yaml(resource_root() / "configs/execution.yaml")["detector_inference"]
        devices = runtime.pop("devices")
        runtime["device"] = execution["device"] if method in {"magic", "provfusion"} else devices[method]
        runtime["blas_coretype"] = settings.get("blas_coretype")
        if method == "nodlink":
            runtime.update(load_yaml(MethodPaths.from_method_directory(root).results / "config.yaml")["algorithm"]["stream"])
        elif method == "orthrus":
            runtime["fuse_edges"] = settings["fuse_edges"]
        elif method != "provfusion":
            native = load_yaml(MethodPaths.from_method_directory(root).results / "config.yaml")["algorithm"]
            runtime["fuse_edges"] = native["fuse_edges"]
        return {
            "artifact_kind": "runtime_resources",
            "partition": partition,
            "template_id": spec.template_id,
            "threshold": calibration["threshold"],
            "fit_split": "train",
            "calibration_split": CALIBRATION_SPLITS[method],
            "production_data": True,
            "stage": "runtime_ready",
            "runtime_backend": runtime_descriptor(
                method,
                root,
                graph_store,
                {
                    **runtime,
                    "algorithm": load_yaml(MethodPaths.from_method_directory(root).results / "config.yaml")["algorithm"],
                    "partition": partition,
                    "threshold": calibration["threshold"],
                    "log_path": str(config.paths(partition, method).logs / "inference.log"),
                },
            ),
        }


class OCRPreparation:
    """将固定窗口特征、类型模型和子图规则装配成 OCR-APT 准备任务。"""

    @staticmethod
    def input_identity(spec, partition, source):
        """标识 OCR 任务采用的公开数据来源。"""
        params = _parameters(spec, partition, source)
        return input_identity(params, partition, source)

    def prepare(self, spec, partition, source, config, work, execution):
        """准备固定窗口来源，再顺序构建 OCR 特征、训练和校准产物。"""
        params = {**_parameters(spec, partition, source), "device": cuda_device(execution["device"]), "cpu_threads": execution["cpu_threads"]}
        defaults = load_yaml(resource_root() / "configs/detectors/ocr_apt.yaml")["subgraphs"]
        params["subgraphs"] = {**defaults, **params.get("subgraphs", {})}
        allowed = {"source_index", "source_export", "graph_mode", "subgraphs", "cpu_threads", "device"}
        if set(params) - allowed:
            raise ValueError("unsupported candidate adapter parameters")
        torch.set_num_threads(params["cpu_threads"])
        with measure_resources("cpu") as source_cost:
            source_index = prepare_source(params, partition, source, config, work)
        params.pop("source_export", None)
        params["source_index"] = str(source_index)
        return prepare_ocr(
            {
                **params,
                "profile": spec.fit,
                "source_cost": source_cost,
                "template": spec.template_id,
                "artifact_store": str(config.paths(partition, "shared").artifacts),
                "results_dir": str(config.paths(partition, spec.template_id).results),
                "logs_dir": str(config.paths(partition, spec.template_id).logs),
                "result_run": str(config.paths(partition, spec.template_id).artifacts),
                "output": str(work),
                "feature_view": spec.feature_view,
                "source_identity": source.model_dump(mode="json", exclude={"parameters"}),
            }
        )


def train_velox(prepared, output, settings):
    """训练VELOX重构网络，并以正常验证批次的最大分数校准阈值。"""
    cfg, directory, features, graphs = prepared
    output = Path(output)
    device = torch.device(settings["device"])
    network = VeloxModel(
        cfg["text"]["dimensions"] + len(NODE_TYPES),
        cfg["model"]["output_dim"],
        len(cfg["relation_vocabulary"]),
        cfg["model"]["projection_factor"],
    ).to(device)
    optimization = cfg["optimization"]
    optimizer = torch.optim.Adam(network.parameters(), lr=optimization["learning_rate"], weight_decay=optimization["weight_decay"])
    batches_per_epoch = sum(math.ceil(graph.num_events / cfg["batch_size"]) for graph in graphs["train"])
    for epoch in range(optimization["epochs"]):
        network.train()
        losses = []
        with log_tqdm(
            None, f"VELOX epoch {epoch + 1}/{optimization['epochs']}", total=batches_per_epoch, unit="batch", leave=False
        ) as progress:
            for graph in graphs["train"]:
                for batch in features.batches(graph, device):
                    optimizer.zero_grad()
                    loss = network(batch)
                    losses.append(finite_loss(loss))
                    loss.backward()
                    optimizer.step()
                    progress.set_postfix(loss=f"{losses[-1]:.4g}", refresh=False)
                    progress.update(1)
        append_metrics(
            MethodPaths.from_method_directory(output).logs,
            {"algorithm": "detector", "epoch": epoch + 1, "step": epoch + 1, "loss": float(np.mean(losses))},
        )
    model_dir = MethodPaths.from_method_directory(output).model_weights.parent
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = model_dir / "weights.pt"
    torch.save(network.state_dict(), checkpoint)
    network.eval()
    maximum = -math.inf
    with (
        torch.no_grad(),
        log_tqdm(
            None,
            "VELOX validation calibration",
            unit="batch",
            total=sum(math.ceil(g.num_events / cfg["batch_size"]) for g in graphs["validation"]),
        ) as progress,
    ):
        for graph in graphs["validation"]:
            for batch in features.batches(graph, device):
                maximum = max(maximum, network(batch, inference=True).max().item())
                progress.update(1)
    atomic_json(
        MethodPaths.from_method_directory(output).calibration,
        {"threshold": maximum, "source": "benign_validation", "score_unit": "edge_loss", "rule": "maximum_validation_score"},
    )
    atomic_json(
        MethodPaths.from_method_directory(output).results / "fit.json",
        {"split": "train", "selection_rule": "fixed_last_epoch", "selected_epoch": epoch + 1},
    )


def train_orthrus(prepared, output, settings):
    """训练ORTHRUS时序模型，重载权重后用正常验证窗口校准阈值。"""
    cfg, feature_dir, text_path, ids, splits = prepared
    output = Path(output)
    device = torch.device(settings["device"])
    train, validation = splits["train"], splits["val"]
    full = SimpleNamespace(**{name: torch.cat([getattr(g, name) for g in train + validation]) for name in ("msg", "edge_type")})
    model = orthrus.build_model(train[0], device, cfg, len(ids))
    optimizer = orthrus.optimizer_factory(cfg, set(model.parameters()))
    epochs = cfg.detection.gnn_training.num_epochs
    batch_size = cfg.detection.gnn_training.encoder.batch_size
    batches_per_epoch = sum(math.ceil(graph.num_events / batch_size) for graph in train)
    for epoch in range(epochs):
        model.encoder.reset_state()
        losses = []
        model.train()
        with log_tqdm(None, f"ORTHRUS epoch {epoch + 1}/{epochs}", total=batches_per_epoch, unit="batch", leave=False) as progress:
            for graph in train:
                graph.to(device)
                graph_losses = []
                for batch in orthrus.batch_loader_factory(cfg, graph, model.graph_reindexer):
                    optimizer.zero_grad()
                    loss = model(batch, full)
                    graph_losses.append(finite_loss(loss))
                    loss.backward()
                    optimizer.step()
                    progress.set_postfix(loss=f"{graph_losses[-1]:.4g}", refresh=False)
                    progress.update(1)
                graph.to("cpu")
                losses.append(float(np.mean(graph_losses)))
        append_metrics(
            MethodPaths.from_method_directory(output).logs,
            {"algorithm": "detector", "epoch": epoch + 1, "step": epoch + 1, "loss": float(np.mean(losses))},
        )
    checkpoint = MethodPaths.from_method_directory(output).model_weights
    orthrus.save_model(model, checkpoint)
    # 与部署一致：重载权重和邻居后，仅播放正常验证窗口。
    model = orthrus.load_model(orthrus.build_model(train[0], device, cfg, len(ids)), checkpoint)
    model.eval()
    maximum = -math.inf
    with (
        torch.no_grad(),
        log_tqdm(
            None,
            "ORTHRUS validation calibration",
            unit="batch",
            total=sum(math.ceil(graph.num_events / batch_size) for graph in validation),
        ) as progress,
    ):
        for graph in validation:
            graph.to(device)
            for batch in orthrus.batch_loader_factory(cfg, graph, model.graph_reindexer):
                maximum = max(maximum, model(batch, full, inference=True).max().item())
                progress.update(1)
            graph.to("cpu")
    atomic_json(
        MethodPaths.from_method_directory(output).calibration,
        {"threshold": maximum, "source": "benign_validation", "score_unit": "edge_loss", "rule": "maximum_validation_score"},
    )
    atomic_json(
        MethodPaths.from_method_directory(output).results / "fit.json",
        {"split": "train", "selection_rule": "fixed_last_epoch", "selected_epoch": epoch + 1},
    )


def train_magic(prepared, output, settings):
    """训练官方固定末轮模型，拟合正常 kNN 参照并以正常验证最大分数冻结阈值。"""
    cfg, splits = prepared
    device = torch.device(settings["device"])
    paths = MethodPaths.from_method_directory(output)
    optimization = cfg["optimization"]
    model = MagicModel(cfg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=optimization["learning_rate"], weight_decay=optimization["weight_decay"])
    for epoch in range(optimization["epochs"]):
        model.train()
        total = 0.0
        progress = log_tqdm(splits["train"], f"MAGIC epoch {epoch + 1}/{optimization['epochs']}", unit="window", leave=False)
        for path in progress:
            graph = torch.load(path, weights_only=False).to(device)
            # 原实体训练逐图更新，损失先除以正常训练图数量。
            loss = model(graph) / len(splits["train"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            value = loss.item()
            total += value
            progress.set_postfix(loss=f"{value:.4g}", refresh=False)
        append_metrics(paths.logs, {"algorithm": "detector", "epoch": epoch + 1, "step": epoch + 1, "loss": total})
    paths.model_weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), paths.model_weights)
    model.eval()
    embeddings = []
    with torch.no_grad():
        for path in log_tqdm(splits["train"], "MAGIC benign reference embeddings", unit="window"):
            graph = torch.load(path, weights_only=False).to(device)
            embeddings.append(model.embed(graph).cpu().numpy())
    log("MAGIC kNN: fitting complete benign reference and normal distance")
    detector = MagicKNN(cfg["knn"], settings["cpu_threads"]).fit(np.concatenate(embeddings))
    del embeddings
    paths.model_state.mkdir(parents=True, exist_ok=True)
    detector.save(paths.knn_reference)
    maximum = -math.inf
    count = 0
    with torch.no_grad():
        for path in log_tqdm(splits["validation"], "MAGIC validation calibration", unit="window"):
            graph = torch.load(path, weights_only=False).to(device)
            scores = detector.score(model.embed(graph).cpu().numpy())
            maximum = max(maximum, float(scores.max()))
            count += len(scores)
    atomic_json(
        paths.calibration,
        {
            "threshold": maximum,
            "source": "benign_validation",
            "score_unit": "node_knn_distance_ratio",
            "rule": "maximum_validation_score",
            "validation_nodes": count,
        },
    )
    atomic_json(
        paths.results / "fit.json",
        {
            "split": "train",
            "selection_rule": "fixed_last_epoch",
            "selected_epoch": optimization["epochs"],
            "reference_nodes": len(detector.reference),
        },
    )


def train_provfusion(prepared, output, settings):
    """训练双 GMAE 与因果 MLP，以完整正常验证集冻结三路分布及原生投票。"""
    cfg, splits = prepared
    device = torch.device(settings["device"])
    paths = MethodPaths.from_method_directory(output)
    model = ProvFusionModel(cfg).to(device)
    for name, width in (("attribute", None), ("structure", 3)):
        _train_provfusion_mae(getattr(model, name), width, splits["train"], cfg["optimization"], paths, device, name)
    model.eval()
    attributes, structures, source_features, target_features, labels = [], [], [], [], []
    with torch.no_grad():
        for path in log_tqdm(splits["train"], "ProvFusion benign embeddings", unit="window"):
            graph = torch.load(path, weights_only=False, map_location=device)
            embedding = model.attribute.embed(graph, graph.x)
            nonself = graph.edge_index[0] != graph.edge_index[1]
            src, dst = graph.edge_index[:, nonself]
            attributes.append(graph.x.cpu().numpy())
            structures.append(model.structure.embed(graph, graph.x[:, :3]).cpu().numpy())
            source_features.append(embedding[src].cpu())
            target_features.append(embedding[dst].cpu())
            labels.append(graph.edge_attr[nonself].cpu())
    source_features, target_features, labels = map(torch.cat, (source_features, target_features, labels))
    # 新日期划分按论文公式一次性计算类别权重，不沿用上游数据库的人工固定表。
    counts = (labels > 0).sum(0)
    weights = torch.where(counts > 0, ((len(labels) - counts) / counts.clamp_min(1)).sqrt(), 0).to(device)
    options = cfg["causal"]
    optimizer = torch.optim.Adam(model.causal.parameters(), lr=options["learning_rate"], weight_decay=options["weight_decay"])
    for epoch in range(options["epochs"]):
        model.causal.train()
        total, batches = 0.0, 0
        for indices in log_tqdm(
            torch.randperm(len(labels)).split(options["batch_size"]),
            f"ProvFusion causal epoch {epoch + 1}/{options['epochs']}",
            unit="batch",
            leave=False,
        ):
            prediction = model.causal(torch.cat((source_features[indices], target_features[indices]), dim=1).to(device))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(prediction, labels[indices].to(device), weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
            batches += 1
        append_metrics(paths.logs, {"algorithm": "provfusion_causal", "epoch": epoch + 1, "step": epoch + 1, "loss": total / max(1, batches)})
    del source_features, target_features, labels
    model.eval()
    paths.model_weights.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), paths.model_weights)
    references = {"attribute": np.concatenate(attributes), "structure": np.concatenate(structures)}
    del attributes, structures
    structure_knn = ProvFusionKNN(references["structure"], cfg["knn"], device)
    attribute_knn = ProvFusionKNN(references["attribute"], cfg["knn"], device)
    validation = []
    with torch.no_grad():
        for path in log_tqdm(splits["validation"], "ProvFusion full benign validation", unit="window"):
            graph = torch.load(path, weights_only=False, map_location=device)
            validation.append(provfusion_scores(model, graph, structure_knn, attribute_knn))
    validation = np.concatenate(validation)
    voting = ProvFusionVoting(validation.T, cfg["voting"]).calibrate(validation)
    paths.model_state.mkdir(parents=True, exist_ok=True)
    np.savez(
        paths.knn_reference, **references, **{f"distribution_{index}": values for index, values in enumerate(voting.distributions)}
    )
    atomic_json(
        paths.calibration,
        {
            "threshold": cfg["voting"]["minimum_votes"],
            "source": "benign_validation",
            "score_unit": "node_window_votes",
            "rule": "seven_rule_voting_full_validation",
            "dimension_thresholds": voting.thresholds.tolist(),
            "validation_nodes": len(validation),
        },
    )
    atomic_json(
        paths.results / "fit.json",
        {
            "split": "train",
            "selection_rule": "fixed_last_epoch_per_stage",
            "selected_epochs": {"gmae": cfg["optimization"]["epochs"], "causal": options["epochs"]},
            "reference_nodes": len(references["attribute"]),
            "edge_class_weights": weights.cpu().tolist(),
            "edge_class_weight_rule": "sqrt_inverse_frequency_from_current_benign_train",
        },
    )


def _train_provfusion_mae(model, width, paths, config, output, device, name):
    """逐图训练指定视图，保留 Adam 和每轮余弦学习率调度，选固定末轮。"""
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: (1 + math.cos(epoch * math.pi / config["epochs"])) * 0.5)
    for epoch in range(config["epochs"]):
        model.train()
        total = 0.0
        for path in log_tqdm(paths, f"ProvFusion {name} epoch {epoch + 1}/{config['epochs']}", unit="window", leave=False):
            graph = torch.load(path, weights_only=False, map_location=device)
            loss = model(graph, graph.x if width is None else graph.x[:, :width])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        scheduler.step()
        append_metrics(output.logs, {"algorithm": f"provfusion_{name}", "epoch": epoch + 1, "step": epoch + 1, "loss": total / len(paths)})
    model.eval()


def train_flash(prepared, output, settings):
    """按官方剪枝规则训练连续快照，用固定置信度门槛评估正常验证窗口。"""
    cfg, splits = prepared
    device = torch.device(settings["device"])
    optimization = cfg["optimization"]
    paths = MethodPaths.from_method_directory(output)
    train = [torch.load(path, weights_only=False) for path in splits["train"]]
    labels = torch.cat([graph.y for graph in train])
    counts = torch.bincount(labels, minlength=len(NODE_TYPES)).float()
    weights = torch.ones(len(NODE_TYPES))
    present = counts > 0
    if optimization["balanced_loss"]:
        weights[present] = len(labels) / (present.sum() * counts[present])
    criterion = torch.nn.CrossEntropyLoss(weight=weights.to(device))
    model = FlashModel(cfg, len(NODE_TYPES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=optimization["learning_rate"], weight_decay=optimization["weight_decay"])
    masks = [torch.ones(graph.num_nodes, dtype=torch.bool) for graph in train]
    snapshots = []
    paths.model_weights.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(optimization["epochs"]):
        total, batches = 0.0, 0
        with log_tqdm(
            None,
            f"FLASH epoch {epoch + 1}/{optimization['epochs']}",
            unit="batch",
            total=sum(math.ceil(mask.sum().item() / optimization["batch_size"]) for mask in masks),
            leave=False,
        ) as progress:
            for graph, mask in zip(train, masks):
                if not mask.any():
                    continue
                graph = graph.to(device)
                model.train()
                for batch in flash_batches(graph, optimization, mask.to(device)):
                    optimizer.zero_grad()
                    loss = criterion(model(batch.x, batch.edge_index), batch.y)
                    loss.backward()
                    optimizer.step()
                    value = loss.item()
                    total += value
                    batches += 1
                    progress.set_postfix(loss=f"{value:.4g}", refresh=False)
                    progress.update(1)
                graph.to("cpu")
        with (
            torch.no_grad(),
            log_tqdm(
                None,
                f"FLASH epoch {epoch + 1}/{optimization['epochs']} training mask",
                unit="batch",
                total=sum(math.ceil(mask.sum().item() / optimization["batch_size"]) for mask in masks),
                leave=False,
            ) as progress,
        ):
            model.eval()
            for graph, mask in zip(train, masks):
                if not mask.any():
                    continue
                graph = graph.to(device)
                for batch in flash_batches(graph, optimization, mask.to(device)):
                    prediction, confidence = flash_predictions(model(batch.x, batch.edge_index))
                    removed = (prediction == batch.y) | (confidence >= optimization["drop_confidence"])
                    mask[batch.n_id[removed].cpu()] = False
                    progress.update(1)
                graph.to("cpu")
        snapshots.append({name: value.detach().cpu().clone() for name, value in model.state_dict().items()})
        torch.save({"snapshots": snapshots}, paths.model_weights)
        append_metrics(
            paths.logs,
            {
                "algorithm": "detector",
                "epoch": epoch + 1,
                "step": epoch + 1,
                "loss": total / batches if batches else None,
                "remaining_training_nodes": sum(mask.sum().item() for mask in masks),
            },
        )
    threshold = 1 - cfg["detection"]["confidence"]
    count, anomalies = 0, 0
    with torch.no_grad():
        for path in log_tqdm(splits["validation"], "FLASH validation (fixed confidence)", unit="window"):
            graph = torch.load(path, weights_only=False).to(device)
            scores = flash_scores(model, snapshots, graph, cfg)
            count += len(scores)
            anomalies += (scores >= threshold).sum().item()
    atomic_json(
        paths.calibration,
        {
            "threshold": threshold,
            "source": "official_fixed_confidence",
            "rule": f"any_snapshot_correct_type_and_confidence_above_{cfg['detection']['confidence']:g}",
            "score_unit": "node_window",
            "validation_nodes": count,
            "validation_anomalies": anomalies,
        },
    )
    atomic_json(
        paths.results / "fit.json",
        {
            "split": "train",
            "selection_rule": "all_fixed_training_snapshots",
            "selected_epoch": optimization["epochs"],
            "snapshot_count": len(snapshots),
        },
    )


def train_nodlink(prepared, output, settings):
    """训练NODLINK变分自编码器，并用正常训练进程分数校准加权Q80阈值。"""
    cfg, directory, vectors, names, stability = prepared
    device = torch.device(settings["device"])
    output = Path(output)
    optimization = cfg["optimization"]
    data = torch.as_tensor(vectors, dtype=torch.float32)
    loader = torch.utils.data.DataLoader(data, batch_size=optimization["batch_size"], shuffle=True, pin_memory=False)
    model = VariationalAutoencoder(cfg["model"]["latent_dim"], device).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=optimization["learning_rate"], weight_decay=optimization["weight_decay"])
    # 保留原码的初始选模上界；没有合格检查点时明确失败，不用测试结果替代选模。
    best_loss, selected_epoch = 100, None
    model_dir = MethodPaths.from_method_directory(output).model_weights.parent
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = model_dir / "weights.pt"
    model.train()
    for epoch in range(optimization["epochs"]):
        total = 0.0
        progress = log_tqdm(loader, f"NODLINK epoch {epoch + 1}/{optimization['epochs']}", unit="batch", leave=False)
        for batch in progress:
            batch = batch.to(device)
            prediction = model(batch)
            loss = torch.nn.functional.mse_loss(batch, prediction, reduction="sum") + model.encoder.kl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            value = finite_loss(loss)
            total += value
            progress.set_postfix(loss=f"{value:.4g}", refresh=False)
        mean = total / len(data)
        append_metrics(
            MethodPaths.from_method_directory(output).logs, {"algorithm": "detector", "epoch": epoch + 1, "step": epoch + 1, "loss": mean}
        )
        if mean < best_loss:
            best_loss, selected_epoch = mean, epoch + 1
            torch.save(model.state_dict(), checkpoint)
    if selected_epoch is None:
        raise ValueError("NODLINK produced no checkpoint below its original training-loss bound")
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    scorer = NodlinkScorer(model, stability)
    # 同一整数编号直接对应进程名，校准与在线评分共用稳定性加权公式。
    log("NODLINK calibration: scoring normal training processes")
    scores = scorer.score(
        dict(enumerate(vectors)),
        {index: {"newname": name} for index, name in enumerate(names)},
        progress_label="NODLINK normal training calibration",
    )
    threshold = float(np.percentile(list(scores.values()), cfg["calibration"]["percentile"]))
    if not math.isfinite(threshold):
        raise ValueError("NODLINK produced a nonfinite training threshold")
    state = MethodPaths.from_method_directory(output).model_state
    state.mkdir(parents=True, exist_ok=True)
    torch.save(capture_rng(), state / "inference-rng.pt")
    atomic_json(
        MethodPaths.from_method_directory(output).calibration,
        {"threshold": threshold, "source": "benign_train", "score_unit": "process_reconstruction", "rule": "stability_weighted_train_q80"},
    )
    atomic_json(
        MethodPaths.from_method_directory(output).results / "fit.json",
        {"split": "train", "selection_rule": "native_min_training_loss", "selected_epoch": selected_epoch},
    )


class OCRAPTTrainer:
    """按节点类型分别训练 OCR-APT，并以正常验证分位数校准。"""

    def __init__(self, partition, profile, device):
        """检查实验划分，固定随机状态并构建按类型独立训练的 OCR 模型。"""
        self.partition = partition
        set_seed()
        self.profile = profile
        self.model = TypedOCRAPTModel(profile, device)

    def fit(self, features, manifest, output=None):
        """逐类型独立优化；每个输入图保留原始中心/半径更新顺序。"""
        graphs = features.to_data_list()
        self.model.in_dim = features.x.shape[1]
        self.model.models = torch.nn.ModuleDict()
        for type_id in sorted(features.node_type.unique().tolist()):
            set_seed()
            model = self.model.create_type(self.model.in_dim)
            self.model.models[str(type_id)] = model
            name = self.model.type_names[type_id]
            optimizer = torch.optim.Adam(model.parameters(), lr=self.profile["lr"], weight_decay=self.profile["weight_decay"])
            for epoch in range(self.profile["epoch"]):
                model.train()
                total, count = (0.0, 0)
                progress = log_tqdm(graphs, f"OCR {name} epoch {epoch + 1}/{self.profile['epoch']}", unit="graph", leave=False)
                for graph in progress:
                    graph = graph.to(self.model.device)
                    mask = graph.node_type == type_id
                    if mask.any():
                        optimizer.zero_grad()
                        embedding = model(graph.x, graph.edge_index, graph.edge_attr)
                        loss, _ = model.loss_func(embedding[mask], train=True)
                        value = finite_loss(loss)
                        total += value
                        progress.set_postfix(loss=f"{value:.4g}", refresh=False)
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
            self.model.freeze_type(type_id)
        self.selection = "fixed_last_epoch"
        return self.model

    def calibrate(self, features, manifest):
        """在正常验证集上按节点类型分别计算部署分位数阈值。"""
        split = "validation"
        check_features(manifest, self.partition, split)
        values = ocr_scores(self.model, features, progress_label="OCR validation calibration")
        q = 1 - self.model.contamination
        self.benign_scores = {
            kind: sorted((value for value, node_type in zip(values, manifest["node_types"]) if node_type == kind))
            for kind in self.model.type_names
            if kind in manifest["node_types"]
        }
        self.threshold = {name: float(np.quantile(scores, q)) for name, scores in self.benign_scores.items()}
        log(f"OCR calibration complete: source={split}, rule=Q{q * 100:g}, score_unit=node_window, threshold={self.threshold}")
        return {
            "threshold": self.threshold,
            "partition": self.partition,
            "split": split,
            "sample_size": sum((len(scores) for scores in self.benign_scores.values())),
            "quantile": q,
            "quantile_convention": "linear",
            "score_unit": "node_window",
        }

    def score(self, features, manifest):
        """使用冻结类型模型计算节点偏离，不更新权重或中心。"""
        return ocr_scores(self.model, features)


def prepare_ocr(config):
    """顺序准备 OCR 特征、类型模型、正常阈值及冻结推理资源。"""
    index = json.loads(Path(config["source_index"]).read_text())
    partition, template = (index["partition"], config["template"])
    with measure_resources("cpu") as preprocessing_cost:
        profile, vocabulary, time_bounds, features = featurize_ocr(index, config["profile"])
    source_cost = config["source_cost"]
    for key in ("wall_seconds", "cpu_seconds"):
        preprocessing_cost[key] += source_cost[key]
    for key in ("peak_cpu_rss_bytes", "peak_cpu_percent"):
        preprocessing_cost[key] = max(preprocessing_cost[key], source_cost[key])
    store = ResultStore(config["artifact_store"], config["result_run"])
    identity = {
        "template": template,
        "partition": partition,
        "source_id": index["source_id"],
        "window_ns": index["window_ns"],
        "graph_mode": index.get("graph_mode", "fixed"),
        "format_version": 3,
        "feature_view": config.get("feature_view"),
        "source_identity": config.get("source_identity"),
    }

    def stage(kind, parameters, dependencies, builder):
        """发布可复用的冻结权重和校准资源。"""
        return materialize_stage(store, kind, {**identity, **parameters}, dependencies, builder)

    def combined(role):
        """合并训练或验证窗口张量，并保留逐节点类型与原始身份。"""
        pairs = features[role]
        manifests = [manifest for _, manifest in pairs]
        metadata = {
            **manifests[0],
            "node_uuids": [node for m in manifests for node in m["node_uuids"]],
            "node_types": [kind for m in manifests for kind in m["node_types"]],
        }
        return (Batch.from_data_list([data for data, _ in pairs]), metadata)

    def fit(path):
        """训练类型模型，保存冻结权重及选模规则。"""
        data, metadata = combined("train")
        adapter.fit(data, metadata, output=path)
        weights = adapter.model.snapshot()
        torch.save(weights, path / "weights.pt")
        atomic_json(
            path / "fit.json",
            {"split": "train", "selection_rule": getattr(adapter, "selection", "last"), "selected_epoch": profile["epoch"]},
        )
        organize_training_output(path, store.run)

    with measure_resources(config["device"]) as training_cost:
        adapter = OCRAPTTrainer(partition, profile, config["device"])
        weights_key, weights_path = stage("weights", {"profile": profile, "selection": "fixed_last_epoch"}, {}, fit)
        weights = load_tensor_artifact(weights_path / "weights.pt", map_location="cpu", weights_only=False)
        adapter.model.restore(weights)
        calibration_split = CALIBRATION_SPLITS[template]

        def calibrate(path):
            """使用正常验证窗口确定类型阈值和分数参考分布。"""
            torch.manual_seed(SEED)
            data, metadata = combined(calibration_split)
            result = adapter.calibrate(data, metadata)
            atomic_json(path / "calibration.json", {**result, "sorted_benign_scores": adapter.benign_scores})

        calibration_key, calibration_path = stage("calibration", {"split": calibration_split}, {"weights": weights_key}, calibrate)
        calibration = json.loads(calibration_path.read_text())
        adapter.threshold = calibration["threshold"]
        adapter.benign_scores = calibration["sorted_benign_scores"]

    atomic_json(Path(config["results_dir"]) / "resources.json", {"preprocessing": preprocessing_cost, "training": training_cost})
    artifact = {
        "artifact_kind": "runtime_resources",
        "partition": partition,
        "template_id": template,
        "threshold": adapter.threshold,
        "fit_split": "train",
        "calibration_split": calibration_split,
        "production_data": True,
    }
    runtime = load_yaml(resource_root() / "configs/execution.yaml")["detector_inference"]
    runtime["device"] = runtime.pop("devices")[template]
    artifact["runtime_backend"] = runtime_descriptor(
        template,
        config["result_run"],
        None,
        {
            **runtime,
            "log_path": str(Path(config["logs_dir"]) / "inference.log"),
            "template_id": template,
            "partition": partition,
            "profile": profile,
            "window_ns": index["window_ns"],
            "graph_mode": index.get("graph_mode", "fixed"),
            "test_dates": index.get("test_dates", []),
            "relation_vocabulary": list(vocabulary),
            "source_id": index["source_id"],
            "update_order": "score_before_update",
            "time_bounds": time_bounds,
            "subgraphs": config.get("subgraphs") or load_yaml(resource_root() / "configs/detectors/ocr_apt.yaml")["subgraphs"],
        },
    )
    return artifact


def materialize_stage(store, kind, parameters, dependencies, builder):
    """准备入口统一显示阶段完成和失败，算法计算留在 trainer。"""
    log(f"Preparing {store.run.name}: {kind}")
    result = store.materialize(kind, parameters, dependencies, builder)
    log(f"Ready {store.run.name}: {kind}")
    return result


def organize_training_output(path, run):
    """发布权重前将训练记录归入实验目录，清除已恢复的最佳权重暂存。"""
    path, run = Path(path), Path(run)
    training = MethodPaths.from_method_directory(run).logs
    training.mkdir(parents=True, exist_ok=True)
    for name in ("metrics", "figures", "fit.json", "early-stopping.json"):
        source = path / name
        if source.exists():
            target = (MethodPaths.from_method_directory(run).results if name == "fit.json" else training) / name
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
    if (path / "weights.pt").exists():
        (path / "best_validation.pt").unlink(missing_ok=True)


def check_features(manifest, partition, split):
    """检查特征所属分区、角色和原始节点来源，阻断跨划分混用。"""
    if (
        partition not in TRAIN_PARTITIONS
        and partition not in TEST_PARTITIONS
        or manifest["partition"] != partition
        or manifest["split"] != split
    ):
        raise ValueError("candidate feature split violation")


def public_source(config):
    """从公开元数据解析分区日期、关系集合和数据快照。"""
    partition = config["partition"]
    metadata = public_dataset(partition)
    relations = sorted(k for k in get_rel2id(SimpleNamespace(dataset=SimpleNamespace(name=partition))) if isinstance(k, str))
    dates = {
        role: sorted(metadata[field]) for role, field in [("train", "train_dates"), ("validation", "val_dates"), ("test", "test_dates")]
    }
    if not config["snapshot_id"]:
        raise ValueError("source snapshot required")
    return {"partition": partition, "snapshot_id": config["snapshot_id"], "dates": dates, "relations": relations}


def source_adapter(config, source, splits):
    """为指定数据角色构建只读 Parquet 查询入口。"""
    bounds = [date_bounds(date) for split in splits for date in source["dates"][split]]
    return DatasetAdapter(source["partition"], bounds, source["relations"], source["snapshot_id"])


def iter_windows(adapter, dates, interval_ns, page_size=10000):
    """按整数时间边界逐窗分页读取公开事件，不跨过授权日期终点。"""
    for date in dates:
        start, stop = date_bounds(date)

        cursor = start
        while cursor < stop:
            end = min((cursor // interval_ns + 1) * interval_ns, stop)
            after = None
            rows = []
            while True:
                page = adapter.query(Visibility(end), cursor, end, after=after, limit=page_size)
                rows.extend(page)
                if len(page) < page_size:
                    break
                after = (page[-1].event_ns, page[-1].edge_id)
            yield cursor, end, rows
            cursor = end


def _parameters(spec, partition, source):
    """按模板、数据来源、分区覆盖的顺序合并；保留原来的浅合并语义。

    每次返回新字典，候选准备阶段移除临时字段时不会修改已加载配置。
    嵌套参数整体替换，不擅自改为递归合并。
    """
    return {**spec.parameters, **source.parameters, **spec.partition_parameters.get(partition, {})}
