"""统一组织四种方法的特征拟合、模型训练、正常校准和冻结产物发布。"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import fcntl
from functools import partial
from importlib.metadata import PackageNotFoundError, version
import json
import math
from multiprocessing import get_context
from pathlib import Path
import platform
import shutil
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from torch_geometric.data import Batch
import yaml

from apt_detection_agent.detectors.artifacts import (
    load_deployment,
    verify_prepared_artifact,
)
from apt_detection_agent.detectors.configuration import CALIBRATION_SPLITS
from apt_detection_agent.detectors.inference import (
    NormalReference,
    ocr_scores,
    reference_profile,
)
from apt_detection_agent.detectors.models import orthrus
from apt_detection_agent.detectors.models.nodlink import (
    NodlinkScorer,
    VariationalAutoencoder,
)
from apt_detection_agent.detectors.models.ocr_apt import TypedOCRAPTModel
from apt_detection_agent.detectors.models.velox import VeloxModel
from apt_detection_agent.detectors.native import capture_rng, runtime_descriptor
from apt_detection_agent.environment.windows import Visibility
from apt_detection_agent.preprocessing.dataset import (
    DatasetAdapter,
    date_bounds,
    public_dataset,
)
from apt_detection_agent.preprocessing.events import (
    NODE_TYPES,
    input_identity,
    prepare_source,
)
from apt_detection_agent.preprocessing.graph_data import get_rel2id
from apt_detection_agent.preprocessing.featurization import (
    featurize_velox,
    featurize_orthrus,
    featurize_nodlink,
    featurize_ocr,
    prepare_graph,
)
from apt_detection_agent.preprocessing.runtime import set_seed
from apt_detection_agent.utils.artifacts import ResultStore, update_run
from apt_detection_agent.utils.configuration import (
    MethodPaths,
    SEED,
    TEST_PARTITIONS,
    TRAIN_PARTITIONS,
    load_yaml,
    resource_root,
)
from apt_detection_agent.utils.runtime import (
    Progress,
    measure_resources,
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
)


def train(config, datasets_name) -> list[dict]:
    """统一安排四种方法的训练、校准和冻结发布。"""

    selected = list(jobs(config, datasets_name))
    if not selected:
        raise ValueError("no enabled detector and partition combinations")
    execution = load_yaml(ROOT / "configs/execution.yaml")["detector_training"]
    if execution["workers"] == 1:
        return [prepare_one(config, job) for job in selected]
    with ProcessPoolExecutor(
        max_workers=execution["workers"], mp_context=get_context("spawn")
    ) as pool:
        return list(pool.map(partial(prepare_one, config), selected))


def execute(config, command, datasets_name):
    """查询所选数据集上已启用检测方法的准备或验证状态。"""
    selected = list(jobs(config, datasets_name))
    if not selected:
        raise ValueError("no enabled detector and partition combinations")
    if command in ("status", "verify"):
        return [state(config, job, verify=command == "verify") for job in selected]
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


def jobs(config, datasets_name):
    """按启用方法和指定数据集展开训练任务及输入身份。"""
    allowed = set(datasets_name)
    if not allowed or not allowed <= config.partitions.keys():
        raise ValueError("select registered datasets with --datasets_name")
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
                        "inputs": inputs,
                        "partition": partition,
                        "source": config.partitions[partition].model_dump(mode="json"),
                    }
                    yield spec, partition, digest(identity), identity


def state(config, job, verify=False):
    """读取任务发布状态，按需核验已准备产物及其依赖。"""
    spec, partition, key, identity = job
    paths = config.paths(partition, spec.template_id)
    root = paths.artifacts
    path = root / "deployment.json"
    status_file = paths.runtime / "run.json"
    recorded = json.loads(status_file.read_text()) if status_file.exists() else {}
    status, error = recorded.get("status", "missing").upper(), None
    if path.exists():
        try:
            _, manifest = load_deployment(path)
            if manifest["job_key"] != key or manifest["identity"] != identity:
                raise ValueError(
                    "experiment configuration changed; use another experiment name"
                )
            status = "COMPLETE"
        except (ValueError, OSError, KeyError):
            status, error = "FAILED", "integrity_check_failed"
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
    if verify and status != "COMPLETE":
        raise ValueError(f"{spec.template_id}/{partition}: {status}")
    return {
        "template_id": spec.template_id,
        "partition": partition,
        "split_role": "agent_train" if partition in TRAIN_PARTITIONS else "agent_test",
        "key": key,
        "status": status,
        "error": error,
        "manifest": str(path),
    }


def prepare_one(config, job):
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
        if previous.get("job_key") not in (None, key):
            raise ValueError(
                "experiment configuration changed; use another experiment name"
            )
        if (root / "deployment.json").exists():
            load_deployment(root / "deployment.json")
            return state(config, job, verify=True)
        if (
            plugin.input_identity(spec, partition, config.partitions[partition])
            != identity["inputs"]
        ):
            raise ValueError("plugin inputs changed after job selection")
        (paths.results / "config.yaml").write_text(
            yaml.safe_dump(
                {
                    "datasets_name": partition,
                    "exp_name": config.exp_name,
                    "detector": spec.model_dump(mode="json"),
                    "source": config.partitions[partition].model_dump(mode="json"),
                    "execution": load_yaml(ROOT / "configs/execution.yaml"),
                },
                allow_unicode=True,
                sort_keys=False,
            )
        )
        update_run(
            paths.runtime,
            status="running",
            job_key=key,
            identity=identity,
        )
        # 临时模型训练工作区只在本次准备期间存在，不作为第二套结果保留。
        with tempfile.TemporaryDirectory(
            prefix=".prepare-", dir=paths.runtime
        ) as scratch:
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
                artifact["deployment_manifest"] = str(root / "deployment.json")
                verification = verify_prepared_artifact(artifact)
                manifest = {
                    "status": "COMPLETE",
                    "job_key": key,
                    "identity": identity,
                    "split_role": (
                        "agent_train" if partition in TRAIN_PARTITIONS else "agent_test"
                    ),
                    "registry_hash": config.registry_hash,
                    "artifact": artifact,
                    "artifact_store": str(config.paths(partition, "shared").artifacts),
                    "parents": artifact.get("dependency_hashes", {}),
                    "runtime": runtime_versions(),
                    "verification": verification,
                }
                manifest["deployment_hash"] = digest(manifest)
                atomic_json(root / "deployment.json", manifest)
                update_run(paths.runtime, status="prepared")
                return state(config, job, verify=True)
            except BaseException as exc:
                update_run(
                    paths.runtime, status="failed", error_type=type(exc).__name__
                )
                raise


def preparation_method(name: str):
    """将唯一的方法名绑定到共享图准备或 OCR 准备入口。"""
    return {
        "velox": GraphPreparation,
        "orthrus": GraphPreparation,
        "nodlink": GraphPreparation,
        "ocr_apt": OCRPreparation,
    }[name]


class GraphPreparation:
    """让三种图方法共用来源准备与冻结发布，各自保留训练和校准规则。"""

    @staticmethod
    def input_identity(spec, partition, source):
        """组合公开来源身份与当前方法配置，供训练任务复用判定。"""
        params = _parameters(spec, partition, source)
        return {
            **input_identity(params, partition, source),
            "method_config": file_hash(
                resource_root() / f"configs/detectors/{spec.template_id}.yaml"
            ),
        }

    def prepare(self, spec, partition, source, config, work):
        """准备共享图，执行所选方法训练，再发布冻结装载描述。"""
        params = _parameters(spec, partition, source)
        root = config.paths(partition, spec.template_id).artifacts
        method = spec.template_id
        settings = {
            **load_yaml(resource_root() / f"configs/detectors/{method}.yaml")[
                "training"
            ],
            **load_yaml(resource_root() / "configs/execution.yaml")[
                "detector_training"
            ],
        }
        with measure_resources("cpu") as preprocessing_cost:
            index_path = prepare_source(params, partition, source, config, work)
            graph_store = prepare_graph(index_path, config, partition)
            prepared = {
                "velox": lambda: featurize_velox(
                    graph_store, root, settings, partition
                ),
                "orthrus": lambda: featurize_orthrus(graph_store, root, settings),
                "nodlink": lambda: featurize_nodlink(graph_store, root, settings),
            }[method]()
        with measure_resources(settings["device"]) as training_cost:
            {"velox": train_velox, "orthrus": train_orthrus, "nodlink": train_nodlink}[
                method
            ](prepared, root, settings)
        atomic_json(
            config.paths(partition, method).results / "resources.json",
            {"preprocessing": preprocessing_cost, "training": training_cost},
        )
        calibration = json.loads((root / "calibration.json").read_text())
        runtime = load_yaml(resource_root() / "configs/execution.yaml")[
            "detector_inference"
        ]
        runtime["device"] = runtime.pop("devices")[method]
        runtime["blas_coretype"] = settings.get("blas_coretype")
        if method == "nodlink":
            runtime.update(
                load_yaml(
                    MethodPaths.from_method_directory(root).results / "config.yaml"
                )["algorithm"]["stream"]
            )
        elif method == "orthrus":
            runtime["fuse_edges"] = settings["fuse_edges"]
        else:
            native = load_yaml(
                MethodPaths.from_method_directory(root).results / "config.yaml"
            )["algorithm"]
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
            "resource_files": [
                *json.loads((root / "model/model-selection.json").read_text())["files"],
                *[
                    {"path": str(path), "hash": file_hash(path)}
                    for path in (
                        root / "model/model-selection.json",
                        root / "calibration.json",
                    )
                    if path.is_file()
                ],
            ],
            "runtime_backend": runtime_descriptor(
                method,
                root,
                graph_store,
                {
                    **runtime,
                    "algorithm": load_yaml(
                        MethodPaths.from_method_directory(root).results / "config.yaml"
                    )["algorithm"],
                    "partition": partition,
                    "threshold": calibration["threshold"],
                    "log_path": str(
                        config.paths(partition, method).logs / "inference.log"
                    ),
                },
            ),
            "weights_hash": file_hash(root / "model/model-selection.json"),
            "calibration_hash": file_hash(root / "calibration.json"),
        }


class OCRPreparation:
    """将固定窗口特征、类型模型和子图规则装配成 OCR-APT 准备任务。"""

    @staticmethod
    def input_identity(spec, partition, source):
        """标识 OCR 任务采用的公开数据来源。"""
        params = _parameters(spec, partition, source)
        return input_identity(params, partition, source)

    def prepare(self, spec, partition, source, config, work):
        """准备固定窗口来源，再顺序构建 OCR 特征、训练和校准产物。"""
        params = _parameters(spec, partition, source)
        defaults = load_yaml(resource_root() / "configs/detectors/ocr_apt.yaml")[
            "subgraphs"
        ]
        params["subgraphs"] = {**defaults, **params.get("subgraphs", {})}
        allowed = {
            "source_index",
            "source_index_hash",
            "source_export",
            "graph_mode",
            "subgraphs",
            "cpu_threads",
            "device",
        }
        if set(params) - allowed:
            raise ValueError("unsupported candidate adapter parameters")
        torch.set_num_threads(params.get("cpu_threads", 8))
        with measure_resources("cpu") as source_cost:
            source_index = prepare_source(params, partition, source, config, work)
        params.pop("source_export", None)
        params.pop("source_index_hash", None)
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
                "source_identity": source.model_dump(
                    mode="json", exclude={"parameters"}
                ),
            }
        )


def train_velox(prepared, output, settings):
    """使用已拟合的正常特征训练模型并确定部署阈值。"""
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
            MethodPaths.from_method_directory(output).logs,
            {
                "algorithm": "detector",
                "epoch": epoch + 1,
                "step": epoch + 1,
                "loss": float(np.mean(losses)),
            },
        )
    model_dir = output / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = model_dir / "weights.pt"
    torch.save(network.state_dict(), checkpoint)
    network.eval()
    with torch.no_grad():
        maximum = max(
            network(batch, inference=True).max().item()
            for graph in graphs["validation"]
            for batch in features.batches(graph, device)
        )
    atomic_json(
        output / "calibration.json",
        {
            "threshold": maximum,
            "source": "benign_validation",
            "score_unit": "edge_loss",
            "selection_rule": "max_val_loss",
            "selected_epoch": epoch + 1,
        },
    )
    atomic_json(
        model_dir / "model-selection.json",
        {
            "selection_rule": "fixed_last_epoch",
            "selected_epoch": epoch + 1,
            "files": [
                {
                    "path": str(path.resolve()),
                    "hash": file_hash(path),
                    "bytes": path.stat().st_size,
                }
                for path in sorted([*directory.glob("*"), *model_dir.glob("*")])
                if path.is_file()
            ],
        },
    )


def train_orthrus(prepared, output, settings):
    """使用已拟合的正常特征训练模型并确定部署阈值。"""
    cfg, feature_dir, text_path, ids, splits = prepared
    output = Path(output)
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
            MethodPaths.from_method_directory(output).logs,
            {
                "algorithm": "detector",
                "epoch": epoch + 1,
                "step": epoch + 1,
                "loss": float(np.mean(losses)),
            },
        )
    checkpoint = output / "model" / f"model_epoch_{epoch + 1}"
    orthrus.save_model(model, checkpoint)
    # 与部署一致：重载权重和邻居后，仅播放正常验证窗口。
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
        output / "calibration.json",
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
        output / "model/model-selection.json",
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


def train_nodlink(prepared, output, settings):
    """使用已拟合的正常特征训练模型并确定部署阈值。"""
    cfg, directory, vectors, names, stability = prepared
    device = torch.device(settings["device"])
    output = Path(output)
    optimization = cfg["optimization"]
    data = torch.as_tensor(vectors, dtype=torch.float32)
    loader = torch.utils.data.DataLoader(
        data, batch_size=optimization["batch_size"], shuffle=True, pin_memory=False
    )
    model = VariationalAutoencoder(cfg["model"]["latent_dim"], device).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=optimization["learning_rate"],
        weight_decay=optimization["weight_decay"],
    )
    # 保留原码的初始选模上界；没有合格检查点时明确失败，不用测试结果替代选模。
    best_loss, selected_epoch = 100, None
    model_dir = output / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = model_dir / "weights.pt"
    model.train()
    for epoch in log_tqdm(range(optimization["epochs"]), "NODLINK training"):
        total = 0.0
        for batch in loader:
            batch = batch.to(device)
            prediction = model(batch)
            loss = (
                torch.nn.functional.mse_loss(batch, prediction, reduction="sum")
                + model.encoder.kl
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += finite_loss(loss)
        mean = total / len(data)
        append_metrics(
            MethodPaths.from_method_directory(output).logs,
            {
                "algorithm": "detector",
                "epoch": epoch + 1,
                "step": epoch + 1,
                "loss": mean,
            },
        )
        if mean < best_loss:
            best_loss, selected_epoch = mean, epoch + 1
            torch.save(model.state_dict(), checkpoint)
    if selected_epoch is None:
        raise ValueError(
            "NODLINK produced no checkpoint below its original training-loss bound"
        )
    model.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True)
    )
    scorer = NodlinkScorer(model, stability)
    # 同一整数编号直接对应进程名，校准与在线评分共用稳定性加权公式。
    scores = scorer.score(
        dict(enumerate(vectors)),
        {index: {"newname": name} for index, name in enumerate(names)},
    )
    threshold = float(
        np.percentile(list(scores.values()), cfg["calibration"]["percentile"])
    )
    if not math.isfinite(threshold):
        raise ValueError("NODLINK produced a nonfinite training threshold")
    torch.save(capture_rng(), model_dir / "inference-rng.pt")
    atomic_json(
        output / "calibration.json",
        {
            "threshold": threshold,
            "source": "benign_train",
            "score_unit": "process_reconstruction",
            "selection_rule": "stability_weighted_train_q80",
            "selected_epoch": selected_epoch,
        },
    )
    atomic_json(
        model_dir / "model-selection.json",
        {
            "selection_rule": "native_min_training_loss",
            "selected_epoch": selected_epoch,
            "files": [
                {
                    "path": str(path.resolve()),
                    "hash": file_hash(path),
                    "bytes": path.stat().st_size,
                }
                for path in sorted([*directory.glob("*"), *model_dir.glob("*")])
                if path.is_file()
            ],
        },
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
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=self.profile["lr"],
                weight_decay=self.profile["weight_decay"],
            )
            epochs = log_tqdm(None, f"OCR {name} epochs", total=self.profile["epoch"])
            for epoch in range(self.profile["epoch"]):
                model.train()
                total, count = (0.0, 0)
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

    def calibrate(self, features, manifest):
        """在正常验证集上按节点类型分别计算部署分位数阈值。"""
        split = "validation"
        check_features(manifest, self.partition, split)
        values = self.score(features, manifest)
        q = 1 - self.model.contamination
        self.benign_scores = {
            kind: sorted(
                (
                    value
                    for value, node_type in zip(values, manifest["node_types"])
                    if node_type == kind
                )
            )
            for kind in self.model.type_names
            if kind in manifest["node_types"]
        }
        self.threshold = {
            name: float(np.quantile(scores, q))
            for name, scores in self.benign_scores.items()
        }
        log(f"Calibration complete: {split} Q{q * 100:g}, threshold {self.threshold}")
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
        profile, vocabulary, time_bounds, features = featurize_ocr(
            index, config["profile"]
        )
    source_cost = config["source_cost"]
    for key in ("wall_seconds", "cpu_seconds"):
        preprocessing_cost[key] += source_cost[key]
    for key in ("peak_cpu_rss_bytes", "peak_cpu_percent"):
        preprocessing_cost[key] = max(preprocessing_cost[key], source_cost[key])
    store = ResultStore(config["artifact_store"], config["result_run"])
    identity = {
        "template": template,
        "partition": partition,
        "source_snapshot_hash": index["source_snapshot_hash"],
        "source_views": index["views"],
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

    def stage(kind, parameters, dependencies, builder):
        """发布可复用的冻结权重和校准资源。"""
        return materialize_stage(
            store, kind, {**identity, **parameters}, dependencies, builder
        )

    def combined(role):
        """合并训练或验证窗口张量，并保留逐节点类型与原始身份。"""
        pairs = features[role]
        manifests = [manifest for _, manifest in pairs]
        metadata = {
            **manifests[0],
            "node_uuids": [node for m in manifests for node in m["node_uuids"]],
            "node_types": [kind for m in manifests for kind in m["node_types"]],
            "feature_view_hash": digest([m["feature_view_hash"] for m in manifests]),
        }
        return (Batch.from_data_list([data for data, _ in pairs]), metadata)

    def fit(path):
        """训练类型模型，保存冻结权重及选模规则。"""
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
        adapter.fit(data, metadata, output=path)
        weights = adapter.model.snapshot()
        torch.save(weights, path / "weights.pt")
        atomic_json(
            path / "fit.json",
            {
                "split": "train",
                "profile": profile,
                "selection": getattr(adapter, "selection", "last"),
            },
        )
        organize_training_output(path, store.run)

    with measure_resources(config["device"]) as training_cost:
        adapter = OCRAPTTrainer(partition, profile, config["device"])
        weights_key, weights_path = stage(
            "weights",
            {"profile": profile, "selection": "fixed_last_epoch"},
            {},
            fit,
        )
        weights = load_tensor_artifact(
            weights_path / "weights.pt", map_location="cpu", weights_only=False
        )
        adapter.model.restore(weights)
        calibration_split = CALIBRATION_SPLITS[template]

        def calibrate(path):
            """使用正常验证窗口确定类型阈值和分数参考分布。"""
            torch.manual_seed(SEED)
            data, metadata = combined(calibration_split)
            result = adapter.calibrate(data, metadata)
            atomic_json(
                path / "calibration.json",
                {**result, "sorted_benign_scores": adapter.benign_scores},
            )

        calibration_key, calibration_path = stage(
            "calibration",
            {"split": calibration_split},
            {"weights": weights_key},
            calibrate,
        )
        calibration = json.loads((calibration_path / "calibration.json").read_text())
        adapter.threshold = calibration["threshold"]
        adapter.benign_scores = calibration["sorted_benign_scores"]

    atomic_json(
        Path(config["results_dir"]) / "resources.json",
        {"preprocessing": preprocessing_cost, "training": training_cost},
    )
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
        "dependency_hashes": {"weights": weights_key, "calibration": calibration_key},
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
    runtime = load_yaml(resource_root() / "configs/execution.yaml")[
        "detector_inference"
    ]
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
            "source_snapshot_hash": index["source_snapshot_hash"],
            "frozen_config_hash": index.get("frozen_config_hash"),
            "resources": resources,
            "update_order": "score_before_update",
            "time_bounds": time_bounds,
            "subgraphs": config.get("subgraphs")
            or load_yaml(resource_root() / "configs/detectors/ocr_apt.yaml")[
                "subgraphs"
            ],
        },
    )
    artifact["resource_files"] = [
        {"path": value["path"], "hash": value["hash"]}
        for value in resources.values()
        if "hash" in value
    ]
    return artifact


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


def organize_training_output(path, run):
    """发布权重前将训练记录归入实验目录，清除已恢复的最佳权重暂存。"""
    path, run = Path(path), Path(run)
    training = MethodPaths.from_method_directory(run).logs
    training.mkdir(parents=True, exist_ok=True)
    for name in ("metrics", "figures", "metadata", "fit.json", "early-stopping.json"):
        source = path / name
        if source.exists():
            target = (
                MethodPaths.from_method_directory(run).results
                if name in {"metadata", "fit.json"}
                else training
            ) / name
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


def runtime_versions():
    """记录训练产物相关的 Python 与主要数值库版本。"""
    result = {"python": platform.python_version()}
    for name in ("torch", "torch-geometric", "numpy", "scipy", "pydantic"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def public_source(config):
    """从公开元数据解析分区日期、关系集合和数据快照。"""
    partition = config["partition"]
    metadata = public_dataset(partition)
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


def source_adapter(config, source, splits):
    """为指定数据角色构建只读 Parquet 查询入口。"""
    bounds = [date_bounds(date) for split in splits for date in source["dates"][split]]
    return DatasetAdapter(
        source["partition"],
        bounds,
        source["relations"],
        source["snapshot_id"],
    )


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
                page = adapter.query(
                    Visibility(end), cursor, end, after=after, limit=page_size
                )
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
    return {
        **spec.parameters,
        **source.parameters,
        **spec.partition_parameters.get(partition, {}),
    }
