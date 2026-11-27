"""统一组织四种方法的特征拟合、模型训练、正常校准和冻结产物发布。"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import fcntl
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from itertools import groupby
import json
import math
from multiprocessing import get_context
from pathlib import Path
import platform
import resource
import shutil
import tempfile
from threading import Lock
import time
from types import SimpleNamespace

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
from apt_detection_agent.detectors.features.nodlink import NodlinkFeatures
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
    ocr_score_rows,
    ocr_scores,
    reference_profile,
)
from apt_detection_agent.detectors.models import orthrus
from apt_detection_agent.detectors.models.nodlink import (
    NodlinkScorer,
    VariationalAutoencoder,
)
from apt_detection_agent.detectors.models.ocr_apt import TypedOCRAPTModel
from apt_detection_agent.detectors.models.ocr_subgraphs import score_window_subgraphs
from apt_detection_agent.detectors.models.velox import VeloxModel
from apt_detection_agent.detectors.native import capture_rng, runtime_descriptor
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

METHOD_SOURCES = {
    "velox": {
        "repository": "https://github.com/ubc-provenance/PIDSMaker",
        "revision": "91ba9a1ce20be8099dc9afea270b2031ce59607c",
    },
    "orthrus": {
        "repository": "https://github.com/ubc-provenance/orthrus",
        "revision": "e7f25dfee1ddd182a955b88f8a90a8cbd4a8e543",
    },
    "nodlink": {
        "repository": "https://github.com/httpsperanza/NODLINK",
        "revision": "434dbe2d0be88bd034c4af0c819aed641d2b3758",
    },
    "ocr_apt": {
        "repository": "https://github.com/CoDS-GCS/OCR-APT",
        "revision": "d927daf6057c80a46bdc5e44d7aa373d4a3ad5d3",
    },
}
_TRAIN_LOCK = Lock()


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


def execute(config, command, split):
    """查询指定划分中所有已启用检测方法的准备或验证状态。"""
    gate(config, split)
    selected = list(jobs(config, split))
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


def jobs(config, split):
    """按启用方法和指定 Agent 划分展开分区任务及输入身份。"""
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
    """验证训练或测试准备入口，测试任务必须匹配已冻结的公开资源配置。"""
    if split not in ("agent_train", "agent_test"):
        raise ValueError("invalid Agent split")
    if split == "agent_test":
        if not config.frozen_inventory or not config.frozen_config_hash:
            raise ValueError("test preparation requires a verified input manifest")
        require_test_inputs(config.frozen_inventory, config.frozen_config_hash)
        frozen = json.loads(config.frozen_inventory.read_text())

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
    """读取任务发布状态，按需核验已准备产物及其依赖。"""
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
    """锁定单个方法与分区任务，执行准备、验证并发布运行记录。"""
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
        index_path = prepare_source(params, partition, source, config, work)
        index = json.loads(index_path.read_text())
        root = work.parent
        method = spec.template_id
        settings = {
            **load_yaml(resource_root() / f"configs/detectors/{method}.yaml")[
                "training"
            ],
            **load_yaml(resource_root() / "configs/execution.yaml")[
                "detector_training"
            ],
        }
        identity = METHOD_SOURCES[method].copy()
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
        if config.offline_scoring:
            raise ValueError(
                "Prepare frozen resources, then publish scores through window inference"
            )
        if method == "velox":
            train_velox(graph_store, root, settings, partition)
        elif method == "orthrus":
            train_orthrus(graph_store, root, settings)
        else:
            train_nodlink(graph_store, root, settings)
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
            runtime.update(load_yaml(root / "native-config.yaml")["stream"])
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
            "calibration_split": "train" if method == "nodlink" else "validation",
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
        if spec.template_id == "ocr_apt":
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
        source_index = prepare_source(params, partition, source, config, work)
        params.pop("source_export", None)
        params.pop("source_index_hash", None)
        params["source_index"] = str(source_index)
        with _TRAIN_LOCK:
            return prepare_ocr(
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
        # 保留原码按网络、进程、文件插入训练语料的顺序。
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


def train_nodlink(store, output, settings):
    """训练原始双文本 VAE，仅以正常训练损失选模并计算统一加权 Q80。"""
    set_seed()
    torch.set_num_threads(settings["cpu_threads"])
    device = torch.device(settings["device"])
    output = Path(output)
    cfg = load_yaml(ROOT / "configs/detectors/nodlink.yaml")["algorithm"]
    (output / "native-config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    directory = output / "training"
    features = NodlinkFeatures(cfg)
    vectors, names, stability = features.fit(
        store, directory, settings["embedding_workers"]
    )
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
    checkpoint = directory / "weights.pt"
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
            output,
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
    torch.save(capture_rng(), directory / "inference-rng.pt")
    atomic_json(
        output / "scores/calibration.json",
        {
            "threshold": threshold,
            "source": "benign_train",
            "score_unit": "process_reconstruction",
            "selection_rule": "stability_weighted_train_q80",
            "selected_epoch": selected_epoch,
        },
    )
    atomic_json(
        directory / "model-selection.json",
        {
            "selection_rule": "native_min_training_loss",
            "selected_epoch": selected_epoch,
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


class OCRAPTTrainer:
    """按节点类型分别训练 OCR-APT，并以正常验证分位数校准。"""

    def __init__(
        self, partition, profile, device, frozen_inventory=None, frozen_config_hash=None
    ):
        """检查实验划分，固定随机状态并构建按类型独立训练的 OCR 模型。"""
        if partition in TEST:
            if not frozen_inventory or not frozen_config_hash:
                raise ValueError("test preparation requires verified frozen inputs")
            require_test_inputs(frozen_inventory, frozen_config_hash)
        elif partition not in TRAIN:
            raise ValueError("partition outside registered split")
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

    def score_stream(self, features, manifest):
        """只对测试特征生成带原始节点证据的冻结分数。"""
        check_features(manifest, self.partition, "test")
        values = self.score(features, manifest)
        if len(values) != len(manifest["node_uuids"]):
            raise ValueError("candidate output lineage mismatch")
        if not all((math.isfinite(value) for value in values)):
            raise ValueError("nonfinite candidate scores")
        rows = ocr_score_rows(values, manifest, self.benign_scores)
        return {
            "partition": self.partition,
            "template_id": "ocr_apt",
            "rows": rows,
            "threshold": self.threshold,
            "status": "qualification_candidate",
        }

    def score(self, features, manifest):
        """使用冻结类型模型计算节点偏离，不更新权重或中心。"""
        return ocr_scores(self.model, features)


def prepare_ocr(config):
    """顺序准备 OCR 特征、类型模型、正常阈值及冻结推理资源。"""
    index = json.loads(Path(config["source_index"]).read_text())
    partition, template = (index["partition"], config["template"])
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
                or (view.get("frozen_config_hash") != index.get("frozen_config_hash"))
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
    vocabulary = next(iter(vocabularies))
    profile["num_relations"] = 2 * len(typed_relation_vocabulary(vocabulary))
    adapter = OCRAPTTrainer(partition, profile, config["device"], **freeze)
    combine = Batch.from_data_list
    store = (
        ResultStore(config["artifact_store"], config["result_run"], partition)
        if config.get("result_run")
        else ArtifactStore(config["artifact_store"])
    )
    identity = {
        "template": template,
        "partition": partition,
        "upstream_commit": METHOD_SOURCES[template]["revision"],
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

    def stage(kind, parameters, dependencies, builder):
        """将来源依赖与已发布产物依赖分开，并执行一个可复用准备阶段。"""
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

    sources = {role: digest(values) for role, values in views.items()}
    time_bounds = fit_time_bounds(views["train"])
    features = {}
    for role in (
        views if config.get("offline_scoring", False) else ("train", "validation")
    ):
        dependencies = {"source": sources[role]}

        def build_features(path, role=role):
            """将当前数据角色的独立窗口转换为 OCR 张量及来源清单。"""
            rows = [
                ocr_features(view, time_bounds)
                for view in log_tqdm(views[role], f"Features {role}")
            ]
            torch.save(rows, path / "features.pt")

        features[role] = stage(
            "feature_views", {"split": role}, dependencies, build_features
        )

    def read_features(role):
        """读取本次准备阶段生成的可信本地 PyG 特征。"""
        return load_tensor_artifact(
            features[role][1] / "features.pt", map_location="cpu", weights_only=False
        )

    def combined(role):
        """合并训练或验证窗口张量，并保留逐节点类型与原始身份。"""
        pairs = read_features(role)
        manifests = [manifest for _, manifest in pairs]
        metadata = {
            **manifests[0],
            "node_uuids": [node for m in manifests for node in m["node_uuids"]],
            "node_types": [kind for m in manifests for kind in m["node_types"]],
            "feature_view_hash": digest([m["feature_view_hash"] for m in manifests]),
        }
        return (combine([data for data, _ in pairs]), metadata)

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
        if isinstance(store, ResultStore):
            organize_training_output(path, store.run)

    weights_key, weights_path = stage(
        "candidate_weights",
        {"profile": profile, "selection": "fixed_last_epoch"},
        {"features": features["train"][0]},
        fit,
    )
    weights = load_tensor_artifact(
        weights_path / "weights.pt", map_location="cpu", weights_only=False
    )
    adapter.model.restore(weights)
    calibration_split = "validation"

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
        "candidate_calibration",
        {"split": calibration_split},
        {"weights": weights_key, "features": features[calibration_split][0]},
        calibrate,
    )
    calibration = json.loads((calibration_path / "calibration.json").read_text())
    adapter.threshold = calibration["threshold"]
    adapter.benign_scores = calibration["sorted_benign_scores"]

    def score(path):
        """按窗导出冻结节点分数，再生成关联异常子图。"""
        torch.manual_seed(SEED)

        def raw_rows():
            """顺序评分测试窗口，保留其原始来源和发布时间。"""
            for data, metadata in log_tqdm(
                read_features("test"), "Scoring test windows"
            ):
                yield from adapter.score_stream(data, metadata)["rows"]

        def group_rows():
            """将每个测试窗口的异常节点关联为该窗口内的候选子图。"""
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
                    adapter.threshold,
                    adapter.benign_scores,
                )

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
                "calibration_hash": file_hash(calibration_path / "calibration.json"),
                "stage": "node_candidates",
                "fit_split": "train",
                "calibration_split": calibration_split,
            },
        )
        shards = write_score_shards(
            path / "scores",
            group_rows(),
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
                "selection": "native_subgraph_selection",
                "profile": profile,
                "weights_hash": file_hash(weights_path / "weights.pt"),
                "calibration_hash": file_hash(calibration_path / "calibration.json"),
                "fit_split": "train",
                "calibration_split": calibration_split,
                "upstream_commit": METHOD_SOURCES[template]["revision"],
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
            "upstream_commit": METHOD_SOURCES[template]["revision"],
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
    artifact["runtime_backend"] = {
        "kind": "ocr_apt",
        "device": load_yaml(resource_root() / "configs/execution.yaml")[
            "detector_inference"
        ]["devices"][template],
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


def check_features(manifest, partition, split):
    """检查特征所属分区、角色和原始节点来源，阻断跨划分混用。"""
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
