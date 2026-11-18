"""检测器任务、依赖身份和产物准备编排。"""

# 模块关系：任务身份与状态 → 公开源数据 → 特征拟合 → 检测器训练 → 校准 → 评分和冻结资源发布；阶段产物按依赖身份复用。

from __future__ import annotations

from functools import partial
from importlib.metadata import PackageNotFoundError, version
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
import fcntl
import importlib
import importlib.util
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time

from gensim.models import FastText
from torch_geometric.data import Batch
import torch
import yaml

from artifacts import ArtifactStore, ResultStore, update_run
from baseline.common import build_graph_store
from baseline.ocr_apt.subgraphs import score_window_subgraphs
from baseline.native_io import verify_upstream
from config import bind_work_paths, build_config, load_config, resource_root
from detectors.artifacts import (
    detector_result_root,
    iter_visible_rows,
    load_deployment,
    verify_prepared_artifact,
    write_score_shards,
)
from detectors.inference import (
    NormalReference,
    reference_profile,
)
from detectors.models.temporal import build_model
from detectors.native import runtime_descriptor
from detectors.service import _neighbor_snapshot, _tgn_graph
from detectors.training import (
    NODLINKTrainer,
    OCRAPTTrainer,
    SourceLineageResolver,
    _TRAIN_LOCK,
    early_stopping_config,
    models_PINS,
    organize_training_output,
)
from preprocessing.datasets import (
    DatasetAdapter,
    Visibility,
    date_bounds,
    get_rel2id,
    public_dataset,
    source_PIN as PIN,
    source_TEST as TEST,
    source_TRAIN as TRAIN,
)
from preprocessing.features.ocr_apt import (
    ocr_features,
    fit_time_bounds,
    typed_relation_vocabulary,
)
from preprocessing.features.text import fit_nodlink_text, nodlink_features
from preprocessing.features.views import input_identity, prepare_source
from preprocessing.graph_data import (
    GraphReindexer,
    custom_temporal_data_loader,
    load_data_set,
)
from preprocessing.runtime import get_device
from runtime_metrics import Progress, log_tqdm, record_run
from storage import (
    atomic_json,
    digest,
    file_hash,
    load_tensor_artifact,
    require_test_inputs,
)


# 输入：store：所属组件的根目录或产物存储对象。
#       kind：当前记录／资源／阶段的类别标识。
#       parameters：当前组件的参数映射。
#       dependencies：阶段产物的上游依赖身份。
#       builder：构建上下文或阶段产物的注入组件／回调。
# 返回：result。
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


# 用途：收集实际运行依赖的版本，写入产物身份与复现信息。
# 输入：无显式参数；使用本模块声明的配置或进程参数。
# 返回：result。
def runtime_versions():
    result = {"python": platform.python_version()}
    for name in ("torch", "torch-geometric", "numpy", "scipy", "pydantic"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


# 用途：对准备与推理依赖的源码文件计算身份，记录实际使用的实现。
# 输入：spec：已校验的组件能力／配置定义。
# 返回：字典（hash, files）。
def implementation_identity(spec):
    """Hash controller/runtime helpers and the installed plugin's source tree."""
    module_name = spec.adapter.split(":")[0]
    loaded = sys.modules.get(module_name)
    origin = getattr(loaded, "__file__", None)
    if not origin:
        found = importlib.util.find_spec(module_name)
        origin = found.origin if found else None
    if not origin or not Path(origin).is_file():
        raise ValueError("plugin must have an inspectable installed source file")
    plugin = Path(origin).resolve()
    package_root = plugin.parent
    while (package_root.parent / "__init__.py").is_file():
        package_root = package_root.parent
    benchmark = Path(__file__).resolve().parents[1]
    roots = {
        "controller": benchmark / "detectors",
        "datasets": benchmark / "preprocessing",
        "plugin": package_root,
        "baseline": resource_root() / "baseline",
    }
    hashes = {
        name: file_hash(benchmark / name)
        for name in ("storage.py", "artifacts.py", "config.py", "experiments.py")
    }
    for label, root in roots.items():
        for path in sorted(root.rglob("*")):
            if "__pycache__" in path.parts or path.suffix not in {
                ".py",
                ".json",
                ".yaml",
                ".yml",
            }:
                continue
            if path.is_symlink():
                raise ValueError("implementation sources cannot be symlinks")
            if path.is_file():
                hashes[label + "/" + str(path.relative_to(root))] = file_hash(path)
    return {"hash": digest(hashes), "files": hashes}


# 用途：按启用检测器、分区和随机种子展开准备任务及依赖身份。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       split：数据划分或当前处理角色；与模型聊天消息 role 无关。
# 返回：迭代产出：(spec, partition, seed, digest(identity), identity)。
def jobs(config, split):
    allowed = set(TRAIN if split == "agent_train" else TEST)
    # 展开已启用检测器的分区和随机种子任务。
    for spec in config.detectors:
        if spec.enabled:
            implementation = implementation_identity(spec)
            module, name = spec.adapter.split(":")
            plugin = getattr(importlib.import_module(module), name)
            for partition in spec.supported_partitions:
                if partition in allowed:
                    inputs = plugin.input_identity(
                        spec, partition, config.partitions[partition]
                    )
                    for seed in spec.seeds:
                        body = spec.model_dump(
                            mode="json",
                            exclude={
                                "supported_partitions",
                                "seeds",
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
                            "implementation": implementation,
                            "inputs": inputs,
                            "partition": partition,
                            "seed": seed,
                            "source": config.partitions[partition].model_dump(
                                mode="json"
                            ),
                        }
                        yield spec, partition, seed, digest(identity), identity


# 用途：检查请求的数据划分与准备配置是否允许进入本阶段。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       split：数据划分或当前处理角色；与模型聊天消息 role 无关。
# 返回：None；具体状态／文件更新见下方执行步骤。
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


# 用途：读取准备任务或产物的实际状态，可按要求进一步核验完整性。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       job：一个展开后的独立准备／运行任务。
#       verify：读取状态时是否同步执行完整性验证；默认 False。
# 返回：字典（template_id, partition, seed, split_role, key, status, error, manifest）。
def state(config, job, verify=False):
    spec, partition, seed, key, identity = job
    root = detector_result_root(
        config.data_root,
        partition,
        spec.template_id,
        seed,
        config.experiment,
        result_root=config.output_root,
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
        raise ValueError(f"{spec.template_id}/{partition}/{seed}: {status}")
    return {
        "template_id": spec.template_id,
        "partition": partition,
        "seed": seed,
        "split_role": "agent_train" if partition in TRAIN else "agent_test",
        "key": key,
        "status": status,
        "error": error,
        "manifest": str(path),
    }


# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       job：一个展开后的独立准备／运行任务。
# 返回：state(config, job, verify=True)。
def prepare_one(config, job):
    """准备一次实验；大文件由 ResultStore 直接写入最终职责目录。"""
    spec, partition, seed, key, identity = job
    module, name = spec.adapter.split(":")
    plugin = getattr(importlib.import_module(module), name)
    root = detector_result_root(
        config.data_root,
        partition,
        spec.template_id,
        seed,
        config.experiment,
        result_root=config.output_root,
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
        if implementation_identity(spec) != identity["implementation"]:
            raise ValueError("implementation changed after job selection")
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
                    seed,
                    config.partitions[partition],
                    config,
                    Path(scratch),
                )
                if (
                    artifact["partition"],
                    artifact["template_id"],
                    artifact["seed"],
                ) != (partition, spec.template_id, seed):
                    raise ValueError("adapter output identity mismatch")
                if implementation_identity(spec) != identity["implementation"]:
                    raise ValueError("implementation changed during preparation")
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


# 用途：执行选定准备命令，或者返回任务状态／校验结果。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       command：当前命令的子操作标识。
#       split：数据划分或当前处理角色；与模型聊天消息 role 无关。
# 返回：按推导式筛选／映射后的列表。
def execute(config, command, split):
    gate(config, split)
    selected = list(jobs(config, split))
    if not selected:
        raise ValueError("no enabled detector/partition/seed combinations")
    if command == "prepare":
        return [prepare_one(config, job) for job in selected]
    if command in ("status", "verify"):
        return [state(config, job, verify=command == "verify") for job in selected]
    raise ValueError("unsupported operation")


# 输入：spec：已校验的组件能力／配置定义。
#       partition：数据分区标识；不能与其他分区的资源混用。
#       source：来源对象／源实体与目标实体，具体结构由调用点决定。
# 返回：字典。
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


# 类型职责：原始评分核心的独立进程入口；完整系统通过同一方法驱动选择后续阶段。
class CoreAdapter:
    """原始评分核心的独立进程入口；完整系统通过同一方法驱动选择后续阶段。"""

    # 用途：确定本次特征或检测准备依赖的数据与配置身份，防止误用旧产物。
    # 输入：spec：已校验的组件能力／配置定义。
    #       partition：数据分区标识；不能与其他分区的资源混用。
    #       source：来源对象／源实体与目标实体，具体结构由调用点决定。
    # 返回：字典（method_config）。
    @staticmethod
    def input_identity(spec, partition, source):
        params = _parameters(spec, partition, source)
        return {
            **input_identity(params, partition, source),
            "method_config": file_hash(resource_root() / params["method_config"]),
        }

    # 用途：按配置执行所属组件的准备阶段，返回已发布产物或来源清单。
    # 输入：spec：已校验的组件能力／配置定义。
    #       partition：数据分区标识；不能与其他分区的资源混用。
    #       seed：实验随机种子。
    #       source：来源对象／源实体与目标实体，具体结构由调用点决定。
    #       config：本模块使用的已解析配置；字段约束由对应配置模型校验。
    #       work：当前阶段的工作目录。
    # 返回：字典（partition, template_id, seed, threshold, fit_split, calibration_split,
    # production_data, upstream_commit, stage, runtime_backend, source_identity…。
    def prepare(self, spec, partition, seed, source, config, work):
        params = _parameters(spec, partition, source)
        index_path = prepare_source(params, partition, source, config, work)
        index = json.loads(index_path.read_text())
        root = work.parent
        method = {
            "velox": "velox",
            "orthrus": "orthrus",
            "nodlink": "nodlink",
        }[spec.template_id]
        settings = yaml.safe_load(
            (resource_root() / params["method_config"]).read_text()
        )[method]
        settings = {**settings, **params.get("method", {})}
        native_source = (
            resource_root() / "baseline" / settings.get("source_directory", method)
        )
        identity = verify_upstream(native_source, settings["source_revision"])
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
                "seed": seed,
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
        environment = dict(os.environ, PYTHONHASHSEED=str(seed), WANDB_MODE="disabled")
        if settings.get("blas_coretype"):
            environment["OPENBLAS_CORETYPE"] = settings["blas_coretype"]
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
        runtime = dict(params["runtime"])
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
            runtime["fuse_edges"] = native["preprocessing"]["build_graphs"]["fuse_edge"]
        return {
            **stream,
            "partition": partition,
            "template_id": spec.template_id,
            "seed": seed,
            "threshold": calibration["threshold"],
            "fit_split": "train",
            "calibration_split": "validation",
            "production_data": True,
            "upstream_commit": settings["source_revision"],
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
                seed,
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


# 类型职责：准备重构检测器的特征、训练、校准和评分资源，供配置动态加载。
class ReconstructionPreparation:
    # 用途：计算候选来源对缓存身份的贡献。
    # 输入：spec：已校验的组件能力／配置定义。
    #       partition：数据分区标识；不能与其他分区的资源混用。
    #       source：来源对象／源实体与目标实体，具体结构由调用点决定。
    # 返回：input_identity(params, partition, source)。
    @staticmethod
    def input_identity(spec, partition, source):

        params = _parameters(spec, partition, source)
        return input_identity(params, partition, source)

    # 用途：准备候选来源并调用模型缓存流水线。
    # 输入：spec：已校验的组件能力／配置定义。
    #       partition：数据分区标识；不能与其他分区的资源混用。
    #       seed：实验随机种子。
    #       source：来源对象／源实体与目标实体，具体结构由调用点决定。
    #       config：本模块使用的已解析配置；字段约束由对应配置模型校验。
    #       work：当前阶段的工作目录。
    # 返回：prepare_reconstruction_detector({**params, 'profile': spec.fit, 'template':
    # spec.template_id, 'seed': seed, 'artifact_store': str(config.artifact_s…。
    def prepare(self, spec, partition, seed, source, config, work):
        params = _parameters(spec, partition, source)
        if spec.template_id == "ocr_apt":
            defaults = yaml.safe_load(
                (resource_root() / "configs/baselines.yaml").read_text()
            )["ocr_apt"]["subgraphs"]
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
                    "seed": seed,
                    "artifact_store": str(config.artifact_store),
                    "result_run": str(
                        detector_result_root(
                            config.data_root,
                            partition,
                            spec.template_id,
                            seed,
                            config.experiment,
                            result_root=config.output_root,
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


# 用途：从配置生成去除攻击标签的公开数据源描述。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：字典（partition, snapshot_id, dump_hash, upstream_commit, public_metadata_hash,
# source_config_hash, dates, relations, frozen_config_hash）。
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
    if not config["snapshot_id"] or not config["dump_hash"].startswith("sha256:"):
        raise ValueError("source snapshot identity required")
    return {
        "partition": partition,
        "snapshot_id": config["snapshot_id"],
        "dump_hash": config["dump_hash"],
        "upstream_commit": PIN,
        "public_metadata_hash": digest(metadata),
        "source_config_hash": config.get("source_config_hash"),
        "dates": dates,
        "relations": relations,
        "frozen_config_hash": config.get("frozen_config_hash"),
    }


# 用途：按数据日期和时间区间稳定读取事件，逐窗口产出起止边界与事件行。
# 输入：adapter：受数据时间边界约束的源事件适配器。
#       dates：允许处理的数据划分、日期或时间区间集合。
#       interval_ns：数据窗口跨度，单位由命名约定为纳秒。
#       page_size：每次从事件适配器读取的最大事件条数；不足此数即结束本窗口分页，默认 10000。
# 返回：迭代产出：(cursor, end, rows)。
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


# 用途：用数据连接和公开来源描述创建受时间边界约束的读取适配器。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       source：来源对象／源实体与目标实体，具体结构由调用点决定。
#       splits：允许处理的数据划分、日期或时间区间集合。
# 返回：DatasetAdapter(os.environ[config['dsn_env']], source['partition'], bounds,
# source['relations'], source['snapshot_id'], source['dump_hash'])。
def source_adapter(config, source, splits):
    bounds = [date_bounds(date) for split in splits for date in source["dates"][split]]
    return DatasetAdapter(
        os.environ[config["dsn_env"]],
        source["partition"],
        bounds,
        source["relations"],
        source["snapshot_id"],
        source["dump_hash"],
    )


# 用途：只用正常训练数据拟合参照统计，不执行攻击标签评价或检测评分。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       output：本阶段的输出位置。
#       adapter：受数据时间边界约束的源事件适配器；默认 None。
# 返回：normal['profile_hash']。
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
            profile.profile, source, int(config["seed"]), profile.feature_distributions
        )
        atomic_json(output, normal)
        return normal["profile_hash"]
    finally:
        if owned:
            adapter.close()


# 用途：准备时序检测器依赖和冻结推理资源，发布供运行时加载的描述。
# 输入：adapter：受数据时间边界约束的源事件适配器。
#       store_root：所属组件的根目录或产物存储对象。
#       source_manifest：公开来源清单。
# 返回：artifact。
# 调用关系：当前 registry.yaml 不选择此旧内置准备旁路；正式时序准备由 CoreAdapter 调用原生 worker。
def prepare_temporal_detector(adapter, store_root, source_manifest):

    store = (
        store_root if isinstance(store_root, ResultStore) else ArtifactStore(store_root)
    )
    required = {
        "upstream_commit",
        "snapshot_id",
        "dump_hash",
        "source_config_hash",
        "partition",
    }
    if (
        not required <= set(source_manifest)
        or source_manifest["partition"] != adapter.partition
        or source_manifest["upstream_commit"] != PIN
    ):
        raise ValueError("complete source manifest required")

    stage = partial(materialize_stage, store)

    source_key, _ = stage(
        "source_snapshot",
        source_manifest,
        {},
        lambda path: atomic_json(path / "source.json", source_manifest),
    )
    # Hash exact original YAML/profile inputs and template, without credentials.
    profile_files = [
        resource_root() / "configs/detectors/profiles" / f"{name}.yml"
        for name in ["default", "orthrus", "orthrus_non_snooped", "velox"]
    ]
    profiles = {p.name: file_hash(p) for p in profile_files}
    feature_config = {
        "template": adapter.template_id,
        "profiles": profiles,
        "fit_split": "train",
        "feature_view": adapter.feature_view,
        "seed": adapter.seed,
        "bundled_source": adapter.source_identity,
        "adapter_code": file_hash(Path(__file__).parent / "training.py"),
        "pipeline_code": file_hash(__file__),
        "public_dataset_hash": digest(dict(adapter.cfg.dataset)),
    }

    # 用途：构建并发布核心模型所需的图特征。
    # 输入：path：待读取、写入或核验的路径。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def features(path):

        # New source/config keys get an empty preparation tree: stale graph files
        # from a previous snapshot cannot enter a newly published feature DAG.
        adapter.cfg = build_config(
            adapter.cfg_profile,
            adapter.partition,
            path / "prepared",
            adapter.database_config,
            adapter.seed,
            adapter.use_cpu,
        )
        adapter.apply_fit_config()
        adapter.build_features()
        torch.save(adapter.data, path / "batches.pt")

    feature_key, feature_path = stage(
        "features", feature_config, {"source": source_key}, features
    )

    # Both fresh and cached preparation must reference the published location,
    # never the temporary builder directory or the adapter's mutable work tree.
    bind_work_paths(adapter.cfg, feature_path / "prepared")
    if adapter.data is None:
        adapter.data = load_tensor_artifact(
            feature_path / "batches.pt", map_location="cpu", weights_only=False
        )
    model_config = {
        "template": adapter.template_id,
        "seed": adapter.seed,
        "epochs": adapter.cfg.training.num_epochs,
        "profiles": profiles,
        "selection": "last",
        "fit_config": adapter.fit_config,
    }

    # 用途：拟合模型并保存权重、训练记录与诊断产物。
    # 输入：path：待读取、写入或核验的路径。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def model(path):
        adapter.fit()
        torch.save(adapter.model.state_dict(), path / "weights.pt")

        for directory in ("metadata", "metrics", "figures"):
            if (adapter.work / directory).exists():
                shutil.copytree(adapter.work / directory, path / directory)
        shutil.copy2(adapter.work / "fit.json", path / "fit.json")

        if isinstance(store, ResultStore):
            organize_training_output(path, store.run)

    model_key, model_path = stage(
        "detector_weights", model_config, {"features": feature_key}, model
    )
    if adapter.model is None:
        device = get_device(adapter.cfg)
        adapter.model = build_model(
            data_sample=adapter.data[0][0][0],
            device=device,
            cfg=adapter.cfg,
            max_node_num=adapter.data[3],
        )
        adapter.model.load_state_dict(
            load_tensor_artifact(model_path / "weights.pt", map_location=device)
        )
    calibration_key, calibration_path = stage(
        "calibration",
        {"method": "max_val_loss", "partition": adapter.partition},
        {"model": model_key, "features": feature_key},
        lambda path: atomic_json(path / "calibration.json", adapter.calibrate()),
    )
    adapter.calibration = json.loads(
        (calibration_path / "calibration.json").read_text()
    )

    # 用途：整理在线推理所需的冻结资源。
    # 输入：path：待读取、写入或核验的路径。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def runtime_resources(path):

        state = {}
        if "tgn" in adapter.cfg.training.encoder.used_methods:
            size = (
                adapter.cfg.batching.intra_graph_batching.edges.intra_graph_batch_size
            )
            capacity = int(adapter.data[3])
            reindexer = GraphReindexer(
                device="cpu",
                num_nodes=capacity,
                fix_buggy_graph_reindexer=adapter.cfg.batching.fix_buggy_graph_reindexer,
            )
            for split in ("train", "val"):
                for graphs in load_data_set(adapter.cfg, split):
                    for graph in graphs:
                        for batch in custom_temporal_data_loader(graph, size):
                            _tgn_graph(
                                batch,
                                reindexer,
                                "cpu",
                                capacity,
                                adapter.cfg.batching.intra_graph_batching.tgn_last_neighbor,
                                state,
                            )
        torch.save(_neighbor_snapshot(state), path / "initial-neighbors.pt")
        # Frozen configuration contains no database credentials or mixed-stream scores.
        atomic_json(
            path / "configuration.json",
            {k: v for k, v in adapter.cfg.items() if k != "database"},
        )

    runtime_key, runtime_path = stage(
        "frozen_inference_resources",
        {},
        {"features": feature_key, "weights": model_key, "calibration": calibration_key},
        runtime_resources,
    )

    # 用途：生成评分分片与源事件关联清单。
    # 输入：path：待读取、写入或核验的路径。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def scores(path):
        # score_stream's weights hash is the original model; publish it in its
        # expected work location when resuming from a COMPLETE weight artifact.

        shutil.copy2(model_path / "weights.pt", adapter.work / "final_detector.pt")
        resolver = SourceLineageResolver(adapter.cfg)
        try:
            artifact = adapter.score_stream(resolver)
        finally:
            resolver.close()
        shard = write_score_shards(
            path / "shards",
            sorted(
                artifact.pop("rows"), key=lambda r: (r["available_ns"], r["event_ns"])
            ),
            max_rows=adapter.scoring_config["max_rows"],
            shard_by=adapter.scoring_config["shard_by"],
        )
        artifact.update(shard)
        artifact["score_root"] = "shards"
        atomic_json(path / "score_stream.json", artifact)

    score_key, score_path = stage(
        "score_stream",
        {
            "partition": adapter.partition,
            "frozen_weights": True,
            "scoring": adapter.scoring_config,
        },
        {"model": model_key, "calibration": calibration_key, "features": feature_key},
        scores,
    )
    artifact = json.loads((score_path / "score_stream.json").read_text())
    word2vec = feature_path / "prepared/featurization/models/word2vec.model"
    resources = {
        "configuration": runtime_path / "configuration.json",
        "initial_neighbors": runtime_path / "initial-neighbors.pt",
        "weights": model_path / "weights.pt",
        "word2vec": word2vec,
        "calibration": calibration_path / "calibration.json",
    }
    artifact["runtime_backend"] = {
        "kind": "core",
        "template_id": adapter.template_id,
        "max_nodes": int(adapter.data[3]),
        "device": "cpu" if adapter.use_cpu else "cuda",
        **{
            name: {"path": str(path), "hash": file_hash(path)}
            for name, path in resources.items()
        },
        "word2vec_auxiliary": {
            str(p): file_hash(p) for p in word2vec.parent.glob("word2vec.model.*")
        },
        "update_order": "score_before_update",
    }
    artifact["production_data"] = True
    artifact["score_root"] = str(score_path / "shards")
    artifact["dependency_hashes"] = {
        "source": source_key,
        "features": feature_key,
        "model": model_key,
        "calibration": calibration_key,
        "score_stream": score_key,
        "runtime_resources": runtime_key,
    }
    atomic_json(adapter.work / "deployed_score_stream.json", artifact)
    return artifact


# 用途：依次准备特征、重构模型、校准和评分产物，复用内容寻址阶段。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：artifact。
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
    early_stopping = early_stopping_config(profile.pop("early_stopping", None))
    # 按候选算法选择关系度数或进程文本特征。
    if template == "ocr_apt":

        vocabulary = next(iter(vocabularies))
        profile["num_relations"] = 2 * len(typed_relation_vocabulary(vocabulary))
        adapter = OCRAPTTrainer(
            config["implementation_root"], partition, profile, config["seed"], **freeze
        )
        combine = Batch.from_data_list
    elif template == "nodlink":

        adapter = NODLINKTrainer(
            config["implementation_root"], partition, profile, config["seed"], **freeze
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
        "seed": config["seed"],
        "feature_view": config.get("feature_view"),
        "source_identity": config.get("source_identity"),
    }

    # 用途：封装单个阶段的缓存键和产物构建。
    # 输入：kind：当前记录／资源／阶段的类别标识。
    #       parameters：当前组件的参数映射。
    #       dependencies：阶段产物的上游依赖身份。
    #       builder：构建上下文或阶段产物的注入组件／回调。
    # 返回：materialize_stage(store, kind, {**identity, **parameters}, dependencies,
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
                config["seed"],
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

        # 用途：构建并保存训练、验证和评分所需的候选特征。
        # 输入：path：待读取、写入或核验的路径。
        #       role：数据划分或当前处理角色；与模型聊天消息 role 无关；默认 role。
        # 返回：None；具体状态／文件更新见下方执行步骤。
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

    # 用途：读取已经发布的候选特征数据。
    # 输入：role：数据划分或当前处理角色；与模型聊天消息 role 无关。
    # 返回：load_tensor_artifact(features[role][1] / 'features.pt', map_location='cpu',
    # weights_only=False)。
    def read_features(role):
        # ArtifactStore checksums were verified; these are trusted local tensors,
        # not externally supplied pickle files. PyG Data needs weights_only=False.
        return load_tensor_artifact(
            features[role][1] / "features.pt", map_location="cpu", weights_only=False
        )

    # 用途：组合特征视图以供候选适配器使用。
    # 输入：role：数据划分或当前处理角色；与模型聊天消息 role 无关。
    # 返回：(combine([data for (data, _) in pairs]), metadata)。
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

    # 用途：在正常训练特征上拟合候选检测器。
    # 输入：path：待读取、写入或核验的路径。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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
            **(
                {"validation": combined("validation"), "early_stopping": early_stopping}
                if template == "ocr_apt"
                else {}
            ),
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
                "benign_tnr" if template == "ocr_apt" else "minimum_training_loss"
            ),
            **({"early_stopping": early_stopping} if template == "ocr_apt" else {}),
        },
        {
            "features": features["train"][0],
            **(
                {"validation_features": features["validation"][0]}
                if template == "ocr_apt"
                else {}
            ),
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

    # 用途：在指定验证数据上计算方法规定的分数分布和阈值。
    # 输入：path：待读取、写入或核验的路径。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def calibrate(path):
        torch.manual_seed(adapter.seed)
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

    # 用途：发布候选检测器评分及其运行资源。
    # 输入：path：待读取、写入或核验的路径。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def score(path):
        torch.manual_seed(adapter.seed)

        # 用途：逐项生成未经后处理聚合的原始评分记录，供外层发布阶段消费。
        # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
        # 返回：迭代产出：adapter.score_stream(data, metadata)['rows']。
        def raw_rows():
            for data, metadata in log_tqdm(
                read_features("test"), "Scoring test windows"
            ):
                yield from adapter.score_stream(data, metadata)["rows"]

        # 用途：按当前检测方法的分组规则产生评分记录，保留依赖和时间元数据。
        # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
        # 返回：迭代产出：score_window_subgraphs(scored, metadata, view['edges'], settings,
        # config['seed'], adapter.threshold, adapter.benign_scores)。
        def group_rows():
            settings = (
                config.get("subgraphs")
                or yaml.safe_load(
                    (resource_root() / "configs/baselines.yaml").read_text()
                )["ocr_apt"]["subgraphs"]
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
                    config["seed"],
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
                    "seed": config["seed"],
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
                "seed": config["seed"],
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
            "seed": config["seed"],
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
        "seed": config["seed"],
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
        or yaml.safe_load((resource_root() / "configs/baselines.yaml").read_text())[
            "ocr_apt"
        ]["subgraphs"],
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
