"""训练、正常验证、最佳权重恢复及可复用产物准备。"""

from __future__ import annotations

# NODLINK参考：PIDSMaker 32602734（Apache-2.0），按项目职责组织。
# pidsmaker/objectives/reconstruct_node_feat.py

from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from itertools import groupby
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
import fcntl
import importlib
import importlib.util
import json
import math
import multiprocessing
import os
import platform
import random
import resource
import shutil
import sys
import tempfile
import time

from config import CORE, load_config, resource_root
from detectors.inference import (
    StatisticalProfile,
    reference_profile,
    validate_reference,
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
from preprocessing.features import (
    fit_nodlink_text,
    nodlink_features,
    ocr_features,
    validate_view,
)
from storage import (
    ArtifactStore,
    ResultStore,
    update_run,
    atomic_json,
    detector_result_root,
    digest,
    file_hash,
    load_deployment,
    load_tensor_artifact,
    verify_score_artifact,
    write_score_shards,
)

# 通过可插拔适配器调度离线检测器产物构建与部署。


# 收集检测器依赖的运行时版本信息。
def runtime_versions():
    result = {"python": platform.python_version()}
    for name in ("torch", "torch-geometric", "numpy", "scipy", "pydantic"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


# 计算控制器、运行辅助代码和适配器源码的身份。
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
    }
    hashes = {"storage.py": file_hash(benchmark / "storage.py")}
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


# 展开配置中的检测器、分区与种子任务组合。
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
                    inputs = (
                        plugin.input_identity(
                            spec, partition, config.partitions[partition]
                        )
                        if hasattr(plugin, "input_identity")
                        else {}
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
                            "implementation": implementation,
                            "inputs": inputs,
                            "partition": partition,
                            "seed": seed,
                            "source": config.partitions[partition].model_dump(
                                mode="json"
                            ),
                        }
                        yield spec, partition, seed, digest(identity), identity


# 检查准备任务所需的阶段与资源门槛。
def gate(config, split):
    if split not in ("agent_train", "agent_test"):
        raise ValueError("invalid Agent split")
    if split == "agent_test":
        from storage import require_test_inputs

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


# 汇总离线任务的缓存和部署状态。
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


def prepare_one(config, job):
    """准备一次实验；大文件由 ResultStore 直接写入最终职责目录。"""
    import yaml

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
            hasattr(plugin, "input_identity")
            and plugin.input_identity(spec, partition, config.partitions[partition])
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
            evaluation={"effectiveness": "not_measured"},
            performance={"status": "not_measured"},
        )
        # 临时模型训练工作区只在本次准备期间存在，不作为第二套结果保留。
        with tempfile.TemporaryDirectory(prefix=".prepare-", dir=root) as scratch:
            started = time.perf_counter()
            try:
                effective = spec.model_copy(
                    update={
                        "adapter_version": spec.adapter_version
                        + "@"
                        + digest(
                            {
                                "implementation": identity["implementation"]["hash"],
                                "inputs": identity["inputs"],
                            }
                        )
                    }
                )
                artifact = plugin().prepare(
                    effective,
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
                    hasattr(plugin, "input_identity")
                    and plugin.input_identity(
                        spec, partition, config.partitions[partition]
                    )
                    != identity["inputs"]
                ):
                    raise ValueError("plugin inputs changed during preparation")
                artifact["deployment_manifest"] = str(run_path)
                verification = verify_score_artifact(artifact)
                manifest = {
                    "status": "COMPLETE",
                    "job_key": key,
                    "identity": identity,
                    "split_role": "agent_train" if partition in TRAIN else "agent_test",
                    "registry_hash": config.registry_hash,
                    "artifact": artifact,
                    "artifact_store": str(config.artifact_store),
                    "parents": artifact.get("dependency_hashes", {}),
                    "adapter_version": spec.adapter_version,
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


# 按选定操作执行离线检测器任务集合。
def execute(config, command, split):
    gate(config, split)
    selected = list(jobs(config, split))
    if not selected:
        raise ValueError("no enabled detector/partition/seed combinations")
    if command == "prepare":
        executor = (
            ProcessPoolExecutor if config.executor == "process" else ThreadPoolExecutor
        )
        options = (
            {"mp_context": multiprocessing.get_context("spawn")}
            if config.executor == "process"
            else {}
        )
        with executor(max_workers=config.workers, **options) as pool:
            return list(pool.map(partial(prepare_one, config), selected))
    if command in ("status", "verify"):
        return [state(config, job, verify=command == "verify") for job in selected]
    raise ValueError("unsupported operation")


# 提供核心、统计及候选检测器的内置离线适配器。


# Upstream torch/numpy/global RNG and device state must not race in one process.
_TRAIN_LOCK = Lock()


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


# 将核心模型准备流程接入统一离线调度接口。
class CoreAdapter:
    # 调用核心检测器缓存流水线构建部署产物。
    def prepare(self, spec, partition, seed, source, config, work):
        BaseDetectorAdapter = DetectorTrainer
        cached_prepare = prepare_temporal_detector

        params = _parameters(spec, partition, source)
        if set(params) - {"db", "use_cpu"}:
            raise ValueError("unsupported core adapter parameters")
        # 在训练锁内调用核心模型准备，避免共享运行状态冲突。
        with _TRAIN_LOCK:
            adapter = BaseDetectorAdapter(
                template_id=spec.template_id,
                partition=partition,
                work_root=work,
                seed=seed,
                db=params["db"],
                use_cpu=params.get("use_cpu", False),
                frozen_config_hash=config.frozen_config_hash,
                frozen_inventory_path=config.frozen_inventory,
                fit_config=spec.fit,
                calibration_config=spec.calibration.model_dump(),
                scoring_config=spec.scoring.model_dump(),
                feature_view=spec.feature_view,
                adapter_version=spec.adapter_version,
            )
            return cached_prepare(
                adapter,
                ResultStore(
                    config.artifact_store,
                    detector_result_root(
                        config.data_root,
                        partition,
                        spec.template_id,
                        seed,
                        config.experiment,
                        result_root=config.output_root,
                    ),
                    partition,
                ),
                {
                    "partition": partition,
                    "upstream_commit": PIN,
                    "snapshot_id": source.snapshot_id,
                    "dump_hash": source.dump_hash,
                    "source_config_hash": source.source_config_hash,
                },
            )


# 将辅助统计检测器接入统一离线调度接口。
class StatisticalAdapter:
    # 调用统计检测器缓存流水线构建部署产物。
    def prepare(self, spec, partition, seed, source, config, work):
        cached_prepare = prepare_statistical_detector

        params = _parameters(spec, partition, source)
        if spec.fit or set(params) - {"dsn_env", "interval_ns"}:
            raise ValueError(
                "statistics accepts dsn_env/interval_ns and no fit hyperparameters"
            )
        result = cached_prepare(
            {
                **params,
                "partition": partition,
                "seed": seed,
                "snapshot_id": source.snapshot_id,
                "dump_hash": source.dump_hash,
                "source_config_hash": source.source_config_hash,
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
                "frozen_config_hash": config.frozen_config_hash,
                "calibration": spec.calibration.model_dump(),
                "scoring": spec.scoring.model_dump(),
                "feature_view": spec.feature_view,
                "adapter_version": spec.adapter_version,
            }
        )
        return json.loads(Path(result["score_stream"]).read_text())


# 将候选特征来源与模型准备接入统一调度接口。
class ReconstructionPreparation:
    # 计算候选来源对缓存身份的贡献。
    @staticmethod
    def input_identity(spec, partition, source):
        from preprocessing.features import input_identity

        params = _parameters(spec, partition, source)
        identity = input_identity(params, partition, source)
        from storage import file_hash

        package = Path(__file__).resolve().parent.parent
        identity["detector_implementation"] = {
            name: file_hash(package / name)
            for name in (
                "detectors/models.py",
                "detectors/training.py",
                "preprocessing/features.py",
            )
        }
        return identity

    # 准备候选来源并调用模型缓存流水线。
    def prepare(self, spec, partition, seed, source, config, work):
        cached_prepare = prepare_reconstruction_detector

        params = _parameters(spec, partition, source)
        allowed = {
            "source_index",
            "source_index_hash",
            "source_export",
            "implementation_root",
            "embedding_epochs",
            "embedding_workers",
            "graph_mode",
        }
        if set(params) - allowed:
            raise ValueError("unsupported candidate adapter parameters")
        from preprocessing.features import prepare_source

        source_index = prepare_source(
            params, partition, source, config, work, spec.adapter_version
        )
        params.pop("source_export", None)
        params.pop("source_index_hash", None)
        params["source_index"] = str(source_index)
        # 在训练锁内执行候选模型准备。
        with _TRAIN_LOCK:
            return cached_prepare(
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
                    "calibration": spec.calibration.model_dump(),
                    "scoring": spec.scoring.model_dump(),
                    "feature_view": spec.feature_view,
                    "adapter_version": spec.adapter_version,
                    "source_identity": source.model_dump(
                        mode="json", exclude={"parameters"}
                    ),
                }
            )


# 根据官方公开日期准备统计检测器训练、校准与评分产物。


# 提取统计准备所需的公开分区数据来源。
def public_source(config):
    partition = config["partition"]
    metadata = public_dataset(partition)
    if partition in TEST:
        from storage import require_test_inputs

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


# 按固定顺序迭代公开日期内的原生统计窗口。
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


# 构建或复用统计检测器的阶段产物。
def prepare_statistical_detector(config, adapter=None):
    source = public_source(config)
    interval = int(config["interval_ns"])
    seed = int(config["seed"])
    if interval <= 0 or 900_000_000_000 % interval:
        raise ValueError("statistics interval must divide the 900-second agent window")
    owned = adapter is None
    if owned:
        bounds = [date_bounds(d) for dates in source["dates"].values() for d in dates]
        adapter = DatasetAdapter(
            os.environ[config["dsn_env"]],
            source["partition"],
            bounds,
            source["relations"],
            source["snapshot_id"],
            source["dump_hash"],
        )
    if adapter.partition != source["partition"]:
        raise ValueError("source adapter partition mismatch")
    source["production_data"] = adapter.production
    store = (
        ResultStore(
            config["artifact_store"],
            config["result_run"],
            source["partition"],
        )
        if config.get("result_run")
        else ArtifactStore(config["artifact_store"])
    )
    identity = {
        "partition": source["partition"],
        "interval_ns": interval,
        "seed": seed,
        "schema_version": 1,
        "feature_view": config.get("feature_view", "statistical-v1"),
        "adapter_version": config.get("adapter_version", "v1"),
        "profile_code": file_hash(Path(__file__).parent / "inference.py"),
        "pipeline_code": file_hash(__file__),
        "score_store_code": file_hash(Path(__file__).parent / "../storage.py"),
    }

    # 记录统计产物准备的阶段进度。
    def progress(value):
        atomic_json(
            Path(config["output"]) / "progress.json",
            {**value, "partition": source["partition"], "complete": False},
        )

    # 按依赖身份封装单阶段产物构建。
    def stage(kind, parameters, dependencies, builder):
        return store.materialize(
            kind, {**identity, **parameters}, dependencies, builder
        )

    try:
        source_key, _ = stage(
            "statistics_source",
            source,
            {},
            lambda p: atomic_json(p / "source.json", source),
        )

        # 仅从正常训练窗口拟合统计参考。
        def fit(path):
            profile = StatisticalProfile(source["partition"], interval)
            profile.fit_windows(
                iter_windows(adapter, source["dates"]["train"], interval),
                path / "fit-window-summaries.jsonl",
                progress=progress,
            )
            atomic_json(
                path / "normal_profiles.json",
                reference_profile(
                    profile.profile, source, seed, profile.feature_distributions
                ),
            )

        profile_key, profile_path = stage(
            "normal_statistics", {"fit_split": "train"}, {"source": source_key}, fit
        )
        normal = validate_reference(
            json.loads((profile_path / "normal_profiles.json").read_text()),
            source["partition"],
        )
        scorer = StatisticalProfile(source["partition"], interval)
        scorer.profile = normal["profile"]

        # 使用验证窗口校准异常阈值。
        def calibrate(path):
            seen = set()
            scores = []
            for start, _, rows in iter_windows(
                adapter, source["dates"]["validation"], interval
            ):
                scores.extend(row["score"] for row in scorer.score(rows, seen=seen))
                progress(
                    {
                        "phase": "benign_calibration",
                        "window_start_ns": start,
                        "scores": len(scores),
                    }
                )
            scores.sort()
            if not scores:
                raise ValueError("empty benign validation split")
            atomic_json(
                path / "calibration.json",
                {
                    "scores": scores,
                    "threshold": (
                        scores[-1]
                        if config.get("calibration", {}).get("method", "max_val_loss")
                        == "max_val_loss"
                        else scores[
                            max(
                                0,
                                __import__("math").ceil(
                                    config["calibration"]["quantile"] * len(scores)
                                )
                                - 1,
                            )
                        ]
                    ),
                    "sample_size": len(scores),
                    "split": "validation",
                    "profile_hash": normal["profile_hash"],
                },
            )

        calibration_key, calibration_path = stage(
            "statistics_calibration",
            {"split": "validation", "calibration": config.get("calibration", {})},
            {"source": source_key, "profile": profile_key},
            calibrate,
        )
        calibration = json.loads((calibration_path / "calibration.json").read_text())

        # 发布混合事件流评分及在线资源。
        def score(path):
            seen = set()

            # 逐窗口产生统计评分行。
            def rows():
                for start, end, edges in iter_windows(
                    adapter, source["dates"]["test"], interval
                ):
                    required = [e.edge_id for e in edges]
                    for row in scorer.score(edges, seen=seen):
                        row.update(
                            available_ns=end,
                            window_start_ns=start,
                            required_edge_ids=required,
                            percentile=bisect_right(calibration["scores"], row["score"])
                            / len(calibration["scores"]),
                        )
                        yield row
                    progress({"phase": "mixed_scoring", "window_start_ns": start})

            shards = write_score_shards(
                path / "scores",
                rows(),
                max_rows=config.get("scoring", {}).get("max_rows", 10000),
                shard_by=config.get("scoring", {}).get("shard_by", "rows"),
            )
            atomic_json(
                path / "score_stream.json",
                {
                    **shards,
                    "score_root": "scores",
                    "partition": source["partition"],
                    "template_id": "statistical_profile",
                    "threshold": calibration["threshold"],
                    "seed": seed,
                    "fit_split": "train",
                    "calibration_split": "validation",
                    "profile_hash": normal["profile_hash"],
                    "weights_hash": normal["profile_hash"],
                    "calibration_hash": file_hash(
                        calibration_path / "calibration.json"
                    ),
                    "production_data": adapter.production,
                    "source": source,
                },
            )

        score_key, score_path = stage(
            "statistics_scores",
            {"split": "test", "scoring": config.get("scoring", {})},
            {
                "source": source_key,
                "profile": profile_key,
                "calibration": calibration_key,
            },
            score,
        )
        artifact = json.loads((score_path / "score_stream.json").read_text())
        artifact["score_root"] = str(score_path / "scores")
        artifact["runtime_backend"] = {
            "kind": "statistical",
            "profile": normal["profile"],
            "sorted_benign_scores": calibration["scores"],
            "threshold": calibration["threshold"],
            "update_order": "score_before_update",
        }
        artifact["dependency_hashes"] = {
            "source": source_key,
            "profile": profile_key,
            "calibration": calibration_key,
            "score_stream": score_key,
        }
        output = Path(config["output"])
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / "normal_profiles.json", normal)
        atomic_json(output / "statistical_score_stream.json", artifact)
        atomic_json(output / "calibration.json", calibration)
        atomic_json(
            output / "progress.json",
            {"phase": "complete", "complete": True, "partition": source["partition"]},
        )
        return {
            "normal_profiles": str(output / "normal_profiles.json"),
            "score_stream": str(output / "statistical_score_stream.json"),
            "profile_hash": normal["profile_hash"],
            "dependency_hashes": artifact["dependency_hashes"],
        }
    finally:
        if owned:
            adapter.close()


# 调用内置上游组件完成核心模型离线特征、训练、校准与评分。


# 封装固定核心模型准备步骤及数据资源。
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
        import preprocessing.features as features
        import preprocessing.graphs as graphs

        for stage in (
            graphs.main,
            features.transform_graphs,
            features.fit_features,
            features.infer_features,
            features.batch_graphs,
        ):
            stage(self.cfg)
        self.data = features.get_preprocessed_graphs(self.cfg)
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
        from detectors.models import build_model, optimizer_factory
        from preprocessing.features import get_device, set_seed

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
        from preprocessing.features import get_device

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
                        __import__("math").ceil(
                            self.calibration_config["quantile"] * len(scores)
                        )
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
        from detectors.service import core_score_rows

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


# 将离线图批次中的模型输入映射回原始事件。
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


# 封装候选检测器的离线特征校验、拟合与评分流程。


# 固定候选算法的上游版本与运行参数来源。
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


# 校验候选特征的身份、维度与源 UUID 关联。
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


# 提供候选检测器共享的校准和评分输出接口。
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
        self.implementation_hash = file_hash(Path(__file__).with_name("models.py"))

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


# 适配 OCR-APT 局部子图检测模型。
class OCRAPTTrainer(ReconstructionTrainer):
    def __init__(self, root, partition, profile, seed, **freeze):
        super().__init__(
            root, "ocrapt_local_subgraph", partition, profile, seed, **freeze
        )
        from detectors.models import OCRAPTModel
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

    def score(self, features, manifest):
        from detectors.inference import reconstruction_scores

        return reconstruction_scores(self.template, self.model, features)


# 适配 NODLINK 进程重构检测模型。
class NODLINKTrainer(ReconstructionTrainer):
    """PIDSMaker 的图级前向与均值 MSE，保留批准的正常验证早停。"""

    def __init__(self, root, partition, profile, seed, **freeze):
        super().__init__(
            root, "nodlink_process_reconstruction", partition, profile, seed, **freeze
        )
        import torch
        from detectors.models import NODLINKModel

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

    def score(self, features, manifest):
        from detectors.inference import reconstruction_scores

        return reconstruction_scores(self.template, self.model, features)


# 执行候选检测器的完整离线准备流程。
def prepare(config):
    cached_prepare = prepare_reconstruction_detector

    return cached_prepare(config)


# 按内容依赖缓存核心检测器的特征、模型、运行资源与评分。


# 构建或复用核心检测器产物依赖图。
def prepare_temporal_detector(adapter, store_root, source_manifest):
    import torch
    from detectors.models import build_model
    from preprocessing.features import get_device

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
        or source_manifest["upstream_commit"]
        != __import__("preprocessing.datasets", fromlist=["source_PIN"]).source_PIN
    ):
        raise ValueError("complete source manifest required")

    stage = store.materialize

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
        "adapter_version": adapter.adapter_version,
        "seed": adapter.seed,
        "bundled_source": adapter.source_identity,
        "adapter_code": file_hash(Path(__file__).parent / "training.py"),
        "pipeline_code": file_hash(__file__),
        "public_dataset_hash": digest(dict(adapter.cfg.dataset)),
    }

    # 构建并发布核心模型所需的图特征。
    def features(path):
        from config import build_config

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
    from config import bind_work_paths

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
        "selection": adapter.early_stopping or "last",
        "fit_config": adapter.fit_config,
    }

    # 拟合模型并保存权重、训练记录与诊断产物。
    def model(path):
        adapter.fit()
        torch.save(adapter.model.state_dict(), path / "weights.pt")

        for directory in ("metadata", "metrics", "figures"):
            shutil.copytree(adapter.work / directory, path / directory)
        shutil.copy2(adapter.work / "fit.json", path / "fit.json")
        if adapter.early_stopping:
            shutil.copy2(
                adapter.work / "early-stopping.json", path / "early-stopping.json"
            )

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
        {**adapter.calibration_config, "partition": adapter.partition},
        {"model": model_key, "features": feature_key},
        lambda path: atomic_json(path / "calibration.json", adapter.calibrate()),
    )
    adapter.calibration = json.loads(
        (calibration_path / "calibration.json").read_text()
    )

    # 整理在线推理所需的冻结资源。
    def runtime_resources(path):
        from preprocessing.graphs import (
            load_data_set,
            custom_temporal_data_loader,
        )

        # The official neighbor loader traverses train then validation then test.
        # Freeze only normal-prefix raw features, never mixed-stream neighbors.
        history = []
        if "tgn" in adapter.cfg.training.encoder.used_methods:
            size = (
                adapter.cfg.batching.intra_graph_batching.edges.intra_graph_batch_size
            )
            for split in ("train", "val"):
                for graphs in load_data_set(adapter.cfg, split):
                    for graph in graphs:
                        history.extend(custom_temporal_data_loader(graph, size))
        torch.save(history, path / "normal-history.pt")
        # Frozen configuration contains no database credentials or mixed-stream scores.
        atomic_json(
            path / "configuration.json",
            {k: v for k, v in adapter.cfg.items() if k != "database"},
        )

    runtime_key, runtime_path = stage(
        "frozen_inference_resources",
        {"version": 2},
        {"features": feature_key, "weights": model_key, "calibration": calibration_key},
        runtime_resources,
    )

    # 生成评分分片与源事件关联清单。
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
            "score_store_version": 3,
            "scoring": adapter.scoring_config,
        },
        {"model": model_key, "calibration": calibration_key, "features": feature_key},
        scores,
    )
    artifact = json.loads((score_path / "score_stream.json").read_text())
    word2vec = feature_path / "prepared/featurization/models/word2vec.model"
    resources = {
        "configuration": runtime_path / "configuration.json",
        "normal_history": runtime_path / "normal-history.pt",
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


# 编排候选检测器的来源、特征、训练、校准与评分缓存。


# 按依赖身份复用或构建候选检测器产物。
def validate_source_view_order(views, graph_mode):
    """原生闭图可在同一时间戳处分割事件；固定时间窗仍须互斥。"""
    for left, right in zip(views, views[1:]):
        overlap = left["end_ns"] - right["start_ns"]
        if overlap <= 0:
            continue
        # end=max(event_ns)+1；恰好1ns仅代表两图边界时间戳相同。
        if (
            graph_mode != "pidsmaker"
            or overlap != 1
            or not left.get("input_edge_ids")
            or not right.get("input_edge_ids")
            or set(left["input_edge_ids"]) & set(right["input_edge_ids"])
        ):
            raise ValueError("source FeatureView windows overlap")


def prepare_reconstruction_detector(config):
    import torch

    index = json.loads(Path(config["source_index"]).read_text())
    partition, template = index["partition"], config["template"]
    freeze = {}
    if partition in TEST:
        from storage import require_test_inputs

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
            validate_view(view)
            views[role].append(view)
        if not views[role]:
            raise ValueError("candidate requires all three nonempty source splits")
        views[role].sort(key=lambda view: (view["start_ns"], view["end_ns"]))
        validate_source_view_order(views[role], index.get("graph_mode", "fixed"))
    vocabularies = {
        tuple(view["relation_vocabulary"])
        for values in views.values()
        for view in values
    }
    if len(vocabularies) != 1:
        raise ValueError("relation vocabulary must be frozen across source splits")
    profile = dict(config["profile"])
    if (
        template == "nodlink_process_reconstruction"
        and index.get("graph_mode") != "pidsmaker"
    ):
        raise ValueError(
            "NODLINK requires PIDSMaker graph preprocessing; rebuild source views"
        )

    early_stopping = early_stopping_config(profile.pop("early_stopping", None))
    # 按候选算法选择关系度数或进程文本特征。
    if template == "ocrapt_local_subgraph":
        from torch_geometric.data import Batch

        vocabulary = next(iter(vocabularies))
        if profile.get("num_relations", len(vocabulary)) != len(vocabulary):
            raise ValueError(
                "OCRAPTModel relation count differs from frozen source vocabulary"
            )
        profile["num_relations"] = len(vocabulary)
        adapter = OCRAPTTrainer(
            config["implementation_root"], partition, profile, config["seed"], **freeze
        )
        combine = Batch.from_data_list
    elif template == "nodlink_process_reconstruction":
        from torch_geometric.data import Batch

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
    version = {
        "template": template,
        "partition": partition,
        "upstream_commit": models_PINS[template][0],
        "adapter_code": file_hash(Path(__file__)),
        "feature_code": file_hash(
            Path(__file__).parent.parent / "preprocessing/features.py"
        ),
        "pipeline_code": file_hash(__file__),
        "seed": config["seed"],
        "feature_view": config.get("feature_view"),
        "adapter_version": config.get("adapter_version"),
        "source_identity": config.get("source_identity"),
    }

    # 封装单个阶段的缓存键和产物构建。
    def stage(kind, parameters, dependencies, builder):
        return store.materialize(kind, {**version, **parameters}, dependencies, builder)

    sources = {}
    for role in views:
        refs = [digest(view) for view in views[role]]
        sources[role], _ = stage(
            "feature_source_views",
            {"split": role, "view_hashes": refs},
            {},
            lambda path, refs=refs: atomic_json(path / "source.json", refs),
        )
    text_key, reference = None, None
    if template == "nodlink_process_reconstruction":
        from gensim.models import FastText

        text_key, text_path = stage(
            "candidate_text_reference",
            {
                "embedding_epochs": config["embedding_epochs"],
                "workers": config.get("embedding_workers", 1),
            },
            {"source": sources["train"]},
            lambda path: fit_nodlink_text(
                adapter.root,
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
    features = {}
    for role in views:
        dependencies = {"source": sources[role]}
        if text_key:
            dependencies["normal_text"] = text_key

        # 构建并保存训练、验证和评分所需的候选特征。
        def build_features(path, role=role):
            rows = [
                (
                    ocr_features(adapter.root, view)
                    if reference is None
                    else nodlink_features(adapter, view, reference, path / "documents")
                )
                for view in views[role]
            ]
            torch.save(rows, path / "features.pt")

        features[role] = stage(
            "feature_views", {"split": role}, dependencies, build_features
        )

    # 读取已经发布的候选特征数据。
    def read_features(role):
        # ArtifactStore checksums were verified; these are trusted local tensors,
        # not externally supplied pickle files. PyG Data needs weights_only=False.
        return load_tensor_artifact(
            features[role][1] / "features.pt", map_location="cpu", weights_only=False
        )

    # 组合特征视图以供候选适配器使用。
    def combined(role):
        pairs = read_features(role)
        manifests = [manifest for _, manifest in pairs]
        metadata = {
            **manifests[0],
            "node_uuids": [node for m in manifests for node in m["node_uuids"]],
            "feature_view_hash": digest([m["feature_view_hash"] for m in manifests]),
        }
        return combine([data for data, _ in pairs]), metadata

    # 在正常训练特征上拟合候选检测器。
    def fit(path):
        data, metadata = combined("train")
        from runtime_metrics import record_run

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
                if early_stopping
                else {}
            ),
        )
        if template == "ocrapt_local_subgraph":
            model = adapter.model.model
            weights = {
                "state_dict": model.state_dict(),
                "center": model.c,
                "radius": model.r,
                "num_nodes": data.x.shape[0],
                "in_dim": data.x.shape[1],
            }
        else:
            weights = {"state_dict": adapter.model.state_dict()}
        torch.save(weights, path / "weights.pt")
        atomic_json(
            path / "fit.json",
            {
                "split": "train",
                "profile": profile,
                "selection": early_stopping or "last",
            },
        )

    weights_key, weights_path = stage(
        "candidate_weights",
        {"profile": profile, "selection": early_stopping or "last"},
        {
            "features": features["train"][0],
            **(
                {"validation_features": features["validation"][0]}
                if early_stopping
                else {}
            ),
        },
        fit,
    )
    weights = load_tensor_artifact(
        weights_path / "weights.pt", map_location="cpu", weights_only=False
    )
    if template == "ocrapt_local_subgraph":
        detector = adapter.model
        detector.num_nodes, detector.in_dim = weights["num_nodes"], weights["in_dim"]
        detector.batch_size = detector.batch_size or detector.num_nodes
        detector.model = detector.init_model(**detector.kwargs)
        detector.model.load_state_dict(weights["state_dict"])
        for field, saved in [("c", weights["center"]), ("r", weights["radius"])]:
            setattr(
                detector.model,
                field,
                saved.to(detector.device) if torch.is_tensor(saved) else saved,
            )
    else:
        adapter.model.load_state_dict(weights["state_dict"])

    # 使用验证特征冻结候选检测器阈值。
    def calibrate(path):
        data, metadata = combined("validation")
        result = adapter.calibrate(data, metadata)
        calibration_cfg = config.get("calibration")
        if calibration_cfg and calibration_cfg["method"] != "original":
            scores = sorted(adapter.benign_scores)
            q = (
                1.0
                if calibration_cfg["method"] == "max_val_loss"
                else calibration_cfg["quantile"]
            )
            adapter.threshold = scores[
                max(0, __import__("math").ceil(q * len(scores)) - 1)
            ]
            result["threshold"] = adapter.threshold
            result["calibration_config"] = calibration_cfg
            result["quantile_convention"] = "nearest_rank"
        else:
            result["calibration_config"] = calibration_cfg
            result["quantile_convention"] = "linear"
            result["quantile"] = 0.8 if reference else 1 - adapter.model.contamination
        atomic_json(
            path / "calibration.json",
            {**result, "sorted_benign_scores": adapter.benign_scores},
        )

    calibration_key, calibration_path = stage(
        "candidate_calibration",
        {
            "quantile": 0.8 if reference else 1 - adapter.model.contamination,
            "configured": config.get("calibration"),
        },
        {"weights": weights_key, "features": features["validation"][0]},
        calibrate,
    )
    calibration = json.loads((calibration_path / "calibration.json").read_text())
    adapter.threshold, adapter.benign_scores = (
        calibration["threshold"],
        calibration["sorted_benign_scores"],
    )

    # 发布候选检测器评分及其运行资源。
    def score(path):
        # 逐批产生携带源节点关联的评分行。
        def rows():
            for data, metadata in read_features("test"):
                yield from adapter.score_stream(data, metadata)["rows"]

        shards = write_score_shards(
            path / "scores",
            rows(),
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
                "seed": config["seed"],
                "profile": profile,
                "weights_hash": file_hash(weights_path / "weights.pt"),
                "calibration_hash": file_hash(calibration_path / "calibration.json"),
                "fit_split": "train",
                "calibration_split": "validation",
                "upstream_commit": models_PINS[template][0],
            },
        )

    score_key, score_path = stage(
        "candidate_score_stream",
        {"score_store_version": 2, "scoring": config.get("scoring", {})},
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
    artifact["dependency_hashes"] = {
        "weights": weights_key,
        "calibration": calibration_key,
        "score_stream": score_key,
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
        "version": 1,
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
        "implementation": (
            "pidsmaker_fasttext_v1" if text_key else "ocr_relation_degree_v1"
        ),
        "resources": resources,
        "update_order": "score_before_update",
    }
    output = Path(config["output"]).resolve()
    atomic_json(output / "deployed_score_stream.json", artifact)
    return artifact
