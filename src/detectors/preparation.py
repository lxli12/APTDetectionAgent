"""检测器任务、依赖身份和产物准备编排。"""

from __future__ import annotations

from bisect import bisect_right
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace
import fcntl
import importlib
import importlib.util
import json
import math
import os
import platform
import resource
import shutil
import sys
import tempfile
import time

import yaml

from artifacts import ArtifactStore, ResultStore, update_run
from config import load_config, resource_root
from detectors.artifacts import (
    detector_result_root,
    load_deployment,
    verify_score_artifact,
    write_score_shards,
)
from detectors.inference import (
    StatisticalProfile,
    reference_profile,
    validate_reference,
)
from detectors.training import (
    _TRAIN_LOCK,
    organize_training_output,
    DetectorTrainer,
    SourceLineageResolver,
    early_stopping_config,
    models_PINS,
    OCRAPTTrainer,
    NODLINKTrainer,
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
from preprocessing.features.ocr_apt import ocr_features
from preprocessing.features.text import fit_nodlink_text, nodlink_features
from preprocessing.features.views import validate_view
from storage import atomic_json, digest, file_hash, load_tensor_artifact


def runtime_versions():
    result = {"python": platform.python_version()}
    for name in ("torch", "torch-geometric", "numpy", "scipy", "pydantic"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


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


class ReconstructionPreparation:
    # 计算候选来源对缓存身份的贡献。
    @staticmethod
    def input_identity(spec, partition, source):
        from preprocessing.features.views import input_identity

        params = _parameters(spec, partition, source)
        identity = input_identity(params, partition, source)
        from storage import file_hash

        package = Path(__file__).resolve().parent.parent
        identity["detector_implementation"] = {
            name: file_hash(package / name)
            for name in (
                "detectors/models/temporal.py",
                "detectors/models/ocr_apt.py",
                "detectors/models/nodlink.py",
                "detectors/models/__init__.py",
                "detectors/preparation.py",
                "preprocessing/features/views.py",
                "preprocessing/features/ocr_apt.py",
                "preprocessing/features/text.py",
                "preprocessing/runtime.py",
                "detectors/training.py",
                "preprocessing/features/pipeline.py",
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
        from preprocessing.features.views import prepare_source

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
                                math.ceil(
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


def prepare(config):
    cached_prepare = prepare_reconstruction_detector

    return cached_prepare(config)


def prepare_temporal_detector(adapter, store_root, source_manifest):
    import torch
    from detectors.models.temporal import build_model
    from preprocessing.runtime import get_device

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
        {**adapter.calibration_config, "partition": adapter.partition},
        {"model": model_key, "features": feature_key},
        lambda path: atomic_json(path / "calibration.json", adapter.calibrate()),
    )
    adapter.calibration = json.loads(
        (calibration_path / "calibration.json").read_text()
    )

    # 整理在线推理所需的冻结资源。
    def runtime_resources(path):
        from preprocessing.graph_data import load_data_set, custom_temporal_data_loader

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

        if isinstance(store, ResultStore):
            organize_training_output(path, store.run)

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
            adapter.threshold = scores[max(0, math.ceil(q * len(scores)) - 1)]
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
