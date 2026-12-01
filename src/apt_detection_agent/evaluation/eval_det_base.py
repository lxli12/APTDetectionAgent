"""装载冻结检测器，复用环境的十五分钟窗口推理并独立评估检测效果和开销。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

from apt_detection_agent.detectors.artifacts import load_deployment, write_score_shards
from apt_detection_agent.detectors.configuration import CALIBRATION_SPLITS, load_config
from apt_detection_agent.detectors.service import FrozenDetectorRegistry, load_backends
from apt_detection_agent.environment.apt_env import TimeGatedReplayEngine
from apt_detection_agent.environment.windows import SourceCalendar, ToolExecution
from apt_detection_agent.evaluation.labels import load_ground_truth
from apt_detection_agent.evaluation.metrics import distribution, summarize_ranked_scores, write_effectiveness, EFFECTIVENESS_DETAILS
from apt_detection_agent.preprocessing.dataset import DatasetAdapter
from apt_detection_agent.preprocessing.events import source_relations
from apt_detection_agent.utils.configuration import WINDOW_NS, project_paths, resource_root
from apt_detection_agent.utils.runtime import Progress, measure_resources, configure_cuda_devices
from apt_detection_agent.utils.storage import atomic_json


def main(argv=None):
    """按必填数据集、方法和 GPU 执行独立测试，不调用训练或语言模型。"""
    parser = argparse.ArgumentParser(description="Test frozen detectors on 15-minute environment windows")
    parser.add_argument("--config", type=Path, default=resource_root() / "configs/detectors.yaml")
    parser.add_argument("--datasets_name", nargs="+", required=True)
    parser.add_argument("--exp_name", required=True)
    parser.add_argument("--detector_name", choices=list(CALIBRATION_SPLITS), required=True)
    parser.add_argument("--gpu", type=int, required=True, help="服务器物理 GPU 编号，检测器进程内部自动映射")
    args = parser.parse_args(argv)
    if args.gpu < 0:
        parser.error("--gpu must be a nonnegative physical GPU index")
    configure_cuda_devices((), restart=True)
    config = load_config(args.config, args.exp_name)
    if not set(args.datasets_name) <= config.partitions.keys():
        parser.error("unknown dataset")
    for dataset in dict.fromkeys(args.datasets_name):
        print(json.dumps(evaluate_dataset(config, dataset, args.detector_name, args.gpu), ensure_ascii=False), flush=True)


def evaluate_dataset(config, dataset, detector_name, gpu):
    """先完成无标签推理并保存唯一评分流，再加载标签生成逐方法评估。"""
    selected = {
        spec.template_id: spec
        for spec in config.detectors
        if spec.enabled and spec.template_id == detector_name and dataset in spec.supported_partitions
    }
    if not selected:
        raise ValueError("no enabled detector for selected dataset")
    paths = {name: config.paths(dataset, name) for name in selected}
    artifacts = {name: load_deployment(path.artifacts / "deployment.json")[0] for name, path in paths.items()}
    for artifact in artifacts.values():
        artifact["runtime_backend"]["device"] = f"cuda:{gpu}"
    outputs = {name: path.results for name, path in paths.items()}
    predictions = {name: path.predictions for name, path in paths.items()}
    calendar = SourceCalendar.for_partition(dataset)
    expected_windows = sum((end - start) // WINDOW_NS for start, end in calendar.intervals)
    if evaluation_complete(paths[detector_name], dataset, detector_name, gpu, expected_windows):
        return {
            "dataset": dataset,
            "detector": detector_name,
            "status": "complete",
            "reports": {detector_name: str(outputs[detector_name] / "metrics.json")},
            "resources": str(outputs[detector_name] / "resources.json"),
        }
    reset_evaluation_output(paths[detector_name])
    task = SimpleNamespace(
        partition=dataset, start_ns=calendar.intervals[0][0], end_ns=calendar.intervals[-1][1], tool_execution=ToolExecution()
    )
    adapter = DatasetAdapter(dataset, list(calendar.intervals), source_relations(dataset), config.partitions[dataset].snapshot_id)
    backends = {}
    try:
        with measure_resources() as loading:
            backends = load_backends({name: artifact["runtime_backend"] for name, artifact in artifacts.items()}, adapter)
            manager = FrozenDetectorRegistry(
                dataset,
                artifacts,
                {name: spec.public_metadata() for name, spec in selected.items()},
                profile="cold_integrated",
                backends=backends,
                measurement_mode=True,
                concurrency_profile={"workers": 1, "order": list(selected)},
            )
        replay = TimeGatedReplayEngine(adapter, task)
        streams, timing, pipeline = infer_windows(replay, manager, artifacts, outputs, predictions)
        loading_by_method = {name: backend.loading for name, backend in backends.items()}
        universe = replay.nodes
    finally:
        for backend in backends.values():
            backend.close()
        adapter.close()
    # 测试标签只在冻结推理全部结束后读取，不参与模型、阈值或状态选择。
    metadata = project_paths(config.data_root)["data"]["metadata"]
    attacks, starts = load_ground_truth(metadata, dataset)
    reports = {}
    for name, stream in streams.items():
        began = time.perf_counter()
        result = summarize_ranked_scores([stream], universe, attacks, attack_starts=starts)
        result["detection_delay_seconds"] = {
            campaign: ((hit["window_end_ns"] - starts[campaign]) / 1e9 if hit is not None else None)
            for campaign, hit in result["first_hit"].items()
        }
        result["campaign_recall"] = len(result["campaign_hits"]) / len(attacks) if attacks else None
        resources_path = outputs[name] / "resources.json"
        try:
            preparation = json.loads(resources_path.read_text()) if resources_path.is_file() else {}
        except (json.JSONDecodeError, UnicodeDecodeError):
            preparation = {}
        if not isinstance(preparation, dict):
            preparation = {}
        atomic_json(
            resources_path,
            {
                **preparation,
                "loading": loading_by_method[name],
                "inference": timing[name],
                "evaluation_process": {
                    "device": f"cuda:{gpu}",
                    "loading": loading,
                    "inference": pipeline,
                    "scope": "single detector coordinator and child; CPU time and GPU counters belong to coordinator only",
                },
            },
        )
        result["metadata"] = {
            "dataset": dataset,
            "method": name,
            "window_seconds": WINDOW_NS / 1e9,
            "threshold_source": artifacts[name]["calibration_split"],
            "delay_definition": "first anomalous window publication at or after attack start; undetected is null",
            "evaluation_seconds": time.perf_counter() - began,
        }
        write_effectiveness(outputs[name], result)
        reports[name] = str(outputs[name] / "metrics.json")
    return {"dataset": dataset, "detector": detector_name, "reports": reports, "resources": str(outputs[detector_name] / "resources.json")}


def evaluation_complete(paths, dataset, detector_name, gpu, expected_windows):
    """启动时一次核对最终报告与实际窗口总数，不把部分评分目录当作完成。"""
    required = [
        paths.results / "metrics.json",
        paths.results / "windows.json",
        paths.results / "resources.json",
        paths.predictions / "scores.json",
        *(paths.results / filename for filename in EFFECTIVENESS_DETAILS.values()),
    ]
    if not all(path.is_file() for path in required):
        return False
    try:
        metrics = json.loads((paths.results / "metrics.json").read_text())
        windows = json.loads((paths.results / "windows.json").read_text())
        resources = json.loads((paths.results / "resources.json").read_text())
        scores = json.loads((paths.predictions / "scores.json").read_text())
        return (
            metrics["metadata"]["dataset"] == dataset
            and metrics["metadata"]["method"] == detector_name
            and scores["partition"] == dataset
            and scores["template_id"] == detector_name
            and len(windows) == expected_windows
            and resources["inference"]["window_count"] == expected_windows
            and resources["evaluation_process"]["inference"]["window_count"] == expected_windows
            and resources["evaluation_process"]["device"] == f"cuda:{gpu}"
        )
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError):
        return False


def reset_evaluation_output(paths):
    """仅覆盖本方法评分及评估报告，保留训练模型、配置和训练资源记录。"""
    if paths.predictions.is_dir():
        shutil.rmtree(paths.predictions)
    for filename in ("metrics.json", "windows.json", *EFFECTIVENESS_DETAILS.values()):
        (paths.results / filename).unlink(missing_ok=True)


def infer_windows(replay, manager, artifacts, outputs, predictions):
    """完整读取每个窗口，按环境并行发布结果并流式保存评分及计时。"""
    shards = {name: [] for name in artifacts}
    observations = {name: [] for name in artifacts}
    parallel_windows = []
    with measure_resources() as total, Progress(
        total=len(replay.windows), desc=f"{next(iter(artifacts)).upper()} test windows", unit="window"
    ) as progress:
        while (window := replay.advance()) is not None:
            telemetry = manager.advance_window(window["window_start"], window["window_end"], replay.batch)
            parallel_windows.append(telemetry["all_detectors_ms"] / 1000)
            required = [edge.edge_id for edge in replay.batch]
            for info in telemetry["detectors"]:
                name = info["detector_id"]
                observations[name].append({**info, "window_end_ns": window["window_end"]})
                target = predictions[name] / "windows" / f"{replay.sequence:06d}"
                rows = ({**row, "required_edge_ids": required} for row in manager.rows[name])
                chunk = write_score_shards(target, rows)
                for shard in chunk["shards"]:
                    shard["path"] = str(Path(target.name) / shard["path"])
                    shard["input_refs"] = {
                        key: {**ref, "path": str(Path(target.name) / ref["path"])} for key, ref in shard["input_refs"].items()
                    }
                    shards[name].append(shard)
            progress.update(1)
    streams, reports = {}, {}
    for name, artifact in artifacts.items():
        streams[name] = {
            **{key: artifact[key] for key in ("partition", "template_id", "threshold", "fit_split", "calibration_split")},
            "score_root": str(predictions[name] / "windows"),
            "shards": shards[name],
        }
        atomic_json(predictions[name] / "scores.json", streams[name])
        values = observations[name]
        reports[name] = {
            "resource_scope": sorted({row.get("resource_scope", "unspecified") for row in values}),
            "inference_scope": "complete detector window: visible-node lookup, feature transformation, frozen scoring, state update and IPC; excludes result persistence",
            "memory_scope": "per-window worker RSS sampled every 50 ms; CUDA allocator peaks reset per window; includes resident model",
            "inference_seconds": sum(row["total_ms"] for row in values) / 1000,
            "worker_seconds": sum(row["wall_seconds"] for row in values),
            "cpu_seconds": sum(row["cpu_seconds"] for row in values),
            "window_inference_seconds": distribution([row["total_ms"] / 1000 for row in values]),
            "windows_over_15min": sum(row["total_ms"] > WINDOW_NS / 1e6 for row in values),
            "window_count": len(values),
            **{
                key: max((row[key] for row in values if row.get(key) is not None), default=None)
                for key in ("peak_cpu_percent", "peak_cpu_rss_bytes", "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes")
            },
        }
        atomic_json(outputs[name] / "windows.json", values)
    return (
        streams,
        reports,
        {
            **total,
            "window_parallel_seconds": distribution(parallel_windows),
            "windows_over_15min": sum(value > WINDOW_NS / 1e9 for value in parallel_windows),
            "window_count": len(parallel_windows),
        },
    )


if __name__ == "__main__":
    main()
