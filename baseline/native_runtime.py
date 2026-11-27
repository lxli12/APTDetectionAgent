"""原生子进程的复现设置、模型冻结和无标签结果导出。"""

from apt_detection_agent.utils.configuration import SEED
from dataclasses import dataclass
from collections import defaultdict, deque
import csv
import importlib
import importlib.util
import json
import math
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
import random
import re
import sys

import numpy as np
import pandas as pd
import torch

from baseline.common import readonly_store
from apt_detection_agent.detectors.artifacts import write_score_shards
from apt_detection_agent.preprocessing.graph_data import get_rel2id
from apt_detection_agent.preprocessing.runtime import offline_nltk
from apt_detection_agent.utils.runtime import log_tqdm
from apt_detection_agent.utils.storage import atomic_json, file_hash


@dataclass
class NativeRun:
    system: str
    dataset: str
    store: Path
    output: Path
    source: Path
    config: dict
    device: str
    cpu_threads: int
    stage: str
    pipeline: str = "baseline"


def seed_runtime(threads):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(threads)


def native_bare_config(path):
    """先由调用者载入项目输入模块，再建立原始代码的独立 config 名称空间。"""
    spec = importlib.util.spec_from_file_location("config", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["config"] = module
    spec.loader.exec_module(module)
    return module


def trusted_native_load(output):
    """PyTorch 2.6+ 的完整对象读取只用于本次输出内的已生成图和模型。"""
    original = torch.load
    output = Path(output).resolve()

    def load(path, *args, **kwargs):
        name = path if isinstance(path, (str, Path)) else path.name
        if Path(name).resolve().is_relative_to(output):
            kwargs.setdefault("weights_only", False)
        return original(path, *args, **kwargs)

    torch.load = load


def deny_ground_truth(*args, **kwargs):
    raise RuntimeError("Ground truth is unavailable in the native model process")


def freeze_checkpoint(output, directory, *, rule, epoch, additional=()):
    files = []
    for item in (directory, *additional):
        path = Path(item)
        selected = (
            [path]
            if path.is_file()
            else sorted(p for p in path.rglob("*") if p.is_file())
        )
        if not selected:
            raise ValueError(f"No fitted artifacts to freeze: {path}")
        files.extend(selected)
    if not files:
        raise ValueError("Native training produced no selected checkpoint")
    record = {
        "selection_rule": rule,
        "selected_epoch": epoch,
        "test_metrics_used_for_selection": False,
        "files": [
            {"path": str(p.resolve()), "hash": file_hash(p), "bytes": p.stat().st_size}
            for p in files
        ],
    }
    atomic_json(Path(output) / "training/model-selection.json", record, indent=2)
    return record


def last_checkpoint(directory):
    candidates = []
    for path in Path(directory).iterdir():
        match = re.fullmatch(r"model_epoch_(\d+)", path.name)
        if match:
            candidates.append((int(match[1]), path))
    if not candidates:
        raise ValueError("Native training did not publish epoch checkpoints")
    return max(candidates, key=lambda item: item[0])


def check_frozen_checkpoint(output):
    record = json.loads((Path(output) / "training/model-selection.json").read_text())
    for ref in record["files"]:
        if file_hash(ref["path"]) != ref["hash"]:
            raise ValueError("Selected model changed after freezing")
    return record


def seeded_kmeans(module):
    original = module.KMeans

    def create(*args, **kwargs):
        kwargs["random_state"] = SEED
        return original(*args, **kwargs)

    module.KMeans = create


def _initialize_trace_worker(output):
    trusted_native_load(output)
    offline_nltk()


def _native_trace_worker(module_name, tasks, number):
    return importlib.import_module(module_name).worker_func(tasks, number)


def trace_without_labels(predictions, graphs, depimpact, parameters, workers, output):
    """调用原始追踪 worker；不执行依赖 GT 的报告和择优入口。"""
    tasks = []
    for number, ref in enumerate(graphs):
        graph = torch.load(ref["native_path"])
        scores = {
            str(node): float(predictions[int(node)]["score"])
            for node in graph
            if int(node) in predictions
        }
        for node in graph:
            if int(node) in predictions and predictions[int(node)]["y_hat"]:
                tasks.append(
                    (
                        number,
                        ref["native_path"],
                        int(node),
                        scores,
                        parameters.used_method,
                        parameters.score_method,
                    )
                )
    results = []
    if tasks:
        # 保留上游的任务划分和 worker 数学；spawn 初始化仅恢复本次产物的可信读取。
        # 不继承已初始化 CUDA 的父进程，亦不全局关闭 PyTorch 安全读取。
        workload = depimpact.split_list(tasks, workers)
        with multiprocessing.get_context("spawn").Pool(
            processes=workers,
            initializer=_initialize_trace_worker,
            initargs=(str(output),),
        ) as pool:
            batches = pool.starmap(
                _native_trace_worker,
                [(depimpact.__name__, batch, i) for i, batch in enumerate(workload)],
            )
        results = [row for batch in batches for row in batch]
    all_nodes, windows = set(), {}
    for window, graph_path, nodes, poi, seconds in results:
        all_nodes.update(map(int, nodes))
        row = windows.setdefault(
            str(window),
            {"native_graph": graph_path, "native_nodes": set(), "points": []},
        )
        row["native_nodes"].update(map(int, nodes))
        row["points"].append({"native_id": int(poi), "wall_seconds": float(seconds)})
    for row in windows.values():
        row["native_nodes"] = sorted(row["native_nodes"])
    atomic_json(
        Path(output) / "subgraphs/native-tracing.json",
        {
            "ground_truth_supplied": False,
            "windows": windows,
        },
        indent=2,
    )
    return all_nodes


def export_node_predictions(context, predictions, final_nodes, *, calibration):
    """映回真实 UUID；追踪新增但未直接评分的节点不编造分数。"""
    with readonly_store(context.store) as db:
        mapping = dict(db.execute("SELECT id,uuid FROM native_ids"))
        evaluation_nodes = {
            r[0] for r in db.execute("SELECT uuid FROM nodes WHERE (roles & 4)!=0")
        }
    scores = context.output / "scores"
    scores.mkdir(exist_ok=True)
    with (scores / "nodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "node_uuid",
                "native_id",
                "score",
                "predicted_before_triage",
                "predicted",
            ],
        )
        writer.writeheader()
        for node in log_tqdm(
            sorted(set(predictions) | set(final_nodes)),
            f"Writing {context.system.upper()} node scores",
            unit="node",
        ):
            uuid = mapping[int(node)]
            if uuid not in evaluation_nodes:
                continue
            value = predictions.get(node)
            score = float(value["score"]) if value is not None else None
            if score is not None and not math.isfinite(score):
                raise ValueError(f"Nonfinite native score for {uuid}")
            writer.writerow(
                {
                    "node_uuid": uuid,
                    "native_id": int(node),
                    "score": score,
                    "predicted_before_triage": bool(value and value["y_hat"]),
                    "predicted": node in final_nodes,
                }
            )
    atomic_json(context.output / "scores/calibration.json", calibration, indent=2)
    check_frozen_checkpoint(context.output)


def export_edge_score_stream(context, validation, testing, graph_manifest, threshold):
    """共享原生边评分出口：按真实输入窗口发布，节点方法只聚合本窗入射边。"""
    reference = np.sort(
        np.concatenate(
            [
                pd.read_csv(p, usecols=["loss"])["loss"].to_numpy()
                for p in sorted(Path(validation).glob("*.csv"))
            ]
        )
    )
    relations = get_rel2id(
        SimpleNamespace(dataset=SimpleNamespace(name=context.dataset))
    )
    metadata = json.loads(Path(graph_manifest).read_text())
    windows = {
        row["start_ns"]: row for row in metadata["graphs"] if row["split"] == "test"
    }
    with readonly_store(context.store) as db:
        names = dict(db.execute("SELECT id,uuid FROM native_ids"))

    def rows():
        current, matches, required, maxima = None, None, None, {}
        observed_min = observed_max = None

        def record(nodes, edge, time, score):
            return {
                "node_uuids": nodes,
                "edge_ids": [edge],
                "required_edge_ids": required,
                "event_ns": time,
                "score_event_time": time,
                "event_time_min": observed_min,
                "event_time_max": observed_max,
                "available_ns": windows[current]["end_ns"],
                "score": score,
                "percentile": int(np.searchsorted(reference, score, side="right"))
                / len(reference),
                "is_anomalous": score > threshold,
            }

        def node_rows():
            if context.system == "orthrus":
                for node, (score, edge, time) in sorted(maxima.items()):
                    yield record([names[node]], edge, time, score)

        for path in log_tqdm(
            sorted(Path(testing).glob("*.csv")),
            f"Linking {context.system.upper()} scores to events",
            unit="batch",
        ):
            for frame in pd.read_csv(path, chunksize=100000):
                for row in frame.itertuples(index=False):
                    time = int(row.time)
                    window = time // 900_000_000_000 * 900_000_000_000
                    if window != current:
                        yield from node_rows()
                        current, maxima = window, {}
                        graph = torch.load(
                            windows[current]["native_path"], weights_only=False
                        )
                        matches = defaultdict(deque)
                        for src, dst, value in graph.edges(data=True):
                            key = (
                                int(src),
                                int(dst),
                                int(value["time"]),
                                value["label"],
                            )
                            matches[key].append(value["event_uuid"])
                        with readonly_store(context.store) as database:
                            inputs = database.execute(
                                "SELECT e.id,e.ns FROM edges e JOIN windows w ON e.window_id=w.id "
                                "WHERE w.split='test' AND w.start_ns=? ORDER BY e.source_order",
                                (current,),
                            ).fetchall()
                        required = [edge for edge, _ in inputs]
                        times = [time for _, time in inputs]
                        observed_min, observed_max = min(times), max(times)
                        del graph
                    relation = row.edge_type
                    if not isinstance(relation, str) or relation.isdigit():
                        relation = relations[int(relation)]
                    key = (int(row.srcnode), int(row.dstnode), time, relation)
                    if not matches[key]:
                        raise ValueError("Native score has no matching observed event")
                    edge = matches[key].popleft()
                    score = float(row.loss)
                    if context.system == "velox":
                        yield record([names[key[0]], names[key[1]]], edge, time, score)
                    else:
                        for node in key[:2]:
                            if node not in maxima or score > maxima[node][0]:
                                maxima[node] = (score, edge, time)
        yield from node_rows()

    artifact = write_score_shards(
        context.output / "scores/stream", rows(), max_rows=10000, shard_by="event_day"
    )
    artifact.update(
        threshold=float(threshold),
        fit_split="train",
        calibration_split="validation",
        partition=context.dataset,
        seed=SEED,
    )
    atomic_json(context.output / "scores/score-stream.json", artifact)
    return artifact
