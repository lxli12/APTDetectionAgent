"""原生子进程的复现设置、模型冻结和无标签结果导出。"""

from dataclasses import dataclass
import csv
import importlib.util
import json
import math
import multiprocessing
from pathlib import Path
import random
import re
import sys

from baseline.common import readonly_store
from storage import atomic_json, file_hash


@dataclass
class NativeRun:
    system: str
    dataset: str
    seed: int
    store: Path
    output: Path
    source: Path
    config: dict
    device: str
    cpu_threads: int
    stage: str


def seed_runtime(seed, threads):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)


def native_bare_config(path):
    """先由调用者载入项目输入模块，再建立原始代码的独立 config 名称空间。"""
    spec = importlib.util.spec_from_file_location("config", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["config"] = module
    spec.loader.exec_module(module)
    return module


def offline_nltk():
    import nltk

    needed = {"punkt": "tokenizers/punkt", "punkt_tab": "tokenizers/punkt_tab/english"}
    for path in needed.values():
        nltk.data.find(path)
    original = nltk.download

    def download(package, *args, **kwargs):
        if package in needed:
            nltk.data.find(needed[package])
            return True
        return original(package, *args, **kwargs)

    nltk.download = download


def trusted_native_load(output):
    """PyTorch 2.6+ 的完整对象读取只用于本次输出内的已生成图和模型。"""
    import torch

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


def seeded_kmeans(module, seed):
    original = module.KMeans

    def create(*args, **kwargs):
        kwargs["random_state"] = seed
        return original(*args, **kwargs)

    module.KMeans = create


def _initialize_trace_worker(output):
    trusted_native_load(output)
    offline_nltk()


def _native_trace_worker(module_name, tasks, number):
    import importlib

    return importlib.import_module(module_name).worker_func(tasks, number)


def trace_without_labels(predictions, graphs, depimpact, parameters, workers, output):
    """调用原始追踪 worker；不执行依赖 GT 的报告和择优入口。"""
    import torch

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
        for node in sorted(set(predictions) | set(final_nodes)):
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
