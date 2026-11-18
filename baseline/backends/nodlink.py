"""原始 Sysdig NODLINK：双 FastText、稳定性、VAE 与原生图告警。"""

import ast
import importlib
import json
import math
import os
import random
from pathlib import Path
import runpy
import sys

import pandas as pd
import numpy as np
import scipy.sparse.linalg
from gensim.models import FastText
import torch

from detectors.artifacts import write_score_shards
from runtime_metrics import embedding_progress, log, log_tqdm

from baseline.native_io import native_nodes
from baseline.native_runtime import (
    export_node_predictions,
    freeze_checkpoint,
    native_bare_config,
)
from baseline.nodlink_io import coverage_dict, projected_events, training_prefix
from storage import atomic_json


def native_script(path, arguments, *, train_only=False):
    previous = sys.argv
    sys.argv = [str(path), *arguments]
    try:
        if train_only:
            namespace = {
                "__name__": "__main__",
                "__file__": str(path),
                "log_tqdm": log_tqdm,
            }
            tree = TrainingProgress().visit(training_prefix(path.read_text()))
            exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
            return namespace
        settings = (
            {"print": lambda *args, **kwargs: None}
            if path.name in {"filename-embedding.py", "cmdline-embedding.py"}
            else None
        )
        return runpy.run_path(str(path), init_globals=settings, run_name="__main__")
    finally:
        sys.argv = previous


class TrainingProgress(ast.NodeTransformer):
    """固定原始脚本仅增加 epoch/batch 展示，训练表达式保持不变。"""

    def visit_For(self, node):
        self.generic_visit(node)
        names = {
            item.id for item in ast.walk(node.target) if isinstance(item, ast.Name)
        }
        if names & {"epoch", "bx"}:
            node.iter = ast.Call(
                func=ast.Name(id="log_tqdm", ctx=ast.Load()),
                args=[
                    node.iter,
                    ast.Constant(
                        value=(
                            "NODLINK epochs"
                            if "epoch" in names
                            else "NODLINK training batches"
                        )
                    ),
                ],
                keywords=(
                    [
                        ast.keyword(
                            arg="total",
                            value=ast.Call(
                                func=ast.Name(id="len", ctx=ast.Load()),
                                args=[ast.Name(id="train_", ctx=ast.Load())],
                                keywords=[],
                            ),
                        )
                    ]
                    if "bx" in names
                    else []
                ),
            )
        return node


def run(context):
    if context.device != "cuda" or not torch.cuda.is_available():
        raise ValueError(
            "Original NODLINK training requires CUDA; CPU substitution is unsupported"
        )
    source = context.source / "src/Sysdig"
    sys.path.insert(0, str(source))
    native_bare_config(source / "config.py")
    # 旧版 SciPy 路径只作导入兼容；原脚本并未使用导入的 eigsh。
    sys.modules["scipy.sparse.linalg.eigen.arpack"] = scipy.sparse.linalg
    work = context.output / "native/Sysdig"
    data = work / context.dataset
    data.mkdir(parents=True, exist_ok=True)
    previous_directory = Path.cwd()
    original_fasttext = FastText.__init__
    original_iterrows = pd.DataFrame.iterrows
    pd.DataFrame.iterrows = lambda frame: log_tqdm(
        original_iterrows(frame), "Building process graph", total=len(frame)
    )
    progress = embedding_progress(FastText, "NODLINK text training")
    progress.__enter__()

    def seeded_fasttext(self, *args, **kwargs):
        kwargs["seed"] = context.seed
        kwargs["workers"] = context.config["embedding_workers"]
        return original_fasttext(self, *args, **kwargs)

    FastText.__init__ = seeded_fasttext
    try:
        os.chdir(work)
        nodes = native_nodes(context.store)
        train_coverage, train_aliases = coverage_dict()
        with (data / "benign.json").open("w") as stream:
            for _, _, row, _ in projected_events(
                context.store, 1, nodes, train_coverage, train_aliases
            ):
                stream.write(json.dumps(row) + "\n")
        if not train_coverage["included_events"]:
            raise ValueError(
                "No observed source events are representable by native NODLINK"
            )
        native_script(
            source / "process_behavior.py",
            ["--d", context.dataset, "--file", "benign.json"],
        )
        for name in (
            "filename-embedding.py",
            "cmdline-embedding.py",
            "caculate-weight.py",
        ):
            native_script(source / name, ["--d", context.dataset])
        result = native_script(
            source / "train.py",
            ["--d", context.dataset, *context.config.get("training_args", [])],
            train_only=True,
        )
        cutoff = float(result["anomaly_cutoff"])
        if not math.isfinite(cutoff):
            raise ValueError(
                "Native NODLINK produced a nonfinite calibration threshold"
            )
        losses = result["metrics"]["train_loss"]
        selected_epoch = min(range(len(losses)), key=losses.__getitem__) + 1
        fitted = [
            *data.glob("filepath-embedding.model*"),
            *data.glob("cmdline-embedding.model*"),
            data / "tfidf.json",
            data / "stability-embedding.json",
        ]
        atomic_json(
            context.output / "training/loss.json",
            {"train_loss": losses, "epochs": len(losses)},
            indent=2,
        )

        runtime = work / "real-time"
        runtime.mkdir(exist_ok=True)
        os.chdir(runtime)
        sys.path.insert(0, str(source / "real-time"))
        module = importlib.import_module("ProvGraph")
        original_projection = module.RandomBinaryProjections
        module.RandomBinaryProjections = lambda name, count: original_projection(
            name, count, rand_seed=context.seed
        )
        alarm_nodes = set()
        alarm_records = []

        class ObservedGraph(module.ProvGraph):
            def __init__(self, dataset):
                self.attack_process = (
                    set()
                )  # 原始 hw17 专用 GT 调试字段，不给模型真实标签。
                super().__init__(dataset)

            def attack_node(self, node_list):
                # 上游只在 Grubbs 确认告警后调用本诊断钩子；不改变告警判据。
                selected = set(node_list)
                alarm_nodes.update(selected)
                alarm_records.append({"native_nodes": sorted(selected)})
                return []

        replay_state = (
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state(),
            torch.cuda.get_rng_state_all(),
        )

        torch.save(replay_state, context.output / "training/inference-rng.pt")
        freeze_checkpoint(
            context.output,
            data / "AE.model",
            rule="native_min_training_loss",
            epoch=selected_epoch,
            additional=[*fitted, context.output / "training/inference-rng.pt"],
        )

        def replay(role, threshold, records=None):
            # 保留原始训练后的随机流；新增正常验证不消耗测试的随机状态。
            random.setstate(replay_state[0])
            np.random.set_state(replay_state[1])
            torch.set_rng_state(replay_state[2])
            torch.cuda.set_rng_state_all(replay_state[3])
            graph = ObservedGraph(context.dataset)
            measured, window_scores = {}, {}
            infer = graph.AS.VAEInfer

            def observe_scores(*args, **kwargs):
                values = infer(*args, **kwargs)
                for node, value in values.items():
                    value = float(value)
                    if not math.isfinite(value):
                        raise ValueError("Native NODLINK returned a nonfinite score")
                    measured[node] = max(measured.get(node, value), value)
                    window_scores[node] = max(window_scores.get(node, value), value)
                return values

            graph.AS.VAEInfer = observe_scores
            coverage, aliases = coverage_dict()
            _, window_aliases = coverage_dict()
            _, observed_aliases = coverage_dict()
            bucket = window = None
            updates = 0
            required = []
            first = last = None

            def update():
                nonlocal updates
                graph.thread_lock.acquire()
                graph.update(threshold, topK=context.config["graph_top_k"])
                updates += 1

            def publish():
                for hashed, value in sorted(window_scores.items()):
                    for native_id in sorted(window_aliases.get(hashed, ())):
                        yield {
                            "node_uuids": [nodes[str(native_id)]["uuid"]],
                            "edge_ids": [],
                            "required_edge_ids": required,
                            "event_ns": last,
                            "score_event_time": last,
                            "event_time_min": first,
                            "event_time_max": last,
                            "available_ns": (window + 1) * 900_000_000_000,
                            "score": value,
                            "percentile": float(
                                np.searchsorted(reference, value, side="right")
                            )
                            / len(reference),
                            "is_anomalous": value >= threshold,
                        }

            for ns, key, row, evidence in projected_events(
                context.store, role, nodes, coverage, observed_aliases
            ):
                current = ns // context.config["update_interval_ns"]
                if bucket is not None and current != bucket:
                    update()
                current_window = ns // 900_000_000_000
                if window is not None and current_window != window:
                    yield from publish()
                    for hashed, ids in window_aliases.items():
                        aliases[hashed].update(ids)
                    window_aliases.clear()
                    window_scores = {}
                    required = []
                    first = None
                window = current_window
                if first is None:
                    first = ns
                last = ns
                required.append(evidence["edge_id"])
                graph.graph_add_node_mgr(row, key, row["evt.type"])
                # Native labels are MD5(text); the same mapping is used by the reader.
                for hashed, ids in evidence["aliases"].items():
                    window_aliases[hashed].update(ids)
                bucket = current
            if bucket is not None:
                update()
                yield from publish()
            for hashed, ids in window_aliases.items():
                aliases[hashed].update(ids)
            if records is not None:
                records.update(
                    graph=graph,
                    measured=measured,
                    coverage=coverage,
                    aliases=aliases,
                    updates=updates,
                )

        train_cutoff = cutoff
        reference = np.sort(np.asarray(result["loss_dist"]))
        validation_count = 0
        if context.pipeline == "detector":
            validation_scores = np.array([row["score"] for row in replay(2, cutoff)])
            if not len(validation_scores):
                raise ValueError(
                    "Native NODLINK benign validation produced no process scores"
                )
            reference = np.sort(validation_scores)
            validation_count = len(reference)
            cutoff = float(
                np.quantile(validation_scores, context.config["validation_quantile"])
            )
        if context.stage == "prepare":
            atomic_json(
                context.output / "scores/calibration.json",
                {
                    "threshold": cutoff,
                    "source": "benign_validation",
                    "validation_score_count": validation_count,
                    "selected_epoch": selected_epoch,
                },
            )
            return
        # Validation alarms are diagnostics, never test predictions.
        alarm_nodes.clear()
        alarm_records.clear()
        records = {}
        artifact = write_score_shards(
            context.output / "scores/stream",
            replay(4, cutoff, records),
            max_rows=10000,
            shard_by="event_day",
        )
        artifact.update(
            threshold=cutoff,
            fit_split="train",
            calibration_split=(
                "validation" if context.pipeline == "detector" else "train"
            ),
            partition=context.dataset,
            seed=context.seed,
        )
        atomic_json(context.output / "scores/score-stream.json", artifact)
        graph, measured = records["graph"], records["measured"]
        coverage, aliases, updates = (
            records["coverage"],
            records["aliases"],
            records["updates"],
        )

        def representative_of(hashed):
            representative = hashed
            visited = set()
            while representative in graph.taylor_map:
                if representative in visited:
                    raise ValueError("Native NODLINK Taylor identity cycle")
                visited.add(representative)
                representative = graph.taylor_map[representative]
            return representative

        normalized_alarms = {representative_of(n) for n in alarm_nodes}
        predictions, final = {}, set()
        for hashed, ids in aliases.items():
            representative = representative_of(hashed)
            if representative in normalized_alarms:
                final.update(ids)
            if hashed in measured:
                for native_id in ids:
                    predictions[native_id] = {
                        "score": measured[hashed],
                        "y_hat": hashed in graph.filtered
                        or representative in graph.filtered,
                    }
        atomic_json(
            context.output / "subgraphs/native-alerts.json",
            {
                "ground_truth_supplied": False,
                "alarms": alarm_records,
                "taylor_map": graph.taylor_map,
            },
            indent=2,
        )
        atomic_json(
            context.output / "scores/input-coverage.json",
            {
                "train": dict(train_coverage),
                "test": dict(coverage),
                "test_native_label_count": len(aliases),
                "test_uuid_alias_count": sum(len(v) for v in aliases.values()),
                "identity": "Original MD5(text); expand alarms to all observed UUID aliases",
                "clock": "10-second event-time replay; empty intervals omitted",
                "event_time_updates": updates,
                "process_label": "Observed cmd, falling back to observed executable path",
                "netflow_label": "Observed source/destination addresses and available ports",
            },
            indent=2,
        )
        export_node_predictions(
            context,
            predictions,
            final,
            calibration={
                "source": "upstream_nodlink_sysdig",
                "seed": context.seed,
                "threshold": cutoff,
                "native_train_Q80": train_cutoff,
                "validation_score_count": validation_count,
                "detector_calibration_unit": "observed_UUID_per_900s_window_maximum_of_native_10s_scores",
                "test_rng": "native_post_training_state; validation replay isolated",
                "threshold_source": (
                    "benign_validation_Q90"
                    if context.pipeline == "detector"
                    else "native_train_Q80"
                ),
                "pipeline": context.pipeline,
                "selection_rule": "native_min_training_loss",
                "selected_epoch": selected_epoch,
                "decision_rule": "native_VAE_propagation_Taylor_cache_Grubbs_alert",
                "test_metrics_used_for_selection": False,
            },
        )
    finally:
        FastText.__init__ = original_fasttext
        pd.DataFrame.iterrows = original_iterrows
        progress.__exit__(None, None, None)
        os.chdir(previous_directory)
