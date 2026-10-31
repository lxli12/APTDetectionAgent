"""OCR-APT 完整系统：公共图 → 分类型模型 → 子图 → 调查 → 项目评价。"""

import fcntl
import gc
import json
from pathlib import Path
import resource
import time

import networkx as nx
import pandas as pd
import torch
import yaml

from baseline.ocr_apt.data import source_index, build_graph_store, read_graph, masks
from baseline.ocr_apt.training import seed_all, train_models
from baseline.ocr_apt.subgraphs import SubgraphDetector
from evaluation.ground_truth import load_ground_truth
from evaluation.detection_metrics import node_metrics
from storage import atomic_json, file_hash


def labels(base, dataset):
    source = base / "data/evaluation/source-metadata"
    attacks, _ = load_ground_truth(
        source, dataset, json.loads((source / "source_manifest.json").read_text())
    )
    ref = json.loads(
        (base / "data/evaluation/universes" / f"{dataset}.json").read_text()
    )
    if file_hash(ref["path"]) != ref["hash"]:
        raise ValueError("Evaluation universe changed")
    return (
        set(json.loads(Path(ref["path"]).read_text())),
        set().union(*attacks.values()),
        attacks,
    )


def evaluate(out, universe, truth, attacks, predictions, protocol, validation):
    heldout = universe - validation if protocol == "official" else universe
    predictions &= heldout
    report = {
        "status": "complete",
        "protocol": protocol,
        "scope": (
            "held_out_evaluation_nodes"
            if protocol == "official"
            else "project_evaluation_universe"
        ),
        "universe_count": len(heldout),
        "project_universe_count": len(universe),
        "original_gt_count": len(truth),
        "in_graph_gt_count": len(truth & universe),
        "outside_graph_gt_count": len(truth - universe),
        "validation_removed_count": len(validation & universe),
        "validation_removed_malicious": len(validation & truth),
        "metrics": node_metrics(heldout, truth & heldout, predictions),
        "campaigns": {
            k: {"gt_in_scope": len(v & heldout), "detected": len(v & predictions)}
            for k, v in attacks.items()
        },
    }
    (out / "evaluation").mkdir(exist_ok=True)
    atomic_json(out / "evaluation/metrics.json", report, indent=2)
    pd.DataFrame({"node_uuid": sorted(predictions - truth)}).to_csv(
        out / "evaluation/false-positive-nodes.csv", index=False
    )


def completion_status(out, protocol, seed):
    """调查为空不能由成功退出码提升成完整系统完成。"""
    report = json.loads((Path(out) / "reports/status.json").read_text())
    investigated = report.get("status") == "complete"
    if (
        investigated
        and not (Path(out) / "reports/final_comprehensive_report.md").is_file()
    ):
        raise ValueError("Investigation marked complete but final report is missing")
    return {
        "status": "complete" if investigated else "detection_complete",
        "investigation": report.get("status", "unknown"),
        "protocol": protocol,
        "seed": seed,
        "realtime": "not_measured",
    }


def run(args, config):
    seed_all(args.seed)
    torch.set_num_threads(config.get("cpu_threads", 8))
    output_root = (
        getattr(args, "output_root", None)
        or config.get("output_root")
        or args.data_root / "result/baseline"
    )
    root = Path(output_root).expanduser().resolve() / args.dataset / args.system
    out = root / f"seed-{args.seed}" / args.protocol
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.perf_counter()
        snapshot = {
            **config,
            "seed": args.seed,
            "protocol": args.protocol,
            "dataset": args.dataset,
            "output_root": str(root.parent.parent),
        }
        snapshot_file = out / "configuration.yaml"
        if (
            snapshot_file.exists()
            and yaml.safe_load(snapshot_file.read_text()) != snapshot
        ):
            raise ValueError(
                "Existing baseline has different configuration; choose a new run"
            )
        snapshot_file.write_text(
            yaml.safe_dump(snapshot, sort_keys=False, allow_unicode=True)
        )
        try:
            _run(args, config, root, out)
        except Exception as error:
            atomic_json(
                out / "status.json",
                {
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "message": str(error),
                },
                indent=2,
            )
            raise
        finally:
            atomic_json(
                out / "resources.json",
                {
                    "wall_seconds": time.perf_counter() - start,
                    "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "model_device": "cpu",
                    "cpu_threads": torch.get_num_threads(),
                },
                indent=2,
            )


def _run(args, config, root, out):
    store = root / "input/graph.sqlite"
    if args.stage != "investigate":
        store.parent.mkdir(parents=True, exist_ok=True)
        with (store.parent / "prepare.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            index = source_index(args.source_run, args.dataset)
            if not store.exists():
                pending = store.with_suffix(".pending")
                if pending.exists():
                    raise RuntimeError(
                        "Incomplete graph preparation requires inspection"
                    )
                build_graph_store(index, pending)
                pending.rename(store)
            elif json.loads((store.parent / "source.json").read_text())[
                "source_index_hash"
            ] != file_hash(index):
                raise ValueError("Shared baseline input differs from requested source")
        if not (out / "scores/nodes.csv").exists():
            atomic_json(
                out / "status.json",
                {"status": "training", "protocol": args.protocol},
                indent=2,
            )
            if args.protocol == "official":
                _, truth, _ = labels(args.data_root, args.dataset)
                graph, nodes, columns, relations = read_graph(
                    store, [1, 2, 4], config["features"], partition=args.dataset
                )
                graph.train_mask, graph.val_mask, graph.test_mask = masks(
                    nodes,
                    "official",
                    args.seed,
                    truth,
                    config["protocols"]["official"]["validation_fraction"],
                )
                graph.y = torch.tensor(nodes.uuid.isin(truth).to_numpy()).reshape(-1, 1)
                atomic_json(
                    out / "validation-nodes.json",
                    nodes.loc[graph.val_mask.numpy(), "uuid"].tolist(),
                )
                train_models(graph, nodes, relations, config, args.seed, out)
                del graph, nodes
            else:
                # 正常验证协议在拟合阶段不读取任何评价标签，也不包含测试边。
                graph, nodes, columns, relations = read_graph(
                    store, [1, 2], config["features"], partition=args.dataset
                )
                graph.train_mask, graph.val_mask, graph.test_mask = masks(
                    nodes, "normal_validation", args.seed
                )
                testing, test_nodes, _, _ = read_graph(
                    store, [4], config["features"], columns, partition=args.dataset
                )
                testing.test_mask = torch.ones(len(test_nodes), dtype=torch.bool)
                train_models(
                    graph, nodes, relations, config, args.seed, out, testing, test_nodes
                )
                del graph, nodes, testing, test_nodes
            gc.collect()
            atomic_json(
                out / "features.json",
                {"columns": columns, "typed_relations": relations},
                indent=2,
            )
        scores = pd.read_csv(out / "scores/nodes.csv")
        atomic_json(out / "status.json", {"status": "subgraph_detection"}, indent=2)
        detector = SubgraphDetector(store, scores, config["subgraphs"], args.seed)
        graphs, statistics, selected = detector.detect()
        folder = out / "subgraphs"
        folder.mkdir(exist_ok=True)
        statistics.to_csv(folder / "statistics.csv", index=False)
        prediction = set()
        for identifier in selected:
            graph = graphs[identifier]
            prediction.update(graph.nodes)
            atomic_json(folder / f"{identifier}.json", nx.node_link_data(graph))
        atomic_json(folder / "selected.json", selected)
        universe, truth, attacks = labels(args.data_root, args.dataset)
        validation = (
            set(json.loads((out / "validation-nodes.json").read_text()))
            if args.protocol == "official"
            else set()
        )
        evaluate(
            out,
            universe,
            truth,
            attacks,
            prediction & universe,
            args.protocol,
            validation,
        )
        del detector, graphs
        gc.collect()
    if args.stage in ("all", "investigate"):
        from baseline.ocr_apt.investigation import Investigator

        folder = out / "subgraphs"
        selected = json.loads((folder / "selected.json").read_text())
        graphs = {
            f"tc3_anomalous_subgraph_{i}.csv": nx.node_link_graph(
                json.loads((folder / f"{i}.json").read_text())
            )
            for i in selected
        }
        scores = pd.read_csv(out / "scores/nodes.csv")
        investigator = Investigator(
            config["investigation"],
            args.seed,
            store,
            scores.loc[scores.prediction == 1, "node_uuid"],
            out / "reports",
        )
        investigator.run(graphs)
        atomic_json(
            out / "status.json",
            completion_status(out, args.protocol, args.seed),
            indent=2,
        )
    else:
        atomic_json(
            out / "status.json",
            {
                "status": "detection_complete",
                "investigation": "pending",
                "protocol": args.protocol,
            },
            indent=2,
        )
