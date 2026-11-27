"""冻结 baseline 预测后的独立项目评价；标签不传给原生模型进程。"""

import argparse
import csv
import json
import math
from pathlib import Path

from apt_detection_agent.evaluation.labels import load_ground_truth
from apt_detection_agent.evaluation.metrics import node_metrics
from apt_detection_agent.utils.storage import atomic_json, file_hash
from apt_detection_agent.utils.configuration import project_paths


def labels(base, dataset):
    configured = project_paths(data_root=base)["data"]
    source = configured["metadata"]
    attacks, _ = load_ground_truth(
        source, dataset, json.loads((source / "source_manifest.json").read_text())
    )
    ref = json.loads(
        (configured["evaluation_universes"] / f"{dataset}.json").read_text()
    )
    if file_hash(ref["path"]) != ref["hash"]:
        raise ValueError("Evaluation universe changed")
    return (
        set(json.loads(Path(ref["path"]).read_text())),
        set().union(*attacks.values()),
        attacks,
    )


def evaluate(out, universe, truth, attacks, predictions, protocol, validation):
    out = Path(out)
    heldout = universe - validation if protocol == "official" else universe
    predictions = set(predictions) & heldout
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
    atomic_json(out / "evaluation/metrics.json", report, indent=2)
    with (out / "evaluation/false-positive-nodes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["node_uuid"])
        writer.writerows((u,) for u in sorted(predictions - truth))
    return report


def read_predictions(path):
    positive, seen = set(), set()
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            uuid, decision = row["node_uuid"], row["predicted"]
            if uuid in seen or decision not in {
                "True",
                "False",
                "true",
                "false",
                "1",
                "0",
            }:
                raise ValueError("Duplicate UUID or nonboolean baseline prediction")
            seen.add(uuid)
            if decision in {"True", "true", "1"}:
                positive.add(uuid)
    return positive, seen


def evaluate_stages(path, universe, truth, threshold, *, inclusive=False):
    """原始分数阈值候选与原生后处理分别评价，不用最终指标覆盖前级。"""
    threshold_nodes, native_nodes, final_nodes = set(), set(), set()
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            uuid = row["node_uuid"]
            if row["score"]:
                score = float(row["score"])
                if not math.isfinite(score):
                    raise ValueError("Nonfinite stage score")
                if score >= threshold if inclusive else score > threshold:
                    threshold_nodes.add(uuid)
            if row["predicted_before_triage"] == "True":
                native_nodes.add(uuid)
            if row["predicted"] == "True":
                final_nodes.add(uuid)
    return {
        name: node_metrics(universe, truth & universe, nodes & universe)
        for name, nodes in (
            ("threshold_candidates", threshold_nodes),
            ("native_candidates", native_nodes),
            ("native_full_system", final_nodes),
        )
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate frozen baseline predictions")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args(argv)
    from baseline.common import readonly_store
    from baseline.native_runtime import check_frozen_checkpoint

    check_frozen_checkpoint(args.output)
    universe, truth, attacks = labels(args.data_root, args.dataset)
    with readonly_store(args.store) as db:
        source_nodes = {
            r[0] for r in db.execute("SELECT uuid FROM nodes WHERE (roles & 4)!=0")
        }
    if source_nodes != universe:
        raise ValueError(
            "Baseline public test population differs from detector evaluation universe"
        )
    prediction_file = args.output / "scores/nodes.csv"
    predictions, seen = read_predictions(prediction_file)
    report = evaluate(
        args.output, universe, truth, attacks, predictions, "normal_validation", set()
    )
    reference = json.loads(
        (
            project_paths(data_root=args.data_root)["data"]["evaluation_universes"] / f"{args.dataset}.json"
        ).read_text()
    )
    calibration = json.loads((args.output / "scores/calibration.json").read_text())
    report["stages"] = evaluate_stages(
        prediction_file,
        universe,
        truth,
        calibration["threshold"],
        inclusive=calibration["source"] == "upstream_nodlink_sysdig",
    )
    report.update(
        {
            "prediction_hash": file_hash(prediction_file),
            "universe_hash": reference["hash"],
            "reported_node_count": len(seen),
            "test_metrics_used_for_selection": False,
        }
    )
    atomic_json(args.output / "evaluation/metrics.json", report, indent=2)
    print(json.dumps(report["metrics"], sort_keys=True))


if __name__ == "__main__":
    main()
