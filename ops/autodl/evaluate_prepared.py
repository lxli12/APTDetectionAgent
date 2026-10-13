"""从已完成训练的冻结评分生成效果报告；不重训，不把汇总时间当推理时间。"""

import argparse
import csv
import json
import time
from pathlib import Path

from storage import atomic_json, file_hash, refresh_result_index, update_run
from storage import load_deployment
from evaluation.ground_truth import load_ground_truth
from evaluation.detection_metrics import summarize_ranked_scores


def write_effectiveness(out, result):
    """小型指标与逐点明细分开保存；单事件阶跃图无额外信息，不再绘制。"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        k: v for k, v in result.items() if k not in ("curve", "false_positive_nodes")
    }
    summary["details"] = {"false_positive_nodes": "false-positive-nodes.csv"}
    with (out / "false-positive-nodes.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["node_uuid"])
        writer.writerows((node,) for node in result["false_positive_nodes"])
    atomic_json(out / "metrics.json", summary, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    source = args.base / "apt/private/source-metadata"
    manifest_path = source / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for run in args.runs:
        artifact, manifest = load_deployment(run / "run.json")
        partition = artifact["partition"]
        ref_path = (
            args.base
            / "apt/private/phase1-universe-20260926-v2"
            / (partition + ".json")
        )
        ref = json.loads(ref_path.read_text())
        assert file_hash(ref["path"]) == ref["hash"]
        universe = json.loads(Path(ref["path"]).read_text())
        attacks, _ = load_ground_truth(source, partition, manifest)
        out = run / "evaluation"
        target = out / "metrics.json"
        if target.exists():
            raise FileExistsError(target)
        start = time.perf_counter()
        result = summarize_ranked_scores([artifact], universe, attacks)
        write_effectiveness(out, result)
        update_run(
            run,
            evaluation={
                "effectiveness": "complete",
                "partition": partition,
                "seed": artifact["seed"],
                "method": artifact["template_id"],
                "deployment_hash": manifest["deployment_hash"],
                "universe_hash": ref["hash"],
                "labels_hash": file_hash(manifest_path),
                "report_generation_seconds": time.perf_counter() - start,
            },
        )
        refresh_result_index(args.base, result_root=run.parents[4])
        print(
            json.dumps(
                {
                    "run": str(run),
                    "metrics": {
                        k: v
                        for k, v in result.items()
                        if k not in ("curve", "false_positive_nodes")
                    },
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
