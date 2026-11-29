"""评价、测量及奖励服务命令分派。"""

import argparse
import json
from pathlib import Path
import sys

from apt_detection_agent.evaluation.eval_agent import (
    read_completed_run,
    report_main,
)
from apt_detection_agent.evaluation.labels import load_ground_truth
from apt_detection_agent.evaluation.metrics import (
    evaluate_node_submission,
    evaluate_run,
    summarize_usage,
)
from apt_detection_agent.learning.reward import training_signals
from apt_detection_agent.utils.configuration import (
    MethodPaths,
    TEST_PARTITIONS,
    experiment_root,
    agent_root,
)
from apt_detection_agent.utils.storage import (
    atomic_json,
    digest,
    file_hash,
    require_test_inputs,
)


def evaluate_main():
    """分派正式独立指标评分或训练轨迹奖励计算。"""
    parser = argparse.ArgumentParser(
        description="Evaluate system performance, investigation outcomes and detection delays"
    )
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--datasets_name", required=True)
    parser.add_argument("--exp_name", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument(
        "--universe",
        type=Path,
        required=True,
        help="JSON unique source node:UUID array",
    )
    parser.add_argument(
        "--submission", type=Path, help="JSON active alert array or baseline node array"
    )
    parser.add_argument(
        "--run",
        type=Path,
        help="Completed Agent-Train run; output post-rollout scalar training signals",
    )
    parser.add_argument(
        "--alert-history", type=Path, help="Complete versioned alert JSONL"
    )
    parser.add_argument(
        "--usage",
        type=Path,
        help="Measured runner usage, including execution profile/hardware/concurrency",
    )
    parser.add_argument(
        "--expected-manifest",
        type=Path,
        required=True,
        help="Previously frozen hidden split manifest",
    )
    parser.add_argument("--node-only", action="store_true")
    parser.add_argument("--frozen-inventory", type=Path)
    args = parser.parse_args()
    if not args.run and not args.usage:
        parser.error(
            "formal metric scoring requires --usage with execution profile identity"
        )
    if not args.run and (not args.datasets_name or not args.submission):
        parser.error("metric scoring requires --datasets_name and --submission")
    if not args.run and not args.node_only and not args.alert_history:
        parser.error("alert scoring requires complete --alert-history")
    if args.run and (
        args.node_only or args.submission or args.alert_history or args.usage
    ):
        parser.error(
            "--run training signals cannot be combined with metric submission options"
        )
    manifest = json.loads(args.expected_manifest.read_text())
    run = read_completed_run(args.run) if args.run else None
    partition = run["manifest"]["task"]["partition"] if run else args.datasets_name
    if run and args.datasets_name and partition != args.datasets_name:
        parser.error("run partition differs from --datasets_name")

    freeze_hash = None
    if partition in TEST_PARTITIONS:
        if not args.frozen_inventory:
            parser.error("Agent-Test scoring requires the test input manifest")

        freeze_hash = require_test_inputs(args.frozen_inventory)
    attacks, starts = load_ground_truth(args.upstream, partition, manifest)
    universe = json.loads(args.universe.read_text())
    submission = json.loads(args.submission.read_text()) if args.submission else None
    usage = json.loads(args.usage.read_text()) if args.usage else {}
    if not run:
        summarize_usage(usage)
        if not usage.get("execution_profile"):
            parser.error("usage must identify cold_integrated or warm_cached execution")
    if run:
        result = training_signals(run, attacks, universe)
    elif args.node_only:
        result = evaluate_node_submission(universe, attacks, submission)
    else:
        history = [
            json.loads(line)
            for line in args.alert_history.read_text().splitlines()
            if line.strip()
        ]
        result = evaluate_run(universe, attacks, submission, history, starts, usage)
    if not run:
        result["metadata"] = {
            **{
                k: usage[k]
                for k in (
                    "execution_profile",
                    "warm_cached",
                    "hardware_profile",
                    "concurrency_profile",
                )
            },
            "partition": partition,
            "node_only": args.node_only,
            "freeze_hash": freeze_hash,
            "ground_truth_manifest_hash": digest(manifest),
            "universe_hash": file_hash(args.universe),
            "submission_hash": file_hash(args.submission),
        }
    destination = MethodPaths(
        (agent_root if args.method == "agent" else experiment_root)(
            partition, args.exp_name
        ),
        args.method,
    ).results
    atomic_json(destination / "metrics.json", result)
    atomic_json(
        destination / "config.yaml",
        {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["report"]:
        report_main(sys.argv[2:])
    else:
        evaluate_main()
