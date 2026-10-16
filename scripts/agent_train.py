"""准备单个 Agent-Train 调查配置，或在调查结束后独立评价；不训练检测器。"""

import argparse
import json
from pathlib import Path
import platform
import subprocess

import yaml

from config import CORE, CANDIDATE_METADATA
from env.knowledge import verify_artifact
from env.schemas import EpisodeTask
from env.tools import default_registry
from preprocessing.datasets import (
    public_dataset,
    public_platform,
    date_bounds,
    source_TRAIN,
)
from storage import atomic_json, digest, file_hash


def prepare(settings, job, knowledge, tool_uid):
    partition = settings["partition"]
    if partition not in source_TRAIN:
        raise ValueError("this entry is for Agent-Train only")
    root = Path(settings["data_root"])
    artifacts, descriptors, templates = {}, {}, {}
    metadata = {**CORE, **CANDIDATE_METADATA}
    for method, template in settings["detectors"].items():
        path = (
            root
            / "result/detectors"
            / partition
            / method
            / f"seed-{settings['detector_seed']}"
            / settings["detector_run"]
            / "run.json"
        )
        body = json.loads(path.read_text())
        artifact = body["deployment"]["artifact"]
        if (
            artifact["partition"] != partition
            or artifact["seed"] != settings["detector_seed"]
            or artifact["template_id"] != template
        ):
            raise ValueError("detector identity differs from requested run")
        artifacts[template] = str(path)
        descriptors[template] = artifact["runtime_backend"]
        templates[template] = metadata[template]
    dates = public_dataset(partition)["test_dates"]
    intervals = [date_bounds(date) for date in dates]
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    execution = {
        "profile": "cold_integrated",
        "training_diagnostic": True,
        "timing_evidence": None,
        "hardware_profile": {
            "gpu": gpu,
            "platform": platform.platform(),
            "memory_limit_bytes": Path("/sys/fs/cgroup/memory.max").read_text().strip(),
        },
        "concurrency_profile": {
            "workers": settings["detector_workers"],
            "order": list(artifacts),
        },
    }
    source = yaml.safe_load(Path(settings["detector_configuration"]).read_text())[
        "partitions"
    ][partition]
    task = EpisodeTask(
        run_id=settings["run_id"],
        partition=partition,
        host=partition,
        platform=public_platform(partition),
        split_role="agent_train",
        seed=settings["seed"],
        start_ns=min(a for a, b in intervals),
        end_ns=max(b for a, b in intervals),
        budgets=settings["budgets"],
        resource_hashes={},
    )
    task.resource_hashes.update(
        detector_registry=digest(templates),
        tool_registry=default_registry(task.tool_limits).hash,
        knowledge_manifest_hash=digest(verify_artifact(knowledge)),
        execution_profile=digest({**execution, "backend_descriptors": descriptors}),
    )
    job.mkdir(parents=True, exist_ok=True)
    atomic_json(
        job / "detectors.json",
        {
            "schema_version": 1,
            "templates": templates,
            "registry_hash": digest(templates),
        },
        indent=2,
    )
    from preprocessing.datasets import source_relations

    env = {
        "task": task.model_dump(),
        "execution": execution,
        "detector_registry": str(job / "detectors.json"),
        "detector_artifacts": artifacts,
        "knowledge_artifact_dir": str(knowledge),
        "database": {
            "dsn_env": "APT_DATABASE_DSN",
            "date_intervals_ns": intervals,
            "relations": source_relations(partition),
            "snapshot_id": source["snapshot_id"],
            "dump_hash": source["dump_hash"],
        },
    }
    atomic_json(job / "environment.json", env, indent=2)
    agent = {
        "task": task.model_dump(),
        "environment": {
            "worker_socket": str(job / "tool.sock"),
            "worker_uid": tool_uid,
            "worker_timeout_seconds": settings["tool_timeout_seconds"],
        },
        **{k: settings[k] for k in ("policy", "context_budget", "memory_lifecycle")},
    }
    (job / "agent.yaml").write_text(
        yaml.safe_dump(agent, allow_unicode=True, sort_keys=False)
    )
    return task


def evaluate(settings, output):
    # GT 仅在独立的完成后评价命令中加载，不进入准备配置、工具或策略。
    from evaluation.ground_truth import load_ground_truth
    from evaluation.system_metrics import evaluate_run

    attacks, starts = load_ground_truth(
        settings["evaluation"]["source_metadata"], settings["partition"]
    )
    universe = json.loads(Path(settings["evaluation"]["universe"]).read_text())
    if isinstance(universe, dict):
        if file_hash(universe["path"]) != universe["hash"]:
            raise ValueError("evaluation universe changed")
        universe = json.loads(Path(universe["path"]).read_text())
    alerts = json.loads((output / "final_alerts.json").read_text())
    history = [
        json.loads(line)
        for line in (output / "alert_history.jsonl").read_text().splitlines()
        if line.strip()
    ]
    usage = json.loads((output / "resource_usage.json").read_text())
    result = evaluate_run(universe, attacks, alerts, history, starts, usage)
    manifest = json.loads((output / "manifest.json").read_text())
    result["metadata"] = {
        "partition": settings["partition"],
        "seed": settings["seed"],
        "detector_seed": settings["detector_seed"],
        "run_status": manifest["status"],
        "purpose": "agent_train_diagnostic",
        "evaluation_period": "full_fixed_test_graph_population",
    }
    atomic_json(output / "metrics.json", result, indent=2)
    return result["node"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "evaluate"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--knowledge", type=Path)
    parser.add_argument("--tool-uid", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    if args.command == "prepare":
        if args.job is None or args.knowledge is None or args.tool_uid is None:
            parser.error("prepare requires --job, --knowledge and --tool-uid")
        print(
            prepare(
                settings, args.job.resolve(), args.knowledge.resolve(), args.tool_uid
            ).run_id
        )
    else:
        if args.output is None:
            parser.error("evaluate requires --output")
        print(json.dumps(evaluate(settings, args.output)))


if __name__ == "__main__":
    main()
