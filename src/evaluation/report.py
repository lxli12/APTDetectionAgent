"""实验评价编排、跨运行汇总和报告。"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
import argparse
import json

from env.trace import read_investigation, read_trace_document, run_metadata_path
from evaluation.detection_metrics import ratio, confusion_metrics
from evaluation.ground_truth import load_ground_truth
from evaluation.investigation_metrics import (
    _history_by_lineage,
    evaluate_run,
    evaluate_node_submission,
)
from evaluation.system_metrics import summarize_usage
from storage import atomic_json, digest, file_hash


def build_report(config):
    partitions, seeds = config["partitions"], config["seeds"]
    if (
        not partitions
        or not seeds
        or len(set(partitions)) != len(partitions)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("prespecified partition/seed sets must be nonempty and unique")
    expected = {(partition, seed) for partition in partitions for seed in seeds}
    groups, inputs = defaultdict(dict), []
    # 加载每次运行并校验实验身份、分区和种子归属。
    for row in config["runs"]:
        key = (row["configuration"], row["execution_profile"])
        if row["execution_profile"] not in {"cold_integrated", "warm_cached"}:
            raise ValueError(
                "cold_integrated/warm_cached profile must be recorded explicitly"
            )
        identity = row["partition"], row["seed"]
        if identity not in expected or identity in groups[key]:
            raise ValueError("duplicate or unregistered partition/seed result")
        path = Path(row["metrics"])
        result = json.loads(path.read_text())
        metadata = result["metadata"]
        if (metadata["partition"], metadata["seed"]) != identity or metadata[
            "freeze_hash"
        ] != config["freeze_hash"]:
            raise ValueError("metric identity differs from report grid/freeze")
        profile = metadata.get("execution_profile")
        if profile != key[1] or metadata.get("warm_cached") is not (
            profile == "warm_cached"
        ):
            raise ValueError("report profile differs from measured run metadata")
        if not metadata.get("hardware_profile") or not metadata.get(
            "concurrency_profile"
        ):
            raise ValueError("report requires frozen hardware/concurrency identity")
        streaming = result.get("streaming", {})
        if streaming and any(
            streaming.get(k) != metadata[k]
            for k in (
                "execution_profile",
                "warm_cached",
                "hardware_profile",
                "concurrency_profile",
            )
        ):
            raise ValueError("efficiency metadata differs from recorded telemetry")
        groups[key][identity] = result
        inputs.append(
            {
                "configuration": key[0],
                "execution_profile": key[1],
                "partition": identity[0],
                "seed": identity[1],
                "metrics_hash": file_hash(path),
            }
        )
    output = []
    # 检查配置网格完整性后分别聚合分区和种子统计。
    for (name, cache), results in sorted(groups.items()):
        if set(results) != expected:
            raise ValueError(
                "incomplete run grid; do not silently drop failures or choose best seeds"
            )
        identities = {
            digest(
                {
                    k: value["metadata"][k]
                    for k in (
                        "execution_profile",
                        "hardware_profile",
                        "concurrency_profile",
                    )
                }
            )
            for value in results.values()
        }
        if len(identities) != 1:
            raise ValueError(
                "hardware/concurrency changed within one report configuration"
            )
        node_only = {value["metadata"]["node_only"] for value in results.values()}
        if len(node_only) != 1:
            raise ValueError("baseline capabilities differ within one configuration")
        per_seed = {
            str(seed): aggregate_partitions(
                [results[(partition, seed)] for partition in partitions]
            )
            for seed in seeds
        }
        per_partition = {
            partition: aggregate_seeds(
                {str(seed): results[(partition, seed)] for seed in seeds}
            )
            for partition in partitions
        }
        output.append(
            {
                "configuration": name,
                "execution_profile": cache,
                "warm_cached": cache == "warm_cached",
                "efficiency_table": (
                    "main" if cache == "cold_integrated" else "extension"
                ),
                "per_partition_across_seeds": per_partition,
                "per_seed_partition_aggregate": per_seed,
                "across_seeds": aggregate_seeds(per_seed),
            }
        )
    if not output:
        raise ValueError("empty report grid")
    return {
        "freeze_hash": config["freeze_hash"],
        "partitions": partitions,
        "seeds": seeds,
        "std_ddof": 0,
        "cold_integrated": [
            row for row in output if row["execution_profile"] == "cold_integrated"
        ],
        "warm_cached": [
            row for row in output if row["execution_profile"] == "warm_cached"
        ],
        "inputs": inputs,
    }


def report_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate system performance, investigation outcomes and detection delays"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    atomic_json(args.output, build_report(json.loads(args.config.read_text())))


def read_completed_run(path):
    root = Path(path)
    names = (
        (
            "run.json",
            "events.jsonl" if (root / "events.jsonl").exists() else "trace.json",
            "investigation.json",
        )
        if (root / "run.json").exists()
        else (
            "manifest.json",
            "spans.jsonl",
            "final_alerts.json",
            "alert_history.jsonl",
            "provisional_snapshots.jsonl",
            "knowledge_cards.jsonl",
        )
    )
    for name in names:
        source = root / name
        if source.is_symlink() or not source.is_file():
            raise ValueError("run requires regular completed artifacts")
    hashes = {name: file_hash(root / name) for name in names}
    manifest = json.loads(run_metadata_path(root).read_text())
    task = manifest["task"]
    if manifest.get("status") == "failed":
        raise ValueError("failed execution cannot be used as a completed rollout")
    if task["split_role"] != "agent_train" or manifest.get("done") is not True:
        raise ValueError("training signals require completed Agent-Train rollouts")
    if not manifest.get("policy_hash") or not manifest.get("termination_reason"):
        raise ValueError("missing completed run identity")
    ablations = manifest.get("ablations")
    if (
        not isinstance(ablations, dict)
        or set(ablations) != {"disable_knowledge", "disable_memory", "disable_detector"}
        or any(type(v) is not bool for v in ablations.values())
    ):
        raise ValueError("completed run requires explicit ablation identity")
    resources = {
        **task["resource_hashes"],
        "policy": manifest["policy_hash"],
        "ablations": digest(ablations),
    }
    known_knowledge, tool_result = {}, None
    spans, previous, decisions, snapshots = [], None, [], []
    initial_incidents, initial_state = [], None
    pending = None
    context = None
    # 顺序验证跨度链并重建实际执行的状态和卡片来源。
    trace_path = root / (
        "events.jsonl"
        if (root / "events.jsonl").exists()
        else "trace.json" if (root / "trace.json").exists() else "spans.jsonl"
    )
    for row in read_trace_document(trace_path)["events"]:
        body = {key: value for key, value in row.items() if key != "span_hash"}
        if (
            row["sequence_id"] != len(spans) + 1
            or row["previous_hash"] != previous
            or row["span_hash"] != digest(body)
            or row["rollout_id"] != task["run_id"]
            or row["resource_refs"] != resources
        ):
            raise ValueError("span integrity or resource identity mismatch")
        if row["kind"] == "initial_state":
            state = row["payload"]
            if (
                spans
                or initial_state is not None
                or not task.get("source_checkpoint_hash")
            ):
                raise ValueError("unexpected warm-start initial state")
            memory = state["memory"]
            if (
                state["source_checkpoint_hash"] != task["source_checkpoint_hash"]
                or state["source_memory_hash"] != task["initial_memory_hash"]
                or state["initial_memory_hash"] != digest(memory)
                or state["visible_until_exclusive"]
                != task["initial_visible_until_exclusive"]
                or memory["run_id"] != task["run_id"]
                or memory["partition"] != task["partition"]
            ):
                raise ValueError("warm-start source/memory identity mismatch")
            initial_incidents = [
                case["provisional_malicious_nodes"]
                for case in memory["cases"].values()
                if case["provisional_malicious_nodes"]
                and case["status"]
                not in ("closed_benign", "closed_inconclusive", "merged")
            ]
            if state["initial_incidents"] != initial_incidents:
                raise ValueError("initial incidents differ from public warm memory")
            known_knowledge = dict(memory.get("knowledge", {}))
            from env.schemas import KnowledgeCard

            for key, card in known_knowledge.items():
                if KnowledgeCard.model_validate(
                    card
                ).knowledge_id != key or not resources.get("knowledge_manifest_hash"):
                    raise ValueError("invalid warm-start knowledge identity")
            initial_state = state
        elif row["kind"] == "decision_start":
            if pending is not None:
                raise ValueError("incomplete decision boundary")
            pending = row["span_id"]
            context = row["payload"].get("context")
            tool_result = None
        elif row["kind"] == "decision_end":
            if pending is None or row["parent_span_id"] != pending:
                raise ValueError("decision end has no matching start")
            decision = dict(row["payload"])
            if "context_ref" in decision:
                if decision["context_ref"] != pending or context is None:
                    raise ValueError("decision refers to a missing context")
                decision["context"] = context
            decisions.append(decision)
            pending = None
        elif row["kind"] == "tool":
            if (
                pending is None
                or row["parent_span_id"] != pending
                or tool_result is not None
            ):
                raise ValueError("invalid knowledge producer boundary")
            tool_result = row["payload"]
        elif row["kind"] == "cards":
            cards = row["payload"].get("knowledge", [])
            result = tool_result or {}
            if pending is None or row["parent_span_id"] != pending:
                raise ValueError("cards outside decision")
            if [c["knowledge_id"] for c in cards] != result.get(
                "knowledge_card_ids", []
            ):
                raise ValueError("knowledge IDs differ from tool result")
            payload = {
                c["knowledge_id"]: c
                for c in result.get("payload", {}).get("knowledge_cards", [])
            }
            from env.schemas import KnowledgeCard

            for card in cards:
                key = KnowledgeCard.model_validate(card).knowledge_id
                if (
                    result.get("status") != "ok"
                    or not resources.get("knowledge_manifest_hash")
                    or payload.get(key) != card
                ):
                    raise ValueError("fabricated knowledge card span")
                if key in known_knowledge:
                    if known_knowledge[key] != card:
                        raise ValueError("immutable knowledge changed")
                elif card["produced_by_call_id"] != result["call_id"] or result[
                    "tool_name"
                ] not in {
                    "search_attack_knowledge",
                    "get_attack_object",
                    "expand_attack_relations",
                }:
                    raise ValueError("invalid knowledge producer")
                known_knowledge[key] = card
        elif row["kind"] == "memory_transaction":
            snapshot = row["payload"].get("provisional")
            if snapshot is not None:
                if pending is None or snapshot["decision_index"] != len(decisions):
                    raise ValueError("provisional snapshot belongs to another decision")
                snapshots.append(snapshot)
        previous = row["span_hash"]
        spans.append(row)
    if pending is not None or not decisions:
        raise ValueError("rollout has incomplete or empty decisions")
    if task.get("source_checkpoint_hash") and initial_state is None:
        raise ValueError("warm task lacks its pinned source memory")
    investigation = read_investigation(root)
    # 旧产物存在重复摘要时仍验证一致性；新格式直接使用唯一轨迹重建卡片。
    if (
        "provisional_snapshots" in investigation
        and investigation["provisional_snapshots"] != snapshots
    ):
        raise ValueError("provisional snapshots differ from executed trace")
    if "knowledge" in investigation:
        written_knowledge = investigation["knowledge"]
        if (
            len(written_knowledge) != len(known_knowledge)
            or {c["knowledge_id"]: c for c in written_knowledge} != known_knowledge
        ):
            raise ValueError("knowledge artifact differs from executed trace")
    history = investigation["alert_history"]
    grouped = _history_by_lineage(history)
    alerts = investigation["alerts"]
    expected = {
        key: rows[-1] for key, rows in grouped.items() if rows[-1]["status"] == "active"
    }
    if (
        len(alerts) != len(expected)
        or {row["alert_id"]: row for row in alerts} != expected
    ):
        raise ValueError("final alerts differ from executed version history")
    if any(
        file_hash(root / name) != expected_hash
        for name, expected_hash in hashes.items()
    ):
        raise ValueError("run changed during post-rollout evaluation")
    return {
        "manifest": manifest,
        "snapshots": snapshots,
        "alerts": alerts,
        "initial_incidents": initial_incidents,
        "decisions": decisions,
        "spans": spans,
        "artifact_hashes": hashes,
        "source_run_hash": digest(hashes),
    }


def evaluate_main():
    parser = argparse.ArgumentParser(
        description="Evaluate system performance, investigation outcomes and detection delays"
    )
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--partition")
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
    parser.add_argument(
        "--seed", type=int, help="Prespecified run seed for metric report identity"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.run and not args.usage:
        parser.error(
            "formal metric scoring requires --usage with execution profile identity"
        )
    if not args.run and (not args.partition or not args.submission):
        parser.error("metric scoring requires --partition and --submission")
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
    partition = run["manifest"]["task"]["partition"] if run else args.partition
    if run and args.partition and partition != args.partition:
        parser.error("run partition differs from --partition")
    from preprocessing.datasets import source_TEST as TEST

    freeze_hash = None
    knowledge_manifest_hash = None
    if partition in TEST:
        if not args.frozen_inventory:
            parser.error("Agent-Test scoring requires the test input manifest")
        from storage import require_test_inputs

        freeze_hash = require_test_inputs(args.frozen_inventory)
        frozen = json.loads(args.frozen_inventory.read_text())
        knowledge_manifest_hash = digest(
            json.loads(
                Path(frozen["resources"]["knowledge_manifest_hash"]["path"]).read_text()
            )
        )
    if not run and args.seed is None:
        parser.error("metric output requires the prespecified --seed")
    attacks, starts = load_ground_truth(args.upstream, partition, manifest)
    universe = json.loads(args.universe.read_text())
    submission = json.loads(args.submission.read_text()) if args.submission else None
    usage = json.loads(args.usage.read_text()) if args.usage else {}
    if not run:

        summarize_usage(usage)
        if not usage.get("execution_profile"):
            parser.error("usage must identify cold_integrated or warm_cached execution")
    if run:
        from evaluation.reward import training_signals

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
            "environment_version": "apt-stream-env-v1",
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
            "seed": args.seed,
            "node_only": args.node_only,
            "freeze_hash": freeze_hash,
            "knowledge_manifest_hash": knowledge_manifest_hash,
            "ground_truth_manifest_hash": digest(manifest),
            "universe_hash": file_hash(args.universe),
            "submission_hash": file_hash(args.submission),
        }
    atomic_json(args.output, result)


def mean_std(values):
    valid = [value for value in values if value is not None]
    return {
        "mean": mean(valid) if valid else None,
        "std": pstdev(valid) if valid else None,
        "n_valid": len(valid),
        "n_unavailable": len(values) - len(valid),
    }


def aggregate_partitions(results):
    """Combine one seed only; caller must never concatenate different seeds."""
    if not results:
        raise ValueError("at least one partition result is required")
    counts = {
        key: sum(result["node"][key] for result in results)
        for key in ("tp", "fp", "tn", "fn")
    }
    micro = confusion_metrics(**counts)
    macro = {
        key: mean_std([result["node"][key] for result in results])
        for key in ("precision", "recall", "f1", "accuracy", "mcc")
    }
    detected = sum(result["attack"]["detected"] for result in results)
    total = sum(result["attack"]["total"] for result in results)
    coverages = [
        row["node_coverage"] for result in results for row in result["per_attack"]
    ]
    output = {
        "partitions": len(results),
        "node_micro": micro,
        "node_macro": macro,
        "attack_micro": {
            "detected": detected,
            "total": total,
            "recall": ratio(detected, total),
            "macro_node_coverage": mean(coverages) if coverages else None,
        },
    }
    if all("alert_graph" in result for result in results):
        tp, fp, fn = [
            sum(result["alert_graph"][key] for result in results)
            for key in ("agtp", "agfp", "agfn")
        ]
        output["alert_graph_micro"] = {
            "agtp": tp,
            "agfp": fp,
            "agfn": fn,
            "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
        }
    return output


def aggregate_seeds(results_by_seed):
    """Summarize already computed metrics for a fixed experiment/partition set.

    Population standard deviation (ddof=0) is explicit and reproducible.
    No UUID sets are accepted, so best-of-k or union-of-seeds cannot occur.
    """
    if not results_by_seed:
        raise ValueError("at least one seed is required")

    # 将嵌套指标展平为可按路径聚合的数值项。
    def flatten(value, prefix=""):
        fields = {}
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(item, dict):
                fields.update(flatten(item, path))
            elif (
                item is None
                or isinstance(item, (int, float))
                and not isinstance(item, bool)
            ):
                fields[path] = item
        return fields

    records = [flatten(result) for result in results_by_seed.values()]
    keys = sorted(set().union(*(set(record) for record in records)))
    return {
        "seeds": sorted(results_by_seed, key=str),
        "std_ddof": 0,
        "metrics": {
            key: mean_std([record.get(key) for record in records]) for key in keys
        },
    }


def evaluate_agent_output(settings, output):
    # GT 仅在独立的完成后评价命令中加载，不进入准备配置、工具或策略。

    attacks, starts = load_ground_truth(
        settings["evaluation"]["source_metadata"], settings["partition"]
    )
    universe = json.loads(Path(settings["evaluation"]["universe"]).read_text())
    if isinstance(universe, dict):
        if file_hash(universe["path"]) != universe["hash"]:
            raise ValueError("evaluation universe changed")
        universe = json.loads(Path(universe["path"]).read_text())
    investigation = read_investigation(output)
    current = (
        json.loads((output / "metrics.json").read_text())
        if (output / "metrics.json").exists()
        else {}
    )
    usage = current.get("runtime")
    if usage is None:
        usage = json.loads((output / "resource_usage.json").read_text())
    result = evaluate_run(
        universe,
        attacks,
        investigation["alerts"],
        investigation["alert_history"],
        starts,
        usage,
    )
    manifest = json.loads(run_metadata_path(output).read_text())
    result["metadata"] = {
        "partition": settings["partition"],
        "seed": settings["seed"],
        "detector_seed": settings["detector_seed"],
        "run_status": manifest["status"],
        "purpose": "agent_train_diagnostic",
        "evaluation_period": "full_fixed_test_graph_population",
    }
    result.update(
        {
            key: current[key]
            for key in ("runtime", "tools", "api_cost_usd", "cost_note")
            if key in current
        }
    )
    result["evaluation_status"] = "complete"
    atomic_json(output / "metrics.json", result, indent=2)
    return result["node"]
