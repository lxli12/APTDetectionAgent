"""教师轨迹生成、批次计划与失败恢复。"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import argparse
import fcntl
import json

import yaml

from apt_agent.loop import AgentRunner
from apt_agent.policy import APIClient
from env.schemas import AGENT_WINDOW_NS, EpisodeTask
from learning.sft_dataset import trace_to_decisions
from learning.trajectory_generation.filter import select_corpus, version_inventory
from preprocessing.datasets import source_TRAIN as TRAIN
from storage import atomic_json, canonical, digest, file_hash

# 提供教师轨迹生成、批处理、语料筛选和 SFT 导出命令。


# 解析轨迹子命令并调度生成、选择、审阅或转换步骤。
def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate")
    generate.add_argument("--config", required=True)
    generate.add_argument("--output", required=True)
    generate.add_argument("--resume", action="store_true")
    batch = sub.add_parser("batch")
    batch.add_argument("--protocol", required=True)
    batch.add_argument("--episodes", required=True)
    batch.add_argument("--output", required=True)
    batch.add_argument("--execute", action="store_true")
    batch.add_argument("--resume", action="store_true")
    batch.add_argument("--max-attempts", type=int)
    select = sub.add_parser("select")
    select.add_argument("--candidates", required=True)
    select.add_argument(
        "--stage", choices=["pilot-500", "scale-1000", "full-1500"], required=True
    )
    select.add_argument("--output", required=True)
    select.add_argument(
        "--reviewer-type", choices=["human", "assistant"], default="human"
    )
    select.add_argument("--review-count", type=int, default=32)
    select.add_argument("--review-seed", type=int, default=11)
    select.add_argument("--review-receipt")
    select.add_argument("--evaluator-socket", required=True)
    select.add_argument("--evaluator-uid", type=int, required=True)
    checkpoint = sub.add_parser("checkpoint")
    checkpoint.add_argument("--run", required=True)
    checkpoint.add_argument("--state-hash", required=True)
    checkpoint.add_argument("--output", required=True)
    construct = sub.add_parser("construct")
    construct.add_argument("--checkpoints", required=True)
    construct.add_argument(
        "--constructor",
        choices=[
            "calendar_monitor",
            "detector_candidate_triage",
            "case_continuation",
            "deferred_wakeup",
            "multi_case_queue",
            "protocol_recovery",
        ],
        required=True,
    )
    construct.add_argument("--rank-limit", type=int, default=10)
    construct.add_argument("--output", required=True)
    args = parser.parse_args()
    # 处理批次计划与配对教师执行命令。
    if args.command == "batch":

        protocol = yaml.safe_load(Path(args.protocol).read_text())
        episodes = json.loads(Path(args.episodes).read_text())
        plan = plan_batch(protocol, episodes, args.output)
        if not args.execute:
            print(json.dumps(plan, indent=2))
        else:
            report = execute_batch(plan, args.output, args.resume, args.max_attempts)
            print(
                json.dumps(
                    {
                        "complete": report["complete"],
                        "jobs": len(report["jobs"]),
                        "accepted_corpus": False,
                    }
                )
            )
            if not report["complete"]:
                raise SystemExit(2)
        return
    # 根据所选公开构造器生成训练任务。
    if args.command == "construct":

        paths = json.loads(Path(args.checkpoints).read_text())
        if args.constructor == "detector_candidate_triage":
            rows = [
                row
                for path in paths
                for row in detector_candidate_tasks(path, args.rank_limit)
            ]
        elif args.constructor == "calendar_monitor":
            rows = [continuation(path, args.constructor) for path in paths]
        else:
            rows = list(checkpoint_tasks(paths, args.constructor))
        for index, row in enumerate(rows):
            row["task"]["run_id"] = (
                "attempt-" + row["task_family_id"][3:19] + "-" + str(index)
            )
        atomic_json(args.output, rows)
        return
    if args.command == "checkpoint":
        from env.trace import export_checkpoint

        print(export_checkpoint(args.run, args.state_hash, args.output))
        return
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # 分派单次生成、语料选择、审阅与 SFT 导出。
    if args.command == "generate":

        cfg = yaml.safe_load(Path(args.config).read_text())
        run_attempt(cfg, out, resume=args.resume)
    else:
        candidates = [
            json.loads(Path(p).read_text())
            for p in json.loads(Path(args.candidates).read_text())
        ]
        from learning.trajectory_generation.filter import QUOTAS, MINIMUM

        accepted, manifest = select_corpus(
            candidates,
            args.stage,
            digest(
                {
                    "quotas": QUOTAS,
                    "minimum": MINIMUM,
                    "trajectory_review": {
                        "count": (
                            args.review_count
                            if args.reviewer_type == "human"
                            else "all"
                        ),
                        "reviewer_type": args.reviewer_type,
                        "seed": args.review_seed,
                    },
                }
            ),
            args.evaluator_socket,
            args.evaluator_uid,
        )
        atomic_json(out / "corpus_manifest.json", manifest)
        with (out / "decisions.jsonl").open("w") as f:
            for trajectory in accepted:
                for sample in trace_to_decisions(trajectory):
                    f.write(canonical(sample) + "\n")
        from learning.trajectory_generation.filter import (
            review_packet,
            pending_receipt,
        )
        from learning.trajectory_generation.filter import verify_corpus_review

        packet = review_packet(
            accepted, manifest, args.review_count, args.review_seed, args.reviewer_type
        )
        atomic_json(out / "review-packet.json", packet)
        atomic_json(out / "review-receipt.template.json", pending_receipt(packet))
        manifest["trajectory_review"] = {
            "packet": packet,
            "status": "pending",
            "human_reviewed": False,
        }
        if args.review_receipt:
            manifest["trajectory_review"]["receipt"] = json.loads(
                Path(args.review_receipt).read_text()
            )
            manifest["trajectory_review"]["receipt_hash"] = verify_corpus_review(
                manifest
            )
            manifest["trajectory_review"]["status"] = "approved"
            manifest["trajectory_review"]["human_reviewed"] = (
                args.reviewer_type == "human"
            )
            manifest["complete"] = manifest["programmatic_complete"]
        manifest["decisions_hash"] = file_hash(out / "decisions.jsonl")
        atomic_json(out / "corpus_manifest.json", manifest)
        if not manifest["complete"]:
            raise SystemExit(
                "Corpus quotas or trajectory review remain incomplete; no formal training release"
            )


# 使用统一调查循环生成教师轨迹并支持校验后的分支重执行。

generator_TEACHERS = {
    "qwen35": "Qwen3.5-397B-A17B",
    "deepseek4pro": "DeepSeek-V4-Pro",
}


# 在训练分区中调用指定教师执行完整调查。
def generate(
    task,
    teacher,
    provider,
    env,
    output,
    context_builder=None,
    source_checkpoint=None,
    resume=False,
):
    if task.partition not in TRAIN or task.split_role != "agent_train":
        raise ValueError("teacher generation cannot run Agent-Test")
    if (
        teacher not in generator_TEACHERS
        or provider["model"] != generator_TEACHERS[teacher]
    ):
        raise ValueError("teacher model mismatch")
    # A single client owns the complete reset-to-close attempt.
    policy = APIClient(**provider, seed=task.seed)
    result = AgentRunner(env, policy, output, context_builder).run(
        task, resume=resume, source_checkpoint=source_checkpoint
    )
    result["teacher"] = {
        "family": teacher,
        "snapshot": provider["snapshot"],
        "version_kind": provider.get("version_kind", "provider_snapshot"),
        "model": provider["model"],
    }
    if not result["environment"]["counters"]["done"]:
        raise ValueError("incomplete teacher rollout")
    return result


# 从已验证的决策前快照替换动作并重新执行后续轨迹。
def revise_and_reexecute(runner, task, checkpoint, corrected_action):
    """Branch from an integrity-checked pre-decision snapshot, reexecute all suffix."""
    from env.schemas import DecisionEnvelope
    from storage import digest, atomic_json, canonical

    DecisionEnvelope.model_validate(corrected_action)
    bundle = json.loads(Path(checkpoint).read_text())
    state = bundle["state"]
    prefix = bundle["source_spans"]
    if digest(state) != bundle["state_hash"]:
        raise ValueError("review checkpoint changed")
    if state["environment"]["task"] != task.model_dump():
        raise ValueError("review task mismatch")
    from env.trace import validate_trace

    validate_trace(prefix)
    if len(prefix) != state["trace_sequence"]:
        raise ValueError("review must start after a complete decision")
    output = Path(runner.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("review reexecution needs a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "spans.jsonl").open("w") as f:
        for span in prefix:
            f.write(canonical(span) + "\n")
    atomic_json(output / "checkpoint.json", state)
    runner.policy.first_corrected_decision = corrected_action
    return runner.run(task, resume=True)


# 依据公开日历、检测线索与检查点构建训练任务族。

# 限定公开训练任务支持的构造方式。
CONSTRUCTORS = {
    "calendar_monitor",
    "detector_candidate_triage",
    "case_continuation",
    "deferred_wakeup",
    "multi_case_queue",
    "protocol_recovery",
}


# 由分区、时间边界及初始状态生成稳定任务族身份。
def task_family(
    partition,
    start_ns,
    end_ns,
    visible_until_exclusive,
    environment_hash,
    memory_hash,
    constructor_version="1",
):
    if partition not in TRAIN:
        raise ValueError("teacher tasks restricted to Agent-Train")
    return (
        "TF-"
        + digest(
            {
                "partition": partition,
                "stream_start": start_ns,
                "stream_end": end_ns,
                "initial_visible_until_exclusive": visible_until_exclusive,
                "environment_hash": environment_hash,
                "memory_hash": memory_hash,
                "constructor_version": constructor_version,
            }
        )[7:]
    )


# 按对齐的公开日历窗口生成训练任务。
def calendar_tasks(
    partition, start_ns, end_ns, length_ns, initial_snapshot, warm_starts=None
):
    if (
        partition not in TRAIN
        or length_ns <= 0
        or start_ns >= end_ns
        or any(v % AGENT_WINDOW_NS for v in (start_ns, end_ns, length_ns))
    ):
        raise ValueError("invalid public calendar")
    warm_starts = warm_starts or {}
    # 按固定长度切分公开日历，后续片段要求对应热启动状态。
    for start in range(start_ns, end_ns, length_ns):
        stop = min(start + length_ns, end_ns)
        if start != start_ns:
            if start not in warm_starts:
                raise ValueError(
                    "later calendar episode requires real replay warm-up checkpoint"
                )
            yield continuation(warm_starts[start], "calendar_monitor", end_ns=stop)
        else:
            yield {
                "partition": partition,
                "start_ns": start,
                "end_ns": stop,
                "constructor": "calendar_monitor",
                "task_family_id": task_family(
                    partition,
                    start,
                    stop,
                    start,
                    initial_snapshot["environment_hash"],
                    initial_snapshot["memory_hash"],
                ),
            }


# 从已验证检查点构造保持来源身份的续跑任务。
def continuation(checkpoint_path, constructor, run_id=None, end_ns=None):
    from env.trace import load_checkpoint

    if constructor not in CONSTRUCTORS:
        raise ValueError("invalid continuation type")
    bundle = load_checkpoint(checkpoint_path)
    state = bundle["state"]
    task = dict(state["environment"]["task"])
    memory = state["memory"]
    if task["partition"] not in TRAIN:
        raise ValueError("teacher continuation cannot use Agent-Test")
    visible = state["visible_until_exclusive"]
    if end_ns is not None:
        task["end_ns"] = end_ns
    if task["end_ns"] <= visible:
        raise ValueError("continuation needs future public stream")
    if run_id is not None:
        task["run_id"] = run_id
    env_ref = state["environment"].get("worker_state_ref") or digest(
        state["environment"]
    )
    task.update(
        source_checkpoint_hash=digest(bundle),
        initial_environment_ref=env_ref,
        initial_memory_hash=digest(memory),
        initial_visible_until_exclusive=visible,
    )
    from env.schemas import EpisodeTask

    task = EpisodeTask.model_validate(task).model_dump()
    return {
        "task": task,
        "constructor": constructor,
        "source_checkpoint": str(Path(checkpoint_path).resolve()),
        "task_family_id": task_family(
            task["partition"],
            task["start_ns"],
            task["end_ns"],
            visible,
            bundle["environment_hash"],
            bundle["memory_hash"],
        ),
    }


# 根据检查点中的高分异常卡构建候选调查任务。
def detector_candidate_tasks(checkpoint_path, rank_limit):
    from env.trace import load_checkpoint

    if rank_limit < 1:
        raise ValueError("rank limit must be positive")
    bundle = load_checkpoint(checkpoint_path)
    cards = sorted(
        bundle["state"]["memory"]["anomalies"].values(),
        key=lambda c: (-c["raw_score"], c["anomaly_id"]),
    )[:rank_limit]
    for card in cards:
        task = continuation(checkpoint_path, "detector_candidate_triage")
        yield {
            **task,
            "initial_anomaly_id": card["anomaly_id"],
            "initial_seed_uuids": card["node_uuids"],
        }


# 筛选满足指定构造条件的检查点并生成续跑任务。
def checkpoint_tasks(checkpoint_paths, constructor):
    from env.trace import load_checkpoint

    # 筛选符合续跑构造条件的检查点。
    for path in checkpoint_paths:
        bundle = load_checkpoint(path)
        memory = bundle["state"]["memory"]
        if constructor == "deferred_wakeup" and not any(
            c["status"] == "deferred"
            and (c["wake_triggers"] or c["review_at"] is not None)
            for c in memory["cases"].values()
        ):
            continue
        if (
            constructor == "multi_case_queue"
            and len(
                [
                    c
                    for c in memory["cases"].values()
                    if c["status"] not in ("closed_benign", "merged")
                ]
            )
            < 2
        ):
            continue
        if constructor == "case_continuation" and not memory["cases"]:
            continue
        if (
            constructor == "protocol_recovery"
            and bundle["source_spans"][-1]["payload"]["result"]["status"] == "ok"
        ):
            continue
        yield continuation(path, constructor)


# 按冻结的双教师协议规划配对尝试、续跑回执和版本记录。


# 校验训练任务并确定其公开任务族身份。
def family_for(config):
    task = EpisodeTask.model_validate(config["task"])
    if task.partition not in TRAIN or task.split_role != "agent_train":
        raise ValueError("teacher batch cannot access Agent-Test")
    checkpoint = config.get("source_checkpoint")
    if task.source_checkpoint_hash:
        if not checkpoint:
            raise ValueError("continuation checkpoint required")
        row = continuation(
            checkpoint,
            config.get("constructor", "calendar_monitor"),
            end_ns=task.end_ns,
        )
        for name in (
            "source_checkpoint_hash",
            "initial_environment_ref",
            "initial_memory_hash",
            "initial_visible_until_exclusive",
        ):
            if row["task"][name] != getattr(task, name):
                raise ValueError("task initial state differs from real checkpoint")
        if (
            row["task"]["partition"] != task.partition
            or row["task"]["start_ns"] != task.start_ns
        ):
            raise ValueError("continuation changes public stream")
        family = row["task_family_id"]
    else:
        if checkpoint:
            raise ValueError("checkpoint not pinned by task")
        # Sampling seeds, budgets, run IDs and teacher names cannot create families.
        from apt_agent.memory import MemoryController

        memory = MemoryController("family-initial-state", task.partition).snapshot()
        family = task_family(
            task.partition,
            task.start_ns,
            task.end_ns,
            task.start_ns,
            digest(
                {
                    "partition": task.partition,
                    "host": task.host,
                    "resources": task.resource_hashes,
                }
            ),
            digest(memory),
        )
    if config.get("task_family_id", family) != family:
        raise ValueError("supplied family identity differs from public initial state")
    return family


# 为每个任务族生成确定性的双教师配对执行计划。
def plan_batch(protocol, episodes, output):
    if (
        protocol.get("mixture_unit") != "complete_attempt"
        or protocol.get("family_assignment") != "paired"
        or protocol.get("teacher_weights") != {key: 0.5 for key in generator_TEACHERS}
        or set(protocol.get("providers", {})) != set(generator_TEACHERS)
    ):
        raise ValueError(
            "this batch runner requires the frozen paired two-teacher protocol"
        )
    if not episodes:
        raise ValueError("nonempty public episode list required")
    root = Path(output).resolve()
    protocol_hash = digest(protocol)
    jobs, worker_tasks, seen = [], {}, set()
    # 按任务族为两个教师生成独立但可比较的运行尝试。
    for episode in episodes:
        if set(episode) - {
            "task",
            "environment",
            "context_budget",
            "source_checkpoint",
            "task_family_id",
            "constructor",
        }:
            raise ValueError("episode contains unsupported fields")
        env = episode["environment"]
        if (
            set(env) != {"worker_socket", "worker_uid"}
            or not Path(env["worker_socket"]).is_absolute()
            or type(env["worker_uid"]) is not int
            or env["worker_uid"] <= 0
        ):
            raise ValueError("batch teacher requires an isolated tool worker")
        family = family_for(episode)
        task = EpisodeTask.model_validate(episode["task"])
        source_identity = {k: v for k, v in task.model_dump().items() if k != "run_id"}
        signature = digest(source_identity)
        if signature in seen:
            raise ValueError("duplicate episode/seed in batch")
        seen.add(signature)
        for teacher in sorted(generator_TEACHERS):
            provider = deepcopy(protocol["providers"][teacher])
            if provider["model"] != generator_TEACHERS[teacher] or "seed" in provider:
                raise ValueError("provider identity/seed must follow task protocol")
            policy = APIClient(**provider, seed=task.seed)
            run_id = (
                "teacher-"
                + digest(
                    {
                        "episode": signature,
                        "protocol": protocol_hash,
                        "teacher": teacher,
                    }
                )[7:31]
            )
            config = {
                **deepcopy(episode),
                "task": {**task.model_dump(), "run_id": run_id},
                "task_family_id": family,
                "teacher": teacher,
                "provider": provider,
                "protocol_hash": protocol_hash,
            }
            jobs.append(
                {
                    "run_id": run_id,
                    "root": str(root / run_id),
                    "policy_hash": policy.policy_hash,
                    "config": config,
                    "config_hash": digest(config),
                }
            )
            worker_tasks.setdefault(env["worker_socket"], []).append(config["task"])
    for tasks in worker_tasks.values():
        first = tasks[0]
        if any(
            any(
                task[key] != first[key]
                for key in (
                    "partition",
                    "split_role",
                    "resource_hashes",
                    "budgets",
                    "tool_limits",
                )
            )
            for task in tasks
        ):
            raise ValueError(
                "each tool socket must own one frozen partition/resource/budget group"
            )
    body = {
        "schema_version": 1,
        "protocol_hash": protocol_hash,
        "jobs": jobs,
        "worker_tasks": worker_tasks,
    }
    return {**body, "plan_hash": digest(body)}


# 从实际模型调用记录汇总提供商版本及来源证据。


# 执行或恢复单次教师调查并保存质量与版本结果。
def run_attempt(config, output, resume=False):
    from env.environment import create_environment as build_environment
    from apt_agent.context import ContextBuilder
    from evaluation.system_metrics import read_completed_run
    from learning.trajectory_generation.filter import assess

    task = EpisodeTask.model_validate(config["task"])
    if task.split_role != "agent_train" or task.partition not in TRAIN:
        raise ValueError("teacher attempt requires Agent-Train")
    if (
        config["teacher"] not in generator_TEACHERS
        or config["provider"]["model"] != generator_TEACHERS[config["teacher"]]
    ):
        raise ValueError("teacher identity mismatch")
    family_for(config)  # also validate single-attempt family identity
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    teacher_identity = {
        "family": config["teacher"],
        "model": config["provider"]["model"],
        "snapshot": config["provider"]["snapshot"],
        "version_kind": config["provider"].get("version_kind", "provider_snapshot"),
    }
    identity = {
        "teacher": teacher_identity,
        "task_family_id": config["task_family_id"],
        "protocol_hash": config.get("protocol_hash"),
        "config_hash": digest(config),
        "task": task.model_dump(),
        "policy_hash": APIClient(**config["provider"], seed=task.seed).policy_hash,
    }
    stamp = root / "attempt.json"
    if stamp.exists():
        if not resume or json.loads(stamp.read_text()) != identity:
            raise ValueError("existing attempt requires resume with unchanged inputs")
    else:
        if any(root.iterdir()):
            raise ValueError("attempt directory is not empty")
        atomic_json(stamp, identity)
    if (root / "manifest.json").exists():
        run = read_completed_run(root)
        manifest, spans = run["manifest"], run["spans"]
        if (
            manifest["task"] != identity["task"]
            or manifest["policy_hash"] != identity["policy_hash"]
        ):
            raise ValueError("completed attempt differs from batch plan")
    else:
        if (
            resume
            and (root / "spans.jsonl").exists()
            and not (root / "checkpoint.json").exists()
        ):
            raise ValueError(
                "incomplete first decision lacks a durable checkpoint; preserve and inspect"
            )
        env = build_environment(config["environment"], task)
        try:
            if not env.adapter.production:
                raise ValueError("teacher generation requires real data")
            generate(
                task,
                config["teacher"],
                config["provider"],
                env,
                root,
                ContextBuilder(config.get("context_budget", 65536)),
                source_checkpoint=config.get("source_checkpoint"),
                resume=resume,
            )
        finally:
            env.adapter.close()
        run = read_completed_run(root)
        manifest, spans = run["manifest"], run["spans"]
    if manifest.get("production_data") is not True:
        raise ValueError("cannot publish a fixture as a production candidate")
    try:
        quality = assess(spans)
    except (ValueError, KeyError, TypeError):
        quality = {"accepted": False, "reason": "trace_or_quality_validation_failed"}
    candidate = {
        "run_path": str(root.resolve()),
        "trajectory_id": task.run_id,
        "task_family_id": config["task_family_id"],
        "partition": task.partition,
        "teacher": teacher_identity,
        "spans": spans,
        "production_data": True,
        "termination_reason": manifest["termination_reason"],
        "evaluation_verified": False,
        "evaluation_receipt": None,
        "protocol_hash": config.get("protocol_hash"),
        "config_hash": identity["config_hash"],
        "programmatic_quality": quality,
        "version_inventory": version_inventory(spans),
    }
    atomic_json(root / "candidate.json", candidate)
    return candidate


# 校验批计划并在进程锁下执行未完成的教师尝试。
def execute_batch(plan, output, resume=False, max_attempts=None):
    body = {k: v for k, v in plan.items() if k != "plan_hash"}
    if digest(body) != plan.get("plan_hash"):
        raise ValueError("batch plan checksum mismatch")
    if max_attempts is not None and (type(max_attempts) is not int or max_attempts < 1):
        raise ValueError("positive maximum attempts required")
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for job in plan["jobs"]:
        if (
            Path(job["root"]).parent != root
            or job["config_hash"] != digest(job["config"])
            or job["run_id"] != job["config"]["task"]["run_id"]
        ):
            raise ValueError("batch job identity/path changed")
    # 在批次锁内核验并执行任务，保留续跑及失败记录。
    with (root / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = root / "batch-plan.json"
        if saved.exists():
            if not resume or json.loads(saved.read_text()) != plan:
                raise ValueError("resume requires the same frozen batch plan")
        atomic_json(saved, plan)
        states, paths, attempted = [], [], 0
        for job in plan["jobs"]:
            target = Path(job["root"])
            # Completed candidates are independently re-read/hashed on every resume.
            already_complete = (target / "candidate.json").exists()
            if (
                not already_complete
                and max_attempts is not None
                and attempted >= max_attempts
            ):
                states.append({"run_id": job["run_id"], "status": "pending"})
                continue
            if not already_complete:
                attempted += 1
            try:
                result = run_attempt(job["config"], target, resume=resume)
                paths.append(str(target / "candidate.json"))
                states.append(
                    {
                        "run_id": job["run_id"],
                        "status": "completed",
                        "candidate_hash": file_hash(paths[-1]),
                        "programmatic_accepted": result["programmatic_quality"][
                            "accepted"
                        ],
                        "version_inventory": result["version_inventory"],
                    }
                )
            except Exception as exc:
                states.append(
                    {
                        "run_id": job["run_id"],
                        "status": "failed",
                        "error_type": type(exc).__name__,
                    }
                )
            atomic_json(
                root / "batch-progress.json",
                {
                    "plan_hash": plan["plan_hash"],
                    "jobs": states,
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "accepted_corpus": False,
                },
            )
            atomic_json(root / "candidates.json", paths)
        report = {
            "plan_hash": plan["plan_hash"],
            "jobs": states,
            "complete": all(row["status"] == "completed" for row in states),
            "accepted_corpus": False,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_json(root / "batch-progress.json", report)
        atomic_json(root / "candidates.json", paths)
        return report


if __name__ == "__main__":
    main()
