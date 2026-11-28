"""教师轨迹生成、批次计划与失败恢复。"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import json
import yaml
from pathlib import Path

from apt_detection_agent.agent.factory import (
    api_policy_identity,
    get_agent,
    get_environment,
    get_model,
)
from apt_detection_agent.agent.memory.memory import MemoryController
from apt_detection_agent.agent.memory.records import CLOSED_CASE_STATUSES
from apt_detection_agent.agent.runner import AgentRunner
from apt_detection_agent.agent.trace import (
    export_checkpoint,
    load_checkpoint,
    trace_path,
    run_metadata_path,
)
from apt_detection_agent.environment.windows import EpisodeTask
from apt_detection_agent.evaluation.eval_agent import read_completed_run
from apt_detection_agent.learning.dataset import (
    MINIMUM,
    QUOTAS,
    assess,
    pending_receipt,
    review_packet,
    select_corpus,
    trace_to_decisions,
    verify_corpus_review,
    version_inventory,
)
from apt_detection_agent.utils.configuration import (
    TRAIN_PARTITIONS,
    MethodPaths,
    experiment_root,
    WINDOW_NS,
    load_yaml,
    resolve_root_paths,
)
from apt_detection_agent.utils.storage import atomic_json, canonical, digest, file_hash

TEACHERS = {
    "qwen35": "Qwen3.5-397B-A17B",
    "deepseek4pro": "DeepSeek-V4-Pro",
}
CONSTRUCTORS = {
    "calendar_monitor",
    "case_continuation",
    "deferred_wakeup",
    "multi_case_queue",
    "protocol_recovery",
}


def plan_batch(protocol, episodes, output):
    """为每个公开训练任务生成两个教师的配对执行计划。"""
    if (
        protocol.get("mixture_unit") != "complete_attempt"
        or protocol.get("family_assignment") != "paired"
        or protocol.get("teacher_weights") != {key: 0.5 for key in TEACHERS}
        or set(protocol.get("providers", {})) != set(TEACHERS)
    ):
        raise ValueError(
            "this batch runner requires the frozen paired two-teacher protocol"
        )
    if not episodes:
        raise ValueError("nonempty public episode list required")
    root = Path(output).resolve()
    protocol_hash = digest(protocol)
    jobs, seen = [], set()
    # 按任务族为两个教师生成独立但可比较的运行尝试。
    for episode in episodes:
        if set(episode) - {
            "task",
            "environment",
            "context",
            "source_checkpoint",
            "task_family_id",
            "constructor",
            "memory",
            "ablations",
        }:
            raise ValueError("episode contains unsupported fields")
        family = family_for(episode)
        task = EpisodeTask.model_validate(episode["task"])
        source_identity = {k: v for k, v in task.model_dump().items() if k != "run_id"}
        signature = digest(source_identity)
        if signature in seen:
            raise ValueError("duplicate episode in batch")
        seen.add(signature)
        for teacher in sorted(TEACHERS):
            provider = deepcopy(protocol["providers"][teacher])
            context_options = provider.pop("context", episode.get("context", {}))
            if context_options.get("max_output_tokens") is not None:
                provider["max_tokens"] = context_options["max_output_tokens"]
            if provider["model"] != TEACHERS[teacher] or "seed" in provider:
                raise ValueError("provider identity/seed must follow task protocol")
            policy_hash = api_policy_identity(provider)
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
                **({"context": deepcopy(context_options)} if context_options else {}),
                "protocol_hash": protocol_hash,
            }
            jobs.append(
                {
                    "run_id": run_id,
                    "root": str(root / "runtime/teacher/attempts" / run_id),
                    "policy_hash": policy_hash,
                    "config": config,
                    "config_hash": digest(config),
                }
            )
    body = {
        "protocol_hash": protocol_hash,
        "jobs": jobs,
    }
    return {**body, "plan_hash": digest(body)}


def execute_batch(plan, output, resume=False, max_attempts=None):
    """在批次锁内执行计划，保存逐任务状态并复用已完成尝试。"""
    body = {k: v for k, v in plan.items() if k != "plan_hash"}
    if digest(body) != plan.get("plan_hash"):
        raise ValueError("batch plan checksum mismatch")
    if max_attempts is not None and (type(max_attempts) is not int or max_attempts < 1):
        raise ValueError("positive maximum attempts required")
    root = Path(output).resolve()
    batch_paths = MethodPaths(root, "teacher")
    batch_paths.runtime.mkdir(parents=True, exist_ok=True)
    for job in plan["jobs"]:
        if (
            Path(job["root"]).parent != root / "runtime/teacher/attempts"
            or job["config_hash"] != digest(job["config"])
            or job["run_id"] != job["config"]["task"]["run_id"]
        ):
            raise ValueError("batch job identity/path changed")
    # 在批次锁内核验并执行任务，保留续跑及失败记录。
    with (batch_paths.runtime / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = batch_paths.runtime / "batch-plan.json"
        if saved.exists():
            if not resume or json.loads(saved.read_text()) != plan:
                raise ValueError("resume requires the same frozen batch plan")
        atomic_json(saved, plan)
        states, paths, attempted = [], [], 0
        for job in plan["jobs"]:
            target = Path(job["root"])
            # 续跑时重新读取已完成候选，核实其内容与当前批次计划一致。
            already_complete = (
                MethodPaths(target, "agent").results / "candidate.json"
            ).exists()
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
                paths.append(
                    str(MethodPaths(target, "agent").results / "candidate.json")
                )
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
                batch_paths.runtime / "batch-progress.json",
                {
                    "plan_hash": plan["plan_hash"],
                    "jobs": states,
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "accepted_corpus": False,
                },
            )
            atomic_json(batch_paths.results / "candidates.json", paths)
        report = {
            "plan_hash": plan["plan_hash"],
            "jobs": states,
            "complete": all(row["status"] == "completed" for row in states),
            "accepted_corpus": False,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_json(batch_paths.runtime / "batch-progress.json", report)
        atomic_json(batch_paths.results / "candidates.json", paths)
        return report


def run_attempt(config, output, resume=False):
    """核验尝试身份，执行或恢复教师调查并发布候选轨迹。"""
    config = deepcopy(config)
    task = EpisodeTask.model_validate(config["task"])
    if task.split_role != "agent_train" or task.partition not in TRAIN_PARTITIONS:
        raise ValueError("teacher attempt requires Agent-Train")
    if (
        config["teacher"] not in TEACHERS
        or config["provider"]["model"] != TEACHERS[config["teacher"]]
    ):
        raise ValueError("teacher identity mismatch")
    family_for(config)  # 同时校验单次尝试的任务族身份。
    runtime = {
        **config,
        "policy": {**config["provider"], "kind": "api"},
        "artifacts": {"retain_checkpoints": True},
    }
    policy, builder = get_model(runtime)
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
        "policy_hash": policy.policy_hash,
    }
    stamp = MethodPaths(root, "agent").runtime / "attempt.json"
    if stamp.exists():
        if not resume or json.loads(stamp.read_text()) != identity:
            raise ValueError("existing attempt requires resume with unchanged inputs")
    else:
        if (
            MethodPaths(root, "agent").runtime.exists()
            or MethodPaths(root, "agent").traces.exists()
        ):
            raise ValueError("attempt directory is not empty")
        atomic_json(stamp, identity)
    configuration_path = MethodPaths(root, "agent").results / "config.yaml"
    configuration_path.parent.mkdir(parents=True, exist_ok=True)
    configuration_path.write_text(
        yaml.safe_dump(runtime, allow_unicode=True, sort_keys=False)
    )
    if run_metadata_path(root).exists():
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
            and trace_path(root).exists()
            and not (MethodPaths(root, "agent").runtime / "checkpoint.json").exists()
        ):
            raise ValueError(
                "incomplete first decision lacks a durable checkpoint; preserve and inspect"
            )
        env = get_environment(config["environment"], task)
        if not env.production_data:
            env.close()
            policy.close()
            raise ValueError("teacher generation requires real data")
        agent = get_agent(runtime, env=env, policy=policy, output=root, builder=builder)
        generate(
            task,
            config["teacher"],
            config["provider"],
            agent,
            source_checkpoint=config.get("source_checkpoint"),
            resume=resume,
        )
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
    atomic_json(MethodPaths(root, "agent").results / "candidate.json", candidate)
    return candidate


def generate(task, teacher, provider, agent, *, source_checkpoint=None, resume=False):
    """驱动工厂装配的教师 Agent，调查循环与正式运行相同。"""
    if task.partition not in TRAIN_PARTITIONS or task.split_role != "agent_train":
        agent.close()
        raise ValueError("teacher generation cannot run Agent-Test")
    if teacher not in TEACHERS or provider["model"] != TEACHERS[teacher]:
        agent.close()
        raise ValueError("teacher model mismatch")
    result = AgentRunner(agent=agent).run(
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


def calendar_tasks(
    partition,
    start_ns,
    end_ns,
    length_ns,
    initial_snapshot,
    warm_starts=None,
):
    """按固定日历切分任务，后续片段必须提供真实热启动检查点。"""
    if (
        partition not in TRAIN_PARTITIONS
        or length_ns <= 0
        or start_ns >= end_ns
        or any(v % WINDOW_NS for v in (start_ns, end_ns, length_ns))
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


def checkpoint_tasks(checkpoint_paths, constructor):
    """按已有案件和等待任务筛选符合构造条件的检查点。"""
    for path in checkpoint_paths:
        bundle = load_checkpoint(path)
        memory = bundle["state"]["memory"]
        if constructor == "deferred_wakeup" and not any(
            task["state"] == "waiting" for task in memory["tasks"].values()
        ):
            continue
        if (
            constructor == "multi_case_queue"
            and len(
                [
                    c
                    for c in memory["cases"].values()
                    if c["status"] not in CLOSED_CASE_STATUSES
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


def continuation(checkpoint_path, constructor, run_id=None, end_ns=None):
    """从已提交检查点构造保持时间与记忆状态的续跑任务。"""
    if constructor not in CONSTRUCTORS:
        raise ValueError("invalid continuation type")
    bundle = load_checkpoint(checkpoint_path)
    state = bundle["state"]
    task = dict(state["environment"]["task"])
    memory = state["memory"]
    if task["partition"] not in TRAIN_PARTITIONS:
        raise ValueError("teacher continuation cannot use Agent-Test")
    visible = state["visible_until_exclusive"]
    if end_ns is not None:
        task["end_ns"] = end_ns
    if task["end_ns"] <= visible:
        raise ValueError("continuation needs future public stream")
    if run_id is not None:
        task["run_id"] = run_id
    env_ref = digest(state["environment"])
    task.update(
        source_checkpoint_hash=digest(bundle),
        initial_environment_ref=env_ref,
        initial_memory_hash=digest(memory),
        initial_visible_until_exclusive=visible,
    )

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


def family_for(config):
    """核验训练任务及初始状态并返回唯一任务族标识。"""
    task = EpisodeTask.model_validate(config["task"])
    if task.partition not in TRAIN_PARTITIONS or task.split_role != "agent_train":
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
        # 采样种子、预算、运行标识和教师名称不改变任务族身份。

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


def task_family(
    partition,
    start_ns,
    end_ns,
    visible_until_exclusive,
    environment_hash,
    memory_hash,
):
    """根据公开时间范围和起始状态确定任务族身份。"""
    if partition not in TRAIN_PARTITIONS:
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
            }
        )[7:]
    )


def main():
    """分派教师生成、批处理、任务构造和语料选择导出命令。"""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate")
    generate.add_argument("--config", required=True)
    generate.add_argument("--datasets_name", required=True)
    generate.add_argument("--exp_name", required=True)
    generate.add_argument("--resume", action="store_true")
    batch = sub.add_parser("batch")
    batch.add_argument("--protocol", required=True)
    batch.add_argument("--episodes", required=True)
    batch.add_argument("--datasets_name", required=True)
    batch.add_argument("--exp_name", required=True)
    batch.add_argument("--execute", action="store_true")
    batch.add_argument("--resume", action="store_true")
    batch.add_argument("--max-attempts", type=int)
    select = sub.add_parser("select")
    select.add_argument("--candidates", required=True)
    select.add_argument(
        "--stage",
        choices=["pilot-500", "scale-1000", "full-1500"],
        required=True,
    )
    select.add_argument("--output", required=True)
    select.add_argument(
        "--reviewer-type",
        choices=["human", "assistant"],
        default="human",
    )
    select.add_argument("--review-count", type=int, default=32)
    select.add_argument("--review-receipt")
    select.add_argument("--label-metadata", required=True)
    select.add_argument("--universe-path", type=Path, required=True)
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
            "case_continuation",
            "deferred_wakeup",
            "multi_case_queue",
            "protocol_recovery",
        ],
        required=True,
    )
    construct.add_argument("--output", required=True)
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args())))
    if args.command in {"generate", "batch"}:
        args.output = experiment_root(args.datasets_name, args.exp_name)
    # 处理批次计划与配对教师执行命令。
    if args.command == "batch":
        protocol = load_yaml(Path(args.protocol))
        episodes = [
            episode
            for episode in json.loads(Path(args.episodes).read_text())
            if episode["task"]["partition"] == args.datasets_name
        ]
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
        if args.constructor == "calendar_monitor":
            rows = [continuation(path, args.constructor) for path in paths]
        else:
            rows = list(checkpoint_tasks(paths, args.constructor))
        for index, row in enumerate(rows):
            row["task"]["run_id"] = (
                "attempt-"
                # 以任务族摘要构成稳定的运行名称。
                + row["task_family_id"][3:19]
                + "-"
                + str(index)
            )
        atomic_json(args.output, rows)
        return
    if args.command == "checkpoint":
        print(export_checkpoint(args.run, args.state_hash, args.output))
        return
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # 分派单次生成、语料选择、审阅与 SFT 导出。
    if args.command == "generate":
        cfg = load_yaml(Path(args.config))
        if cfg["task"]["partition"] != args.datasets_name:
            parser.error("teacher task differs from selected dataset")
        run_attempt(cfg, out, resume=args.resume)
    else:
        candidates = [
            json.loads(Path(p).read_text())
            for p in json.loads(Path(args.candidates).read_text())
        ]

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
                    },
                }
            ),
            args.label_metadata,
            args.universe_path,
        )
        atomic_json(out / "corpus_manifest.json", manifest)
        with (out / "decisions.jsonl").open("w") as f:
            for trajectory in accepted:
                for sample in trace_to_decisions(trajectory):
                    f.write(canonical(sample) + "\n")

        packet = review_packet(
            accepted,
            manifest,
            args.review_count,
            args.reviewer_type,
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


if __name__ == "__main__":
    main()
