"""按模型名称采集完整或窗口分支轨迹，并导出逐决策 SFT 样本。"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import yaml

from apt_detection_agent.agent.experiments import model_settings, configure_mini_context
from apt_detection_agent.agent.factory import get_agent, get_environment, get_model
from apt_detection_agent.agent.vllm import local_execution_policy
from apt_detection_agent.agent.runner import AgentRunner
from apt_detection_agent.agent.trace import checkpoint_document, export_checkpoint, prepare_agent_run, record_execution_devices
from apt_detection_agent.environment.apt_env import cached_environment
from apt_detection_agent.environment.windows import EpisodeTask
from apt_detection_agent.evaluation.eval_agent import read_completed_run
from apt_detection_agent.learning.dataset import REVIEW_COUNT, MINIMUM, QUOTAS, assess, pending_receipt, review_packet, select_corpus, trace_to_samples, verify_corpus_review, version_inventory
from apt_detection_agent.utils.configuration import MODELS_CONFIG, TRAIN_PARTITIONS, MethodPaths, context_settings, agent_root, load_yaml, resource_root, resolve_root_paths, agent_cuda_roles, ABLATION_FLAGS, select_ablations, ablation_settings
from apt_detection_agent.utils.runtime import configure_cuda_devices
from apt_detection_agent.utils.storage import atomic_json, canonical, digest, path_component


def model_record(name, policy):
    """记录模型名称与实际资源，API 和本地模型共用同一轨迹结构。"""
    return {
        "name": name,
        "kind": policy["kind"],
        "model": policy.get("model") or policy.get("base_model_path"),
        "snapshot": policy.get("snapshot"),
        "version_kind": policy.get("version_kind", "local_checkpoint"),
    }


def family_for(config, run_root):
    """同一源调查的全部窗口片段和模型分支属于同一划分任务族。"""
    return config.get("task_family_id") or str(Path(run_root).resolve())


def plan_batch(registry, episodes, output, models, models_config=None):
    """为各任务按模型名称生成顺序计划，后续模型复用首个模型保存的线索。"""
    root = Path(output).resolve()
    jobs = []
    for index, episode in enumerate(episodes, 1):
        source_cache = episode["environment"]["execution"].get("cache_root")
        task_family = episode.get("task_family_id")
        for name in models:
            path_component(name)
            settings = model_settings(registry, name, models_config)
            run_id = f"{name}-task-{index:06d}"
            target = root / "runtime/trajectories/attempts" / run_id
            if task_family is None:
                task_family = str(Path(source_cache).resolve()) if source_cache else str(target)
            config = {
                **deepcopy(episode),
                **{key: settings[key] for key in ("policy", "context", "memory", "ablations", "data_root")},
                "model_name": name,
                "exp_name": run_id,
                "task_family_id": task_family,
                "task": {**episode["task"], "run_id": run_id},
            }
            if config.get("mini_agent"):
                configure_mini_context(config["mini_agent"], config["context"], config["mini_agent"]["context"]["context_window_tokens"])
            if source_cache:
                config["environment"] = cached_environment(config["environment"], config["task"], source_cache)
            else:
                config["environment"]["task"] = config["task"]
                source_cache = str(target / "runtime/environment/windows")
            jobs.append({"run_id": run_id, "root": str(target), "config": config})
    return {"models": list(models), "jobs": jobs}


def execute_batch(plan, output, resume=False, max_attempts=None, *, llm_gpu=None, detector_gpu=None, mini_agent_gpu=None):
    """顺序执行模型任务并记录结果，不复制既有线索或轨迹正文。"""
    paths = MethodPaths(Path(output), "trajectories")
    states, candidates = [], []
    for job in plan["jobs"]:
        if max_attempts is not None and len(states) >= max_attempts:
            break
        try:
            result = run_attempt(job["config"], job["root"], resume=resume, llm_gpu=llm_gpu, detector_gpu=detector_gpu, mini_agent_gpu=mini_agent_gpu)
            candidates.append(str(MethodPaths(Path(job["root"]), "agent").results / "candidate.json"))
            states.append({"run_id": job["run_id"], "status": "completed", "candidate": result["run_path"]})
        except Exception as exc:
            states.append({"run_id": job["run_id"], "status": "failed", "error": str(exc)})
        atomic_json(paths.runtime / "batch-progress.json", {"jobs": states})
    report = {"jobs": states, "complete": len(states) == len(plan["jobs"]) and all(row["status"] == "completed" for row in states)}
    atomic_json(paths.runtime / "batch-progress.json", report)
    atomic_json(paths.results / "candidates.json", candidates)
    return report


def run_attempt(config, output, resume=False, *, llm_gpu=None, detector_gpu=None, mini_agent_gpu=None):
    """运行指定模型并保存候选索引，完整正文只保留在窗口决策目录。"""
    config = deepcopy(config)
    task = EpisodeTask.model_validate(config["task"])
    if task.partition not in TRAIN_PARTITIONS or task.split_role != "agent_train":
        raise ValueError("SFT collection requires Agent-Train")
    config["context"] = config.get("context") or context_settings()
    root = Path(output)
    config["task_family_id"] = family_for(config, root)
    task = task.model_copy(
        update={"episode_id": task.episode_id or f"{config['task_family_id']}#windows/{task.start_window}+{task.window_count or 'all'}"}
    )
    config["task"] = task.model_dump()
    paths = MethodPaths(root, "agent")
    model = model_record(config["model_name"], config["policy"])
    identity = {"model": model, "task_family_id": config["task_family_id"], "task": task.model_dump()}
    runtime = {
        key: config[key]
        for key in (
            "model_name",
            "data_root",
            "exp_name",
            "prepare_path",
            "evaluation",
            "task",
            "environment",
            "policy",
            "context",
            "memory",
            "ablations",
            "source_checkpoint",
            "task_family_id",
            "mini_agent",
        )
        if key in config
    }
    local = runtime["policy"].get("kind", "api") == "local"
    native = runtime["environment"]["execution"]["profile"] == "cold_integrated"
    devices, _ = agent_cuda_roles(runtime, llm_gpu if local else None, detector_gpu if native else None, mini_agent_gpu=mini_agent_gpu)
    ablation_settings(runtime.get("ablations"))
    execution_devices = {"llm": llm_gpu if local else None, "detector": detector_gpu if native else None, "mini-agent": mini_agent_gpu}
    complete, resume = prepare_agent_run(runtime, root, resume, execution_devices=execution_devices)
    paths.results.mkdir(parents=True, exist_ok=True)
    (paths.results / "config.yaml").write_text(yaml.safe_dump(runtime, allow_unicode=True, sort_keys=False))
    atomic_json(paths.runtime / "attempt.json", identity)
    if not complete:
        policy_options = local_execution_policy(runtime["policy"], llm_gpu) if local else runtime["policy"]
        if local:
            configure_cuda_devices(devices)
        policy, builder = get_model({**runtime, "policy": policy_options}, output=root)
        try:
            env = get_environment(config["environment"], task, detector_gpu=detector_gpu if native else None)
            agent = get_agent(runtime, env=env, policy=policy, output=root, builder=builder, mini_agent_gpu=mini_agent_gpu)
            generate(task, agent, source_checkpoint=config.get("source_checkpoint"), resume=resume)
        finally:
            policy.close()
        record_execution_devices(root, execution_devices)
    run = read_completed_run(root)
    try:
        quality = assess(run["spans"])
    except (ValueError, KeyError, TypeError, ZeroDivisionError):
        quality = {"accepted": False, "reason": "no_effective_investigation"}
    candidate = {
        "schema_version": "2.0",
        "run_path": str(root.resolve()),
        "run_id": task.run_id,
        "episode_id": task.episode_id or f"{config['task_family_id']}#windows/{task.start_window}+{task.window_count or 'all'}",
        "task_family_id": config["task_family_id"],
        "partition": task.partition,
        "model": model,
        "production_data": run["manifest"]["production_data"],
        "termination_reason": run["manifest"]["termination_reason"],
        "programmatic_quality": quality,
        "version_inventory": version_inventory(run["spans"]),
    }
    atomic_json(paths.results / "candidate.json", candidate)
    return candidate


def generate(task, agent, *, source_checkpoint=None, resume=False):
    """直接使用选定模型调查，不按教师或学生身份分派。"""
    return AgentRunner(agent=agent).run(task, resume=resume, source_checkpoint=None if resume else source_checkpoint)


def continuation(path, run_id=None, window_count=None):
    """第 x 窗检查点就是该窗开始前；count=1 只处理这一窗。"""
    path, state = checkpoint_document(path)
    source_root = Path(state["run_root"])
    config = load_yaml(MethodPaths(source_root, "agent").results / "config.yaml")
    task = {
        **state["environment"]["task"],
        "run_id": run_id or f"branch-win-{state['window_index']:06d}",
        "start_window": state["window_index"],
        "episode_id": f"{path}#windows/{state['window_index']}+{window_count or 'all'}",
        "window_count": window_count,
    }
    task = EpisodeTask.model_validate(task).model_dump()
    config.update(
        task=task,
        task_family_id=config.get("task_family_id") or str(source_root.resolve()),
        source_checkpoint=str(path),
        environment=cached_environment(config["environment"], task, state["environment"]["detector_store"]),
    )
    return config


def main():
    """统一分派按模型采集、窗口分支、检查点导出及 SFT 筛选。"""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    generate_parser = sub.add_parser("generate")
    generate_parser.add_argument("--config", required=True)
    generate_parser.add_argument("--model", required=True)
    generate_parser.add_argument("--models-config", default=str(MODELS_CONFIG))
    generate_parser.add_argument("--datasets_name", required=True)
    generate_parser.add_argument("--exp_name", required=True)
    generate_parser.add_argument("--ablation", action="append", default=[], choices=ABLATION_FLAGS)
    generate_parser.add_argument("--resume", action="store_true")
    generate_parser.add_argument("--mini-agent-gpu", nargs="+", action="extend", type=int)
    generate_parser.add_argument("--llm-gpu", nargs="+", action="extend", type=int, help="本地LLM物理卡列表，数量等于TP")
    generate_parser.add_argument("--detector-gpu", type=int, help="原生检测器必填的物理 GPU 编号")
    batch = sub.add_parser("batch")
    batch.add_argument("--config", default=str(resource_root() / "configs/agent.yaml"))
    batch.add_argument("--models-config", default=str(MODELS_CONFIG))
    batch.add_argument("--model", action="append", required=True)
    batch.add_argument("--episodes", required=True)
    batch.add_argument("--datasets_name", required=True)
    batch.add_argument("--exp_name", required=True)
    batch.add_argument("--execute", action="store_true")
    batch.add_argument("--ablation", action="append", default=[], choices=ABLATION_FLAGS)
    batch.add_argument("--resume", action="store_true")
    batch.add_argument("--max-attempts", type=int)
    batch.add_argument("--mini-agent-gpu", nargs="+", action="extend", type=int)
    batch.add_argument("--llm-gpu", nargs="+", action="extend", type=int, help="本批本地LLM物理卡列表，数量等于TP")
    batch.add_argument("--detector-gpu", type=int, help="本批原生检测器使用的物理 GPU 编号")
    select = sub.add_parser("select")
    select.add_argument("--candidates", required=True)
    select.add_argument("--stage", choices=["pilot-500", "scale-1000", "full-1500"], required=True)
    select.add_argument("--output", required=True)
    select.add_argument("--reviewer-type", choices=["human", "assistant"], default="human")
    select.add_argument("--review-count", type=int, default=REVIEW_COUNT)
    select.add_argument("--review-receipt")
    select.add_argument("--label-metadata", required=True)
    select.add_argument("--universe-path", type=Path, required=True)
    checkpoint = sub.add_parser("checkpoint")
    checkpoint.add_argument("--run", required=True)
    checkpoint.add_argument("--window", type=int, required=True, help="第 x 窗开始调查前的检查点；不是完成该窗后的状态")
    checkpoint.add_argument("--output", required=True)
    construct = sub.add_parser("construct")
    construct.add_argument("--checkpoints", required=True)
    construct.add_argument("--window-count", type=int, required=True, help="从每个检查点对应窗口开始跑 n 窗；10/1 只跑第 10 窗")
    construct.add_argument("--output", required=True)
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args())))
    if args.command == "checkpoint":
        print(export_checkpoint(args.run, args.window, args.output))
        return
    if args.command == "construct":
        paths = json.loads(Path(args.checkpoints).read_text())
        atomic_json(args.output, [continuation(path, window_count=args.window_count) for path in paths])
        return
    if args.command == "batch":
        episodes = [row for row in json.loads(Path(args.episodes).read_text()) if row["task"]["partition"] == args.datasets_name]
        output = agent_root(args.datasets_name, args.exp_name)
        plan = plan_batch(load_yaml(args.config), episodes, output, args.model, args.models_config)
        for job in plan["jobs"]:
            select_ablations(job["config"], args.ablation, args.resume)
        print(
            json.dumps(
                (execute_batch(plan, output, args.resume, args.max_attempts, llm_gpu=args.llm_gpu, detector_gpu=args.detector_gpu, mini_agent_gpu=args.mini_agent_gpu) if args.execute else plan), ensure_ascii=False, indent=2
            )
        )
        return
    if args.command == "generate":
        config = load_yaml(args.config)
        settings = model_settings(load_yaml(resource_root() / "configs/agent.yaml"), args.model, args.models_config)
        config.update({key: settings[key] for key in ("policy", "context", "memory", "ablations")})
        if config.get("mini_agent"):
            configure_mini_context(config["mini_agent"], config["context"], config["mini_agent"]["context"]["context_window_tokens"])
        select_ablations(config, args.ablation, args.resume)
        config.update(model_name=args.model, exp_name=args.exp_name)
        config["task"]["run_id"] = f"{args.exp_name}-{args.datasets_name}"
        config["environment"]["task"] = config["task"]
        agent_cuda_roles(config, args.llm_gpu, args.detector_gpu, mini_agent_gpu=args.mini_agent_gpu)
        print(json.dumps(run_attempt(config, agent_root(args.datasets_name, args.exp_name), args.resume, llm_gpu=args.llm_gpu, detector_gpu=args.detector_gpu, mini_agent_gpu=args.mini_agent_gpu), ensure_ascii=False, indent=2))
        return
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    candidates = [json.loads(Path(p).read_text()) for p in json.loads(Path(args.candidates).read_text())]

    accepted, manifest = select_corpus(
        candidates,
        args.stage,
        digest(
            {
                "quotas": QUOTAS,
                "minimum": MINIMUM,
                "trajectory_review": {
                    "count": (args.review_count if args.reviewer_type == "human" else "all"),
                    "reviewer_type": args.reviewer_type,
                },
            }
        ),
        args.label_metadata,
        args.universe_path,
    )
    atomic_json(out / "corpus_manifest.json", manifest)
    with (out / "samples.jsonl").open("w") as f:
        for trajectory in accepted:
            for sample in trace_to_samples(trajectory):
                f.write(canonical(sample) + "\n")

    packet = review_packet(accepted, manifest, args.review_count, args.reviewer_type)
    atomic_json(out / "review-packet.json", packet)
    atomic_json(out / "review-receipt.template.json", pending_receipt(packet))
    manifest["trajectory_review"] = {"packet": packet, "status": "pending", "human_reviewed": False}
    if args.review_receipt:
        manifest["trajectory_review"]["receipt"] = json.loads(Path(args.review_receipt).read_text())
        manifest["trajectory_review"]["receipt_hash"] = verify_corpus_review(manifest)
        manifest["trajectory_review"]["status"] = "approved"
        manifest["trajectory_review"]["human_reviewed"] = args.reviewer_type == "human"
        manifest["complete"] = manifest["programmatic_complete"]
    manifest["samples_path"] = str((out / "samples.jsonl").resolve())
    atomic_json(out / "corpus_manifest.json", manifest)
    if not manifest["complete"]:
        raise SystemExit("Corpus quotas or trajectory review remain incomplete; no formal training release")


if __name__ == "__main__":
    main()
