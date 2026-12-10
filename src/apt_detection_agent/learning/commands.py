"""准备 ms-swift 原生配置、路径清单和训练入口，不扫描或哈希模型权重。"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

from apt_detection_agent.utils.configuration import SEED, MethodPaths, context_settings, experiment_root, load_yaml, resource_root, CUDA_ALLOWED_ENV, cuda_process_environment, learning_cuda_roles, context_budgets, resolve_root_paths
from apt_detection_agent.utils.storage import atomic_json
from apt_detection_agent.agent.experiments import model_settings, configure_filter_context, apply_setting_overrides
from apt_detection_agent.agent.factory import get_model
from apt_detection_agent.agent.reviewer_agent import ReviewerAgentConfig
from apt_detection_agent.agent.vllm import local_execution_policy

TRAINING_SCHEMA_VERSION = "2.0"
SWIFT_VERSION = "4.6.1"


def run_training_cli(train, method):
    """读取项目配置，准备、训练和 RL 推理服务共用同一入口。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--datasets_name", required=True)
    parser.add_argument("--exp_name", required=True)
    parser.add_argument("--mode", choices=(("prepare", "train", "rollout") if method == "rl" else ("prepare", "train")), default="train")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--train-gpus", nargs="+", type=int, help="SFT/RL 训练必填的物理 GPU 列表")
    parser.add_argument("--rollout-gpus", nargs="+", type=int, help="RL rollout 服务必填的物理 GPU 列表")
    parser.add_argument("--filter-agent-model", help="RL筛选模型；省略则不启用filter-agent")
    parser.add_argument("--filter-agent-context-window-tokens", type=int)
    parser.add_argument("--filter-agent-gpu", nargs="+", action="extend", type=int, help="RL filter-agent服务专用物理卡列表，不与训练/rollout卡重叠")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="覆盖已声明配置，例如filter_agent.policy.base_model_path")
    args = parser.parse_args()
    config = load_yaml(args.config)
    config.update(datasets_name=args.datasets_name, exp_name=args.exp_name, method=method, mode=args.mode)
    config["reviewer_agent"] = ReviewerAgentConfig.model_validate(config.get("reviewer_agent") or {}).model_dump()
    config["filter_agent"] = None
    config["filter_agent_gpu"] = args.filter_agent_gpu
    if args.filter_agent_model:
        if method != "rl":
            raise ValueError("UNAVAILABLE: filter-agent is a rollout reader, not an SFT training model.")
        filter_config = model_settings({}, args.filter_agent_model)
        config["filter_agent"] = {key: filter_config[key] for key in ("model_name", "policy", "context")}
        configure_filter_context(config["filter_agent"], args.filter_agent_context_window_tokens)
    elif args.filter_agent_gpu is not None or args.filter_agent_context_window_tokens is not None:
        raise ValueError("INVALID_ARGUMENT: filter-agent options require '--filter-agent-model'.")
    apply_setting_overrides(config, args.overrides)
    if config["filter_agent"]:
        config["filter_agent"]["policy"]["max_tokens"] = context_budgets(config["filter_agent"]["context"])["max_output_tokens"]
        local = config["filter_agent"]["policy"]["kind"] == "local"
        if not local and args.filter_agent_gpu is not None:
            raise ValueError("INVALID_ARGUMENT: API filter-agent does not use '--filter-agent-gpu'.")
        if local and args.mode == "rollout" and args.filter_agent_gpu is None and not config["filter_agent"]["policy"]["vllm"]["service_url"]:
            raise ValueError("INVALID_ARGUMENT: local RL filter-agent requires '--filter-agent-gpu'.")
        if set(args.filter_agent_gpu or []) & set((args.train_gpus or []) + (args.rollout_gpus or [])):
            raise ValueError("INVALID_ARGUMENT: RL filter-agent requires a dedicated GPU outside train/rollout devices.")
    config = resolve_root_paths(config)
    scope = cuda_process_environment(learning_cuda_roles(method, args.mode, args.train_gpus, args.rollout_gpus))
    if args.mode == "rollout":
        config["rollout"]["env"] = {**config["rollout"].get("env", {}), "CUDA_VISIBLE_DEVICES": scope["CUDA_VISIBLE_DEVICES"]}
    else:
        config["swift"]["ENV"] = {
            **config["swift"].get("ENV", {}),
            "CUDA_VISIBLE_DEVICES": scope["CUDA_VISIBLE_DEVICES"],
            "NPROC_PER_NODE": len(scope["CUDA_VISIBLE_DEVICES"].split(",")),
        }
    if args.resume_from:
        config["resume_from"] = str(args.resume_from.resolve())
    train(config)


def training_paths(config):
    """从数据集和实验名派生唯一训练目录。"""
    return MethodPaths(experiment_root(config["datasets_name"], config["exp_name"]), config["method"])


def swift_arguments(config):
    """将框架无关的共同设置与项目统一的 thinking、容量配置合并。"""
    paths = training_paths(config)
    context = context_budgets(context_settings(config.get("context")))
    template_kwargs = context["tokenizer"]["chat_template_kwargs"]
    args = {
        **config["swift"],
        "model": config["model_path"],
        "output_dir": str(paths.artifacts / "checkpoints"),
        "add_version": False,
        "seed": SEED,
        "data_seed": SEED,
        "enable_thinking": template_kwargs["enable_thinking"],
        # 真实用户轮次由统一适配层处理，Swift 不再把每次工具反馈当作思考清理边界。
        "preserve_thinking": True,
        "max_length": context["context_window_tokens"],
        "max_new_tokens": context["max_output_tokens"],
        "split_dataset_ratio": 0,
        "remove_unused_columns": False,
        "padding_free": False,
        "packing": False,
        "loss_scale": "last_round+ignore_think_prefix",
        "disable_ignore_empty_think": True,
        "logging_dir": str(paths.logs),
        "external_plugins": [str(resource_root() / "apt_detection_agent/learning/swift_plugin.py")],
    }
    if config.get("resume_from"):
        args["resume_from_checkpoint"] = config["resume_from"]
    return args


def prepare_swift(config, args, dataset_path):
    """保存原生参数与可读来源路径，框架负责模型及优化器恢复。"""
    paths = training_paths(config)
    paths.results.mkdir(parents=True, exist_ok=True)
    args["dataset"] = [str(Path(dataset_path).resolve())]
    (paths.results / "config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    native = paths.results / "swift.yaml"
    native.write_text(yaml.safe_dump(args, allow_unicode=True, sort_keys=False))
    atomic_json(
        paths.results / "training.json",
        {
            "schema_version": TRAINING_SCHEMA_VERSION,
            "framework": "ms-swift",
            "framework_version": SWIFT_VERSION,
            "method": config["method"],
            "algorithm": config.get("algorithm", "sft"),
            "dataset": str(Path(dataset_path).resolve()),
            "model": config["model_path"],
            "resume_checkpoint": config.get("resume_from"),
            "native_config": str(native.resolve()),
            "native_checkpoints": args["output_dir"],
            "thinking": args["enable_thinking"],
        },
    )
    return native


def launch_swift(config, native_config, command):
    """使用官方 CLI 启动训练或推理服务，支持其原生多进程启动约定。"""
    if config.get("mode") == "prepare":
        print(str(native_config))
        return
    configured = config["rollout"]["env"] if command == "rollout" else config["swift"]["ENV"]
    scope = cuda_process_environment([f"cuda:{gpu}" for gpu in str(configured["CUDA_VISIBLE_DEVICES"]).split(",")])
    env = {
        **os.environ,
        **{key: str(value) for key, value in configured.items()},
        **scope,
        CUDA_ALLOWED_ENV: scope["CUDA_VISIBLE_DEVICES"],
        "APT_SWIFT_CONFIG": str((training_paths(config).results / "config.yaml").resolve()),
    }
    filter_policy = None
    try:
        filter_config = config.get("filter_agent")
        if filter_config and filter_config["policy"]["kind"] == "local" and command == "rollout":
            filter_paths = MethodPaths(training_paths(config).root, "filter-agent")
            options = local_execution_policy(filter_config["policy"], config["filter_agent_gpu"])
            filter_policy, builder = get_model({**filter_config, "policy": options}, output=filter_paths.runtime)
            env["APT_FILTER_AGENT_SERVICE"] = json.dumps({"base_url": filter_policy.base_url, "served_model": filter_policy.reported_model, "model_name": filter_config["model_name"], "policy": filter_config["policy"], "context_window": builder.model_context["context_window"], "stop_token_ids": filter_policy.stop_token_ids})
            atomic_json(filter_paths.runtime / "execution.json", {"llm": config["filter_agent_gpu"], "role": "rollout-filter-agent-service"})
        subprocess.run([sys.executable, "-m", "swift.cli.main", command, str(native_config)], env=env, check=True)
    finally:
        if filter_policy:
            filter_policy.close()
