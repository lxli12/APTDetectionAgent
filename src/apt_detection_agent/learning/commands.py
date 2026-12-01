"""准备 ms-swift 原生配置、路径清单和训练入口，不扫描或哈希模型权重。"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml

from apt_detection_agent.utils.configuration import SEED, MethodPaths, context_settings, experiment_root, load_yaml, resource_root, CUDA_ALLOWED_ENV, cuda_process_environment, learning_cuda_roles, context_budgets
from apt_detection_agent.utils.storage import atomic_json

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
    args = parser.parse_args()
    config = load_yaml(args.config)
    config.update(datasets_name=args.datasets_name, exp_name=args.exp_name, method=method, mode=args.mode)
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
        "preserve_thinking": False,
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
    subprocess.run([sys.executable, "-m", "swift.cli.main", command, str(native_config)], env=env, check=True)
