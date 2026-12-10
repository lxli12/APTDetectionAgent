"""将窗口片段任务交给 ms-swift 采样与训练，保留可配置 DEC-GRPO。"""

import json
from copy import deepcopy
from pathlib import Path

import yaml

from apt_detection_agent.agent.review_agent import DispositionReviewConfig
from apt_detection_agent.environment.apt_env import cached_environment
from apt_detection_agent.learning.commands import launch_swift, prepare_swift, run_training_cli, swift_arguments, training_paths
from apt_detection_agent.utils.configuration import context_settings
from apt_detection_agent.utils.storage import canonical


def train(config):
    """导出可复用窗口任务，启动原生 GRPO 训练或其独立 rollout 服务。"""
    paths = training_paths(config)
    paths.runtime.mkdir(parents=True, exist_ok=True)
    args = swift_arguments(config)
    adapter = json.loads((Path(config["sft_checkpoint"]) / "adapter_config.json").read_text())
    args.update(
        rlhf_type="grpo",
        use_vllm=True,
        vllm_mode="server",
        vllm_server_host=[config["rollout"]["host"]],
        vllm_server_port=[config["rollout"]["port"]],
        multi_turn_scheduler="apt_investigation",
        reward_funcs=["apt_investigation"],
        loss_type="grpo",
        scale_rewards="group",
        max_completion_length=args["max_new_tokens"],
        adapters=[config["sft_checkpoint"]],
        ref_adapters=[config["sft_checkpoint"]],
        lora_rank=adapter["r"],
        lora_alpha=adapter["lora_alpha"],
    )
    target = paths.runtime / "episodes.jsonl"
    episodes = json.loads(Path(config["episode_manifest"]).read_text())
    disposition_review = DispositionReviewConfig.model_validate(config.get("disposition_review") or {}).model_dump()
    config["disposition_review"] = disposition_review
    with target.open("w") as writer:
        for index, episode in enumerate(episodes, 1):
            if episode["task"]["partition"] != config["datasets_name"]:
                continue
            if episode["task"]["split_role"] != "agent_train":
                raise ValueError("RL cannot use Agent-Test")
            runtime = deepcopy(episode)
            runtime["mini_agent"] = deepcopy(config.get("mini_agent"))
            runtime["disposition_review"] = deepcopy(disposition_review)
            runtime["context"] = context_settings(config.get("context"))
            runtime["policy"] = {"kind": "local", "base_model_path": config["model_path"]}
            runtime["model_name"] = Path(config["model_path"]).name
            runtime["task"]["episode_id"] = runtime["task"].get("episode_id") or f"episode-{index:06d}"
            runtime["environment"] = cached_environment(
                runtime["environment"], runtime["task"], runtime["environment"]["execution"]["cache_root"]
            )
            runtime["task_family_id"] = runtime.get("task_family_id") or str(Path(runtime["environment"]["execution"]["cache_root"]))
            path = paths.runtime / "episodes" / f"episode-{index:06d}.yaml"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(runtime, allow_unicode=True, sort_keys=False))
            writer.write(
                canonical(
                    {
                        "messages": [{"role": "user", "content": runtime["task"]["episode_id"]}],
                        "episode_path": str(path.resolve()),
                        "episode_id": runtime["task"]["episode_id"],
                        "task_family_id": runtime["task_family_id"],
                        "chat_template_kwargs": runtime["context"]["tokenizer"]["chat_template_kwargs"],
                    }
                )
                + "\n"
            )
    native = prepare_swift(config, args, target)
    if config.get("mode") == "rollout":
        server = {
            "ENV": config["rollout"]["env"],
            "model": config["model_path"],
            "model_type": args["model_type"],
            "template": args["template"],
            "torch_dtype": args["torch_dtype"],
            "external_plugins": args["external_plugins"],
            "multi_turn_scheduler": "apt_investigation",
            "enable_thinking": args["enable_thinking"],
            "host": config["rollout"]["host"],
            "port": config["rollout"]["port"],
            "vllm_use_async_engine": True,
            "vllm_enable_lora": True,
            "vllm_max_lora_rank": max([adapter["r"], *adapter.get("rank_pattern", {}).values()]),
            "vllm_tensor_parallel_size": config["rollout"]["tensor_parallel_size"],
            "vllm_max_model_len": args["max_length"],
            "vllm_gpu_memory_utilization": config["rollout"]["gpu_memory_utilization"],
            "vllm_max_num_seqs": config["rollout"]["max_num_seqs"],
            "vllm_enable_prefix_caching": True,
        }
        native = paths.results / "rollout.yaml"
        native.write_text(yaml.safe_dump(server, allow_unicode=True, sort_keys=False))
        launch_swift(config, native, "rollout")
    else:
        launch_swift(config, native, "rlhf")


def main():
    """解析配置并启动 ms-swift 强化学习。"""
    run_training_cli(train, "rl")


if __name__ == "__main__":
    main()
