"""实验配置解析、策略绑定和组合计划。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Literal
import json

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

from config import merge
from env.schemas import task_inputs
from preprocessing.datasets import source_TEST as TEST
from storage import digest, file_hash, path_component


def resolve_settings(config, args):
    """CLI选择本次实验，允许覆盖已有参数；不为每次运行另建源码配置。"""
    if args.model not in config["models"]:
        raise ValueError("unknown model profile: " + args.model)
    settings = merge(config["defaults"], config["models"][args.model])
    # 通用生成默认值必须进入实际 policy 配置，而非只保留在准备阶段。
    local = settings["policy"]["kind"] == "local"
    generation_fields = {
        "temperature": "temperature",
        "max_output_tokens": "max_new_tokens" if local else "max_tokens",
        **({"prefill_chunk_size": "prefill_chunk_size"} if local else {}),
    }
    for source, target in generation_fields.items():
        settings["policy"].setdefault(target, settings["generation"][source])
    for assignment in args.overrides:
        key, separator, value = assignment.partition("=")
        if not separator:
            raise ValueError("--set requires dotted.key=value")
        target = settings
        parts = key.split(".")
        for part in parts[:-1]:
            if not isinstance(target.get(part), dict):
                raise ValueError("unknown configuration key: " + key)
            target = target[part]
        if parts[-1] not in target:
            raise ValueError("unknown configuration key: " + key)
        target[parts[-1]] = yaml.safe_load(value)
        if len(parts) == 2 and parts[0] == "generation":
            if parts[1] not in generation_fields:
                raise ValueError(
                    "generation option does not apply to this policy: " + key
                )
            settings["policy"][generation_fields[parts[1]]] = target[parts[-1]]
    if args.seed < 0 or (args.detector_seed is not None and args.detector_seed < 0):
        raise ValueError("seeds must be nonnegative")
    root = Path(args.data_root or settings["data_root"]).resolve()
    settings.update(
        partition=args.partition,
        seed=args.seed,
        run_id=args.run_id or f"{args.partition}-{args.model}-seed{args.seed}",
        data_root=str(root),
        model_profile=args.model,
        detector_seed=(
            args.detector_seed if args.detector_seed is not None else args.seed
        ),
        detector_run=path_component(args.detector_run),
        detector_configuration=str(args.detector_config.resolve()),
    )
    settings["policy"]["seed"] = args.seed
    settings["evaluation"] = {
        "source_metadata": str(root / "data/evaluation/source-metadata"),
        "universe": str(root / "data/evaluation/universes" / f"{args.partition}.json"),
    }
    path_component(settings["run_id"])
    return settings


class Variant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy: Literal["base", "sft", "dec_grpo"]
    ablation: Literal["full", "no_knowledge", "no_memory", "no_detector"] = "full"
    # Each configuration/ablation is preregistered in its own immutable freeze.
    frozen_inventory: Path
    freeze_hash: str
    agent_template: Path
    launch_template: Path


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    experiment_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    data_root: Path
    output_root: Path
    python: Path
    launcher: Path
    seeds: list[int] = Field(min_length=1)
    partitions: list[str]
    variants: list[Variant] = Field(min_length=1)
    tasks: dict[str, Path]

    # 检查测试分区、种子和变体组合的完整性。
    @model_validator(mode="after")
    def validate_grid(self):
        if set(self.partitions) != set(TEST) or len(self.partitions) != len(TEST):
            raise ValueError(
                "formal grid requires exactly the four held-out partitions"
            )
        if len(set(self.seeds)) != len(self.seeds) or any(s < 0 for s in self.seeds):
            raise ValueError("unique nonnegative seeds required")
        identities = [(v.policy, v.ablation) for v in self.variants]
        if len(set(identities)) != len(identities):
            raise ValueError("duplicate experimental variant")
        if set(self.tasks) != set(self.partitions):
            raise ValueError("one full-period task template per partition required")
        for p in [
            self.data_root,
            self.output_root,
            self.python,
            self.launcher,
            *self.tasks.values(),
            *[
                p
                for v in self.variants
                for p in (v.frozen_inventory, v.agent_template, v.launch_template)
            ],
        ]:
            if not p.is_absolute():
                raise ValueError("absolute paths required")
        if self.data_root.resolve() not in self.output_root.resolve().parents:
            raise ValueError("experiment products must be below data_root")
        return self


def bind_policy(variant, agent, frozen):
    policy = agent["policy"]
    if policy.get("kind") != "local":
        raise ValueError(
            "formal base/SFT/RL grid requires locally frozen checkpoint paths"
        )
    resources = frozen["resources"]
    base = resources["policy_base"]
    if Path(policy["base_model_path"]).resolve() != Path(base["path"]).resolve():
        raise ValueError("base checkpoint differs from declared policy_base")
    key = {
        "base": "policy_base",
        "sft": "policy_sft_final",
        "dec_grpo": "policy_rl_final",
    }[variant.policy]
    selected = resources[key]
    adapter = policy.get("adapter_path")
    if variant.policy == "base":
        if adapter:
            raise ValueError("base variant cannot load a fine-tuned adapter")
    elif not adapter or Path(adapter).resolve() != Path(selected["path"]).resolve():
        raise ValueError("variant checkpoint differs from selected input resource")

    # 计算冻结推理文件集合的身份并确认模型权重存在。
    def fingerprint(resource):
        files = {
            name: "sha256:" + sha.removeprefix("sha256:")
            for name, sha in resource["files"].items()
            if Path(name).suffix
            in {".json", ".safetensors", ".bin", ".model", ".txt", ".jinja"}
        }
        if not any(Path(name).suffix in {".safetensors", ".bin"} for name in files):
            raise ValueError("frozen policy inventory contains no model weights")
        return digest(files)

    base_hash = fingerprint(base)
    expected = digest(
        {
            "base": base_hash,
            "adapter": None if variant.policy == "base" else fingerprint(selected),
        }
    )
    if policy.get("policy_hash") not in (None, expected):
        raise ValueError(
            "template policy identity differs from selected frozen checkpoint"
        )
    policy["base_model_hash"], policy["policy_hash"] = base_hash, expected


def plan(config, selected=None):
    variants = [
        v for v in config.variants if selected is None or v.ablation in selected
    ]
    if not variants:
        raise ValueError("no preregistered variants selected")
    inputs = {}
    rows = []
    # 展开变体、分区与种子组合并固定每个任务输入身份。
    for variant in variants:
        # Planning reads small local configuration files only, not models or datasets.
        for path in (
            variant.agent_template,
            variant.launch_template,
            variant.frozen_inventory,
        ):
            inputs[str(path)] = file_hash(path)
        agent_template = yaml.safe_load(variant.agent_template.read_text())
        launch_template = json.loads(variant.launch_template.read_text())
        bind_policy(
            variant, agent_template, json.loads(variant.frozen_inventory.read_text())
        )
        for partition in config.partitions:
            task_path = config.tasks[partition]
            inputs[str(task_path)] = file_hash(task_path)
            task_template = json.loads(task_path.read_text())
            if (
                task_template["partition"] != partition
                or task_template["split_role"] != "agent_test"
            ):
                raise ValueError("task template partition/split mismatch")
            for seed in config.seeds:
                run_id = f"{config.experiment_id}-{variant.policy}-{variant.ablation}-{partition}-{seed}"
                root = (
                    config.output_root
                    / path_component(partition)
                    / path_component(f"{variant.policy}-{variant.ablation}")
                    / path_component(config.experiment_id)
                    / f"seed-{seed}"
                )
                agent = deepcopy(agent_template)
                task = deepcopy(task_template)
                task.update(
                    run_id=run_id, seed=seed, frozen_config_hash=variant.freeze_hash
                )
                agent["task"] = task
                agent["policy"]["seed"] = seed
                agent["ablations"] = {
                    k: False for k in ("disable_memory", "disable_detector")
                }
                agent["ablations"].update(AGENT_ABLATIONS[variant.ablation])
                launch = deepcopy(launch_template)
                launch.update(
                    split_role="agent_test",
                    freeze_inventory=str(variant.frozen_inventory),
                    expected_freeze_hash=variant.freeze_hash,
                )
                for role in launch["roles"].values():
                    role["cwd"] = role["code_root"]
                    role.setdefault("env", {})["PYTHONHASHSEED"] = str(seed)
                agent_role = launch["roles"]["agent"]
                # receipt directory is administrator-owned; only the basename changes.
                agent_role["public_receipt"] = str(
                    Path(agent_role["public_receipt"]).with_name(run_id + ".json")
                )
                task["public_freeze_receipt"] = agent_role["public_receipt"]
                agent_role["argv"] = [
                    str(config.python),
                    "-s",
                    "-m",
                    "main",
                    "agent",
                    "--config",
                    str(root / "config.yaml"),
                    "--output",
                    str(root / "traces"),
                ]
                rows.append(
                    {
                        "run_id": run_id,
                        "partition": partition,
                        "seed": seed,
                        "policy": variant.policy,
                        "ablation": variant.ablation,
                        "root": str(root),
                        "agent": agent,
                        "launch": launch,
                        "argv": [
                            str(config.python),
                            "-I",
                            str(config.launcher),
                            "--config",
                            str(root / "logs/launch.json"),
                            "--role",
                            "agent",
                        ],
                    }
                )
    body = {
        "config_hash": digest(config.model_dump(mode="json")),
        "inputs": inputs,
        "runs": rows,
    }
    return {**body, "plan_hash": digest(body)}


AGENT_ABLATIONS = {
    "full": {},
    "no_memory": {"disable_memory": True},
    "no_detector": {"disable_detector": True},
}


def save_settings(settings, output):
    """保存解析后的参数；同一任务续跑仅允许调整执行额度。"""
    path = output / "config.yaml"
    if path.exists():
        if task_inputs(yaml.safe_load(path.read_text())) != task_inputs(settings):
            raise ValueError(
                "output already contains a different experiment configuration"
            )
    output.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False))
