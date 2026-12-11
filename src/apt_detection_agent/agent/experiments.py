"""实验配置解析、策略绑定和组合计划。"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

from apt_detection_agent.utils.configuration import SEED, TEST_PARTITIONS, TRAIN_PARTITIONS, agent_defaults, context_settings, load_yaml, merge, project_paths, agent_root, resolve_root_paths, MODELS_CONFIG, model_registry, context_budgets, ablation_settings
from apt_detection_agent.utils.storage import digest, file_hash, path_component, local_policy_reference

COMPARISON_MODELS = {"gemma-4-12b-it", "qwen3.5-9b", "qwen3.5-27b"}


class Variant(BaseModel):
    """描述策略与消融组合及其固定资源。"""

    model_config = ConfigDict(extra="forbid")
    policy: Literal["base", "sft", "dec_grpo", "grpo"]
    ablations: list[str] = Field(default_factory=list)

    frozen_inventory: Path
    freeze_hash: str
    agent_template: Path
    launch_template: Path

    @property
    def ablation(self):
        """从组件组合派生唯一可读实验名，不维护第二份开关状态。"""
        ablation_settings(dict.fromkeys(self.ablations, True))
        return "__".join(sorted(set(self.ablations))) or "full"


class ExperimentConfig(BaseModel):
    """约束测试分区、任务模板和实验输出位置。"""

    model_config = ConfigDict(extra="forbid")
    exp_name: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    prepare_path: str
    data_root: Path
    python: Path
    launcher: Path
    partitions: list[str]
    variants: list[Variant] = Field(min_length=1)
    tasks: dict[str, Path]

    @model_validator(mode="after")
    def validate_grid(self):
        """检查实验组合唯一性及任务和路径对应关系。"""
        if (
            not self.partitions
            or len(set(self.partitions)) != len(self.partitions)
            or not set(self.partitions) <= set((*TRAIN_PARTITIONS, *TEST_PARTITIONS))
        ):
            raise ValueError("select unique registered datasets")
        identities = [(v.policy, v.ablation) for v in self.variants]
        if len(set(identities)) != len(identities):
            raise ValueError("duplicate experimental variant")
        if set(self.tasks) != set(self.partitions):
            raise ValueError("one full-period task template per partition required")
        for p in [
            self.data_root,
            self.python,
            self.launcher,
            *self.tasks.values(),
            *[p for v in self.variants for p in (v.frozen_inventory, v.agent_template, v.launch_template)],
        ]:
            if not p.is_absolute():
                raise ValueError("absolute paths required")
        return self


def model_settings(config, model_name, models_config=None):
    """按模型名称装配统一提示词、生成参数与唯一 context 预算。"""
    config = resolve_root_paths(config)
    models = model_registry(models_config or MODELS_CONFIG)
    if model_name not in models:
        raise ValueError("unknown model profile: " + model_name)
    settings = merge(merge(agent_defaults(), config.get("defaults", {})), models[model_name])
    settings["context"] = context_settings(settings.get("context"))
    # 通用生成默认值必须进入实际 policy 配置，而非只保留在准备阶段。
    local = settings["policy"]["kind"] == "local"
    if local and model_name.lower() in COMPARISON_MODELS:
        policy = settings["policy"]
        policy["temperature"] = settings["generation"]["temperature"]
        shared = settings["generation"]["comparison_sampling"]
        policy.setdefault("generation_options", {}).update(shared)
        overrides = policy.get("non_thinking_generation_options", {})
        policy["non_thinking_generation_options"] = {k: v for k, v in overrides.items() if k not in shared and k != "temperature"}
    if not local:
        settings["policy"] = merge(settings["api"], settings["policy"])
    generation_fields = {"temperature": "temperature"}
    if local and (settings["policy"].get("vllm") or {}).get("tool_call_parser") == "gemma4":
        for key in ("gemma_repeat_count", "gemma_argument_repeat_count"):
            generation_fields[key] = key
    for source, target in generation_fields.items():
        settings["policy"].setdefault(target, settings["generation"][source])
    settings["policy"]["max_tokens"] = context_budgets(settings["context"])["max_output_tokens"]
    settings.pop("api")
    settings.pop("filter_agent_defaults")
    settings["ablations"] = ablation_settings(settings.get("ablations"))
    settings["model_name"] = model_name
    return settings


def resolve_settings(config, args):
    """选择模型和本次实验，数值 context 预算始终由统一配置控制。"""
    settings = model_settings(config, args.model, args.models_config)
    filter_name = getattr(args, "filter_agent_model", None)
    settings["filter_agent"] = None
    if filter_name:
        filter_config = model_settings(config, filter_name, args.models_config)
        settings["filter_agent"] = {key: filter_config[key] for key in ("model_name", "policy", "context")}
        configure_filter_context(settings["filter_agent"], getattr(args, "filter_agent_context_window_tokens", None),
                              defaults=merge(agent_defaults()["filter_agent_defaults"], config.get("defaults", {}).get("filter_agent_defaults", {})))
    apply_setting_overrides(settings, args.overrides)
    settings["context"] = context_settings(settings["context"])
    # 输出额度只有 context 一处配置；生成参数与容量预算使用同一值。
    settings["policy"]["max_tokens"] = context_budgets(settings["context"])["max_output_tokens"]
    if settings["filter_agent"]:
        filter_config = settings["filter_agent"]
        filter_config["policy"]["max_tokens"] = context_budgets(filter_config["context"])["max_output_tokens"]
    elif getattr(args, "filter_agent_context_window_tokens", None) is not None:
        raise ValueError("INVALID_ARGUMENT: '--filter-agent-context-window-tokens' requires '--filter-agent-model'.")
    settings = resolve_root_paths(settings)
    root = Path(resolve_root_paths(args.data_root or settings["data_root"])).resolve()
    settings.update(
        partition=args.datasets_name,
        run_id=f"{args.exp_name}-{args.datasets_name}",
        data_root=str(root),
        exp_name=args.exp_name,
        prepare_path=args.prepare_path,
        model_profile=args.model,
        detector_configuration=str(args.detector_config.resolve()),
    )
    data_paths = project_paths(data_root=root)["data"]
    settings["evaluation"] = {
        "source_metadata": str(data_paths["metadata"]),
    }
    path_component(settings["run_id"])
    return settings


def apply_setting_overrides(settings, assignments):
    """对已声明字段应用命令行覆盖，调查与学习复用同一解析规则。"""
    generation_fields = {"temperature": "temperature"}
    for assignment in assignments:
        key, separator, value = assignment.partition("=")
        if not separator:
            raise ValueError("--set requires dotted.key=value")
        if key == "filter_agent_gpu":
            raise ValueError("INVALID_ARGUMENT: use '--filter-agent-gpu' to select the physical execution device.")
        if key in {"policy.max_tokens", "filter_agent.policy.max_tokens"}:
            raise ValueError("INVALID_ARGUMENT: output limits are derived from 'context', do not override 'policy.max_tokens'.")
        target = settings
        parts = key.split(".")
        for part in parts[:-1]:
            if not isinstance(target.get(part), dict):
                raise ValueError("unknown configuration key: " + key)
            target = target[part]
        if parts[-1] not in target:
            raise ValueError("unknown configuration key: " + key)
        target[parts[-1]] = yaml.safe_load(value)
        if parts[:2] == ["generation", "comparison_sampling"] and len(parts) == 3:
            if settings.get("model_name", "").lower() not in COMPARISON_MODELS:
                raise ValueError("comparison sampling does not apply to this model: " + key)
            settings["policy"]["generation_options"][parts[-1]] = target[parts[-1]]
        if len(parts) == 2 and parts[0] == "generation":
            if parts[1] not in generation_fields:
                raise ValueError("generation option does not apply to this policy: " + key)
            settings["policy"][generation_fields[parts[1]]] = target[parts[-1]]


def configure_filter_context(filter_config, capacity=None, *, defaults=None):
    """初始化筛选角色的独立额度；命令行覆盖在初始化之后应用。"""
    defaults = defaults or agent_defaults()["filter_agent_defaults"]
    filter_config["context"].update(context_window_tokens=defaults["context_window_tokens"] if capacity is None else capacity,
                           output_ratio=defaults["output_ratio"], max_input_tokens=None, max_output_tokens=None)
    filter_config["context"]["tokenizer"]["chat_template_kwargs"]["enable_thinking"] = False
    filter_config["format_retry_limit"] = defaults["format_retry_limit"]
    filter_config["policy"]["max_tokens"] = context_budgets(filter_config["context"])["max_output_tokens"]


def plan(config, selected=None):
    """展开策略、消融及分区组合，生成可执行实验计划。"""
    variants = [v for v in config.variants if selected is None or v.ablation in selected]
    if not variants:
        raise ValueError("no preregistered variants selected")
    inputs = {}
    rows = []
    # 展开变体、分区组合并固定每个任务输入身份。
    for variant in variants:
        for path in (variant.agent_template, variant.launch_template, variant.frozen_inventory):
            inputs[str(path)] = file_hash(path)
        agent_template = load_yaml(variant.agent_template)
        launch_template = load_yaml(variant.launch_template)
        bind_policy(variant, agent_template, json.loads(variant.frozen_inventory.read_text()))
        for partition in config.partitions:
            task_path = config.tasks[partition]
            inputs[str(task_path)] = file_hash(task_path)
            task_template = json.loads(task_path.read_text())
            if task_template["partition"] != partition or task_template["split_role"] != (
                "agent_train" if partition in TRAIN_PARTITIONS else "agent_test"
            ):
                raise ValueError("task template partition/split mismatch")
            run_id = f"{config.exp_name}-{variant.policy}-{variant.ablation}-{partition}"
            root = agent_root(partition, f"{config.exp_name}-{variant.policy}-{variant.ablation}")
            agent = deepcopy(agent_template)
            task = deepcopy(task_template)
            task.update(run_id=run_id, frozen_config_hash=variant.freeze_hash)
            agent["task"] = task
            agent["exp_name"] = root.name
            agent["prepare_path"] = config.prepare_path
            agent["ablations"] = ablation_settings(dict.fromkeys(variant.ablations, True))
            launch = deepcopy(launch_template)
            launch.update(
                split_role=task_template["split_role"],
                freeze_inventory=str(variant.frozen_inventory),
                expected_freeze_hash=variant.freeze_hash,
            )
            for role in launch["roles"].values():
                role["cwd"] = role["code_root"]
                role.setdefault("env", {})["PYTHONHASHSEED"] = str(SEED)
            agent_role = launch["roles"]["agent"]

            agent_role["public_receipt"] = str(Path(agent_role["public_receipt"]).with_name(run_id + ".json"))
            task["public_freeze_receipt"] = agent_role["public_receipt"]
            agent_role["argv"] = [
                str(config.python),
                "-s",
                "-m",
                "apt_detection_agent",
                "agent",
                "--config",
                str(root / "results/agent/config.yaml"),
                "--datasets_name",
                partition,
                "--exp_name",
                root.name,
                "--prepare_path",
                config.prepare_path,
            ]
            rows.append(
                {
                    "run_id": run_id,
                    "partition": partition,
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
                        str(root / "runtime/agent/launch.json"),
                        "--role",
                        "agent",
                    ],
                }
            )
    body = {"config_hash": digest(config.model_dump(mode="json")), "inputs": inputs, "runs": rows}
    return {**body, "plan_hash": digest(body)}


def bind_policy(variant, agent, frozen):
    """将策略变体绑定到已冻结的模型权重。"""
    policy = agent["policy"]
    if policy.get("kind") != "local":
        raise ValueError("formal base/SFT/RL grid requires locally frozen checkpoint paths")
    resources = frozen["resources"]
    base = resources["policy_base"]
    if Path(policy["base_model_path"]).resolve() != Path(base["path"]).resolve():
        raise ValueError("base checkpoint differs from declared policy_base")
    key = {"base": "policy_base", "sft": "policy_sft_checkpoint", "dec_grpo": "policy_rl_checkpoint", "grpo": "policy_rl_checkpoint"}[
        variant.policy
    ]
    selected = resources[key]
    adapter = policy.get("adapter_path")
    if variant.policy == "base":
        if adapter:
            raise ValueError("base variant cannot load a fine-tuned adapter")
    elif not adapter or Path(adapter).resolve() != Path(selected["path"]).resolve():
        raise ValueError("variant checkpoint differs from selected input resource")

    expected = local_policy_reference(base["path"], adapter)
    if policy.get("policy_ref") not in (None, expected):
        raise ValueError("template policy differs from selected checkpoint")
    policy["policy_ref"] = expected
