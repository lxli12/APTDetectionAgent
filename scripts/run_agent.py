# 生成配置指定的实验网格，显式 --execute 时执行。
"""Plan the configured run grid; execute explicitly with --execute.

No shell, automatic rental, API call or training occurs when planning. Runtime
commands go through the configured per-role launcher, not the planning process.
"""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from typing import Literal
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from storage import digest, atomic_json, file_hash, path_component
from preprocessing.datasets import source_TEST as TEST

ABLATIONS = {
    "full": {},
    "no_knowledge": {"disable_knowledge": True},
    "no_memory": {"disable_memory": True},
    "no_detector": {"disable_detector": True},
}


# 声明策略、消融方式与对应冻结资源。
class Variant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy: Literal["base", "sft", "dec_grpo"]
    ablation: Literal["full", "no_knowledge", "no_memory", "no_detector"] = "full"
    # Each configuration/ablation is preregistered in its own immutable freeze.
    frozen_inventory: Path
    freeze_hash: str
    agent_template: Path
    launch_template: Path


# 约束正式实验分区、种子、变体与启动模板。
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


# 将本地策略权重及适配器绑定到 测试输入资源。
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


# 展开变体、分区与种子组合并生成带指纹的运行计划。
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
                    k: False
                    for k in ("disable_knowledge", "disable_memory", "disable_detector")
                }
                agent["ablations"].update(ABLATIONS[variant.ablation])
                launch = deepcopy(launch_template)
                launch.update(
                    split_role="agent_test",
                    freeze_inventory=str(variant.frozen_inventory),
                    expected_freeze_hash=variant.freeze_hash,
                )
                agent_role = launch["roles"]["agent"]
                # receipt directory is administrator-owned; only the basename changes.
                agent_role["public_receipt"] = str(
                    Path(agent_role["public_receipt"]).with_name(run_id + ".json")
                )
                task["public_freeze_receipt"] = agent_role["public_receipt"]
                agent_role["argv"] = [
                    str(config.python),
                    "-I",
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
        "schema_version": 1,
        "config_hash": digest(config.model_dump(mode="json")),
        "inputs": inputs,
        "runs": rows,
    }
    return {**body, "plan_hash": digest(body)}


# 验证计划及审阅回执后通过指定启动器执行各任务。
def execute_plan(plan_body):
    if (
        digest({k: v for k, v in plan_body.items() if k != "plan_hash"})
        != plan_body["plan_hash"]
    ):
        raise ValueError("plan content changed")
    for path, sha in plan_body["inputs"].items():
        if file_hash(path) != sha:
            raise ValueError("reviewed input changed")
    from storage import require_test_inputs

    # 逐运行核验配置与冻结身份，再交给指定角色启动器。
    for row in plan_body["runs"]:
        launch = row["launch"]
        require_test_inputs(launch["freeze_inventory"], launch["expected_freeze_hash"])
        root = Path(row["root"])
        receipt = root / "completed.json"
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved["plan_hash"] != plan_body["plan_hash"]:
                raise ValueError("cannot reuse results from another plan")
            if file_hash(root / "traces/manifest.json") != saved["run_manifest_hash"]:
                raise ValueError("completed run changed")
            continue
        import os, pwd

        if os.geteuid() != 0:
            raise PermissionError("formal runs require the administrator UID launcher")
        identity = pwd.getpwnam(launch["roles"]["agent"]["user"])
        if identity.pw_uid == 0:
            raise ValueError("agent must use a separate non-root UID")
        root.mkdir(parents=True, exist_ok=True)
        (root / "logs").mkdir(exist_ok=True)
        run_root = root / "traces"
        if run_root.exists():
            raise ValueError(
                "incomplete run exists; inspect and explicitly resume its harness before grid recovery"
            )
        run_root.mkdir(mode=0o700)
        os.chown(run_root, identity.pw_uid, identity.pw_gid)
        (root / "config.yaml").write_text(yaml.safe_dump(row["agent"]))
        atomic_json(root / "logs/launch.json", launch)
        # launcher requires root-owned non-writable config parents and actual isolated UIDs.
        subprocess.run(row["argv"], check=True)
        manifest = root / "traces/manifest.json"
        data = json.loads(manifest.read_text())
        if (
            data.get("policy_hash") != row["agent"]["policy"]["policy_hash"]
            or data.get("ablations") != row["agent"]["ablations"]
            or any(
                data.get("task", {}).get(k) != v
                for k, v in row["agent"]["task"].items()
            )
        ):
            raise ValueError("completed run differs from planned policy/task/ablation")
        if data.get("done") is not True:
            raise ValueError("run did not publish a completed manifest")
        atomic_json(
            receipt,
            {
                "plan_hash": plan_body["plan_hash"],
                "run_manifest_hash": file_hash(manifest),
            },
        )


# 读取实验配置并分派计划生成或已审阅计划执行。
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ablation", action="append", choices=sorted(ABLATIONS))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    raw = yaml.safe_load(args.config.read_text())
    cfg = ExperimentConfig.model_validate(raw)
    result = plan(cfg, args.ablation)
    if args.execute:
        execute_plan(result)
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
