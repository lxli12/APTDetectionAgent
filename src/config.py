"""检测器配置、数据分区参数和方法能力声明。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Literal
import copy
import json
import sys

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import yaml

from env.schemas import Strict
from preprocessing.datasets import (
    public_dataset,
    source_TEST as TEST,
    source_TRAIN as TRAIN,
)
from storage import digest, file_hash, path_component

# 来源：pidsmaker/config/pipeline.py

# 定义研究人员使用的严格检测器配置与路径校验。


# 禁止配置中出现未声明字段。


# ── 检测器配置合同 ──
# 声明异常阈值的校准规则。
class Calibration(Strict):
    method: Literal["max_val_loss", "empirical_quantile", "original"] = "max_val_loss"
    quantile: float = Field(default=0.995, gt=0, le=1)


# 声明检测器评分阶段的配置。
class Scoring(Strict):
    shard_by: Literal["event_day", "rows"] = "rows"
    state_policy: Literal["frozen"] = "frozen"
    max_rows: int = Field(default=10000, gt=0)


# 声明单个检测器的算法、输入和适用范围。
class DetectorSpec(Strict):
    template_id: str = Field(pattern=r"^[a-z][a-z0-9_]+$")
    adapter: str = Field(pattern=r"^[a-zA-Z_][\w.]*:[a-zA-Z_]\w*$")
    adapter_version: str
    enabled: bool = True
    supported_partitions: list[str] = Field(min_length=1)
    feature_view: str
    anomaly_view: str = "behavioral"
    output_granularity: Literal["edge", "node", "local_subgraph", "entity_window"]
    seeds: list[int] = Field(min_length=1)
    fit: dict[str, Any] = Field(default_factory=dict)
    calibration: Calibration = Field(default_factory=Calibration)
    scoring: Scoring = Field(default_factory=Scoring)
    parameters: dict[str, Any] = Field(default_factory=dict)

    partition_parameters: dict[str, dict[str, Any]] = Field(default_factory=dict)

    # 验证原方法阈值规则适用于指定检测器。
    @model_validator(mode="after")
    def original_calibration_supported(self):
        if self.calibration.method == "original" and self.template_id not in {
            "ocrapt_local_subgraph",
            "nodlink_process_reconstruction",
        }:
            raise ValueError(
                "original calibration is supported by the two pinned candidate adapters only"
            )
        return self

    # 提取允许向 Agent 公开的检测器能力描述。
    def public_metadata(self):
        return {
            "granularity": self.output_granularity,
            "anomaly_view": self.anomaly_view,
            "feature_view": self.feature_view,
            "supported_partitions": self.supported_partitions,
        }

    # 校验检测器声明的分区范围。
    @field_validator("supported_partitions")
    @classmethod
    def partitions(cls, values):
        if len(set(values)) != len(values) or not set(values) <= set(TRAIN) | set(TEST):
            raise ValueError("unique official partitions required")
        return values

    # 检查随机种子列表是否合法。
    @field_validator("seeds")
    @classmethod
    def seeds_valid(cls, values):
        if len(set(values)) != len(values) or any(x < 0 for x in values):
            raise ValueError("unique nonnegative fixed seeds required")
        return values


# 声明分区对应的公开数据来源。
class PartitionSource(Strict):
    snapshot_id: str = Field(min_length=1)
    dump_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    source_config_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    parameters: dict[str, Any] = Field(default_factory=dict)


# 汇总检测器、资源路径与执行配置。
class DetectorConfig(Strict):
    schema_version: Literal[1] = 1
    data_root: Path
    experiment: str = "default"
    artifact_store: Path
    output_root: Path
    detectors: list[DetectorSpec] = Field(min_length=1)
    partitions: dict[str, PartitionSource]
    workers: int = Field(default=1, ge=1, le=32)
    executor: Literal["thread", "process"] = "process"
    frozen_inventory: Path | None = None
    frozen_config_hash: str | None = None
    qualification: dict[str, Any] | None = None

    # 检查路径、标识和配置中禁止出现的凭据。
    @model_validator(mode="after")
    def validate_paths_and_ids(self):
        if not self.data_root.is_absolute():
            raise ValueError("absolute confirmed data_root required")
        from storage import path_component

        path_component(self.experiment)
        root = self.data_root.resolve()
        for path in (self.artifact_store, self.output_root):
            if not path.is_absolute() or root not in path.resolve().parents:
                raise ValueError("all artifacts and outputs must be below data_root")
        ids = [x.template_id for x in self.detectors]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate template id")
        needed = {
            p for d in self.detectors if d.enabled for p in d.supported_partitions
        }
        if not needed <= self.partitions.keys():
            raise ValueError("source identity missing for configured partitions")

        # 递归拒绝直接嵌入配置的敏感连接信息。
        def check_secrets(value):
            if isinstance(value, dict):
                if any(
                    k.lower() in {"password", "api_key", "token", "secret"}
                    for k in value
                ):
                    raise ValueError(
                        "use protected environment/libpq credentials, not manifest values"
                    )
                for item in value.values():
                    check_secrets(item)
            elif isinstance(value, list):
                for item in value:
                    check_secrets(item)

        check_secrets(self.model_dump(mode="json"))
        return self

    # 计算检测器配置的注册表身份。
    @property
    def registry_hash(self):
        return digest([x.model_dump(mode="json") for x in self.detectors if x.enabled])


# ── 配置读取与递归合并 ──
# 读取配置文件并执行严格模型校验。
def load_config(path):

    return DetectorConfig.model_validate(yaml.safe_load(Path(path).read_text()))


ROOT = Path(__file__).resolve().parent


# 提供属性访问形式的嵌套模型配置。
class Config(dict):
    # 按属性名读取配置并处理缺失字段。
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None

    # 将属性赋值写入配置映射。
    def __setattr__(self, key, value):
        self[key] = value


# 将普通映射递归转换为配置对象。
def as_config(value):
    if isinstance(value, dict):
        return Config({k: as_config(v) for k, v in value.items()})
    if isinstance(value, list):
        return [as_config(v) for v in value]
    return value


# 递归合并配置覆盖值。
def merge(base, overlay):
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        result[key] = (
            merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else copy.deepcopy(value)
        )
    return result


def resource_root():
    """源码运行和安装包运行共用同一配置/来源清单，不依赖当前工作目录。"""
    candidates = (
        ROOT.parent,
        ROOT / "share/apt_agent",
        ROOT.parent / "share/apt_agent",
        Path(sys.prefix) / "share/apt_agent",
    )
    for root in candidates:
        if (root / "configs/detectors/profiles/default.yml").is_file() and (
            root / "docs/detector-source-manifest.json"
        ).is_file():
            return root
    raise FileNotFoundError(
        "installed detector profiles and source manifest are missing"
    )


# ── 原方法配置与工作路径 ──
# 加载指定方法的 YAML 参数。
def load_profile(name):
    if name not in {"default", "orthrus", "orthrus_non_snooped", "velox"}:
        raise ValueError("unknown packaged profile")
    data = (
        yaml.safe_load(
            (resource_root() / "configs/detectors/profiles" / f"{name}.yml").read_text()
        )
        or {}
    )
    parent = data.pop("_include_yml", None)
    return merge(load_profile(parent), data) if parent else data


def bundled_identity():
    """对项目自己的实现和方法配置计算身份；旧产物清单保持不变。"""
    package = Path(__file__).resolve().parent
    repository = resource_root()
    paths = sorted(package.rglob("*.py"))
    return {
        "source_hash": digest(
            {str(p.relative_to(package)): file_hash(p) for p in paths}
        ),
        "manifest_hash": file_hash(repository / "docs/detector-source-manifest.json"),
        "integration_hash": digest(
            {str(p.relative_to(package)): file_hash(p) for p in paths}
        ),
        "profiles": {
            p.name: file_hash(p)
            for p in sorted((repository / "configs/detectors/profiles").glob("*.yml"))
        },
    }


# 组合数据分区与检测方法的有效配置。
def build_config(profile, partition, work_root, db, seed=0, use_cpu=False):
    if profile not in {"velox", "orthrus_non_snooped"}:
        raise ValueError("only frozen core profiles are supported")
    if set(db) - {"host", "port", "user", "password", "database"}:
        raise ValueError("unsupported database connection field")
    physical_database = db.get("database")
    if physical_database is not None and (
        not isinstance(physical_database, str)
        or not physical_database
        or "\0" in physical_database
    ):
        raise ValueError("database must be a nonempty name")
    values = load_profile(profile)
    values.update(
        dataset={**public_dataset(partition), "name": partition},
        database={
            "host": db.get("host"),
            "user": db.get("user"),
            "password": db.get("password"),
            "port": int(db.get("port", 5432)),
        },
        _use_cpu=use_cpu,
        _is_running_mc_dropout=False,
    )
    if physical_database is not None:
        # A restored snapshot may have a different physical name. Keep official
        # partition/date/type metadata unchanged; only route the connection.
        values["dataset"]["database"] = physical_database
        values["dataset"]["database_all_file"] = physical_database
    cfg = as_config(values)
    cfg.training.seed = seed
    cfg.featurization.seed = seed
    cfg.batching.multi_dataset_training = False
    cfg.featurization.multi_dataset_training = False
    cfg.batching.global_batching.global_batching_batch_size = None
    cfg.batching.global_batching.global_batching_batch_size_inference = None
    cfg.batching.inter_graph_batching.inter_graph_batch_size = None
    cfg.training.decoder.predict_edge_type.balanced_loss = False
    cfg.construction.mimicry_edge_num = 0
    if cfg.featurization.training_split != "train" or cfg.training.decoder.use_few_shot:
        raise ValueError("unsafe core fit profile")
    bind_work_paths(cfg, work_root)
    for section in cfg.values():
        if isinstance(section, dict) and "_logs_dir" in section:
            Path(section["_logs_dir"]).mkdir(parents=True, exist_ok=True)
    return cfg


# 将配置中的中间产物目录绑定到本次工作路径。
def bind_work_paths(cfg, work_root):
    """Bind paths after atomic publication, without changing immutable artifacts."""
    work = Path(work_root).resolve()
    for stage in (
        "construction",
        "transformation",
        "featurization",
        "feat_inference",
        "batching",
        "training",
    ):
        section = cfg[stage]
        section._task_path = str(work / stage)
        section._logs_dir = str(work / stage / "logs")
    cfg.construction._graphs_dir = str(work / "construction" / "graphs")
    cfg.construction._dicts_dir = str(work / "construction" / "dicts")
    cfg.transformation._graphs_dir = str(work / "transformation" / "graphs")
    cfg.featurization._model_dir = str(work / "featurization" / "models")
    cfg.feat_inference._edge_embeds_dir = str(work / "feat_inference" / "edges")
    cfg.batching._preprocessed_graphs_dir = str(work / "batching" / "graphs")
    return cfg


# 读取配置选择的 DARPA 节点属性。
def get_darpa_tc_node_feats_from_cfg(cfg):
    features = cfg.construction.node_label_features
    return {
        kind: [x.strip() for x in features[kind].split(",")]
        for kind in ("subject", "file", "netflow")
    }


# 取得当前数据划分的日期。
def get_dates_from_cfg(cfg):
    return cfg.dataset.train_dates + cfg.dataset.val_dates + cfg.dataset.test_dates


# 为多数据集运行更新配置。
def update_cfg_for_multi_dataset(cfg, dataset):
    raise ValueError("cross-partition feature fitting is prohibited")


# 检查解码器与训练目标兼容。
def decoder_matches_objective(decoder, objective):
    return decoder == "edge_mlp" and objective == "predict_edge_type"


CORE = {
    "velox_edge_semantic": {
        "granularity": "edge",
        "anomaly_view": "semantic",
        "architecture": "linear",
        "upstream_config": "velox",
    },
    "orthrus_ano_temporal_node": {
        "granularity": "node",
        "anomaly_view": "temporal_neighborhood",
        "architecture": "temporal_gnn",
        "upstream_config": "orthrus_non_snooped",
    },
}


CANDIDATES = {"ocrapt_local_subgraph", "nodlink_process_reconstruction"}


CANDIDATE_METADATA = {
    "ocrapt_local_subgraph": {
        "granularity": "local_subgraph",
        "anomaly_view": "topology",
        "architecture": "ocrgcn",
        "upstream_config": "ocrapt",
    },
    "nodlink_process_reconstruction": {
        "granularity": "node",
        "anomaly_view": "reconstruction",
        "architecture": "vae",
        "upstream_config": "nodlink",
    },
}


STATISTICAL_METADATA = {
    "granularity": "entity_window",
    "anomaly_view": "statistical",
    "profile": "partition_local_normal",
}


# ── Agent 配置解析 ──
def resolve_settings(config, args):
    """CLI选择本次实验，允许覆盖已有参数；不为每次运行另建源码配置。"""
    if args.model not in config["models"]:
        raise ValueError("unknown model profile: " + args.model)
    settings = merge(config["defaults"], config["models"][args.model])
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


# ── 实验组合与计划展开 ──
# 表示一个模型与消融条件组合。
class Variant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy: Literal["base", "sft", "dec_grpo"]
    ablation: Literal["full", "no_knowledge", "no_memory", "no_detector"] = "full"
    # Each configuration/ablation is preregistered in its own immutable freeze.
    frozen_inventory: Path
    freeze_hash: str
    agent_template: Path
    launch_template: Path


# 声明可复用实验配置和比较维度。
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


# 将所选模型配置绑定到策略调用参数。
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


# 展开配置选定的实验组合。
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
                agent["ablations"].update(AGENT_ABLATIONS[variant.ablation])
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


AGENT_ABLATIONS = {
    "full": {},
    "no_knowledge": {"disable_knowledge": True},
    "no_memory": {"disable_memory": True},
    "no_detector": {"disable_detector": True},
}
