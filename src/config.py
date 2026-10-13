"""检测器配置、数据分区参数和方法能力声明。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
import copy
import sys

from pydantic import Field, field_validator, model_validator
import yaml

from env.schemas import Strict
from preprocessing.datasets import (
    public_dataset,
    source_TEST as TEST,
    source_TRAIN as TRAIN,
)
from storage import digest, file_hash

# 来源：pidsmaker/config/pipeline.py

# 定义研究人员使用的严格检测器配置与路径校验。


# 禁止配置中出现未声明字段。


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


# 读取配置文件并执行严格模型校验。
def load_config(path):

    return DetectorConfig.model_validate(yaml.safe_load(Path(path).read_text()))


ROOT = Path(__file__).resolve().parent


class Config(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None

    def __setattr__(self, key, value):
        self[key] = value


def as_config(value):
    if isinstance(value, dict):
        return Config({k: as_config(v) for k, v in value.items()})
    if isinstance(value, list):
        return [as_config(v) for v in value]
    return value


def merge(base, overlay):
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        result[key] = (
            merge(result.get(key, {}), value)
            if isinstance(value, dict)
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
        _test_mode=False,
        _debug=False,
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


def get_darpa_tc_node_feats_from_cfg(cfg):
    features = cfg.construction.node_label_features
    return {
        kind: [x.strip() for x in features[kind].split(",")]
        for kind in ("subject", "file", "netflow")
    }


def get_dates_from_cfg(cfg):
    return cfg.dataset.train_dates + cfg.dataset.val_dates + cfg.dataset.test_dates


def update_cfg_for_multi_dataset(cfg, dataset):
    raise ValueError("cross-partition feature fitting is prohibited")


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
