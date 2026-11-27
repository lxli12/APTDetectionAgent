"""检测器配置及上游 Config 边界转换。"""


from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
import copy

from pydantic import Field, field_validator

from apt_detection_agent.environment.schemas import Strict
from apt_detection_agent.preprocessing.datasets import (
    public_dataset,
    source_TEST as TEST,
    source_TRAIN as TRAIN,
)
from storage import (
    digest,
    file_hash,
    load_yaml,
    project_paths,
    resource_root,
)


CORE = {
    "velox": {
        "granularity": "edge",
        "anomaly_view": "semantic",
        "architecture": "linear",
        "upstream_config": "velox",
    },
    "orthrus": {
        "granularity": "node",
        "anomaly_view": "temporal_neighborhood",
        "architecture": "temporal_gnn",
        "upstream_config": "orthrus_non_snooped",
    },
}

CANDIDATES = {"ocr_apt", "nodlink"}

CANDIDATE_METADATA = {
    "ocr_apt": {
        "granularity": "local_subgraph",
        "anomaly_view": "topology",
        "architecture": "ocrgcn",
        "upstream_config": "ocrapt",
    },
    "nodlink": {
        "granularity": "node",
        "anomaly_view": "reconstruction",
        "architecture": "vae",
        "upstream_config": "nodlink",
    },
}


class Scoring(Strict):
    shard_by: Literal["event_day", "rows"] = "rows"
    state_policy: Literal["frozen"] = "frozen"
    max_rows: int = Field(default=10000, gt=0)


class DetectorSpec(Strict):
    template_id: str = Field(pattern=r"^[a-z][a-z0-9_]+$")
    adapter: str = Field(pattern=r"^[a-zA-Z_][\w.]*:[a-zA-Z_]\w*$")
    enabled: bool = True
    supported_partitions: list[str] = Field(min_length=1)
    feature_view: str
    anomaly_view: str = "behavioral"
    description: str = ""
    output_granularity: Literal["edge", "node", "local_subgraph", "entity_window"]
    fit: dict[str, Any] = Field(default_factory=dict)
    scoring: Scoring = Field(default_factory=Scoring)
    parameters: dict[str, Any] = Field(default_factory=dict)

    partition_parameters: dict[str, dict[str, Any]] = Field(default_factory=dict)

    # supported_partitions）。
    def public_metadata(self):
        return {
            "granularity": self.output_granularity,
            "description": self.description,
            "anomaly_view": self.anomaly_view,
            "feature_view": self.feature_view,
            "supported_partitions": self.supported_partitions,
        }

    @field_validator("supported_partitions")
    @classmethod
    def partitions(cls, values):
        if len(set(values)) != len(values) or not set(values) <= set(TRAIN) | set(TEST):
            raise ValueError("unique official partitions required")
        return values


class PartitionSource(Strict):
    snapshot_id: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)


class DetectorConfig(Strict):
    data_root: Path
    result_root: Path
    experiment: str = "default"
    # offline_scoring：仅开发验证显式开启全量测试评分；默认只准备在线推理资源。
    offline_scoring: bool = False
    artifact_store: Path
    output_root: Path
    detectors: list[DetectorSpec] = Field(min_length=1)
    partitions: dict[str, PartitionSource]
    workers: int = Field(default=1, ge=1, le=32)
    executor: Literal["thread", "process"] = "process"
    frozen_inventory: Path | None = None
    frozen_config_hash: str | None = None
    qualification: dict[str, Any] | None = None

    @property
    def registry_hash(self):
        return digest([x.model_dump(mode="json") for x in self.detectors if x.enabled])


def load_config(path):
    settings = load_yaml(Path(path))
    paths = project_paths(settings.get("data_root"), settings.get("result_root"))
    defaults = {
        "data_root": paths["data_root"],
        "result_root": paths["result_root"],
        "artifact_store": paths["data"]["processed"],
        "output_root": paths["result"]["detectors"],
    }
    return DetectorConfig.model_validate({**defaults, **settings})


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
            merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else copy.deepcopy(value)
        )
    return result


def load_profile(name):
    if name not in {"default", "orthrus", "orthrus_non_snooped", "velox"}:
        raise ValueError("unknown packaged profile")
    data = (
        load_yaml(resource_root() / "configs/detectors/profiles" / f"{name}.yml")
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
        "profiles": {
            p.name: file_hash(p)
            for p in sorted((repository / "configs/detectors/profiles").glob("*.yml"))
        },
    }


def build_config(profile, partition, work_root, db, use_cpu=False):
    if profile not in {"velox", "orthrus_non_snooped"}:
        raise ValueError("only frozen core profiles are supported")
    if set(db) - {"host", "port", "user", "password", "database"}:
        raise ValueError("unsupported database connection field")
    values = load_profile(profile)
    values.update(
        dataset={**public_dataset(partition), "name": partition},
        _use_cpu=use_cpu,
        _is_running_mc_dropout=False,
    )
    cfg = as_config(values)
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
