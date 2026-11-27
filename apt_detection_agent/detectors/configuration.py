"""检测器配置及上游 Config 边界转换。"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Literal
import copy
from pydantic import Field, field_validator
from apt_detection_agent.utils.configuration import Strict
from apt_detection_agent.utils.configuration import EXPERIMENT
from apt_detection_agent.utils.storage import digest, file_hash
from apt_detection_agent.utils.configuration import WINDOW_NS, load_yaml, project_paths, resource_root




TRAIN = tuple(EXPERIMENT["train_partitions"])
TEST = tuple(EXPERIMENT["test_partitions"])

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
    source = load_yaml(resource_root() / "configs/preprocessing.yaml")
    execution = load_yaml(resource_root() / "configs/execution.yaml")
    definitions = []
    for name in settings["detectors"]:
        method = load_yaml(resource_root() / f"configs/detectors/{name}.yaml")
        spec = method["spec"]
        spec["supported_partitions"] = list(source["partitions"])
        spec["partition_parameters"] = {partition: {"source_export": {"public_source_manifest": source["public_source_manifest"], "window_ns": WINDOW_NS}} for partition in source["partitions"]}
        spec["parameters"] = {"cpu_threads": execution["detector_training"]["cpu_threads"]} if name == "ocr_apt" else {}
        definitions.append(spec)
    return DetectorConfig.model_validate({**defaults, **settings, "detectors": definitions, "partitions": source["partitions"]})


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










def get_darpa_tc_node_feats_from_cfg(cfg):
    features = cfg.construction.node_label_features
    return {
        kind: [x.strip() for x in features[kind].split(",")]
        for kind in ("subject", "file", "netflow")
    }


def get_dates_from_cfg(cfg):
    return cfg.dataset.train_dates + cfg.dataset.val_dates + cfg.dataset.test_dates


def decoder_matches_objective(decoder, objective):
    return decoder == "edge_mlp" and objective == "predict_edge_type"
