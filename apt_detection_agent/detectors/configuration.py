"""加载方法配置、数据来源与执行资源，形成训练发布所需的统一配置。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator

from apt_detection_agent.utils.configuration import (
    EXPERIMENT,
    Strict,
    WINDOW_NS,
    load_yaml,
    project_paths,
    resource_root,
)
from apt_detection_agent.utils.storage import digest

TRAIN = tuple(EXPERIMENT["train_partitions"])
TEST = tuple(EXPERIMENT["test_partitions"])
CALIBRATION_SPLITS = {
    "velox": "validation",
    "orthrus": "validation",
    "nodlink": "train",
    "ocr_apt": "validation",
}


class Scoring(Strict):
    """声明冻结分数的分片格式和每片规模。"""

    shard_by: Literal["event_day", "rows"] = "rows"
    state_policy: Literal["frozen"] = "frozen"
    max_rows: int = Field(default=10000, gt=0)


class DetectorSpec(Strict):
    """定义一个检测方法的公开能力、训练参数与支持分区。"""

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

    def public_metadata(self):
        """只导出 Agent 可见的能力描述，不暴露训练资源或标签。"""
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
        """确保分区没有重复且属于固定实验划分。"""
        if len(set(values)) != len(values) or not set(values) <= set(TRAIN) | set(TEST):
            raise ValueError("unique official partitions required")
        return values


class PartitionSource(Strict):
    """标识分区数据快照和数据准备参数。"""

    snapshot_id: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)


class DetectorConfig(Strict):
    """统一持有方法清单、路径、分区及测试输入冻结信息。"""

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
        """标识当前启用方法的完整配置，用于冻结资源匹配。"""
        return digest([x.model_dump(mode="json") for x in self.detectors if x.enabled])


def load_config(path):
    """分别读取方法、预处理和资源配置，再按唯一来源组装训练入口。"""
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
        spec["partition_parameters"] = {
            partition: {
                "source_export": {
                    "public_source_manifest": source["public_source_manifest"],
                    "window_ns": WINDOW_NS,
                }
            }
            for partition in source["partitions"]
        }
        spec["parameters"] = (
            {
                name: execution["detector_training"][name]
                for name in ("cpu_threads", "device")
            }
            if name == "ocr_apt"
            else {}
        )
        definitions.append(spec)
    return DetectorConfig.model_validate(
        {
            **defaults,
            **settings,
            "detectors": definitions,
            "partitions": source["partitions"],
        }
    )
