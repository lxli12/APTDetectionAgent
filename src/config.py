"""检测器配置及上游 Config 边界转换。"""

# 模块关系：严格方法配置模型 → 合并配置与源码身份 → 绑定数据及工作路径 → 原生方法常量；训练划分和调查任务角色不混用。

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal
import copy

from pydantic import Field, field_validator, model_validator
import yaml

from env.schemas import Strict
from preprocessing.datasets import (
    public_dataset,
    source_TEST as TEST,
    source_TRAIN as TRAIN,
)
from storage import digest, file_hash, path_component, resource_root


# 类型职责：以声明字段保存 Scoring 配置／状态；字段含义见下方逐项说明。
class Scoring(Strict):
    # 字段：shard_by — 评分分片的容量上限和分片规则。
    shard_by: Literal["event_day", "rows"] = "rows"
    # 字段：state_policy — 检测评分使用的状态策略；冻结资源不能在线训练。
    state_policy: Literal["frozen"] = "frozen"
    # 字段：max_rows — 评分分片的容量上限和分片规则。
    max_rows: int = Field(default=10000, gt=0)


# 类型职责：以声明字段保存 DetectorSpec 配置／状态；字段含义见下方逐项说明。
class DetectorSpec(Strict):
    # 字段：template_id — 当前检测器或算法实现标识。
    template_id: str = Field(pattern=r"^[a-z][a-z0-9_]+$")
    # 字段：adapter — 可动态导入的准备适配器入口，格式为 module:Class。
    adapter: str = Field(pattern=r"^[a-zA-Z_][\w.]*:[a-zA-Z_]\w*$")
    # 字段：enabled — 是否纳入实际启用的检测器注册表。
    enabled: bool = True
    # 字段：supported_partitions — 该方法声明支持的数据分区。
    supported_partitions: list[str] = Field(min_length=1)
    # 字段：feature_view — 当前检测器采用的特征视角。
    feature_view: str
    # 字段：anomaly_view — 检测方法的异常视角描述。
    anomaly_view: str = "behavioral"
    # 字段：description — 显示标签或阶段说明。
    description: str = ""
    # 字段：output_granularity — 检测分数对应的对象粒度。
    output_granularity: Literal["edge", "node", "local_subgraph", "entity_window"]
    # 字段：seeds — 查询起始实体集合或实验随机种子集合，由所属模块区分。
    seeds: list[int] = Field(min_length=1)
    # 字段：fit — 原生检测器拟合参数，不是调查模型输出。
    fit: dict[str, Any] = Field(default_factory=dict)
    # 字段：scoring — 离线评分分片及状态策略配置。
    scoring: Scoring = Field(default_factory=Scoring)
    # 字段：parameters — 当前组件的参数映射。
    parameters: dict[str, Any] = Field(default_factory=dict)

    # 字段：partition_parameters — 按分区覆盖的参数映射。
    partition_parameters: dict[str, dict[str, Any]] = Field(default_factory=dict)

    # 用途：提取允许向 Agent 公开的检测器能力描述。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：字典（granularity, description, anomaly_view, feature_view,
    # supported_partitions）。
    def public_metadata(self):
        return {
            "granularity": self.output_granularity,
            "description": self.description,
            "anomaly_view": self.anomaly_view,
            "feature_view": self.feature_view,
            "supported_partitions": self.supported_partitions,
        }

    # 用途：校验检测器声明的分区范围。
    # 输入：values：待转换、校验或计算的输入值。
    # 返回：values。
    @field_validator("supported_partitions")
    @classmethod
    def partitions(cls, values):
        if len(set(values)) != len(values) or not set(values) <= set(TRAIN) | set(TEST):
            raise ValueError("unique official partitions required")
        return values

    # 用途：检查随机种子列表是否合法。
    # 输入：values：待转换、校验或计算的输入值。
    # 返回：values。
    @field_validator("seeds")
    @classmethod
    def seeds_valid(cls, values):
        if len(set(values)) != len(values) or any(x < 0 for x in values):
            raise ValueError("unique nonnegative fixed seeds required")
        return values


# 类型职责：以声明字段保存 PartitionSource 配置／状态；字段含义见下方逐项说明。
class PartitionSource(Strict):
    # 字段：snapshot_id — 源数据快照标识和转储内容摘要。
    snapshot_id: str = Field(min_length=1)
    # 字段：dump_hash — 源数据快照标识和转储内容摘要。
    dump_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    # 字段：source_config_hash — 公开源配置的内容摘要。
    source_config_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    # 字段：parameters — 当前组件的参数映射。
    parameters: dict[str, Any] = Field(default_factory=dict)


# 类型职责：以声明字段保存 DetectorConfig 配置／状态；字段含义见下方逐项说明。
class DetectorConfig(Strict):
    # 字段：data_root — 数据、结果或工作文件根目录。
    data_root: Path
    # 字段：experiment — 实验名称，用作受限的单级结果目录名。
    experiment: str = "default"
    # offline_scoring：仅开发验证显式开启全量测试评分；默认只准备在线推理资源。
    offline_scoring: bool = False
    # 字段：artifact_store — 所属组件的根目录或产物存储对象。
    artifact_store: Path
    # 字段：output_root — 当前实验或准备阶段的结果根目录。
    output_root: Path
    # 字段：detectors — 启用的检测器标识集合。
    detectors: list[DetectorSpec] = Field(min_length=1)
    # 字段：partitions — 本配置实际运行的数据分区集合。
    partitions: dict[str, PartitionSource]
    # 字段：workers — 离线计算并行工作数。
    workers: int = Field(default=1, ge=1, le=32)
    # 字段：executor — 当前同名工具的执行回调。
    executor: Literal["thread", "process"] = "process"
    # 字段：frozen_inventory — 冻结实验配置摘要或输入清单。
    frozen_inventory: Path | None = None
    # 字段：frozen_config_hash — 冻结实验配置摘要或输入清单。
    frozen_config_hash: str | None = None
    # 字段：qualification — 独立准入评价的配置。
    qualification: dict[str, Any] | None = None

    # 用途：检查路径、标识和配置中禁止出现的凭据。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self。
    @model_validator(mode="after")
    def validate_paths_and_ids(self):
        if not self.data_root.is_absolute():
            raise ValueError("absolute confirmed data_root required")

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

        # 用途：递归拒绝直接嵌入配置的敏感连接信息。
        # 输入：value：待转换、校验或计算的输入值。
        # 返回：None；具体状态／文件更新见下方执行步骤。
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

    # 用途：计算检测器配置的注册表身份。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：digest([x.model_dump(mode='json') for x in self.detectors if x.enabled])。
    @property
    def registry_hash(self):
        return digest([x.model_dump(mode="json") for x in self.detectors if x.enabled])


# 用途：读取 YAML 并通过 DetectorConfig 严格校验后返回检测器准备配置。
# 输入：path：待读取、写入或核验的路径。
# 返回：DetectorConfig.model_validate(yaml.safe_load(Path(path).read_text()))。
def load_config(path):

    return DetectorConfig.model_validate(yaml.safe_load(Path(path).read_text()))


# 类型职责：支持字典键与属性访问的配置容器；转换由 as_config 递归完成。
class Config(dict):
    # 用途：按属性名读取配置并处理缺失字段。
    # 输入：key：映射键或内容寻址身份。
    # 返回：self[key]。
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None

    # 用途：将属性赋值写入配置映射。
    # 输入：key：映射键或内容寻址身份。
    #       value：待转换、校验或计算的输入值。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def __setattr__(self, key, value):
        self[key] = value


# 用途：递归把字典转换为支持属性访问的配置对象，列表元素同步转换。
# 输入：value：待转换、校验或计算的输入值。
# 返回：Config({k: as_config(v) for (k, v) in value.items()})；或 按推导式筛选／映射后的列表；或 value。
def as_config(value):
    if isinstance(value, dict):
        return Config({k: as_config(v) for k, v in value.items()})
    if isinstance(value, list):
        return [as_config(v) for v in value]
    return value


# 用途：递归合并配置映射，覆盖层优先；不在原输入上修改。
# 输入：base：配置合并的基础层与优先覆盖层。
#       overlay：配置合并的基础层与优先覆盖层。
# 返回：result。
def merge(base, overlay):
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        result[key] = (
            merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else copy.deepcopy(value)
        )
    return result


# 用途：加载检测器方法配置，并按继承关系合并父配置。
# 输入：name：当前对象、资源或字段的名称。
# 返回：merge(load_profile(parent), data) if parent else data。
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


# 输入：无显式参数；使用本模块声明的配置或进程参数。
# 返回：字典（source_hash, profiles）。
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


# 用途：把方法配置、数据分区、数据库和工作路径组合成原生检测器配置。
# 输入：profile：方法配置、执行配置或正常统计参照，按当前组件区分。
#       partition：数据分区标识；不能与其他分区的资源混用。
#       work_root：数据、结果或工作文件根目录。
#       db：数据库、RPC 连接或连接配置；不得写入公开产物。
#       seed：实验随机种子；默认 0。
#       use_cpu：计算设备或是否强制使用 CPU；默认 False。
# 返回：cfg。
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


# 用途：产物原子发布后绑定当前工作路径，不改写已发布的不可变资源。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       work_root：数据、结果或工作文件根目录。
# 返回：cfg。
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


# 用途：解析各实体类型的特征字段清单，供节点标签与特征构造共用。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：按推导式整理的映射。
def get_darpa_tc_node_feats_from_cfg(cfg):
    features = cfg.construction.node_label_features
    return {
        kind: [x.strip() for x in features[kind].split(",")]
        for kind in ("subject", "file", "netflow")
    }


# 用途：按训练、验证、测试顺序返回配置声明的日期。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：cfg.dataset.train_dates + cfg.dataset.val_dates + cfg.dataset.test_dates。
def get_dates_from_cfg(cfg):
    return cfg.dataset.train_dates + cfg.dataset.val_dates + cfg.dataset.test_dates


# 用途：明确拒绝跨分区特征拟合，阻止上游多数据集调用绕过隔离约束。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验；本实现不读取此参数，保留统一回调／协议签名。
#       dataset：数据分区标识；不能与其他分区的资源混用；本实现不读取此参数，保留统一回调／协议签名。
# 返回：不返回成功结果；此入口明确抛出异常以阻止不允许的调用。
def update_cfg_for_multi_dataset(cfg, dataset):
    raise ValueError("cross-partition feature fitting is prohibited")


# 用途：检查当前允许的解码器与训练目标组合是否一致。
# 输入：decoder：解码器和预测目标标识。
#       objective：解码器和预测目标标识。
# 返回：decoder == 'edge_mlp' and objective == 'predict_edge_type'。
def decoder_matches_objective(decoder, objective):
    return decoder == "edge_mlp" and objective == "predict_edge_type"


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
