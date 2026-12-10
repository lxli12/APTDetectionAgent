"""读取实验协议、路径和组件配置，并在 CUDA 依赖导入前确定进程设备范围。"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict
import yaml

ROOT = Path(__file__).resolve().parents[2]
MODELS_CONFIG = ROOT / "configs/models.yaml"
EXPERIMENT = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
SEED = EXPERIMENT["seed"]
TRAIN_PARTITIONS = tuple(EXPERIMENT["train_partitions"])
TEST_PARTITIONS = tuple(EXPERIMENT["test_partitions"])
WINDOW_NS = EXPERIMENT["window_minutes"] * 60 * 1_000_000_000

CUDA_ALLOWED_ENV = "APT_CUDA_ALLOWED_DEVICES"
CUDA_RNG_ENV = "APT_CUDA_RNG_DEVICES"
CUDA_BOUND_ENV = "APT_CUDA_BOUND"


ABLATION_FLAGS = (
    "no_note_memory", "no_task_memory", "no_memory_retrieval", "no_event_wakeup",
    "no_case_context", "no_alert_context", "no_context_deduplication", "no_action_history", "no_history_compaction", "no_detector", "no_filter_agent", "no_reviewer_agent",
)


def ablation_settings(values=None):
    """在装配时核对独立组件开关，默认均保留组件。"""
    values = values or {}
    if set(values) - set(ABLATION_FLAGS) or any(type(value) is not bool for value in values.values()):
        raise ValueError("INVALID_ARGUMENT: unknown ablation component; choose " + ", ".join(ABLATION_FLAGS))
    return {name: values.get(name, False) for name in ABLATION_FLAGS}


def select_ablations(settings, selected, resume=False):
    """组合多个独立no开关，并在新实验首次运行前冻结。"""
    if resume and selected:
        raise ValueError("UNAVAILABLE: --resume preserves frozen ablations; omit --ablation.")
    if selected:
        settings["ablations"] = ablation_settings({**settings.get("ablations", {}), **dict.fromkeys(selected, True)})
    return settings


class ResumeStateMismatch(ValueError):
    """表示续跑状态与当前配置不匹配，停止恢复并保留原状态。"""


def cuda_process_environment(devices, *, rng_devices=None):
    """按物理卡号限制执行设备，更换卡时保留原随机状态的索引。"""
    inherited = os.environ.get(CUDA_ALLOWED_ENV, os.environ.get("CUDA_VISIBLE_DEVICES"))
    allowed = None if inherited is None else [device.strip() for device in inherited.split(",")]
    selected = []
    for device in devices:
        device = str(device)
        if not device.startswith("cuda"):
            continue
        physical = device.partition(":")[2] or (allowed[0] if allowed and allowed[0] else "0")
        if allowed is not None and physical not in allowed:
            raise ValueError(f"GPU {physical} is outside CUDA_VISIBLE_DEVICES={inherited}")
        if physical not in selected:
            selected.append(physical)
    rng_indices = selected
    if rng_devices is not None:
        rng_indices = list(dict.fromkeys(
            str(device).partition(":")[2] or "0" for device in rng_devices if str(device).startswith("cuda")
        ))
        if len(rng_indices) != len(selected):
            raise ValueError("GPU override must preserve the number of CUDA RNG streams")
    return {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": ",".join(selected),
        CUDA_RNG_ENV: ",".join(rng_indices),
        CUDA_BOUND_ENV: "1",
    }

def cuda_device(device):
    """将物理设备配置转换为本进程可见范围内的 CUDA 编号。"""
    device = str(device)
    if not device.startswith("cuda"):
        return device
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return device
    physical = device.partition(":")[2] or visible.split(",")[0]
    return f"cuda:{visible.split(',').index(physical)}"


def local_model_devices(policy, gpus):
    """在启动时解析模型选卡，核对分片数且不为外部服务暴露设备。"""
    selected = [] if gpus is None else ([gpus] if isinstance(gpus, int) else list(gpus))
    if policy.get("vllm", {}).get("service_url"):
        if selected:
            raise ValueError("external vLLM services select GPUs in 'serve-model'; omit client GPU arguments")
        return []
    expected = policy["vllm"]["tensor_parallel_size"]
    if len(selected) != expected or len(set(selected)) != len(selected) or any(type(gpu) is not int or gpu < 0 for gpu in selected):
        raise ValueError(f"local model requires {expected} distinct nonnegative GPU indices, got {selected}")
    return [f"cuda:{gpu}" for gpu in selected]


def agent_cuda_roles(config, llm_gpu, detector_gpu, *, model_only=False, filter_agent_gpu=None):
    """分别约束实际启动的角色，独立模型预检不启动检测器。"""
    local = config["policy"].get("kind", "api") == "local"
    native = not model_only and config["environment"]["execution"]["profile"] == "cold_integrated"
    devices = []
    filter_config = None if ablation_settings(config.get("ablations"))["no_filter_agent"] else config.get("filter_agent")
    for name, policy, gpu in (("llm", config["policy"], llm_gpu), ("filter-agent", filter_config["policy"] if filter_config else {}, filter_agent_gpu)):
        if policy.get("kind") == "local":
            devices.extend(local_model_devices(policy, gpu))
        elif gpu is not None:
            raise ValueError(f"no local {name} GPU role; omit --{name}-gpu")
    for name, active, gpu in (("detector", native, detector_gpu),):
        if active and (gpu is None or gpu < 0):
            raise ValueError(f"--{name}-gpu is required for the active {name} role")
        if not active and gpu is not None:
            raise ValueError(f"no active {name} GPU role; omit --{name}-gpu")
        if active:
            devices.append(f"cuda:{gpu}")
    return [], devices


def learning_cuda_roles(method, mode, train_gpus, rollout_gpus):
    """只接受本次训练或采样服务对应的必填设备列表。"""
    rollout = method == "rl" and mode == "rollout"
    selected = rollout_gpus if rollout else train_gpus
    irrelevant = train_gpus if rollout else rollout_gpus
    flag = "--rollout-gpus" if rollout else "--train-gpus"
    if not selected or any(gpu < 0 for gpu in selected):
        raise ValueError(f"{flag} requires nonnegative physical GPU indices")
    if irrelevant is not None:
        raise ValueError("specify only the GPU role launched by this command")
    return [f"cuda:{gpu}" for gpu in selected]


def bootstrap_cuda_environment():
    """仅用轻量配置依赖解析入口，在导入 Torch、Swift 或 vLLM 前限制设备。"""
    original = getattr(sys, "orig_argv", ())
    module = original[original.index("-m") + 1] if "-m" in original else None
    public_entries = {
        "apt_detection_agent",
        "apt_detection_agent.learning.sft",
        "apt_detection_agent.learning.rl",
        "apt_detection_agent.learning.trajectories",
        "apt_detection_agent.evaluation.eval_det_base",
    }
    if os.environ.get(CUDA_BOUND_ENV) == "1" and module not in public_entries:
        return
    if module is None or not module.startswith("apt_detection_agent"):
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        os.environ.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": visible, CUDA_ALLOWED_ENV: visible, CUDA_RNG_ENV: visible, CUDA_BOUND_ENV: "1"})
        return
    argv = list(original[original.index("-m") + 2:])
    action = argv.pop(0) if module == "apt_detection_agent" and argv else module.rsplit(".", 1)[-1]
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gpu", "--gpus", nargs="+", type=int)
    parser.add_argument("--llm-gpu", nargs="+", action="extend", type=int)
    parser.add_argument("--filter-agent-gpu", nargs="+", action="extend", type=int)
    parser.add_argument("--detector-gpu", type=int)
    parser.add_argument("--train-gpus", nargs="+", type=int)
    parser.add_argument("--rollout-gpus", nargs="+", type=int)
    parser.add_argument("--config", action="append", default=[])
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--datasets_name")
    parser.add_argument("--exp_name")
    parser.add_argument("--mode", default="train")
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--models-config", default=MODELS_CONFIG)
    parser.add_argument("--episodes")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--role", choices=("main", "filter-agent"), default="filter-agent")
    args, _ = parser.parse_known_args(argv)
    requested = [f"cuda:{gpu}" for gpu in args.gpu or ()]
    if any(gpu < 0 for gpu in [*(args.gpu or []), *(args.llm_gpu or []), *(args.filter_agent_gpu or [])]) or (args.detector_gpu is not None and args.detector_gpu < 0):
        raise ValueError("GPU arguments must be nonnegative physical indices")
    process_devices, allowed_devices = [], requested.copy()
    help_only = any(value in {"-h", "--help"} for value in argv)
    if not help_only and action in {"agent", "agent-jobs"} and (action == "agent" or (argv and argv[0] in {"run", "check-model", "serve-model"})):
        paths = args.config if action == "agent" else [MethodPaths(agent_root(args.datasets_name, args.exp_name), "agent").results / "config.yaml"]
        config = select_ablations(load_configuration(paths, args.overrides), getattr(args, "ablation", ()) or ())
        if requested:
            raise ValueError("Agent roles require separate --llm-gpu and --detector-gpu, not --gpu")
        if action == "agent-jobs" and argv[0] == "serve-model":
            role = config if args.role == "main" else config.get("filter_agent")
            if not role or role["policy"].get("kind") != "local":
                raise ValueError("serve-model requires an active local model role")
            policy = copy.deepcopy(role["policy"])
            policy["vllm"]["service_url"] = None
            selected = args.llm_gpu if args.role == "main" else args.filter_agent_gpu
            if args.detector_gpu is not None or (args.filter_agent_gpu if args.role == "main" else args.llm_gpu) is not None:
                raise ValueError("serve-model accepts only the selected role's GPU arguments")
            allowed_devices = local_model_devices(policy, selected)
        else:
            process_devices, allowed_devices = agent_cuda_roles(config, args.llm_gpu, args.detector_gpu, model_only=action == "agent-jobs" and argv[0] == "check-model", filter_agent_gpu=args.filter_agent_gpu)
    elif not help_only and action == "baseline":
        if argv and argv[0] == "train":
            process_devices = requested[:1]
        else:
            allowed_devices = [f"cuda:{gpu}" for gpu in args.llm_gpu or ()]
            if args.detector_gpu is not None:
                allowed_devices.append(f"cuda:{args.detector_gpu}")
    elif not help_only and action == "detector" and argv and argv[0] == "train":
        if not requested:
            raise ValueError("Detector training requires --gpu")
        process_devices = requested[:1]
    elif not help_only and action in {"sft", "rl"}:
        if requested:
            raise ValueError("training and rollout require separate --train-gpus or --rollout-gpus")
        allowed_devices = learning_cuda_roles(action, args.mode, args.train_gpus, args.rollout_gpus)
        if args.filter_agent_gpu is not None:
            if action != "rl":
                raise ValueError("INVALID_ARGUMENT: '--filter-agent-gpu' is only valid for an active RL filter-agent service.")
            allowed_devices.extend(f"cuda:{gpu}" for gpu in args.filter_agent_gpu)
    elif not help_only and action == "trajectories" and argv and argv[0] in {"generate", "batch"}:
        models = model_registry(args.models_config)
        if argv[0] == "generate":
            config = load_configuration(args.config)
            config["policy"] = models[args.model[0]]["policy"]
            process_devices, allowed_devices = agent_cuda_roles(config, args.llm_gpu, args.detector_gpu, filter_agent_gpu=args.filter_agent_gpu)
        elif args.execute:
            config = load_configuration(args.config)
            episodes = json.loads(Path(args.episodes).read_text())
            local_policies = [models[name]["policy"] for name in args.model if models[name]["policy"].get("kind", "api") == "local"]
            local = bool(local_policies)
            native = any(
                episode["task"]["partition"] == args.datasets_name
                and episode["environment"]["execution"]["profile"] == "cold_integrated"
                and not episode["environment"]["execution"].get("cache_root")
                for episode in episodes
            )
            roles = {"filter_agent": config.get("filter_agent"), "policy": local_policies[0] if local else {"kind": "api"}, "environment": {"execution": {"profile": "cold_integrated" if native else "warm_cached"}}}
            process_devices, allowed_devices = agent_cuda_roles(roles, args.llm_gpu, args.detector_gpu, filter_agent_gpu=args.filter_agent_gpu)
            for policy in local_policies[1:]:
                local_model_devices(policy, args.llm_gpu)
    if help_only:
        allowed_devices = []
    scope = cuda_process_environment(allowed_devices)
    process = cuda_process_environment(process_devices)
    os.environ.update({**process, CUDA_ALLOWED_ENV: scope["CUDA_VISIBLE_DEVICES"]})


def load_configuration(paths, overrides=()):
    """合并配置和点路径覆盖，供轻量启动及正式运行共同消费。"""
    combined = {}
    for path in paths:
        layer = load_yaml(Path(path))
        if not isinstance(layer, dict):
            raise ValueError("configuration file must contain a mapping")
        combined = merge(combined, layer)
    for item in overrides:
        key, separator, value = item.partition("=")
        if not separator or any(not part for part in key.split(".")):
            raise ValueError("override must be dotted.path=value")
        layer = yaml.safe_load(value)
        for part in reversed(key.split(".")):
            layer = {part: layer}
        combined = merge(combined, layer)
    return resolve_root_paths(combined)


class Contract(BaseModel):
    """定义禁止额外字段并校验赋值的公共数据合同。"""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Strict(BaseModel):
    """定义拒绝额外配置字段的基础类型。"""

    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class MethodPaths:
    """从实验根目录派生一种方法的唯一分类目录。"""

    root: Path
    method: str

    @classmethod
    def from_method_directory(cls, directory):
        """从已分类的方法目录定位同一实验的其他类别。"""
        directory = Path(directory)
        return cls(directory.parent.parent, directory.name)

    def __post_init__(self):
        """限制方法名为单个目录，确保分类路径不被覆盖。"""
        if not self.method or self.method in {".", ".."} or Path(self.method).name != self.method:
            raise ValueError("method must be a nonempty directory name")

    def directory(self, category):
        """按产物类别定位方法目录，不创建副本或兼容路径。"""
        return Path(self.root) / category / self.method

    @property
    def artifacts(self):
        """定位冻结资源。"""
        return self.directory("artifacts")

    @property
    def model_weights(self):
        """定位检测器最终选定权重，不通过 epoch 目录猜测。"""
        return self.artifacts / "model/weights.pt"

    @property
    def model_state(self):
        """定位检测器必需的冻结初始化状态，按方法实际需要生成。"""
        return self.artifacts / "model/state"

    @property
    def knn_reference(self):
        """统一定位方法的正常训练近邻参照及其冻结统计。"""
        return self.model_state / "knn-reference.npz"

    @property
    def calibration(self):
        """定位检测器正常阈值及参考分布的唯一正文。"""
        return self.artifacts / "calibration.json"

    def detector_resources(self):
        """生成部署所需的可读资源引用，不扫描文件或复制正文。"""
        resources = {"weights": {"path": str(self.model_weights)}, "calibration": {"path": str(self.calibration)}}
        if self.method != "ocr_apt":
            resources["features"] = {"path": str(self.artifacts / "features")}
        if self.method in {"orthrus", "nodlink"}:
            resources["state"] = {"path": str(self.model_state)}
        elif self.method in {"magic", "provfusion"}:
            resources["state"] = {"path": str(self.knn_reference)}
        return resources

    @property
    def results(self):
        """定位实际配置和独立评估结果。"""
        return self.directory("results")

    @property
    def runtime(self):
        """定位任务状态与恢复检查点。"""
        return self.directory("runtime")

    @property
    def logs(self):
        """定位训练及执行日志。"""
        return self.directory("logs")

    @property
    def predictions(self):
        """定位无标签推理结果。"""
        return self.directory("predictions")

    @property
    def investigation(self):
        """定位 Agent 分离保存的调查状态和告警。"""
        return self.predictions / "investigation"

    @property
    def alert_history(self):
        """定位按告警身份和版本保存的完整历史。"""
        return self.investigation / "alert_history"

    def alert_version(self, alert_id, version):
        """从运行时生成的告警身份及版本派生唯一历史文件位置。"""
        return self.alert_history / alert_id / f"version-{version:06d}.json"

    @property
    def traces(self):
        """定位交互事件及其引用正文。"""
        return self.directory("traces")


def context_settings(options=None):
    """合并统一默认与实验冻结值，恢复不覆盖已有容量及思考设置。"""
    defaults = agent_defaults()["context"]
    merged = {**defaults, **(options or {})}
    tokenizer = {**defaults["tokenizer"], **merged.get("tokenizer", {})}
    tokenizer["chat_template_kwargs"] = {**defaults["tokenizer"]["chat_template_kwargs"], **tokenizer.get("chat_template_kwargs", {})}
    merged["tokenizer"] = tokenizer
    merged["compaction"] = {**defaults["compaction"], **merged.get("compaction", {})}
    merged["compaction"].pop("retained_memory_ratio", None)  # 旧冻结配置中的该字段已停用。
    return merged


def context_budgets(options, capacity=None):
    """在装配时按单一容量与用途比例派生预算，显式冻结值优先。"""
    options = copy.deepcopy(options)
    capacity = min(options["context_window_tokens"], capacity) if capacity is not None else options["context_window_tokens"]
    available = capacity - options["safety_margin_tokens"]
    for ratio in (options["output_ratio"], options["compaction"]["output_ratio"]):
        if not 0 < ratio < 1:
            raise ValueError("INVALID_ARGUMENT: output_ratio must be between 0 and 1.")
    options["max_output_tokens"] = int(available * options["output_ratio"]) if options.get("max_output_tokens") is None else options["max_output_tokens"]
    options["max_input_tokens"] = available - options["max_output_tokens"] if options.get("max_input_tokens") is None else options["max_input_tokens"]
    compaction = options["compaction"]
    compaction["max_output_tokens"] = int(available * compaction["output_ratio"]) if compaction.get("max_output_tokens") is None else compaction["max_output_tokens"]
    compaction["max_input_tokens"] = available - compaction["max_output_tokens"] if compaction.get("max_input_tokens") is None else compaction["max_input_tokens"]
    compaction["max_summary_tokens"] = int(compaction["max_output_tokens"] * compaction["summary_limit_ratio"]) if compaction.get("max_summary_tokens") is None else compaction["max_summary_tokens"]
    return options


def summary_target_tokens(compaction):
    """按有效正文硬限制缩放软目标，避免显式下调上限后提示仍要求更长摘要。"""
    return min(int(compaction["max_output_tokens"] * compaction["summary_target_ratio"]), int(compaction["max_summary_tokens"] * compaction["summary_target_ratio"] / compaction["summary_limit_ratio"]))


def resource_root():
    """源码与可编辑安装均直接使用当前仓库的运行资源。"""
    return ROOT


def project_paths(data_root=None):
    """解析数据输入、模型、输出及解释器的唯一基础路径。"""
    settings = _path_settings()
    project = _resolve_path_tree(settings["root"], ROOT)
    data_base = _resolve_path_tree(data_root or ".", project)
    return {
        "project_root": project,
        "data_root": data_base,
        "model_root": _resolve_path_tree(settings["model_root"], project),
        "models": _resolve_path_tree(settings.get("models", {}), _resolve_path_tree(settings["model_root"], project)),
        "data": _resolve_path_tree(settings["data"], data_base),
        "outputs": _resolve_path_tree(settings["outputs"], project),
        "runtime": _resolve_path_tree(settings["runtime"], project),
    }


def experiment_root(dataset, exp_name):
    """用必填数据集与实验名定位输出，拒绝路径逃逸。"""
    for value in (dataset, exp_name):
        if not value or value in {".", ".."} or Path(value).name != value or "\\" in value:
            raise ValueError("dataset and exp_name must be nonempty directory names")
    return project_paths()["outputs"] / dataset / exp_name


def evaluation_universe_path(dataset, prepare_path):
    """从共享准备目录派生唯一的完整测试评价节点文件。"""
    return MethodPaths(experiment_root(dataset, prepare_path), "shared").artifacts / "universe.json"


def agent_root(dataset, exp_name):
    """将调查输出独立放入数据集的 agent 目录，准备产物继续使用原目录。"""
    root = experiment_root(dataset, exp_name)
    return root.parent / "agent" / root.name


def baseline_root(dataset, exp_name):
    """将系统 baseline 调查与共享准备、检测器训练及项目 Agent 实验隔离。"""
    root = experiment_root(dataset, exp_name)
    return root.parent / "baselines" / root.name


def resolve_root_paths(value):
    """展开配置中的逻辑路径；不改写字典键或字符串中间的路径片段。"""
    paths = project_paths()
    aliases = {
        "models": paths["models"],
        "data": paths["data"],
        "outputs": paths["outputs"],
        "runtime": paths["runtime"],
        "model_root": paths["model_root"],
    }

    def alias(value):
        """展开显式路径引用，普通文本保持原值。"""
        if value.startswith("@outputs/"):
            return str(paths["outputs"] / value[len("@outputs/") :])
        if value.startswith("@model_root/"):
            return str(paths["model_root"] / value[len("@model_root/") :])
        for namespace, tree in aliases.items():
            prefix = "@" + namespace + "."
            if value.startswith(prefix):
                parts = value[len(prefix) :].split("/")
                keys = parts[0].split(".")
                item = tree
                for key in keys:
                    item = item[key]
                return str(Path(item).joinpath(*parts[1:]))
        return value

    def expand(item):
        """递归解析配置容器中的路径引用，保留容器类型。"""
        if isinstance(item, Path):
            return Path(expand(str(item)))
        if isinstance(item, str):
            item = alias(item)
            return item
        if isinstance(item, dict):
            return {key: expand(val) for key, val in item.items()}
        if isinstance(item, list):
            return [expand(val) for val in item]
        if isinstance(item, tuple):
            return tuple(expand(val) for val in item)
        return item

    return expand(value)


def load_yaml(path):
    """加载 YAML 并解析明确的路径引用。"""
    path = resolve_root_paths(Path(path))
    return resolve_root_paths(yaml.safe_load(path.read_text()))


def agent_defaults():
    """返回独立副本；运行配置仍须冻结并记录实际覆盖值。"""
    return {"data_root": str(project_paths()["data_root"]), **resolve_root_paths(copy.deepcopy(_agent_defaults()))}


@lru_cache(maxsize=None)
def model_registry(path=MODELS_CONFIG):
    """进程内按注册表路径一次读取模型配置，装配时深拷贝具体模型。"""
    return load_yaml(path)["models"]


@lru_cache(maxsize=1)
def execution_settings():
    """进程内一次读取执行资源，调用方只读复用公共配置。"""
    return load_yaml(resource_root() / "configs/execution.yaml")


def _path_settings():
    """读取唯一的项目路径配置。"""
    return yaml.safe_load((resource_root() / "configs/paths.yaml").read_text())


def _resolve_path_tree(values, base):
    """递归将相对路径解析为指定根目录下的绝对路径。"""
    if isinstance(values, dict):
        return {key: _resolve_path_tree(value, base) for key, value in values.items()}
    path = Path(values).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


@lru_cache(maxsize=1)
def _agent_defaults():
    """缓存磁盘上的 Agent 默认配置。"""
    return yaml.safe_load((resource_root() / "configs/agent.yaml").read_text())["defaults"]


def merge(base, overlay):
    """递归合并配置层，并复制覆盖值，避免修改调用方的原始配置。"""
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else copy.deepcopy(value)
    return result
