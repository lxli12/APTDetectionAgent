"""提供系统 baseline 的共用训练、运行和独立评价命令入口。"""

import argparse
import json
from importlib import import_module
from pathlib import Path

import yaml

from apt_detection_agent.baselines.runner import run
from apt_detection_agent.baselines.evaluation import evaluate
from apt_detection_agent.utils.configuration import MODELS_CONFIG, MethodPaths, TRAIN_PARTITIONS, TEST_PARTITIONS, baseline_root, cuda_device, experiment_root, load_yaml, resource_root
from apt_detection_agent.utils.runtime import configure_cuda_devices, measure_resources
from apt_detection_agent.utils.storage import atomic_json, temporary_directory


def main(argv=None):
    """训练和运行阶段不读取标签；独立 evaluate 才加载测试标注。"""
    parser = argparse.ArgumentParser(description="System LLM baselines under the shared experiment protocol")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "run", "evaluate", "test"):
        sub = commands.add_parser(command)
        sub.add_argument("--datasets_name", required=True, choices=sorted((*TRAIN_PARTITIONS, *TEST_PARTITIONS)))
        if command != "train":
            sub.add_argument("--exp_name", required=True)
        sub.add_argument("--baseline", required=True, choices=("provseek", "provagent") if command == "train" else ("provseek", "ocr_apt", "provagent"))
        if command != "evaluate":
            sub.add_argument("--config", type=Path)
            sub.add_argument("--prepare_path", required=True)
        if command == "train":
            sub.add_argument("--gpu", type=int, help="AE/EPD 训练使用的物理 GPU；省略使用 CPU")
        if command in {"run", "test"}:
            sub.add_argument("--protocol", choices=("streaming", "offline"), default="streaming")
            sub.add_argument("--llm-model", required=True, help="与 models.yaml 注册名一致；所有作者角色使用该模型")
            sub.add_argument("--models-config", type=Path, default=MODELS_CONFIG)
            sub.add_argument("--cti", choices=("allowed", "disabled"), help="覆盖配置中的 CTI 许可范围")
            sub.add_argument("--cti-archive", type=Path, help="allowed 模式使用的作者原始代码包，只导入情报向量与文本")
            sub.add_argument("--detector-source", choices=("cached", "native"), help="OCR-APT 复用已有完整评分，或执行冻结 detector")
            sub.add_argument("--detector-gpu", type=int, help="OCR 原生 detector 使用的物理卡")
            sub.add_argument("--retrieval", choices=("full_context", "vector"), help="OCR 后处理的全文或作者向量检索设置")
            sub.add_argument("--llm-gpu", type=int, nargs="+", help="本地自管模型的物理卡，数量匹配 TP")
            sub.add_argument("--thinking", choices=("on", "off"))
            sub.add_argument("--reasoning-effort", choices=("low", "high", "max"))
            sub.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args(argv)
    root = experiment_root(args.datasets_name, args.prepare_path) if args.command == "train" else baseline_root(args.datasets_name, args.exp_name)
    paths = MethodPaths(root, args.baseline)
    if args.command == "evaluate":
        print(json.dumps(evaluate(paths), ensure_ascii=False))
        return
    options = load_yaml(args.config or resource_root() / f"configs/baselines/{args.baseline}.yaml")
    gpu = getattr(args, "gpu", None)
    device = "cpu" if gpu is None else f"cuda:{gpu}"
    configure_cuda_devices([device] if gpu is not None else (), restart=True)
    device = cuda_device(device)
    source = MethodPaths(experiment_root(args.datasets_name, args.prepare_path), "shared")
    if args.command == "train":
        paths.results.mkdir(parents=True, exist_ok=True)
        paths.runtime.mkdir(parents=True, exist_ok=True)
        paths.artifacts.parent.mkdir(parents=True, exist_ok=True)
        with temporary_directory(paths.runtime, prefix=".fit-") as work:
            staged = MethodPaths(work, args.baseline)
            with measure_resources(device) as resources:
                import_module("apt_detection_agent.baselines." + args.baseline + ".runner").train(args, options, source, staged, device)
            staged.artifacts.rename(paths.artifacts)
            (staged.results / "fit.json").rename(paths.results / "fit.json")
        (paths.results / "config.yaml").write_text(yaml.safe_dump({"partition": args.datasets_name, "prepare_path": args.prepare_path, **options}, sort_keys=False))
        atomic_json(paths.results / "resources.json", {"training": resources})
    else:
        run(args, options, paths, device)
        if args.command == "test":
            print(json.dumps(evaluate(paths), ensure_ascii=False))

