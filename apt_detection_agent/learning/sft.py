"""将已选窗口片段的逐步样本交给 ms-swift 执行原生 SFT。"""

import json
from pathlib import Path

from apt_detection_agent.learning.commands import (
    launch_swift,
    prepare_swift,
    run_training_cli,
    swift_arguments,
    training_paths,
)
from apt_detection_agent.learning.dataset import verify_corpus_review
from apt_detection_agent.utils.storage import canonical


def train(config):
    """准备标准 messages 数据，使用框架的模板、损失与检查点恢复。"""
    paths = training_paths(config)
    paths.runtime.mkdir(parents=True, exist_ok=True)
    corpus = json.loads(Path(config["corpus_manifest"]).read_text())
    verify_corpus_review(corpus)
    if not corpus.get("complete") or corpus.get("split_roles") != ["agent_train"]:
        raise ValueError("SFT requires an approved Agent-Train corpus")
    source = Path(config["dataset"])
    target = paths.runtime / "samples.jsonl"
    with source.open() as reader, target.open("w") as writer:
        for line in reader:
            sample = json.loads(line)
            if sample["partition"] == config["datasets_name"]:
                writer.write(canonical(sample) + "\n")
    args = swift_arguments(config)
    native = prepare_swift(config, args, target)
    launch_swift(config, native, "sft")


def main():
    """解析配置并启动 ms-swift 监督微调。"""
    run_training_cli(train, "sft")


if __name__ == "__main__":
    main()
