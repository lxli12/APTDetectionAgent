"""导出已核验原始快照的公开评价节点全集，不读取攻击标签。"""

# 模块关系：导出已核验原始快照的公开评价节点全集，不读取攻击标签。

import argparse
import json
from pathlib import Path

from preprocessing.datasets import export
from storage import atomic_json, project_paths, resolve_root_paths


# 用途：解析本模块命令行入口，按参数执行对应数据处理／训练／评价流程。
# 输入：argv：CLI 参数序列；None 时由 argparse 读取进程参数；默认 None。
# 返回：None；具体状态／文件更新见下方执行步骤。
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Export the evaluation universe from a verified raw snapshot"
    )
    parser.add_argument(
        "--source", type=Path, required=True, help="Ready source receipt"
    )
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--artifact-store", type=Path)
    parser.add_argument("--output", type=Path, help="Evaluation universe reference JSON")
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args(argv))))
    paths = project_paths(data_root=args.data_root)
    data_root = paths["data_root"]
    artifact_store = args.artifact_store or paths["data"]["processed"]
    receipt = json.loads(args.source.read_text())
    output = args.output or paths["data"]["evaluation_universes"] / f"{receipt['partition']}.json"
    if data_root.resolve() not in output.resolve().parents or output.is_symlink():
        parser.error("--output must be a regular reference file below data_root")
    reference = export(args.source, artifact_store, data_root)
    if output.exists() and json.loads(output.read_text()) != reference:
        raise ValueError(
            "Existing evaluation universe differs; choose a fresh output path"
        )
    atomic_json(output, reference)
    print(json.dumps(reference))


if __name__ == "__main__":
    main()
