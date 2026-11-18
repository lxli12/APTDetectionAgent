"""导出已核验原始快照的公开评价节点全集，不读取攻击标签。"""

# 模块关系：导出已核验原始快照的公开评价节点全集，不读取攻击标签。

import argparse
import json
from pathlib import Path

from preprocessing.datasets import export
from storage import atomic_json


# 用途：解析本模块命令行入口，按参数执行对应数据处理／训练／评价流程。
# 输入：argv：CLI 参数序列；None 时由 argparse 读取进程参数；默认 None。
# 返回：None；具体状态／文件更新见下方执行步骤。
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Export the evaluation universe from a verified raw snapshot"
    )
    parser.add_argument(
        "--source", type=Path, required=True, help="RESTORED_VERIFIED source receipt"
    )
    parser.add_argument(
        "--credentials",
        type=Path,
        required=True,
        help="Protected read-only database credential JSON",
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--artifact-store", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="Evaluation universe reference JSON"
    )
    args = parser.parse_args(argv)
    root = args.data_root.resolve()
    if root not in args.output.resolve().parents or args.output.is_symlink():
        parser.error("--output must be a regular reference file below --data-root")
    reference = export(
        args.source, args.credentials, args.artifact_store, args.data_root
    )
    if args.output.exists() and json.loads(args.output.read_text()) != reference:
        raise ValueError(
            "Existing evaluation universe differs; choose a fresh output path"
        )
    atomic_json(args.output, reference)
    print(json.dumps(reference))


if __name__ == "__main__":
    main()
