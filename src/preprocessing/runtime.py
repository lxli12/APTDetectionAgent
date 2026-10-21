"""预处理设备、随机状态和工作目录操作。"""

# 上游来源、固定版本与符号映射见 docs/detector-source-manifest.json。
# 授权及修改说明见 THIRD_PARTY_NOTICES.md 与 licenses/。


from __future__ import annotations

from collections import defaultdict
import os
import random
import shutil

from config import update_cfg_for_multi_dataset
from preprocessing.datasets import get_multi_datasets
from runtime_metrics import log
from storage import load_tensor_artifact


def get_device(cfg):
    import torch

    if cfg._use_cpu:
        return torch.device("cpu")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == torch.device("cpu"):
        log("Warning: the device is CPU instead of CUDA")
    return device


def copy_directory(src_path, dest_path):
    if not os.path.isdir(src_path):
        log(f"The source path '{src_path}' does not exist or is not a directory.")
        return

    if os.path.exists(dest_path):
        log(
            f"The destination path '{dest_path}' already exists. Removing it for a fresh copy."
        )
        shutil.rmtree(dest_path)

    try:
        shutil.copytree(src_path, dest_path)
        log(f"Directory copied successfully from '{src_path}' to '{dest_path}'.")
    except Exception as e:
        log(f"An error occurred while copying the directory: {e}")


def set_seed(cfg, seed=None):
    import numpy as np
    import torch

    seed = cfg.training.seed if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if cfg.training.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_indexid2msg(cfg, gather_multi_dataset=False):
    # 读取指定方法的来源文件。
    def load_file(cfg):
        indexid2msg_file = os.path.join(cfg.construction._dicts_dir, "indexid2msg.pkl")
        indexid2msg = load_tensor_artifact(indexid2msg_file, weights_only=False)
        return indexid2msg

    if gather_multi_dataset:
        multi_datasets = get_multi_datasets(cfg)
        log(f"Multi-dataset order: {multi_datasets}")

        all_indexid2msg = {}
        cumsum = 0
        for dataset in multi_datasets:
            cfg, _ = update_cfg_for_multi_dataset(cfg, dataset)

            indexid2msg = load_file(cfg)
            max_node = max(map(int, list(indexid2msg.keys())))
            indexid2msg = {str(int(k) + cumsum): v for k, v in indexid2msg.items()}
            cumsum += max_node

            # Merge the cumsumed indices and original values from all datasets
            all_indexid2msg = {**all_indexid2msg, **indexid2msg}
        return all_indexid2msg

    indexid2msg = load_file(cfg)
    indexid2msg = dict(sorted(indexid2msg.items(), key=lambda item: int(item[0])))
    return indexid2msg


def get_split2nodes(cfg, gather_multi_dataset=False):
    # 读取指定方法的来源文件。
    def load_file(cfg):
        path = os.path.join(cfg.construction._dicts_dir, "split2nodes.pkl")
        split2nodes = load_tensor_artifact(path, weights_only=False)
        return split2nodes

    multi_datasets = get_multi_datasets(cfg)
    use_multi_dataset = "none" not in cfg.construction.multi_dataset

    if gather_multi_dataset and use_multi_dataset:
        all_split2nodes = defaultdict(set)
        cumsum = 0
        for dataset in multi_datasets:
            cfg, _ = update_cfg_for_multi_dataset(cfg, dataset)

            split2nodes = load_file(cfg)
            indexid2msg = get_indexid2msg(cfg)
            max_node = max(map(int, list(indexid2msg.keys())))
            split2nodes = {
                k: {str(int(e) + cumsum) for e in v} for k, v in split2nodes.items()
            }
            cumsum += max_node

            for k, v in split2nodes.items():
                all_split2nodes[k] |= v
        return all_split2nodes

    return load_file(cfg)
