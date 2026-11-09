"""预处理设备选择与随机状态设置。"""

from __future__ import annotations

import random

import nltk
import numpy as np
import torch

from runtime_metrics import log

# 上游来源、固定版本与实现范围见 THIRD_PARTY_NOTICES.md。
# 授权及修改说明见 THIRD_PARTY_NOTICES.md 与 licenses/。


def get_device(cfg):

    if cfg._use_cpu:
        return torch.device("cpu")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == torch.device("cpu"):
        log("Warning: the device is CPU instead of CUDA")
    return device


def set_seed(cfg=None, seed=None):

    seed = cfg.training.seed if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if cfg is not None and cfg.training.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def offline_nltk():
    needed = {"punkt": "tokenizers/punkt", "punkt_tab": "tokenizers/punkt_tab/english"}
    for path in needed.values():
        nltk.data.find(path)
    original = nltk.download

    def download(package, *args, **kwargs):
        if package in needed:
            nltk.data.find(needed[package])
            return True
        return original(package, *args, **kwargs)

    nltk.download = download
