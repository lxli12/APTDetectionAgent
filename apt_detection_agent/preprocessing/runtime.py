"""预处理设备选择与随机状态设置。"""

from __future__ import annotations

import random

import nltk
import numpy as np
import torch

from apt_detection_agent.utils.configuration import SEED
from apt_detection_agent.utils.runtime import log

# 上游来源、固定版本与实现范围见 THIRD_PARTY_NOTICES.md。
# 授权及修改说明见 THIRD_PARTY_NOTICES.md 与 licenses/。


def get_device(cfg):
    """按配置选择 CPU 或可用的 CUDA 设备。"""
    if cfg._use_cpu:
        return torch.device("cpu")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == torch.device("cpu"):
        log("Warning: the device is CPU instead of CUDA")
    return device


def set_seed(cfg=None):
    """固定各随机源为实验种子，并按训练配置启用确定性算法。"""
    random.seed(SEED)
    np.random.seed(SEED)

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if cfg is not None and cfg.training.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def offline_nltk():
    """复用已安装的分词资源，避免上游代码重复下载相同资源。"""
    needed = {"punkt": "tokenizers/punkt", "punkt_tab": "tokenizers/punkt_tab/english"}
    for path in needed.values():
        nltk.data.find(path)
    original = nltk.download

    def download(package, *args, **kwargs):
        """已知分词资源只检查本地安装，其余请求交给原下载函数。"""
        if package in needed:
            nltk.data.find(needed[package])
            return True
        return original(package, *args, **kwargs)

    nltk.download = download
