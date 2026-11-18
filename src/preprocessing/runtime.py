"""预处理设备选择与随机状态设置。"""

# 模块关系：预处理设备选择与随机状态设置。

from __future__ import annotations

import random

import nltk
import numpy as np
import torch

from runtime_metrics import log

# 上游来源、固定版本与实现范围见 THIRD_PARTY_NOTICES.md。
# 授权及修改说明见 THIRD_PARTY_NOTICES.md 与 licenses/。


# 用途：依据配置和实际 CUDA 可用性选择计算设备。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：torch.device('cpu')；或 device。
def get_device(cfg):

    if cfg._use_cpu:
        return torch.device("cpu")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == torch.device("cpu"):
        log("Warning: the device is CPU instead of CUDA")
    return device


# 用途：统一设置 Python、NumPy 和 Torch 随机种子。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验；默认 None。
#       seed：实验随机种子；默认 None。
# 返回：None；具体状态／文件更新见下方执行步骤。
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


# 用途：将已有 NLTK 资源接入离线执行，缺失资源仍按原接口报错。
# 输入：无显式参数；使用本模块声明的配置或进程参数。
# 返回：None；具体状态／文件更新见下方执行步骤。
def offline_nltk():
    needed = {"punkt": "tokenizers/punkt", "punkt_tab": "tokenizers/punkt_tab/english"}
    for path in needed.values():
        nltk.data.find(path)
    original = nltk.download

    # 用途：优先复用本地资源；需要下载时委托原下载接口。
    # 输入：package：NLTK 资源包名称。
    #       args：当前函数或工具操作的入参集合。
    #       kwargs：转交下层实现的关键字参数；本函数不另造参数语义。
    # 返回：True；或 original(package, *args, **kwargs)。
    def download(package, *args, **kwargs):
        if package in needed:
            nltk.data.find(needed[package])
            return True
        return original(package, *args, **kwargs)

    nltk.download = download
