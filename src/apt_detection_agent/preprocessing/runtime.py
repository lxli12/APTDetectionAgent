"""预处理随机状态设置与原方法分词资源检查。"""

from __future__ import annotations

import random

import nltk
import numpy as np
import torch

from apt_detection_agent.utils.configuration import SEED

# 上游来源、固定版本与实现范围见 THIRD_PARTY_NOTICES.md。
# 授权及修改说明见 THIRD_PARTY_NOTICES.md 与 licenses/。


def set_seed():
    """固定各随机源为实验种子，并关闭 cuDNN 自动调优。"""
    random.seed(SEED)
    np.random.seed(SEED)

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def require_tokenizer_resources():
    """确认原方法分词所需资源已安装，不修改 NLTK 的下载函数。"""
    for path in ("tokenizers/punkt", "tokenizers/punkt_tab/english"):
        nltk.data.find(path)
