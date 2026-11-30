"""检测器共享的路径分词、地址分词和词元位置权重；方法特征由各自模块负责。"""

import re

from nltk.tokenize import word_tokenize


def tokenize_path(sentence: str):
    """将路径分隔符规范化后按原方法切分词元。"""
    new_sentence = re.sub(r"\\+", "/", sentence)
    return word_tokenize(new_sentence.replace("/", " / "))


def tokenize_netflow(sentence: str):
    """按原方法分离网络地址和端口标点，再执行分词。"""
    return word_tokenize(sentence.replace(":", " : ").replace(".", " . "))


def cal_word_weight(n, percentage):
    """计算词元位置对应的线性递减权重。"""
    d = -1 / n * percentage / 100
    a_1 = 1 / n - 0.5 * (n - 1) * d
    sequence = []
    for i in range(n):
        a_i = a_1 + i * d
        sequence.append(a_i)
    return sequence
