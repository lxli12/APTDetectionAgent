"""公开模型类；按需解析历史序列化所需的类和损失回调。"""

# 模块关系：包入口：声明本包职责与必要的公开导出；具体业务逻辑由同目录实现模块承担。

from importlib import import_module

__all__ = ["VeloxModel", "ORTHRUSModel", "OCRAPTModel", "NODLINKModel"]

# 旧完整模型对象引用 detectors.models 下的类；新代码直接导入具体子模块。
_SERIALIZED_SYMBOLS = {
    "CustomMLPBase": "temporal",
    "CustomModel": "temporal",
    "LinearEncoder": "temporal",
    "CustomEdgeMLP": "temporal",
    "cross_entropy": "temporal",
    "EdgeTypePrediction": "temporal",
    "ValidationWrapper": "temporal",
    "TGNMemory": "temporal",
    "TimeEncodingMemory": "temporal",
    "IdentityMessage": "temporal",
    "LastAggregator": "temporal",
    "MeanAggregator": "temporal",
    "TimeEncoder": "temporal",
    "GraphAttentionEmbedding": "temporal",
    "GRU": "temporal",
    "TGNEncoder": "temporal",
    "EdgePredictionModel": "temporal",
    "VeloxModel": "temporal",
    "ORTHRUSModel": "temporal",
    "RGCNConv": "ocr_apt",
    "FastRGCNConv": "ocr_apt",
    "OCRGCNBase": "ocr_apt",
    "Detector": "ocr_apt",
    "OCRAPT_DeepDetector": "ocr_apt",
    "OCRAPTModel": "ocr_apt",
    "NODLINKEncoder": "nodlink",
    "NODLINKDecoder": "nodlink",
    "NODLINKModel": "nodlink",
}


# 用途：按名称解析延迟加载对象或配置成员；未定义名称按属性访问合同报错。
# 输入：name：当前对象、资源或字段的名称。
# 返回：value。
def __getattr__(name):
    family = _SERIALIZED_SYMBOLS.get(name)
    if family is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{family}"), name)
    globals()[name] = value
    return value
