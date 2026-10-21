"""公开模型类；按需解析历史序列化所需的类和损失回调。"""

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


def __getattr__(name):
    family = _SERIALIZED_SYMBOLS.get(name)
    if family is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{family}"), name)
    globals()[name] = value
    return value
