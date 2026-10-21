"""按节点类型训练官方 OCRGCN，并保存原模型、loss 和节点预测。

与 detector 训练分开：调用作者 fit/validate/predict 流程，保留其 TNR/AUC/F1
停止规则；不将项目 detector 的正常验证 loss 早停替换进 baseline。
"""

from pathlib import Path
from copy import copy
import random
import time

import numpy as np
import pandas as pd
import torch

from detectors.models.ocr_apt import OCRAPTModel
from storage import atomic_json


class RecordedOCRGCN(OCRAPTModel):
    """仅观测官方训练，不修改损失、中心、半径或停止条件。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.history = []
        self._loss_sum = 0.0
        self._batches = 0

    def forward_model(self, data, train=True, **kwargs):
        loss, score = super().forward_model(data, train=train, **kwargs)
        if train:
            self._loss_sum += float(loss.detach().cpu()) * data.batch_size
            self._batches += 1
        return loss, score

    def validate_model(self, data, **kwargs):
        start = time.perf_counter()
        stop = super().validate_model(data, **kwargs)
        self.history.append(
            {
                "epoch": len(self.history) + 1,
                "loss": self._loss_sum / max(int(data.active_mask.sum()), 1),
                "validation_seconds": time.perf_counter() - start,
                "stop_code": int(stop),
            }
        )
        self._loss_sum = 0.0
        self._batches = 0
        return stop


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_models(
    graph,
    nodes,
    num_relations,
    config,
    seed,
    out,
    testing_graph=None,
    testing_nodes=None,
):
    """官方单图上按类型划 active_mask；测试标签只由协议指定，不读取评价报告。"""
    out = Path(out)
    (out / "model").mkdir(parents=True, exist_ok=True)
    (out / "training").mkdir(exist_ok=True)
    results = []
    timings = {}
    for kind in sorted(nodes.type.unique()):
        type_mask = torch.tensor(nodes.type.eq(kind).to_numpy())
        train = graph.train_mask & type_mask
        valid = graph.val_mask & type_mask
        evaluation_graph = graph if testing_graph is None else testing_graph
        evaluation_nodes = nodes if testing_nodes is None else testing_nodes
        test = evaluation_graph.test_mask & torch.tensor(
            evaluation_nodes.type.eq(kind).to_numpy()
        )
        if not train.any() or not valid.any():
            raise ValueError(
                f"{kind}: no train/validation nodes; do not silently omit this type"
            )
        # PyG 浅复制只替换角色掩码；不为每个类型复制整张图。
        data = copy(graph)
        data.train_mask = train
        data.val_mask = valid
        data.active_mask = train.clone()
        malicious = float(data.y[valid].sum()) / int(valid.sum())
        contamination = min(
            max(round(malicious, 3), config["min_contamination"]),
            config["max_contamination"],
        )
        seed_all(seed)
        model = RecordedOCRGCN(
            num_relations=num_relations, contamination=contamination, **config["model"]
        )
        if model.device != "cpu" and str(model.device) != "cpu":
            raise ValueError(
                "Official validation uses sklearn on CPU tensors; this baseline currently requires gpu=-1"
            )
        start = time.perf_counter()
        model.fit(data, fig_title=str(out / "training" / kind))
        train_seconds = time.perf_counter() - start
        torch.save(model, out / "model" / f"{kind}.pt")
        atomic_json(
            out / "training" / f"{kind}.json",
            {
                "seed": seed,
                "contamination": model.contamination,
                "epochs": len(model.history),
                "training_seconds": train_seconds,
                "history": model.history,
            },
            indent=2,
        )
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot([h["epoch"] for h in model.history], [h["loss"] for h in model.history])
        ax.set(xlabel="Epoch", ylabel="Training loss", title=kind)
        fig.savefig(out / "training" / f"{kind}-loss.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        # 官方验证后再测试，predict 不更新权重/中心/半径。
        for mask in (train, valid):
            data.active_mask = mask
            model.predict(data)
        start = time.perf_counter()
        if test.any():
            evaluation_data = copy(evaluation_graph)
            evaluation_data.active_mask = test
            prediction, scores, probabilities = model.predict(
                evaluation_data, return_pred=True, return_score=True, return_prob=True
            )
            ids = np.flatnonzero(test.numpy())
            results.append(
                pd.DataFrame(
                    {
                        "node_uuid": evaluation_nodes.iloc[ids].uuid.to_numpy(),
                        "node_type": kind,
                        "prediction": prediction.numpy(),
                        "score": scores.numpy(),
                        "probability": probabilities.numpy(),
                    }
                )
            )
        timings[kind] = {
            "training_seconds": train_seconds,
            "inference_seconds": time.perf_counter() - start,
        }
        del model, data
    output = pd.concat(results, ignore_index=True)
    if not np.isfinite(output[["score", "probability"]].to_numpy()).all():
        raise ValueError(
            "Official model returned nonfinite score/probability; preserve failure for diagnosis"
        )
    (out / "scores").mkdir(exist_ok=True)
    output.to_csv(out / "scores/nodes.csv", index=False)
    atomic_json(out / "training/timing.json", timings, indent=2)
    return output
