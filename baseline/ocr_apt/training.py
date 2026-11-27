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
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from apt_detection_agent.detectors.models.ocr_apt import OCRAPTModel
from apt_detection_agent.utils.storage import atomic_json


class RecordedOCRGCN(OCRAPTModel):
    """复用原训练和停止规则；正常协议通过独立验证图适配时间划分。"""

    def __init__(self, validation_data=None, **kwargs):
        super().__init__(**kwargs)
        self.validation_data = validation_data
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
        if self.validation_data is None:
            stop = super().validate_model(data, **kwargs)
        else:
            # 独立正常日期图；沿用原 loss_func_val/TNR，不按未来 UUID 筛节点。
            with torch.no_grad():
                embedding = self.model(
                    data.x.to(self.device),
                    data.edge_index.to(self.device),
                    data.edge_attr.to(self.device),
                )
                _, scores = self.model.loss_func(
                    embedding[data.active_mask.to(self.device)], train=False
                )
                threshold = np.percentile(scores.cpu(), 100 * (1 - self.contamination))
                validation = self.validation_data
                embedding = self.model(
                    validation.x.to(self.device),
                    validation.edge_index.to(self.device),
                    validation.edge_attr.to(self.device),
                )
                stop = self.model.loss_func_val(
                    embedding[validation.active_mask.to(self.device)],
                    label=validation.y[validation.active_mask],
                    threshold=threshold,
                )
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

    @torch.no_grad()
    def decision_function(self, data, label=None, batch_size=None):
        # 原 predict 只切换 eval 模式；冻结评分无需保留反向计算图。
        return super().decision_function(data, label=label, batch_size=batch_size)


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
    validation_graph=None,
    validation_nodes=None,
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
        if validation_graph is None:
            valid = graph.val_mask & type_mask
            validation_data = None
        else:
            valid = validation_graph.val_mask & torch.tensor(
                validation_nodes.type.eq(kind).to_numpy()
            )
            validation_data = copy(validation_graph)
            validation_data.active_mask = valid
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
        data.val_mask = (
            valid
            if validation_graph is None
            else torch.zeros(len(nodes), dtype=torch.bool)
        )
        data.active_mask = train.clone()
        validation_labels = (
            data.y[valid] if validation_data is None else validation_data.y[valid]
        )
        malicious = float(validation_labels.sum()) / int(valid.sum())
        contamination = min(
            max(round(malicious, 3), config["min_contamination"]),
            config["max_contamination"],
        )
        seed_all(seed)
        model = RecordedOCRGCN(
            validation_data=validation_data,
            num_relations=num_relations,
            contamination=contamination,
            **config["model"],
        )
        start = time.perf_counter()
        model.fit(data, fig_title=str(out / "training" / kind))
        train_seconds = time.perf_counter() - start
        model.validation_data = None
        torch.save(model, out / "model" / f"{kind}.pt")
        atomic_json(
            out / "training" / f"{kind}.json",
            {
                "contamination": model.contamination,
                "threshold": float(model.threshold_),
                "threshold_source": "native_last_training_epoch_scores",
                "training_score_count": len(model.decision_score_),
                "epochs": len(model.history),
                "training_seconds": train_seconds,
                "history": model.history,
                "normal_split": (
                    "independent_temporal_graphs"
                    if validation_data is not None
                    else "native_transductive_masks"
                ),
                "training_nodes": int(train.sum()),
                "validation_nodes": int(valid.sum()),
                "train_validation_uuid_overlap": (
                    len(
                        set(nodes.loc[train.numpy(), "uuid"])
                        & set(validation_nodes.loc[valid.numpy(), "uuid"])
                    )
                    if validation_nodes is not None
                    else None
                ),
            },
            indent=2,
        )
        fig = Figure()
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.plot([h["epoch"] for h in model.history], [h["loss"] for h in model.history])
        ax.set(xlabel="Epoch", ylabel="Training loss", title=kind)
        fig.savefig(out / "training" / f"{kind}-loss.png", dpi=150, bbox_inches="tight")
        fig.clear()
        # 官方验证后再测试，predict 不更新权重/中心/半径。
        data.active_mask = train
        model.predict(data)
        if validation_data is None:
            data.active_mask = valid
            model.predict(data)
        else:
            model.predict(validation_data)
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
            "model_device": str(model.device),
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
