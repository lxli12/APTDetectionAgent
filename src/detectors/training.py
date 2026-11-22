"""模型训练、验证、早停、校准及来源追踪。"""

# 模块关系：正常训练特征 → 方法专属拟合／选模 → 验证集校准 → 冻结模型评分；此处是检测器训练，不是 Agent 策略训练。

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from threading import Lock
import math
import random
import shutil

import numpy as np
import torch
import yaml

from detectors.inference import (
    reconstruction_rows,
    reconstruction_scores,
)
from detectors.models.nodlink import NODLINKModel
from detectors.models.ocr_apt import TypedOCRAPTModel
from preprocessing.datasets import (
    source_TEST as TEST,
    source_TRAIN as TRAIN,
)
from preprocessing.runtime import set_seed
from runtime_metrics import (
    append_metrics,
    finite_loss,
    log,
    log_tqdm,
)
from storage import (
    ROOT,
    digest,
    file_hash,
    require_test_inputs,
)

_TRAIN_LOCK = Lock()


# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       native：原生方法配置或已加载的原生实现模块。
#       output：本阶段的输出位置。
# 返回：(model, validation, testing)。
def fit_native_velox(cfg, native, output):
    """原生模型与训练批次；固定末轮选模，训练循环不调用验证或测试。"""
    native.set_seed(cfg)
    device = native.get_device(cfg)
    train, validation, testing, capacity = native.get_preprocessed_graphs(cfg)
    model = native.build_model(train[0][0], device, cfg, capacity)
    optimizer = native.optimizer_factory(cfg, parameters=set(model.parameters()))
    epochs = log_tqdm(
        range(cfg.detection.gnn_training.num_epochs), "VELOX training epochs"
    )
    for epoch in epochs:
        model.reset_state()
        model.to_fine_tuning(False)
        total = count = 0
        for graph_batch in train:
            accumulated = torch.zeros(1, device=device)
            for index, graph in enumerate(
                log_tqdm(graph_batch, f"VELOX epoch {epoch + 1} train", leave=False)
            ):
                graph.to(device)
                model.train()
                optimizer.zero_grad()
                loss = model(graph)["loss"]
                accumulated = accumulated + loss
                total += finite_loss(loss)
                count += 1
                if (index + 1) % cfg.detection.gnn_training.grad_accumulation == 0:
                    accumulated.backward()
                    optimizer.step()
                    accumulated = torch.zeros(1, device=device)
                graph.to("cpu")
            if accumulated.requires_grad:
                accumulated.backward()
                optimizer.step()
        epochs.set_postfix(loss=total / count)
        append_metrics(
            output,
            {
                "algorithm": "detector",
                "epoch": epoch + 1,
                "step": epoch + 1,
                "loss": total / count,
            },
        )
    return model, validation, testing


# 用途：校验并规范早停配置；未配置时返回 None。
# 输入：value：待转换、校验或计算的输入值。
# 返回：None；或 dict(value)。
def early_stopping_config(value):
    if value is None:
        return None
    if (
        set(value) - {"patience", "evaluation_interval", "max_delta"}
        or "patience" not in value
    ):
        raise ValueError(
            "early stopping requires patience and optional evaluation_interval/max_delta"
        )
    for key in ("patience", "evaluation_interval"):
        if key in value and (type(value[key]) is not int or value[key] < 1):
            raise ValueError("early stopping counts must be positive integers")
    if "max_delta" in value and (
        not isinstance(value["max_delta"], (int, float)) or value["max_delta"] < 0
    ):
        raise ValueError("early stopping max_delta must be nonnegative")
    return dict(value)


models_PINS = {
    "ocr_apt": (
        "d927daf6057c80a46bdc5e44d7aa373d4a3ad5d3",
        "https://github.com/CoDS-GCS/OCR-APT",
    ),
    "nodlink": (
        "32602734bc9f896be5fc0f03f0a185c967cd6624",
        "https://github.com/ubc-provenance/PIDSMaker",
    ),
}


# 用途：检查特征清单的数据分区与划分，阻止训练、验证、测试混用。
# 输入：manifest：资源、图或输入的清单，保留来源和校验信息。
#       partition：数据分区标识；不能与其他分区的资源混用。
#       split：数据划分或当前处理角色；与模型聊天消息 role 无关。
# 返回：None；具体状态／文件更新见下方执行步骤。
def check_features(manifest, partition, split):
    if (
        partition not in TRAIN
        and partition not in TEST
        or manifest["partition"] != partition
        or manifest["split"] != split
    ):
        raise ValueError("candidate feature split violation")
    if partition in TEST and not manifest.get("frozen_config_hash"):
        raise ValueError("sealed test FeatureView required")
    if (
        not manifest.get("feature_extractor_hash")
        or not manifest.get("feature_view_hash")
        or not manifest.get("source_snapshot_hash")
    ):
        raise ValueError("feature source identities missing")
    if not manifest["node_uuids"] or not all(
        n.startswith("node:") for n in manifest["node_uuids"]
    ):
        raise ValueError("missing raw UUID lineage")


# 类型职责：重构模型的公共评分和验证校准实现，具体拟合由方法子类负责。
class ReconstructionTrainer:
    # 用途：初始化 ReconstructionTrainer 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：root：所属组件的根目录或产物存储对象。
    #       template：当前检测器或算法实现标识。
    #       partition：数据分区标识；不能与其他分区的资源混用。
    #       profile：方法配置、执行配置或正常统计参照，按当前组件区分。
    #       seed：实验随机种子。
    #       frozen_inventory：冻结实验配置摘要或输入清单；默认 None。
    #       frozen_config_hash：冻结实验配置摘要或输入清单；默认 None。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(
        self,
        root,
        template,
        partition,
        profile,
        seed,
        frozen_inventory=None,
        frozen_config_hash=None,
    ):
        if partition in TEST:

            if not frozen_inventory or not frozen_config_hash:
                raise ValueError(
                    "candidate test preparation requires verified test inputs"
                )
            require_test_inputs(frozen_inventory, frozen_config_hash)
        elif partition not in TRAIN:
            raise ValueError("partition outside registered split")
        self.root = Path(root).resolve()
        self.template, self.partition, self.profile, self.seed = (
            template,
            partition,
            profile,
            seed,
        )
        # 同一实验seed控制Python、NumPy及PyTorch，不留下第三方默认随机状态。

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        self.implementation_hash = digest(
            {
                str(p.relative_to(Path(__file__).parent)): file_hash(p)
                for p in sorted((Path(__file__).parent / "models").rglob("*.py"))
            }
        )

    # 输入：features：当前模型或预处理阶段使用的图／特征对象。
    #       manifest：资源、图或输入的清单，保留来源和校验信息。
    # 返回：字典（threshold, partition, split, sample_size, quantile, quantile_convention,
    # score_unit）。
    # 状态：更新实例字段 benign_scores, threshold。
    def calibrate(self, features, manifest):
        """算法拥有阈值来源：OCR benign val 按类型 Q99.9，NODLINK val Q90。"""

        ocr = self.template == "ocr_apt"
        split = "validation"
        check_features(manifest, self.partition, split)
        values = self.score(features, manifest)
        q = 1 - self.model.contamination if ocr else 0.9
        if ocr:
            self.benign_scores = {
                kind: sorted(
                    value
                    for value, node_type in zip(values, manifest["node_types"])
                    if node_type == kind
                )
                for kind in self.model.type_names
                if kind in manifest["node_types"]
            }
            self.threshold = {
                name: float(np.quantile(scores, q))
                for name, scores in self.benign_scores.items()
            }
        else:
            self.benign_scores = sorted(values)
            self.threshold = float(np.quantile(values, q))
        log(f"Calibration complete: {split} Q{q * 100:g}, threshold {self.threshold}")
        return {
            "threshold": self.threshold,
            "partition": self.partition,
            "split": split,
            "sample_size": (
                sum(len(scores) for scores in self.benign_scores.values())
                if ocr
                else len(values)
            ),
            "quantile": q,
            "quantile_convention": "linear",
            "score_unit": "node_window" if ocr else "node",
        }

    # 用途：将候选模型输出转换为带来源关联的评分流。
    # 输入：features：当前模型或预处理阶段使用的图／特征对象。
    #       manifest：资源、图或输入的清单，保留来源和校验信息。
    # 返回：字典（partition, template_id, rows, threshold, status, seed）。
    def score_stream(self, features, manifest):
        check_features(manifest, self.partition, "test")
        values = self.score(features, manifest)
        if len(values) != len(manifest["node_uuids"]):
            raise ValueError("candidate output lineage mismatch")
        if not all(math.isfinite(value) for value in values):
            raise ValueError("nonfinite candidate scores")

        rows = reconstruction_rows(values, manifest, self.benign_scores)
        return {
            "partition": self.partition,
            "template_id": self.template,
            "rows": rows,
            "threshold": self.threshold,
            "status": "qualification_candidate",
            "seed": self.seed,
        }

    # 用途：对传入特征计算冻结模型分数，评分过程不更新训练权重。
    # 输入：features：当前模型或预处理阶段使用的图／特征对象。
    #       manifest：资源、图或输入的清单，保留来源和校验信息；本实现不读取此参数，保留统一回调／协议签名。
    # 返回：reconstruction_scores(self.template, self.model, features)。
    def score(self, features, manifest):

        return reconstruction_scores(self.template, self.model, features)


# 类型职责：按实体类型独立拟合 OCR 模型，并用正常验证 TNR 控制早停。
class OCRAPTTrainer(ReconstructionTrainer):
    # 用途：初始化 OCRAPTTrainer 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：root：所属组件的根目录或产物存储对象。
    #       partition：数据分区标识；不能与其他分区的资源混用。
    #       profile：方法配置、执行配置或正常统计参照，按当前组件区分。
    #       seed：实验随机种子。
    #       freeze：构造检测器训练器时传入的冻结配置参数。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, root, partition, profile, seed, **freeze):
        specifications = yaml.safe_load(
            (ROOT / "configs/detectors/registry.yaml").read_text()
        )["detectors"]
        defaults = next(
            spec["fit"] for spec in specifications if spec["template_id"] == "ocr_apt"
        )
        profile = {
            **{
                key: value for key, value in defaults.items() if key != "early_stopping"
            },
            **profile,
        }
        super().__init__(root, "ocr_apt", partition, profile, seed, **freeze)

        torch.manual_seed(seed)
        self.model = TypedOCRAPTModel(**profile)

    # 输入：features：当前模型或预处理阶段使用的图／特征对象。
    #       manifest：资源、图或输入的清单，保留来源和校验信息。
    #       output：本阶段的输出位置；默认 None。
    #       validation：验证数据或验证配置，不可用测试数据替代；默认 None。
    #       early_stopping：选模用早停配置；方法不支持时按接口说明处理；默认 None。
    # 返回：self.model。
    # 状态：更新实例字段 selection。
    def fit(
        self, features, manifest, output=None, validation=None, early_stopping=None
    ):
        """逐类型独立优化；每个输入图保留原始中心/半径更新顺序。"""
        graphs = features.to_data_list()
        validation_features, validation_manifest = validation
        self.model.in_dim = features.x.shape[1]
        self.model.prototype.in_dim = features.x.shape[1]
        self.model.models = torch.nn.ModuleDict()
        for type_id in sorted(features.node_type.unique().tolist()):
            set_seed(seed=self.seed)
            model = self.model.prototype.init_model(**self.model.prototype.kwargs)
            self.model.models[str(type_id)] = model
            name = self.model.type_names[type_id]
            stopping = early_stopping or {}
            model.patience = stopping.get("patience", model.patience)
            model.max_delta = stopping.get("max_delta", model.max_delta)
            evaluation_interval = stopping.get("evaluation_interval", 1)
            model.malicious_percentage = 0
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=self.model.prototype.lr,
                weight_decay=self.model.prototype.weight_decay,
            )
            epochs = log_tqdm(
                None, f"OCR {name} epochs", total=self.model.prototype.epoch
            )
            for epoch in range(self.model.prototype.epoch):
                model.train()
                total, count = 0.0, 0
                for graph in log_tqdm(
                    graphs, f"OCR {name} epoch {epoch + 1} train", leave=False
                ):
                    graph = graph.to(self.model.device)
                    mask = graph.node_type == type_id
                    if mask.any():
                        optimizer.zero_grad()
                        embedding = model(graph.x, graph.edge_index, graph.edge_attr)
                        loss, _ = model.loss_func(embedding[mask], train=True)
                        total += finite_loss(loss)
                        loss.backward()
                        optimizer.step()
                        count += 1
                    graph.to("cpu")
                threshold, tnr, stopped = None, None, False
                if (
                    epoch == 0
                    or (epoch + 1) % evaluation_interval == 0
                    or epoch + 1 == self.model.prototype.epoch
                ):
                    train_scores = self._type_scores(features, manifest, type_id)
                    val_scores = self._type_scores(
                        validation_features, validation_manifest, type_id
                    )
                    threshold = float(
                        np.quantile(train_scores, 1 - self.model.contamination)
                    )
                    tnr = float(np.mean(np.asarray(val_scores) <= threshold))
                    stopped = bool(model.early_stop_f1_auc_max(None, None, tnr))
                if output is not None:
                    append_metrics(
                        output,
                        {
                            "algorithm": "detector",
                            "node_type": name,
                            "step": epoch + 1,
                            "epoch": epoch,
                            "loss": total / count,
                            "loss_scope": "independent_type_graph_mean",
                            "val_tnr": tnr,
                            "threshold": threshold,
                            "stopped": stopped,
                        },
                    )
                epochs.set_postfix(
                    loss=total / count, val_tnr=tnr, stopped=stopped, refresh=False
                )
                epochs.update(1)
                epochs.refresh()
                if stopped:
                    break
            epochs.close()
            self.model.freeze_type(type_id)
        self.selection = "independent_per_type_benign_tnr_stop"
        return self.model

    # 用途：收集指定实体类型的评分，供类型独立的选择与校准使用。
    # 输入：features：当前模型或预处理阶段使用的图／特征对象。
    #       manifest：资源、图或输入的清单，保留来源和校验信息。
    #       type_id：实体类型索引或名称集合。
    # 返回：list(maxima.values())。
    def _type_scores(self, features, manifest, type_id):
        model = self.model.models[str(type_id)]
        model.eval()
        maxima = {}
        offset = 0
        with torch.no_grad():
            for graph in features.to_data_list():
                graph = graph.to(self.model.device)
                mask = graph.node_type == type_id
                if mask.any():
                    embedding = model(graph.x, graph.edge_index, graph.edge_attr)
                    _, scores = model.loss_func(embedding[mask], train=False)
                    ids = mask.nonzero(as_tuple=True)[0].cpu().tolist()
                    for index, score in zip(ids, scores.cpu().tolist()):
                        uuid = manifest["node_uuids"][offset + index]
                        maxima[uuid] = max(maxima.get(uuid, -math.inf), score)
                offset += graph.num_nodes
                graph.to("cpu")
        if not maxima:
            raise ValueError(
                f"OCR {self.model.type_names[type_id]} has no scoring nodes"
            )
        return list(maxima.values())


# 类型职责：PIDSMaker 图级 MSE；固定轮数、最低训练损失选模。
class NODLINKTrainer(ReconstructionTrainer):
    """PIDSMaker 图级 MSE；固定轮数、最低训练损失选模。"""

    # 用途：初始化 NODLINKTrainer 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：root：所属组件的根目录或产物存储对象。
    #       partition：数据分区标识；不能与其他分区的资源混用。
    #       profile：方法配置、执行配置或正常统计参照，按当前组件区分。
    #       seed：实验随机种子。
    #       freeze：构造检测器训练器时传入的冻结配置参数。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, root, partition, profile, seed, **freeze):
        super().__init__(root, "nodlink", partition, profile, seed, **freeze)

        self.device = profile.get(
            "device", "cuda" if torch.cuda.is_available() else "cpu"
        )
        torch.manual_seed(seed)
        self.model = NODLINKModel(device=self.device).to(self.device)

    # 用途：用所属方法声明的训练数据拟合模型或特征资源。
    # 输入：features：当前模型或预处理阶段使用的图／特征对象。
    #       manifest：资源、图或输入的清单，保留来源和校验信息；本实现不读取此参数，保留统一回调／协议签名。
    #       output：本阶段的输出位置；默认 None。
    #       validation：验证数据或验证配置，不可用测试数据替代；默认 None；本实现不读取此参数，保留统一回调／协议签名。
    #       early_stopping：选模用早停配置；方法不支持时按接口说明处理；默认 None；本实现不读取此参数，保留统一回调／协议签名。
    # 返回：self.model。
    # 状态：更新实例字段 selection。
    def fit(
        self, features, manifest, output=None, validation=None, early_stopping=None
    ):

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.profile.get("learning_rate", 0.001),
            weight_decay=self.profile.get("weight_decay", 1e-5),
        )
        graphs = features.to_data_list()
        best_loss, best_state, best_epoch = float("inf"), None, None
        for epoch in log_tqdm(range(self.profile["epochs"]), "NODLINK epoch"):
            self.model.train()
            total = 0.0
            for graph in graphs:
                graph = graph.to(self.device)
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(self.model(graph), graph.x)
                total += finite_loss(loss)
                loss.backward()
                optimizer.step()
                graph.to("cpu")
            mean_loss = total / len(graphs)
            if not math.isfinite(mean_loss):
                raise FloatingPointError("nonfinite NODLINK training loss")
            if mean_loss < best_loss:
                best_loss, best_epoch = mean_loss, epoch + 1
                best_state = deepcopy(self.model.state_dict())
            if output is not None:
                append_metrics(
                    output,
                    {
                        "algorithm": "detector",
                        "step": epoch + 1,
                        "epoch": epoch,
                        "loss": mean_loss,
                    },
                )
        self.model.load_state_dict(best_state)
        self.selection = {
            "method": "min_train_loss",
            "epoch": best_epoch,
            "loss": best_loss,
        }
        return self.model


# 输入：path：待读取、写入或核验的路径。
#       run：当前运行的状态集合或实验目录。
# 返回：None；具体状态／文件更新见下方执行步骤。
def organize_training_output(path, run):
    """发布权重前将训练记录归入实验目录，清除已恢复的最佳权重暂存。"""
    path, run = Path(path), Path(run)
    training = run / "training"
    training.mkdir(parents=True, exist_ok=True)
    for name in ("metrics", "figures", "metadata", "fit.json", "early-stopping.json"):
        source = path / name
        if source.exists():
            target = training / name
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()
            source.rename(target)
    if (path / "weights.pt").exists():
        (path / "best_validation.pt").unlink(missing_ok=True)
