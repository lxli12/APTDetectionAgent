"""作者 VELOX 1.0.0：原始训练/验证时序与评分，独立导出末轮模型。"""

from apt_detection_agent.utils.configuration import SEED
from apt_detection_agent.detectors.training import fit_native_velox
from apt_detection_agent.utils.runtime import embedding_progress, log_tqdm, log

from pathlib import Path
from apt_detection_agent.utils.storage import atomic_json
import sys

from baseline.native_io import install_database_bridge, materialize_graphs
from baseline.native_runtime import (
    deny_ground_truth,
    export_edge_score_stream,
    export_node_predictions,
    freeze_checkpoint,
    seed_runtime,
)


def run(context):
    sys.path.insert(0, str(context.source))
    install_database_bridge(context.store)
    from pidsmaker.config import pipeline
    from pidsmaker.utils import utils, labelling

    # 作者版本将 seed 硬编码为0；实验种子显式覆盖，调用位置保持不变。
    utils.set_seed = lambda cfg: seed_runtime(context.cpu_threads)
    utils.log_tqdm, utils.log = log_tqdm, log
    labelling.get_ground_truth = deny_ground_truth
    arguments = [
        context.config["profile"],
        context.dataset,
        "--artifact_dir_in_container",
        str(context.output / "native"),
    ]
    if context.device == "cpu":
        arguments.append("--cpu")
    arguments.extend(context.config.get("native_args", []))
    args, unknown = pipeline.get_runtime_required_args(True, arguments)
    if unknown:
        raise ValueError(f"Unknown VELOX arguments: {unknown}")
    cfg = pipeline.get_yml_cfg(args)
    from yacs.config import CfgNode
    from apt_detection_agent.utils.configuration import load_yaml, resource_root
    cfg.merge_from_other_cfg(CfgNode(load_yaml(resource_root() / "configs/detectors/velox.yaml")["algorithm"]))

    # 上游模块在路径和随机设置完成后导入，不能提前绑定其他版本。
    from pidsmaker.preprocessing.build_graph_methods import build_default_graphs
    from pidsmaker.preprocessing import transformation
    from pidsmaker.featurization import feat_training, feat_inference
    from pidsmaker.featurization.feat_training_methods import feat_training_word2vec
    from pidsmaker.detection import graph_preprocessing, gnn_training
    from pidsmaker.detection.training_methods import inference_loop
    from pidsmaker.detection.evaluation_methods import node_evaluation
    from pidsmaker.utils.data_utils import save_model

    if cfg.detection.gnn_training.decoder.use_few_shot:
        raise ValueError("VELOX requires unsupervised training")
    if context.pipeline == "detector":
        cfg.training_loop.run_evaluation = "final_only"
    if cfg.detection.evaluation.node_evaluation.threshold_method == "magic":
        raise ValueError("Test-derived threshold is forbidden")
    cfg.featurization.feat_training.training_split = "train"
    cfg.featurization.feat_training.word2vec.num_workers = context.config[
        "embedding_workers"
    ]
    original_word2vec = feat_training_word2vec.Word2Vec

    def seeded_word2vec(*args, **kwargs):
        kwargs["seed"] = SEED
        return original_word2vec(*args, **kwargs)

    feat_training_word2vec.Word2Vec = seeded_word2vec
    log("Reading observed node metadata")
    messages = build_default_graphs.compute_indexid2msg(cfg)
    dates = materialize_graphs(
        context.store,
        cfg.preprocessing.build_graphs._graphs_dir,
        messages,
        utils.ns_time_to_datetime_US,
        full_dates=False,
        fuse=cfg.preprocessing.build_graphs.fuse_edge,
    )
    cfg.dataset.train_files = [f"graph_{int(day[-2:])}" for day in dates["train"]]
    cfg.dataset.val_files = [f"graph_{int(day[-2:])}" for day in dates["validation"]]
    cfg.dataset.test_files = [f"graph_{int(day[-2:])}" for day in dates["test"]]
    cfg.database.password = ""
    (context.output / "native-config.yaml").write_text(cfg.dump())
    splits = build_default_graphs.compute_and_save_split2nodes(cfg)
    build_default_graphs.save_indexid2msg(messages, splits, cfg)
    transformation.main(cfg)
    with embedding_progress(
        original_word2vec, "VELOX text training", cfg.featurization.feat_training.epochs
    ):
        feat_training.main(cfg)
    feat_inference.main(cfg)
    graph_preprocessing.main(cfg)

    final_epoch = cfg.detection.gnn_training.num_epochs - 1
    checkpoint = context.output / "training" / f"model_epoch_{final_epoch}"
    original_inference = inference_loop.main

    def record_final_model(cfg, model, val_data, test_data, epoch, split, logging=True):
        # 只增加模型持久化；不更改训练/验证调用顺序或根据测试结果择优。
        if epoch == final_epoch:
            save_model(model, str(checkpoint), cfg)
        return original_inference(
            cfg, model, val_data, test_data, epoch, split, logging
        )

    if context.pipeline == "detector":
        from pidsmaker.detection.training_methods import training_loop

        model, validation_graphs, test_graphs = fit_native_velox(
            cfg, training_loop, context.output
        )
        save_model(model, str(checkpoint), cfg)
    else:
        inference_loop.main = record_final_model
        gnn_training.main(cfg)
    freeze_checkpoint(
        context.output,
        checkpoint,
        rule="preregistered_last_native_epoch",
        epoch=final_epoch,
        additional=[cfg.featurization.feat_training._model_dir],
    )
    if context.pipeline == "detector":
        original_inference(
            cfg, model, validation_graphs, test_graphs, final_epoch, "val"
        )
        validation_path = (
            Path(cfg.detection.gnn_training._edge_losses_dir) / "val" / checkpoint.name
        )
        cutoff = node_evaluation.get_threshold(
            str(validation_path),
            cfg.detection.evaluation.node_evaluation.threshold_method,
        )
        log(f"Frozen benign validation threshold: {cutoff}")
        if context.stage == "prepare":
            atomic_json(
                context.output / "scores/calibration.json",
                {
                    "threshold": float(cutoff),
                    "source": "benign_validation",
                    "selected_epoch": final_epoch,
                },
            )
            return
        original_inference(
            cfg, model, validation_graphs, test_graphs, final_epoch, "test"
        )
    node_evaluation.get_ground_truth_nids = lambda cfg: (set(), {})
    base = Path(cfg.detection.gnn_training._edge_losses_dir)
    validation = base / "val" / checkpoint.name
    testing = base / "test" / checkpoint.name
    predictions, threshold = node_evaluation.get_node_predictions(
        str(validation), str(testing), cfg
    )
    manifest = (
        Path(cfg.preprocessing.build_graphs._graphs_dir).parent
        / "public-native-graphs.json"
    )
    export_edge_score_stream(context, validation, testing, manifest, threshold)
    predictions = {
        int(k): {a: b for a, b in v.items() if a != "y_true"}
        for k, v in predictions.items()
    }
    export_node_predictions(
        context,
        predictions,
        {node for node, row in predictions.items() if row["y_hat"]},
        calibration={
            "source": "author_velox_1.0.0",
            "pipeline": context.pipeline,
            "threshold": float(threshold),
            "threshold_source": "benign_validation_maximum",
            "selected_epoch": final_epoch,
            "test_metrics_used_for_selection": False,
        },
    )
