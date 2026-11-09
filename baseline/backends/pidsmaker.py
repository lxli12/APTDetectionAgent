"""PIDSMaker 原生流水线：方法配置、末轮冻结及独立预测导出。"""

import json
from pathlib import Path
import sys

from baseline.native_io import install_database_bridge, materialize_graphs
from baseline.native_runtime import (
    deny_ground_truth,
    export_node_predictions,
    freeze_checkpoint,
    last_checkpoint,
    seeded_kmeans,
    trace_without_labels,
)


def run(context):
    sys.path.insert(0, str(context.source))
    install_database_bridge(context.store)
    from pidsmaker.config import pipeline
    from pidsmaker.utils import labelling

    # 此 guard 只检查 GT 是否存在；模型阶段明确不提供 GT。
    labelling.ensure_ground_truth_available = lambda cfg: None
    labelling.get_ground_truth = deny_ground_truth
    labelling.get_GP_of_each_attack = deny_ground_truth
    profile = context.config["profile"]
    arguments = [
        profile,
        context.dataset,
        "--artifact_dir",
        str(context.output / "native"),
        "--save_for_viz",
        "--training.seed",
        str(context.seed),
        "--featurization.seed",
        str(context.seed),
    ]
    if context.device == "cpu":
        arguments.append("--cpu")
    arguments.extend(context.config.get("native_args", []))
    args, unknown = pipeline.get_runtime_required_args(True, arguments)
    if unknown:
        raise ValueError(f"Unknown native PIDSMaker arguments: {unknown}")
    cfg = pipeline.get_yml_cfg(args)
    if (
        cfg._from_weights
        or cfg.training.seed != context.seed
        or cfg.featurization.seed != context.seed
    ):
        raise ValueError(
            "Native PIDSMaker requires fresh training with the requested seed"
        )
    if (
        cfg.training.decoder.use_few_shot
        or cfg.training_loop.run_evaluation != "each_epoch"
    ):
        raise ValueError(
            "This adapter requires native unsupervised each_epoch training"
        )
    if cfg.evaluation.node_evaluation.threshold_method == "magic":
        raise ValueError("Test-derived threshold is forbidden in normal_validation")

    from pidsmaker.preprocessing.build_graph_methods import build_default_graphs
    from pidsmaker.featurization.featurization_methods import featurization_word2vec
    from pidsmaker.tasks import transformation, feat_inference, training
    from pidsmaker.tasks.batching import get_preprocessed_graphs
    from pidsmaker.factory import build_model
    from pidsmaker.utils.data_utils import load_model
    from pidsmaker.utils.utils import get_device, ns_time_to_datetime_US
    from pidsmaker.detection.training_methods import inference_loop
    from pidsmaker.detection.evaluation_methods import node_evaluation, evaluation_utils

    messages = build_default_graphs.compute_indexid2msg(cfg)
    dates = materialize_graphs(
        context.store,
        cfg.construction._graphs_dir,
        messages,
        lambda ns: ns_time_to_datetime_US(ns, timezone=cfg.dataset.timezone),
        full_dates=True,
        fuse=cfg.construction.fuse_edge,
    )
    cfg.dataset.train_dates = dates["train"]
    cfg.dataset.val_dates = dates["validation"]
    cfg.dataset.test_dates = dates["test"]
    cfg.database.password = ""
    (context.output / "native-config.yaml").write_text(cfg.dump())
    splits = build_default_graphs.compute_and_save_split2nodes(cfg)
    build_default_graphs.save_indexid2msg(messages, splits, cfg)
    transformation.main(cfg)
    featurization_word2vec.main(cfg)
    feat_inference.main(cfg)
    training.main(cfg)

    epoch, checkpoint = last_checkpoint(cfg.training._trained_models_dir)
    freeze_checkpoint(
        context.output,
        checkpoint,
        rule="preregistered_last_native_epoch",
        epoch=epoch,
        additional=[cfg.featurization._model_dir],
    )
    train, validation, testing, maximum = get_preprocessed_graphs(cfg)
    model = build_model(
        data_sample=train[0][0],
        device=get_device(cfg),
        cfg=cfg,
        max_node_num=maximum,
        all_data=(validation, testing),
    )
    load_model(model, str(checkpoint))
    inference_loop.main(cfg, model, validation, testing, epoch, "all")
    # 上游预测函数附带 GT 注释；预测数学不使用该注释，不输出空标签的假评估。
    node_evaluation.get_ground_truth_nids = lambda cfg: (set(), {})
    seeded_kmeans(evaluation_utils, context.seed)
    base = Path(cfg.training._edge_losses_dir)
    predictions, threshold, _ = node_evaluation.get_node_predictions(
        str(base / "val" / checkpoint.name),
        str(base / "test" / checkpoint.name),
        cfg,
    )
    predictions = {
        int(k): {a: b for a, b in v.items() if a != "y_true"}
        for k, v in predictions.items()
    }
    final = {k for k, v in predictions.items() if v["y_hat"]}
    if cfg.triage.used_method == "depimpact":
        from pidsmaker.triage.tracing_methods import depimpact

        metadata = json.loads(
            (
                Path(cfg.construction._graphs_dir).parent / "public-native-graphs.json"
            ).read_text()
        )
        final = trace_without_labels(
            predictions,
            [r for r in metadata["graphs"] if r["split"] == "test"],
            depimpact,
            cfg.triage.depimpact,
            min(context.cpu_threads, cfg.triage.depimpact.workers),
            context.output,
        )
    elif cfg.triage.used_method is not None:
        raise ValueError(
            f"Unsupported native PIDSMaker triage: {cfg.triage.used_method}"
        )
    export_node_predictions(
        context,
        predictions,
        final,
        calibration={
            "source": "upstream_pidsmaker",
            "profile": profile,
            "selected_epoch": epoch,
            "validation_threshold": float(threshold),
            "triage": cfg.triage.used_method,
            "embedding_training_split": cfg.featurization.training_split,
            "seed": context.seed,
            "test_metrics_used_for_selection": False,
        },
    )
