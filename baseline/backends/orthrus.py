"""原始 ORTHRUS 的训练、校准、KMeans 与 DEPIMPACT。"""

import json
from pathlib import Path
import sys

from baseline.native_io import (
    SnapshotConnection,
    install_database_bridge,
    materialize_graphs,
    native_nodes,
)
from baseline.native_runtime import (
    deny_ground_truth,
    export_node_predictions,
    freeze_checkpoint,
    last_checkpoint,
    native_bare_config,
    seeded_kmeans,
    trace_without_labels,
)


def run(context):
    sys.path.insert(0, str(context.source / "src"))
    config = native_bare_config(context.source / "src/config.py")
    config.ROOT_ARTIFACT_DIR = str(context.output / "native")
    arguments = [context.dataset, "--seed", str(context.seed)]
    if context.device == "cpu":
        arguments.append("--cpu")
    arguments.extend(context.config.get("native_args", []))
    args, unknown = config.get_runtime_required_args(True, arguments)
    if unknown:
        raise ValueError(f"Unknown native ORTHRUS arguments: {unknown}")
    cfg = config.get_yml_cfg(args)
    if cfg._from_weights or cfg._seed != context.seed:
        raise ValueError(
            "Native ORTHRUS requires fresh training with the requested seed"
        )
    install_database_bridge(context.store)

    from graph_construction import build_orthrus_graphs
    from edge_featurization import build_feature_word2vec, embed_edges_feature_word2vec
    from detection import (
        orthrus_gnn_training,
        orthrus_gnn_testing,
        node_evaluation,
        evaluation_utils,
    )
    from attack_reconstruction.tracing_methods import depimpact
    import labelling
    import provnet_utils

    labelling.get_ground_truth = deny_ground_truth
    # 原函数同时附加 y_true；这里只取不依赖标签的预测，并立即移除该注释字段。
    node_evaluation.get_ground_truth_nids = lambda cfg: (set(), {})
    seeded_kmeans(evaluation_utils, context.seed)
    connection = SnapshotConnection(context.store)
    try:
        messages = build_orthrus_graphs.get_node_list(connection.cursor(), cfg)
    finally:
        connection.close()
    nodes = native_nodes(context.store)
    node_messages = {
        i: messages[row["uuid"].removeprefix("node:")] for i, row in nodes.items()
    }
    dates = materialize_graphs(
        context.store,
        cfg.graph_construction.build_graphs._graphs_dir,
        node_messages,
        provnet_utils.ns_time_to_datetime_US,
        full_dates=False,
        fuse=True,
    )
    cfg.dataset.train_files = [f"graph_{int(d[-2:])}" for d in dates["train"]]
    cfg.dataset.val_files = [f"graph_{int(d[-2:])}" for d in dates["validation"]]
    cfg.dataset.test_files = [f"graph_{int(d[-2:])}" for d in dates["test"]]
    for key in list(cfg.dataset):
        if "ground_truth" in key or key == "attack_to_time_window":
            cfg.dataset[key] = [] if isinstance(cfg.dataset[key], list) else ""
    cfg.database.password = ""
    (context.output / "native-config.yaml").write_text(cfg.dump())
    build_feature_word2vec.main(cfg)
    embed_edges_feature_word2vec.main(cfg)
    orthrus_gnn_training.main(cfg)
    epoch, checkpoint = last_checkpoint(cfg.detection.gnn_training._trained_models_dir)
    freeze_checkpoint(
        context.output,
        checkpoint,
        rule="preregistered_last_native_epoch",
        epoch=epoch,
        additional=[cfg.edge_featurization.embed_nodes.feature_word2vec._model_dir],
    )
    selected = context.output / "native/selected-models"
    selected.mkdir(exist_ok=True)
    link = selected / checkpoint.name
    if not link.exists():
        link.symlink_to(checkpoint.resolve(), target_is_directory=True)
    cfg.detection.gnn_training._trained_models_dir = str(selected)
    orthrus_gnn_testing.main(cfg)
    base = Path(cfg.detection.gnn_testing._edge_losses_dir)
    validation = base / "val" / checkpoint.name
    testing = base / "test" / checkpoint.name
    predictions = node_evaluation.get_node_predictions(
        str(validation), str(testing), cfg
    )
    for row in predictions.values():
        row.pop("y_true", None)
    predictions = {int(k): v for k, v in predictions.items()}
    graph_meta = json.loads(
        (
            Path(cfg.graph_construction.build_graphs._graphs_dir).parent
            / "public-native-graphs.json"
        ).read_text()
    )
    graphs = [r for r in graph_meta["graphs"] if r["split"] == "test"]
    final = trace_without_labels(
        predictions,
        graphs,
        depimpact,
        cfg.attack_reconstruction.tracing.depimpact,
        min(context.cpu_threads, cfg.attack_reconstruction.tracing.depimpact.workers),
        context.output,
    )
    reference = evaluation_utils.get_threshold(
        str(validation), cfg.detection.evaluation.node_evaluation.threshold_method
    )
    use_kmeans = cfg.detection.evaluation.node_evaluation.use_kmeans
    export_node_predictions(
        context,
        predictions,
        final,
        calibration={
            "source": "upstream_orthrus",
            "selected_epoch": epoch,
            "validation_reference_threshold": float(reference),
            "threshold_used_for_labels": not use_kmeans,
            "decision_rule": (
                "native_topk_kmeans_then_depimpact"
                if use_kmeans
                else "native_validation_threshold_then_depimpact"
            ),
            "kmeans_top_k": (
                cfg.detection.evaluation.node_evaluation.kmeans_top_K
                if use_kmeans
                else None
            ),
            "seed": context.seed,
            "test_metrics_used_for_selection": False,
        },
    )
