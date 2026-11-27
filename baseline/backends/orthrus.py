"""原始 ORTHRUS 的训练、校准、KMeans 与 DEPIMPACT。"""

from apt_detection_agent.utils.configuration import SEED
import json
from apt_detection_agent.utils.storage import atomic_json
from functools import partial
from pathlib import Path
import sys

from apt_detection_agent.utils.runtime import embedding_progress, log_tqdm, log

from gensim.models import Word2Vec
import numpy as np

from baseline.common import readonly_store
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
    export_edge_score_stream,
    last_checkpoint,
    native_bare_config,
    seeded_kmeans,
    trace_without_labels,
)


def frozen_word_vectors(
    indexid2msg, model_path, use_node_types, decline_percentage, *, native
):
    """原分词、位置权重与归一化；未知词按 PIDSMaker 约定使用零向量。"""
    model = Word2Vec.load(model_path)
    zeros = np.zeros(model.vector_size)
    tokenizers = {
        "subject": native.tokenize_subject,
        "file": native.tokenize_file,
        "netflow": native.tokenize_netflow,
    }
    output = {}
    unknown, total = 0, 0
    for index, (kind, label) in log_tqdm(
        indexid2msg.items(), "Embedding observed nodes"
    ):
        tokens = tokenizers[kind](f"{kind} {label}" if use_node_types else label)
        total += len(tokens)
        unknown += sum(word not in model.wv for word in tokens)
        if tokens:
            weights = native.cal_word_weight(len(tokens), decline_percentage)
            vectors = [model.wv[word] if word in model.wv else zeros for word in tokens]
            vector = np.mean([w * v for w, v in zip(weights, vectors)], axis=0)
            norm = np.linalg.norm(vector)
            output[int(index)] = vector / norm if norm else vector
        else:
            output[int(index)] = zeros.copy()
    native.log(f"Frozen Word2Vec: {unknown}/{total} tokens outside training vocabulary")
    return output


def score_detector(cfg, native, evaluation, checkpoint, *, score_test=True):
    """冻结权重后先验证校准，再进行唯一一次测试评分。"""
    _, validation, testing, full_data, capacity = native.load_all_datasets(cfg)
    device = native.get_device(cfg)
    model = native.build_model(testing[0], device, cfg, capacity)
    model = native.load_model(model, str(checkpoint))
    cursor, connection = native.init_database_connection(cfg)
    try:
        messages = {k: str(v) for k, v in native.gen_nodeid2msg(cur=cursor).items()}
    finally:
        connection.close()

    def score(graphs, split):
        for graph in log_tqdm(graphs, f"ORTHRUS {split} windows"):
            graph.to(device)
            native.test(
                graph, full_data, model, messages, split, checkpoint.name, cfg, device
            )
            graph.to("cpu")

    score(validation, "val")
    directory = (
        Path(cfg.detection.gnn_testing._edge_losses_dir) / "val" / checkpoint.name
    )
    cutoff = evaluation.get_threshold(
        str(directory), cfg.detection.evaluation.node_evaluation.threshold_method
    )
    log(f"Frozen benign validation threshold: {cutoff}")
    if score_test:
        score(testing, "test")
    return cutoff


def run(context):
    sys.path.insert(0, str(context.source / "src"))
    config = native_bare_config(context.source / "src/config.py")
    config.ROOT_ARTIFACT_DIR = str(context.output / "native")
    import provnet_utils

    provnet_utils.log = log
    arguments = [context.dataset]
    if context.device == "cpu":
        arguments.append("--cpu")
    arguments.extend(context.config.get("native_args", []))
    args, unknown = config.get_runtime_required_args(True, arguments)
    if unknown:
        raise ValueError(f"Unknown native ORTHRUS arguments: {unknown}")
    cfg = config.get_yml_cfg(args)
    if cfg._from_weights or cfg._seed != SEED:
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

    for module in (
        build_feature_word2vec,
        embed_edges_feature_word2vec,
        orthrus_gnn_training,
        orthrus_gnn_testing,
    ):
        if hasattr(module, "tqdm"):
            module.tqdm = log_tqdm
    labelling.get_ground_truth = deny_ground_truth
    # 原函数同时附加 y_true；这里只取不依赖标签的预测，并立即移除该注释字段。
    node_evaluation.get_ground_truth_nids = lambda cfg: (set(), {})
    seeded_kmeans(evaluation_utils)
    log("Reading observed node metadata")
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
        fuse=context.config["fuse_edges"],
    )
    cfg.dataset.train_files = [f"graph_{int(d[-2:])}" for d in dates["train"]]
    cfg.dataset.val_files = [f"graph_{int(d[-2:])}" for d in dates["validation"]]
    cfg.dataset.test_files = [f"graph_{int(d[-2:])}" for d in dates["test"]]
    for key in list(cfg.dataset):
        if "ground_truth" in key or key == "attack_to_time_window":
            cfg.dataset[key] = [] if isinstance(cfg.dataset[key], list) else ""
    cfg.database.password = ""
    cfg.edge_featurization.embed_nodes.feature_word2vec.num_workers = context.config[
        "embedding_workers"
    ]
    if context.pipeline == "detector":
        cfg.detection.evaluation.node_evaluation.use_kmeans = False
    (context.output / "native-config.yaml").write_text(cfg.dump())
    # 项目统一正常训练参考；原始文本算法、网络和损失均保持作者实现。
    with readonly_store(context.store) as db:
        train_ids = {
            int(r[0])
            for r in db.execute(
                "SELECT i.id FROM native_ids i JOIN nodes n ON n.uuid=i.uuid WHERE (n.roles & 1)!=0"
            )
        }
    original_corpus = build_feature_word2vec.load_corpus_from_database

    def normal_corpus(indexid2msg, use_node_types):
        return original_corpus(
            {key: value for key, value in indexid2msg.items() if int(key) in train_ids},
            use_node_types,
        )

    build_feature_word2vec.load_corpus_from_database = normal_corpus
    embed_edges_feature_word2vec.get_indexid2vec = partial(
        frozen_word_vectors, native=embed_edges_feature_word2vec
    )
    with embedding_progress(
        Word2Vec,
        "ORTHRUS text training",
        cfg.edge_featurization.embed_nodes.feature_word2vec.epochs,
    ):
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
    if context.pipeline == "detector":
        cutoff = score_detector(
            cfg,
            orthrus_gnn_testing,
            evaluation_utils,
            checkpoint,
            score_test=context.stage != "prepare",
        )
        if context.stage == "prepare":
            atomic_json(
                context.output / "scores/calibration.json",
                {
                    "threshold": float(cutoff),
                    "source": "benign_validation",
                    "selected_epoch": epoch,
                },
            )
            return
    else:
        orthrus_gnn_testing.main(cfg)
    base = Path(cfg.detection.gnn_testing._edge_losses_dir)
    validation = base / "val" / checkpoint.name
    testing = base / "test" / checkpoint.name
    reference = evaluation_utils.get_threshold(
        str(validation), cfg.detection.evaluation.node_evaluation.threshold_method
    )
    graph_manifest = (
        Path(cfg.graph_construction.build_graphs._graphs_dir).parent
        / "public-native-graphs.json"
    )
    export_edge_score_stream(context, validation, testing, graph_manifest, reference)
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
    if context.pipeline == "baseline":
        final = trace_without_labels(
            predictions,
            graphs,
            depimpact,
            cfg.attack_reconstruction.tracing.depimpact,
            min(
                context.cpu_threads, cfg.attack_reconstruction.tracing.depimpact.workers
            ),
            context.output,
        )
    else:
        final = {node for node, value in predictions.items() if value["y_hat"]}
    use_kmeans = cfg.detection.evaluation.node_evaluation.use_kmeans
    export_node_predictions(
        context,
        predictions,
        final,
        calibration={
            "source": "upstream_orthrus",
            "threshold": float(reference),
            "embedding_training_split": "train",
            "pipeline": context.pipeline,
            "selected_epoch": epoch,
            "validation_reference_threshold": float(reference),
            "threshold_used_for_labels": not use_kmeans,
            "decision_rule": (
                "native_topk_kmeans_then_depimpact"
                if use_kmeans
                else "native_validation_threshold"
            ),
            "kmeans_top_k": (
                cfg.detection.evaluation.node_evaluation.kmeans_top_K
                if use_kmeans
                else None
            ),
            "test_metrics_used_for_selection": False,
        },
    )
