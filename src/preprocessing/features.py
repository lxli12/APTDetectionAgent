"""公开事件特征导出、校验，以及四种方法的特征和文本处理。"""

from __future__ import annotations

# NODLINK参考：PIDSMaker 32602734（Apache-2.0），按项目职责组织。
# pidsmaker/featurization/featurization_methods/featurization_fasttext.py
# pidsmaker/featurization/feat_inference_methods/feat_inference_fasttext.py
# pidsmaker/preprocessing/transformation_methods/transformation_undirected.py

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import json
import os
import random
import re
import shutil

from config import update_cfg_for_multi_dataset
from preprocessing.datasets import (
    SourceExport,
    date_bounds,
    get_multi_datasets,
    get_node_map,
    get_rel2id,
    get_split_to_files,
    make_source_identity,
    source_TEST as TEST,
    source_TRAIN as TRAIN,
)
from runtime_metrics import log, log_start, log_tqdm
from storage import (
    ResultStore,
    atomic_json,
    digest,
    file_hash,
    load_tensor_artifact,
)

# 从公开溯源事件构建 OCR-APT 与 NODLINK 候选特征视图。


# ── 特征视图合同与发布 ──
# 校验特征视图的公开来源、结构与节点关联。
def validate_view(view):
    from env.schemas import Node, Edge

    if (
        view["partition"] not in TRAIN
        and not (view["partition"] in TEST and view.get("frozen_config_hash"))
        or view["split"] not in {"train", "validation", "test"}
    ):
        raise ValueError(
            "candidate view requires Agent-Train or a sealed test identity"
        )
    if (
        not view["source_snapshot_hash"].startswith("sha256:")
        or not view["relation_vocabulary"]
    ):
        raise ValueError("source snapshot and frozen relation vocabulary required")
    nodes = [Node.model_validate(row) for row in view["nodes"]]
    edges = [Edge.model_validate(row) for row in view["edges"]]
    ids = {node.node_uuid for node in nodes}
    if len(ids) != len(nodes) or len({edge.edge_id for edge in edges}) != len(edges):
        raise ValueError("FeatureView contains duplicate source identity")
    if not edges or any(
        not view["start_ns"] <= e.event_ns < view["end_ns"]
        or e.src_uuid not in ids
        or e.dst_uuid not in ids
        or e.relation not in view["relation_vocabulary"]
        for e in edges
    ):
        raise ValueError("FeatureView time, relation or endpoint mismatch")
    return nodes, edges


# 按官方公开日期导出带节点来源的候选特征视图。
def export_views(config):
    """Export exact public source dates; large artifacts stay under output."""
    from preprocessing.datasets import DatasetAdapter, Visibility

    from preprocessing.datasets import (
        validate_public_manifest,
        make_source_identity,
    )
    from config import PartitionSource

    public = validate_public_manifest(
        config["public_source_manifest"], config["public_source_manifest_hash"]
    )
    matches = [p for p in public["partitions"] if p["partition"] == config["partition"]]
    if len(matches) != 1:
        raise ValueError("candidate export requires a registered source partition")
    freeze_hash = None
    if matches[0]["split_role"] == "agent_test":
        from storage import require_test_inputs

        if not config.get("frozen_inventory"):
            raise ValueError(
                "test FeatureViews require verified test inputs before any source read"
            )
        freeze_hash = require_test_inputs(
            config["frozen_inventory"], config.get("frozen_config_hash")
        )
    if any("campaigns" in item for item in public["partitions"]):
        raise ValueError("candidate exporter must receive the public source manifest")
    split = matches[0]
    intervals = {
        name: [date_bounds(date) for date in split[key]]
        for name, key in [
            ("train", "train_dates"),
            ("validation", "validation_dates"),
            ("test", "test_dates"),
        ]
    }
    window = config["window_ns"]
    if not isinstance(window, int) or window <= 0:
        raise ValueError("positive preregistered feature window required")
    database = config["database"]
    root = Path(config["output"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    source_identity = make_source_identity(
        PartitionSource(
            snapshot_id=database["snapshot_id"],
            dump_hash=database["dump_hash"],
            source_config_hash=config["source_config_hash"],
        ),
        config["public_source_manifest"],
        config["public_source_manifest_hash"],
    )
    source_hash = digest(source_identity)
    index = {
        "partition": config["partition"],
        "source_snapshot_hash": source_hash,
        "source_identity": source_identity,
        "frozen_config_hash": freeze_hash,
        "window_ns": window,
        "graph_mode": config.get("graph_mode", "fixed"),
        "test_dates": split["test_dates"],
        "views": {key: [] for key in intervals},
        "idle_windows": [],
    }
    adapter = DatasetAdapter(
        os.environ[database["dsn_env"]],
        config["partition"],
        [pair for group in intervals.values() for pair in group],
        database["relations"],
        database["snapshot_id"],
        database["dump_hash"],
    )
    try:
        # 按公开训练、验证与混合日期分别导出来源视图。
        for role, dates in intervals.items():
            for begin, end in dates:
                # NODLINK 使用 PIDSMaker 原生闭图与融合；OCR 保留其特征窗口。
                native = config.get("graph_mode", "fixed") == "pidsmaker"
                if native:
                    from preprocessing.datasets import NativeGraphBuffer

                    buffer = NativeGraphBuffer(
                        SimpleNamespace(
                            time_window_size=window / 60_000_000_000, fuse_edge=True
                        ),
                        [
                            date
                            for date in split[
                                {
                                    "train": "train_dates",
                                    "validation": "validation_dates",
                                    "test": "test_dates",
                                }[role]
                            ]
                        ],
                    )
                step = 900_000_000_000 if native else window
                for start in range(begin, end, step):
                    stop = min(start + step, end)
                    rows, after = [], None
                    while True:
                        batch = adapter.scan(start, stop, after, 10000)
                        if not batch:
                            break
                        rows.extend(batch)
                        after = batch[-1].event_ns, batch[-1].edge_id
                    batches = (
                        list(buffer.advance(start, stop, rows))
                        if native
                        else [(rows, rows)]
                    )
                    if not batches or not rows:
                        index["idle_windows"].append(
                            {"split": role, "start_ns": start, "end_ns": stop}
                        )
                    for selected, raw in batches:
                        if not selected:
                            continue
                        nodes = [
                            adapter.node(uuid, Visibility(stop)).model_dump()
                            for uuid in sorted(
                                {n for e in selected for n in (e.src_uuid, e.dst_uuid)}
                            )
                        ]
                        view = {
                            "partition": config["partition"],
                            "split": role,
                            "start_ns": (
                                min(e.event_ns for e in raw) if native else start
                            ),
                            "end_ns": (
                                max(e.event_ns for e in raw) + 1 if native else stop
                            ),
                            "available_ns": stop,
                            "input_edge_ids": [e.edge_id for e in raw],
                            "frozen_config_hash": freeze_hash,
                            "source_snapshot_hash": source_hash,
                            "relation_vocabulary": sorted(database["relations"]),
                            "nodes": nodes,
                            "edges": [row.model_dump() for row in selected],
                        }
                        validate_view(view)
                        path = root / role / f"{view['start_ns']}-{view['end_ns']}.json"
                        atomic_json(path, view)
                        index["views"][role].append(
                            {"path": str(path), "hash": file_hash(path)}
                        )
    finally:
        adapter.close()
    if any(not values for values in index["views"].values()):
        raise ValueError("a source split contains no usable graph windows")
    atomic_json(root / "feature_views.json", index)
    return index


# 汇总特征视图的文件指纹与来源身份。
def view_manifest(view, node_ids, extractor_hash):
    _, edges = validate_view(view)
    by_node = {node: [] for node in node_ids}
    for edge in edges:
        for node in {edge.src_uuid, edge.dst_uuid} & by_node.keys():
            by_node[node].append(edge.edge_id)
    return {
        "partition": view["partition"],
        "split": view["split"],
        "frozen_config_hash": view.get("frozen_config_hash"),
        "contained_splits": [view["split"]],
        "node_uuids": node_ids,
        "feature_extractor_hash": extractor_hash,
        "feature_view_hash": digest(view),
        "source_snapshot_hash": view["source_snapshot_hash"],
        "edge_ids_by_node": by_node,
        "input_edge_ids": view.get("input_edge_ids", [edge.edge_id for edge in edges]),
        "available_ns": view.get("available_ns", view["end_ns"]),
        "event_time_min": min(edge.event_ns for edge in edges),
        "event_time_max": max(edge.event_ns for edge in edges),
    }


# ── OCR-APT 和 NODLINK 视图 ──
# 按固定关系词表构造归一化的入边和出边度数特征。
def ocr_features(root, view):
    """Original incoming/outgoing relation-degree features with fixed columns.

    Upstream removes zero columns separately per graph. Reindex to the frozen
    source vocabulary so unseen validation relations cannot change dimensions.
    Per-row L2 normalization has no mixed-stream fitting statistics.
    """
    import torch
    import pandas as pd
    from torch_geometric.data import Data

    nodes, edges = validate_view(view)
    order = order_x_features
    args = SimpleNamespace(
        host=view["partition"],
        dataset="tc3",
        get_timestamps_features=False,
        timestamps_in_minutes=False,
        get_idle_time=False,
        get_cumulative_active_time=False,
        get_lifespan=False,
        fill_with_mean=False,
        normalize_features=True,
    )
    feature_path = Path(__file__)
    fn = lambda frame, relations: ocr_feature_engineering(args, frame, relations)
    frame = pd.DataFrame(
        [
            {
                "source-id": e.src_uuid,
                "destination-id": e.dst_uuid,
                "edge-type": e.relation,
                "timestamp": e.event_ns,
            }
            for e in edges
        ]
    )
    features = fn(frame, view["relation_vocabulary"]).set_index("node_uuid")
    columns = order(view["partition"], view["relation_vocabulary"])
    node_ids = sorted(node.node_uuid for node in nodes)
    matrix = features.reindex(index=node_ids, columns=columns, fill_value=0).to_numpy(
        dtype="float32"
    )
    indexes = {node: i for i, node in enumerate(node_ids)}
    relations = {relation: i for i, relation in enumerate(view["relation_vocabulary"])}
    data = Data(
        x=torch.tensor(matrix),
        edge_index=torch.tensor(
            [
                [indexes[e.src_uuid] for e in edges],
                [indexes[e.dst_uuid] for e in edges],
            ],
            dtype=torch.long,
        ),
        edge_attr=torch.tensor(
            [relations[e.relation] for e in edges], dtype=torch.long
        ),
        active_mask=torch.ones(len(nodes), dtype=torch.bool),
    )
    manifest = view_manifest(
        view,
        node_ids,
        digest(
            {
                "extractor": file_hash(feature_path),
                "ordering": file_hash(__file__),
                "columns": columns,
                "normalization": "original_l2_per_row",
                "timestamps": False,
            }
        ),
    )
    return data, manifest


# PIDSMaker 32602734：固定字段、NLTK 分词、单 FastText 和单位长度节点向量。
# 不拼接 Sysdig 的双端地址，不增加 IPv6 修补或语义 IDF/稳定性算法。
def nodlink_label(node):
    attrs = node.attributes
    if node.node_type == "subject":
        return str(attrs.get("cmd_line", attrs.get("cmd", "")))
    if node.node_type == "file":
        return str(attrs.get("path", ""))
    return " ".join(
        str(attrs.get(k, attrs.get(fallback, "")))
        for k, fallback in (("remote_ip", "dst_addr"), ("remote_port", "dst_port"))
    )


def fit_nodlink_text(root, views, output, seed, embedding_epochs=100, workers=1):
    """只使用正常训练节点的去重标签拟合 PIDSMaker FastText。"""
    from gensim.models import FastText

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    labels, corpus = set(), []
    for view in views:
        if view["split"] != "train":
            raise ValueError("NODLINK text reference must use normal train only")
        nodes, _ = validate_view(view)
        for node in nodes:
            label = nodlink_label(node)
            if label not in labels:
                labels.add(label)
                corpus.append(tokenize_label(label, node.node_type))
    model = FastText(
        min_count=2,
        vector_size=256,
        workers=workers,
        alpha=0.01,
        window=3,
        negative=3,
        seed=seed,
    )
    model.build_vocab(corpus)
    if not len(model.wv):
        raise ValueError("normal text has no tokens meeting min_count=2")
    model.train(corpus, epochs=embedding_epochs, total_examples=len(corpus))
    model.save(str(output / "fasttext.pkl"))
    atomic_json(
        output / "text.json",
        {
            "fit_split": "train",
            "seed": seed,
            "implementation": "pidsmaker_fasttext_v1",
            "epochs": embedding_epochs,
            "workers": workers,
            "source_views": [digest(v) for v in views],
        },
    )
    return {"model": model, "manifest_hash": file_hash(output / "text.json")}


def nodlink_features(adapter, view, text_reference, output=None):
    """与 PIDSMaker 相同的标签均值/L2向量及补反向边规则；不在线拟合。"""
    import numpy as np
    import torch
    from torch_geometric.data import Data

    nodes, edges = validate_view(view)
    nodes = sorted(nodes, key=lambda node: node.node_uuid)
    vectors = []
    for node in nodes:
        tokens = tokenize_label(nodlink_label(node), node.node_type)
        vector = np.mean([text_reference["model"].wv[word] for word in tokens], axis=0)
        vector = vector / (np.linalg.norm(vector) + 1e-12)
        if not np.isfinite(vector).all():
            raise ValueError("nonfinite PIDSMaker node embedding")
        vectors.append(vector)
    ids = [n.node_uuid for n in nodes]
    positions = {node: i for i, node in enumerate(ids)}
    pairs = [(positions[e.src_uuid], positions[e.dst_uuid]) for e in edges]
    # 与 transformation_undirected.main 一致：只对原图不存在反向边的边补边。
    present = set(pairs)
    pairs += [(v, u) for u, v in list(pairs) if (v, u) not in present]
    data = Data(
        x=torch.tensor(np.asarray(vectors), dtype=torch.float32),
        edge_index=torch.tensor(pairs, dtype=torch.long).t().contiguous(),
    )
    return data, view_manifest(view, ids, text_reference["manifest_hash"])


# Derived from https://github.com/ubc-provenance/PIDSMaker
# Commit: 32602734bc9f896be5fc0f03f0a185c967cd6624
# Original path: pidsmaker/utils/utils.py
# License: Apache-2.0; see LICENSE in this component directory.
# Project modifications: Select core utility closure; psycopg3 read-only connections; remove import-time NLTK download; preserve explicit seed zero; reject cross-partition setup in local config. Trusted graph cache loads explicitly allow object deserialization.


# ── 原方法文本分词与基础转换 ──
# 按参考方法切分路径文本。
def tokenize_path(sentence: str):
    from nltk.tokenize import word_tokenize

    new_sentence = re.sub(r"\\+", "/", sentence)
    return word_tokenize(new_sentence.replace("/", " / "))


# 按参考方法切分网络端点文本。
def tokenize_netflow(sentence: str):
    from nltk.tokenize import word_tokenize

    return word_tokenize(sentence.replace(":", " : ").replace(".", " . "))


# 按节点类型选择文本分词方式。
def tokenize_label(node_label, node_type):
    if node_label == "":
        return [""]
    elif node_type in {"subject", "file"}:
        return tokenize_path(node_label)
    elif node_type == "netflow":
        return tokenize_netflow(node_label)
    raise ValueError("Invalid node type")


# 选择特征处理使用的计算设备。
def get_device(cfg):
    import torch

    if cfg._use_cpu:
        return torch.device("cpu")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == torch.device("cpu"):
        log("Warning: the device is CPU instead of CUDA")
    return device


# 复制方法所需的目录内容。
def copy_directory(src_path, dest_path):
    if not os.path.isdir(src_path):
        log(f"The source path '{src_path}' does not exist or is not a directory.")
        return

    if os.path.exists(dest_path):
        log(
            f"The destination path '{dest_path}' already exists. Removing it for a fresh copy."
        )
        shutil.rmtree(dest_path)

    try:
        shutil.copytree(src_path, dest_path)
        log(f"Directory copied successfully from '{src_path}' to '{dest_path}'.")
    except Exception as e:
        log(f"An error occurred while copying the directory: {e}")


# 生成关系类别的独热特征。
def gen_relation_onehot(rel2id):
    import torch

    relvec = torch.nn.functional.one_hot(
        torch.arange(0, len(rel2id.keys()) // 2), num_classes=len(rel2id.keys()) // 2
    )
    rel2vec = {}
    for i in rel2id.keys():
        if type(i) is not int:
            rel2vec[i] = relvec[rel2id[i] - 1]
            rel2vec[relvec[rel2id[i] - 1]] = i
    return rel2vec


# 读取索引编号到节点描述的映射。
def get_indexid2msg(cfg, gather_multi_dataset=False):
    # 读取指定方法的来源文件。
    def load_file(cfg):
        indexid2msg_file = os.path.join(cfg.construction._dicts_dir, "indexid2msg.pkl")
        indexid2msg = load_tensor_artifact(indexid2msg_file, weights_only=False)
        return indexid2msg

    if gather_multi_dataset:
        multi_datasets = get_multi_datasets(cfg)
        log(f"Multi-dataset order: {multi_datasets}")

        all_indexid2msg = {}
        cumsum = 0
        for dataset in multi_datasets:
            cfg, _ = update_cfg_for_multi_dataset(cfg, dataset)

            indexid2msg = load_file(cfg)
            max_node = max(map(int, list(indexid2msg.keys())))
            indexid2msg = {str(int(k) + cumsum): v for k, v in indexid2msg.items()}
            cumsum += max_node

            # Merge the cumsumed indices and original values from all datasets
            all_indexid2msg = {**all_indexid2msg, **indexid2msg}
        return all_indexid2msg

    indexid2msg = load_file(cfg)
    indexid2msg = dict(sorted(indexid2msg.items(), key=lambda item: int(item[0])))
    return indexid2msg


# 读取各划分包含的节点集合。
def get_split2nodes(cfg, gather_multi_dataset=False):
    # 读取指定方法的来源文件。
    def load_file(cfg):
        path = os.path.join(cfg.construction._dicts_dir, "split2nodes.pkl")
        split2nodes = load_tensor_artifact(path, weights_only=False)
        return split2nodes

    multi_datasets = get_multi_datasets(cfg)
    use_multi_dataset = "none" not in cfg.construction.multi_dataset

    if gather_multi_dataset and use_multi_dataset:
        all_split2nodes = defaultdict(set)
        cumsum = 0
        for dataset in multi_datasets:
            cfg, _ = update_cfg_for_multi_dataset(cfg, dataset)

            split2nodes = load_file(cfg)
            indexid2msg = get_indexid2msg(cfg)
            max_node = max(map(int, list(indexid2msg.keys())))
            split2nodes = {
                k: {str(int(e) + cumsum) for e in v} for k, v in split2nodes.items()
            }
            cumsum += max_node

            for k, v in split2nodes.items():
                all_split2nodes[k] |= v
        return all_split2nodes

    return load_file(cfg)


# 初始化本次特征或模型处理的随机状态。
def set_seed(cfg, seed=None):
    import numpy as np
    import torch

    seed = cfg.training.seed if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if cfg.training.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


# Derived from https://github.com/ubc-provenance/PIDSMaker
# Commit: 32602734bc9f896be5fc0f03f0a185c967cd6624
# License: Apache-2.0; see THIRD_PARTY_NOTICES.md and licenses/.
# Original paths:
#   pidsmaker/tasks/construction.py
#   pidsmaker/tasks/transformation.py
#   pidsmaker/tasks/featurization.py
#   pidsmaker/tasks/feat_inference.py
#   pidsmaker/tasks/batching.py
# Project modifications: Consolidated selected project components; see per-source
# modification records in THIRD_PARTY_NOTICES.md. Original algorithms retained.


# 原样返回不需变换的特征。
def no_transformation(base_dir, dst_dir):
    # If no transformation is used, we copy all original graphs to the transformation task path
    copy_directory(base_dir, dst_dir)


# 将已拟合特征变换应用到图。
def transform_graphs(cfg):
    if cfg.transformation.used_methods != "none":
        raise ValueError("core transform profile mismatch")
    no_transformation(cfg.construction._graphs_dir, cfg.transformation._graphs_dir)


# 拟合训练图的特征变换。
def fit_features(cfg):
    set_seed(cfg, seed=cfg.featurization.seed)
    if cfg.featurization.used_method != "word2vec":
        raise ValueError("core feature profile mismatch")
    fit(cfg)


# 用已拟合变换生成节点特征。
def feat_inference(indexid2vec, etype2oh, ntype2oh, sorted_paths, out_dir, cfg):
    import torch
    from preprocessing.graphs import CollatableTemporalData

    for path in log_tqdm(sorted_paths, desc="Computing edge embeddings"):
        graph = load_tensor_artifact(path, weights_only=False)
        sorted_edges = graph.edges(data=True, keys=True)

        src, dst, msg, t, y = [], [], [], [], []
        for u, v, k, attr in sorted_edges:
            src.append(int(u))
            dst.append(int(v))
            t.append(int(attr["time"]))
            y.append(int(attr.get("y", 0)))

            # If the graph structure has been changed in transformation, we may loose
            # the edge label
            if "label" in attr:
                edge_label = etype2oh[attr["label"]]
            else:
                edge_label = torch.zeros_like(etype2oh[list(etype2oh.keys())[0]])

            # Only types
            if indexid2vec is None:
                msg.append(
                    torch.cat(
                        [
                            ntype2oh[graph.nodes[u]["node_type"]],
                            edge_label,
                            ntype2oh[graph.nodes[v]["node_type"]],
                        ]
                    )
                )

            # Types + node embeddings
            else:
                msg.append(
                    torch.cat(
                        [
                            ntype2oh[graph.nodes[u]["node_type"]],
                            torch.from_numpy(indexid2vec[u]),
                            edge_label,
                            ntype2oh[graph.nodes[v]["node_type"]],
                            torch.from_numpy(indexid2vec[v]),
                        ]
                    )
                )

        data = CollatableTemporalData(
            src=torch.tensor(src).to(torch.long),
            dst=torch.tensor(dst).to(torch.long),
            t=torch.tensor(t).to(torch.long),
            msg=torch.vstack(msg).to(torch.float),
            y=torch.tensor(y).to(torch.long),
        )

        os.makedirs(out_dir, exist_ok=True)
        file = path.split("/")[-1]
        torch.save(data, os.path.join(out_dir, f"{file}.TemporalData.simple"))


# ── 特征准备编排 ──
# 根据配置执行特征准备流程。
def main_from_config(cfg):
    rel2id = get_rel2id(cfg)
    ntype2id = get_node_map()
    etype2onehot = gen_relation_onehot(rel2id=rel2id)
    ntype2onehot = gen_relation_onehot(rel2id=ntype2id)

    base_dir = cfg.transformation._graphs_dir
    split_to_files = get_split_to_files(cfg, base_dir)

    # Here we get a mapping {node_id => embedding vector}
    indexid2vec = get_indexid2vec(cfg)

    # Create edges for Train, Val, Test sets
    for split, sorted_paths in split_to_files.items():
        feat_inference(
            indexid2vec=indexid2vec,
            etype2oh=etype2onehot,
            ntype2oh=ntype2onehot,
            sorted_paths=sorted_paths,
            out_dir=os.path.join(cfg.feat_inference._edge_embeds_dir, f"{split}/"),
            cfg=cfg,
        )


# 读取节点索引到特征向量的映射。
def get_indexid2vec(cfg):
    if cfg.featurization.used_method != "word2vec":
        raise ValueError("core feature profile mismatch")
    return embed_nodes(cfg)


# 为指定图计算已冻结的特征表示。
def infer_features(cfg):
    return main_from_config(cfg)


# 加载方法需要的预处理图。
def get_preprocessed_graphs(cfg):
    from preprocessing.graphs import load_all_datasets

    if cfg.batching.save_on_disk:
        log("Loading preprocessed graphs...")
        out_dir = cfg.batching._preprocessed_graphs_dir
        out_file = os.path.join(out_dir, "torch_graphs.pkl")
        train_data, val_data, test_data, max_node_num = load_tensor_artifact(
            out_file, weights_only=False
        )

    else:
        log("Computing graphs...")
        device = get_device(cfg)
        train_data, val_data, test_data, max_node_num = load_all_datasets(cfg, device)

    return train_data, val_data, test_data, max_node_num


# 按配置将图组合为批次。
def batch_graphs(cfg):
    import torch
    from preprocessing.graphs import load_all_datasets

    set_seed(cfg)
    log_start(__file__)

    if cfg.batching.save_on_disk:
        device = get_device(cfg)
        train_data, val_data, test_data, max_node_num = load_all_datasets(cfg, device)

        out_dir = cfg.batching._preprocessed_graphs_dir
        out_file = os.path.join(out_dir, "torch_graphs.pkl")
        os.makedirs(out_dir, exist_ok=True)
        log(f"Saving preprocessed graphs to {out_file}...")
        torch.save((train_data, val_data, test_data, max_node_num), out_file)

    else:
        log("Not saving to disk, skipping this task.")


__all__ = [
    "transform_graphs",
    "fit_features",
    "infer_features",
    "batch_graphs",
    "get_preprocessed_graphs",
]


# Derived from https://github.com/ubc-provenance/PIDSMaker
# Commit: 32602734bc9f896be5fc0f03f0a185c967cd6624
# License: Apache-2.0; see THIRD_PARTY_NOTICES.md and licenses/.
# Original paths:
#   pidsmaker/featurization/featurization_utils.py
#   pidsmaker/featurization/featurization_methods/featurization_word2vec.py
#   pidsmaker/featurization/feat_inference_methods/feat_inference_word2vec.py
# Project modifications: Consolidated selected project components; see per-source
# modification records in THIRD_PARTY_NOTICES.md. Original algorithms retained.


# 确定可用于拟合特征的划分。
def get_splits_to_train_featurization(cfg):
    """
    Returns the splits on which train the embedding method.
    """
    training_split = cfg.featurization.training_split.strip()

    if training_split == "train":
        return ["train"]

    raise ValueError(f"Invalid training split {training_split}")


# 从已允许节点构造文本语料。
def get_corpus(cfg, doc2vec_format=False, gather_multi_dataset=False):
    """
    Returns the tokenized labels of all nodes within a specific split.
    For training, the train split can be used to get only the corpus of train set.
    """
    from gensim.models.doc2vec import TaggedDocument

    splits = get_splits_to_train_featurization(cfg)
    split2nodes = get_split2nodes(cfg, gather_multi_dataset=gather_multi_dataset)
    nodes_to_include = set().union(*(split2nodes[split] for split in splits))

    words, tags = [], []
    node_labels = set()
    indexid2msg = get_indexid2msg(cfg, gather_multi_dataset=gather_multi_dataset)

    for node, msg in indexid2msg.items():
        node_type, node_label = msg

        if (node in nodes_to_include) and (node_label not in node_labels):
            node_labels.add(node_label)
            tags.append(node)

            words.append(tokenize_label(node_label, node_type))

    if doc2vec_format:
        words = [
            TaggedDocument(words=word_list, tags=[str(tag)])
            for word_list, tag in zip(words, tags)
        ]

    return words


# ── 词向量训练与节点嵌入 ──
# 拟合训练语料的文本向量模型。
def train_word2vec(corpus, cfg, model_save_path):
    """Train Word2Vec model on graph corpus (random walks).

    Args:
        corpus: List of walks (sequences of node labels)
        cfg: Configuration with Word2Vec hyperparameters
        model_save_path: Path to save trained model

    Returns:
        Word2Vec: Trained model
    """
    from gensim.models import Word2Vec

    emb_dim = cfg.featurization.emb_dim
    alpha = cfg.featurization.word2vec.alpha
    window_size = cfg.featurization.word2vec.window_size
    min_count = cfg.featurization.word2vec.min_count
    use_skip_gram = cfg.featurization.word2vec.use_skip_gram
    num_workers = cfg.featurization.word2vec.num_workers
    epochs = cfg.featurization.epochs
    compute_loss = cfg.featurization.word2vec.compute_loss
    negative = cfg.featurization.word2vec.negative
    SEED = cfg.featurization.seed

    model = Word2Vec(
        corpus,
        alpha=alpha,
        vector_size=emb_dim,
        window=window_size,
        min_count=min_count,
        sg=use_skip_gram,
        workers=num_workers,
        epochs=1,
        compute_loss=compute_loss,
        negative=negative,
        seed=SEED,
    )

    epoch_loss = model.get_latest_training_loss()
    log(f"Epoch: 0/{epochs}; loss: {epoch_loss}")

    for epoch in range(epochs - 1):
        model.running_training_loss = 0
        model.train(
            corpus, epochs=1, total_examples=len(corpus), compute_loss=compute_loss
        )
        epoch_loss = model.get_latest_training_loss()
        log(f"Epoch: {epoch + 1}/{epochs}; loss: {epoch_loss}")

    loss = model.get_latest_training_loss()
    log(f"Epoch: {epochs}; loss: {loss}")

    model.init_sims(replace=True)
    model.save(os.path.join(model_save_path, "word2vec.model"))
    log(f"Save word2vec to {os.path.join(model_save_path, 'word2vec.model')}")


# 拟合模型并保存评分状态。
def fit(cfg):
    log_start(__file__)
    model_save_path = cfg.featurization._model_dir
    os.makedirs(model_save_path, exist_ok=True)

    log("Loading and tokenizing corpus from database...")
    multi_dataset_training = cfg.featurization.multi_dataset_training

    corpus = get_corpus(cfg, gather_multi_dataset=multi_dataset_training)

    log(f"Building feature word2vec model and save model to {model_save_path}")
    train_word2vec(corpus=corpus, cfg=cfg, model_save_path=model_save_path)


# 计算文本词项权重。
def cal_word_weight(n, percentage):
    d = -1 / n * percentage / 100
    a_1 = 1 / n - 0.5 * (n - 1) * d
    sequence = []
    for i in range(n):
        a_i = a_1 + i * d
        sequence.append(a_i)
    return sequence


# 把节点描述编码为向量。
def embed_nodes(cfg):
    import numpy as np
    from gensim.models import Word2Vec

    log_start(__file__)
    indexid2msg = get_indexid2msg(cfg)

    word2vec_model_path = os.path.join(cfg.featurization._model_dir, "word2vec.model")
    model = Word2Vec.load(word2vec_model_path)

    decline_percentage = cfg.featurization.word2vec.decline_rate

    zeros = np.zeros((cfg.featurization.emb_dim,))
    indexid2vec = {}
    for indexid, msg in log_tqdm(
        indexid2msg.items(), desc="Embeding all nodes in the dataset"
    ):
        node_type, node_label = msg[0], msg[1]
        tokens = tokenize_label(node_label, node_type)

        weight_list = cal_word_weight(len(tokens), decline_percentage)

        word_vectors = [
            model.wv[word] if word in model.wv else zeros for word in tokens
        ]
        weighted_vectors = [
            weight * word_vec for weight, word_vec in zip(weight_list, word_vectors)
        ]
        sentence_vector = np.mean(weighted_vectors, axis=0)

        normalized_vector = sentence_vector / (np.linalg.norm(sentence_vector) + 1e-12)
        indexid2vec[indexid] = np.array(normalized_vector)

    return indexid2vec


# 按模型要求排列特征列。
def order_x_features(host, edge_types):
    if host == "cadets":
        edge_types = [
            "execute",
            "unlink",
            "change_principal",
            "modify_file_attributes",
            "rename",
            "link",
            "write",
            "read",
            "sendto",
            "recvfrom",
            "sendmsg",
            "recvmsg",
            "modify_process",
            "connect",
            "mmap",
            "fcntl",
            "fork",
            "truncate",
            "lseek",
            "flows_to",
            "accept",
            "create_object",
            "close",
            "exit",
            "open",
            "bind",
            "signal",
            "other",
        ]
    elif host == "theia":
        edge_types = [
            "execute",
            "unlink",
            "modify_file_attributes",
            "write",
            "read",
            "sendto",
            "recvfrom",
            "sendmsg",
            "recvmsg",
            "connect",
            "write_socket_params",
            "read_socket_params",
            "clone",
            "mmap",
            "shm",
            "mprotect",
            "open",
            "boot",
        ]
    elif host == "trace":
        edge_types = [
            "execute",
            "unlink",
            "change_principal",
            "modify_file_attributes",
            "update",
            "rename",
            "link",
            "write",
            "read",
            "connect",
            "sendmsg",
            "recvmsg",
            "clone",
            "fork",
            "loadlibrary",
            "mmap",
            "mprotect",
            "truncate",
            "accept",
            "create_object",
            "close",
            "exit",
            "open",
            "unit",
        ]
    elif host == "SysClient0051":
        edge_types = [
            "DELETE",
            "MODIFY",
            "RENAME",
            "WRITE",
            "READ",
            "CREATE",
            "MESSAGE_OUTBOUND",
            "MESSAGE_INBOUND",
            "LOAD",
            "REMOTE_CREATE",
            "OPEN_INBOUND",
            "OPEN",
            "REMOVE",
            "EDIT",
            "ADD",
            "START",
            "TERMINATE",
            "START_INBOUND",
            "START_OUTBOUND",
        ]
    elif host == "SysClient0501":
        edge_types = [
            "COMMAND",
            "DELETE",
            "MODIFY",
            "RENAME",
            "WRITE",
            "READ",
            "CREATE",
            "MESSAGE_OUTBOUND",
            "MESSAGE_INBOUND",
            "LOAD",
            "REMOTE_CREATE",
            "OPEN_INBOUND",
            "OPEN",
            "REMOVE",
            "EDIT",
            "ADD",
            "START",
            "TERMINATE",
            "START_INBOUND",
            "START_OUTBOUND",
        ]
    elif host == "SysClient0201":
        edge_types = [
            "COMMAND",
            "DELETE",
            "MODIFY",
            "RENAME",
            "WRITE",
            "READ",
            "CREATE",
            "MESSAGE_OUTBOUND",
            "MESSAGE_INBOUND",
            "LOAD",
            "REMOTE_CREATE",
            "OPEN_INBOUND",
            "OPEN",
            "REMOVE",
            "EDIT",
            "ADD",
            "START",
            "TERMINATE",
            "START_INBOUND",
            "START_OUTBOUND",
        ]
    elif host == "SimulatedUbuntu":
        edge_types = [
            "execve",
            "rmdir",
            "chmod",
            "rename",
            "write",
            "writev",
            "read",
            "readv",
            "sendto",
            "send",
            "recvfrom",
            "sendmsg",
            "recvmsg",
            "clone",
            "fork",
            "pipe",
            "fcntl",
        ]
    elif host == "SimulatedW10":
        edge_types = ["Write", "Read", "Send", "Recv", "Start", "Load"]
    elif host == "SimulatedWS12":
        edge_types = ["Write", "Read", "Send", "Recv", "Start", "Load"]
    else:
        print("Undefined dataset", host)
    sorted_edge_types = []
    for edge in edge_types:
        sorted_edge_types.append("out_" + edge.replace("EVENT_", "").lower())
        sorted_edge_types.append("in_" + edge.replace("EVENT_", "").lower())
    print("Available edges for this host", sorted_edge_types)
    return sorted_edge_types


# ── OCR-APT 原特征计算 ──
# 按 OCR 参考流程构造关系与度特征。
def ocr_feature_engineering(args, graph_df, edge_types):
    import pandas as pd
    from sklearn.preprocessing import normalize

    all_nodes_uuid = set(
        graph_df["source-id"].unique().tolist()
        + graph_df["destination-id"].unique().tolist()
    )
    sorted_edge_types = order_x_features(args.host, edge_types)
    edge_types_dic = {edge: 0 for edge in sorted_edge_types}
    x_list = {node: edge_types_dic.copy() for node in all_nodes_uuid}
    if args.dataset == "optc":
        date_format = "%Y-%m-%d %H:%M:%S.%f"
    dict_columns = {elem: idx for idx, elem in enumerate(graph_df.columns.tolist())}
    for row in graph_df.itertuples(index=False):
        src_uuid = str(row[dict_columns["source-id"]])
        dst_uuid = str(row[dict_columns["destination-id"]])
        edge_type = str(row[dict_columns["edge-type"]]).replace("EVENT_", "").lower()
        if args.dataset == "optc":
            edge_time = datetime.strptime(row[dict_columns["timestamp"]], date_format)
        else:
            edge_time = row[dict_columns["timestamp"]]
        x_list[src_uuid][str("out_" + edge_type)] += 1
        x_list[dst_uuid][str("in_" + edge_type)] += 1
        if args.get_timestamps_features:
            if "event_timestamp_lst" in x_list[src_uuid].keys():
                x_list[src_uuid]["event_timestamp_lst"].append(edge_time)
            else:
                x_list[src_uuid]["event_timestamp_lst"] = [edge_time]
            if "event_timestamp_lst" in x_list[dst_uuid].keys():
                x_list[dst_uuid]["event_timestamp_lst"].append(edge_time)
            else:
                x_list[dst_uuid]["event_timestamp_lst"] = [edge_time]
    if args.get_timestamps_features:
        second_threshold = 1.00
        for node_uuid in x_list.keys():
            if len(x_list[node_uuid]["event_timestamp_lst"]) > 1:
                x_list[node_uuid]["event_timestamp_lst"].sort()
                event_timestamps = pd.Series(x_list[node_uuid]["event_timestamp_lst"])
                gaps_durations = event_timestamps.diff().dropna()
                if args.dataset == "optc":
                    gaps_durations_sec = gaps_durations.dt.total_seconds()
                elif args.host in ["SimulatedW10", "SimulatedWS12"]:
                    gaps_durations_sec = gaps_durations / 1000
                else:
                    gaps_durations_sec = gaps_durations / 1000000000
                if args.get_cumulative_active_time:
                    active_durations = gaps_durations_sec[
                        gaps_durations_sec < second_threshold
                    ]
                    idle_durations = gaps_durations_sec[
                        gaps_durations_sec >= second_threshold
                    ]
                else:
                    idle_durations = gaps_durations_sec
                if args.get_idle_time:
                    if len(idle_durations) > 0:
                        x_list[node_uuid]["avg_idle_time"] = int(
                            round(idle_durations.mean())
                        )
                        x_list[node_uuid]["max_idle_time"] = int(
                            round(idle_durations.max())
                        )
                        x_list[node_uuid]["min_idle_time"] = int(
                            round(idle_durations.min())
                        )
                    else:
                        x_list[node_uuid]["avg_idle_time"] = 0
                        x_list[node_uuid]["max_idle_time"] = 0
                        x_list[node_uuid]["min_idle_time"] = 0
                if args.get_cumulative_active_time:
                    if len(active_durations) > 0:
                        x_list[node_uuid]["cumulative_active_time"] = int(
                            round(active_durations.sum())
                        )
                    else:
                        x_list[node_uuid]["cumulative_active_time"] = 0
                if args.get_lifespan:
                    x_list[node_uuid]["lifespan"] = int(round(gaps_durations_sec.sum()))
            else:
                if args.get_idle_time:
                    x_list[node_uuid]["avg_idle_time"] = 0
                    x_list[node_uuid]["max_idle_time"] = 0
                    x_list[node_uuid]["min_idle_time"] = 0
                if args.get_cumulative_active_time:
                    x_list[node_uuid]["cumulative_active_time"] = 0
                if args.get_lifespan:
                    x_list[node_uuid]["lifespan"] = 0
            del x_list[node_uuid]["event_timestamp_lst"]
    x_list_df = pd.DataFrame.from_dict(x_list, orient="index")
    # # removes all columns in x_list_df that are entirely zeros. Not necessary to keep
    x_list_df = x_list_df.loc[:, (x_list_df != 0).any(axis=0)]
    del x_list

    if args.timestamps_in_minutes:
        timeFeatures_to_scale = []
        if args.get_idle_time:
            timeFeatures_to_scale.extend(
                ["max_idle_time", "min_idle_time", "avg_idle_time"]
            )
        if args.get_cumulative_active_time:
            timeFeatures_to_scale.append("cumulative_active_time")
        if args.get_lifespan:
            timeFeatures_to_scale.append("lifespan")
        if len(timeFeatures_to_scale) > 0:
            x_list_df[timeFeatures_to_scale] = x_list_df[timeFeatures_to_scale] / 60
    x_list_df = x_list_df.reset_index()
    x_list_df.rename(columns={"index": "node_uuid"}, inplace=True)
    if args.fill_with_mean:
        print("Fill nan with mean")
        mean_features = x_list_df.loc[:, x_list_df.columns != "node_uuid"].mean()
        x_list_df = x_list_df.fillna(mean_features)
    else:
        print("Fill nan with 0")
        x_list_df = x_list_df.fillna(0)
    if args.normalize_features:
        sorted_edge_types = [
            action for action in sorted_edge_types if action in x_list_df.columns
        ]
        timestamp_features = [
            column
            for column in x_list_df.columns
            if (column not in sorted_edge_types) and (column != "node_uuid")
        ]

        normalized_x_list_df = x_list_df[["node_uuid"]]

        # Normalize L2 Unit vector normalization (L2) for actions , and MinMax
        normalized_data = normalize(x_list_df[sorted_edge_types], norm="l2", axis=1)
        normalized_x_list_df[sorted_edge_types] = pd.DataFrame(
            normalized_data, columns=sorted_edge_types
        )
        if args.get_idle_time or args.get_cumulative_active_time or args.get_lifespan:
            from sklearn.preprocessing import MinMaxScaler

            scaler = MinMaxScaler()
            normalized_x_list_df[timestamp_features] = pd.DataFrame(
                scaler.fit_transform(x_list_df[timestamp_features]),
                columns=timestamp_features,
            )
        del x_list_df
        x_list_df = normalized_x_list_df

    print("Total Number of features:", len(x_list_df.columns) - 1)
    print("Extracted features:", x_list_df.columns)

    return x_list_df


# ── 来源索引与准备缓存 ──
# 核验图索引的划分、时间和输入字段。
def validate_index(path, partition, expected_hash=None, source=None):

    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("source index requires a regular file")
    if expected_hash is not None and file_hash(path) != expected_hash:
        raise ValueError("source index hash differs from pinned input")
    index = json.loads(path.read_text())
    if index["partition"] != partition or set(index["views"]) != {
        "train",
        "validation",
        "test",
    }:
        raise ValueError("source index partition/splits differ")
    identity = index.get("source_identity")
    if (
        source is None
        or not isinstance(identity, dict)
        or set(identity)
        != {
            "snapshot_id",
            "dump_hash",
            "source_config_hash",
            "public_source_manifest",
            "public_source_manifest_hash",
        }
    ):
        raise ValueError(
            "source index lacks explicit verifiable source_identity; regenerate legacy indexes"
        )
    expected_identity = make_source_identity(
        source,
        identity["public_source_manifest"],
        identity["public_source_manifest_hash"],
    )
    if identity != expected_identity or index["source_snapshot_hash"] != digest(
        identity
    ):
        raise ValueError(
            "source index snapshot/dump/config identity differs from current PartitionSource"
        )
    inputs = {
        "index": file_hash(path),
        "public_manifest": identity["public_source_manifest_hash"],
    }
    for role, entries in index["views"].items():
        if not entries:
            raise ValueError("source index requires all nonempty splits")
        for item in entries:
            view_path = Path(item["path"])
            if not view_path.is_absolute():
                view_path = path.parent / view_path
            if view_path.is_symlink() or file_hash(view_path) != item["hash"]:
                raise ValueError("source FeatureView hash differs")
            view = json.loads(view_path.read_text())
            validate_view(view)
            if (
                view["partition"] != partition
                or view["split"] != role
                or view["source_snapshot_hash"] != index["source_snapshot_hash"]
                or view.get("frozen_config_hash") != index.get("frozen_config_hash")
            ):
                raise ValueError("source FeatureView identity differs")
            inputs[str(view_path.resolve())] = item["hash"]
    return index, inputs


# 记录准备阶段所依赖的输入身份。
def input_identity(params, partition, source):
    if ("source_index" in params) == ("source_export" in params):
        raise ValueError("choose exactly one pinned source_index or source_export")
    if "source_index" in params:
        if not params.get("source_index_hash"):
            raise ValueError("immutable source_index_hash required")
        _, inputs = validate_index(
            params["source_index"],
            partition,
            params["source_index_hash"],
            source=source,
        )
        return inputs
    cfg = SourceExport.model_validate(params["source_export"])
    make_source_identity(
        source, cfg.public_source_manifest, cfg.public_source_manifest_hash
    )
    return {
        "public_manifest": cfg.public_source_manifest_hash,
        "export_config": digest(
            {
                **cfg.model_dump(mode="json"),
                "graph_mode": params.get("graph_mode", "fixed"),
            }
        ),
        "source": digest(source.model_dump(mode="json")),
    }


# 生成可复用的图和特征来源。
def prepare_source(params, partition, source, config, work, implementation_version):
    identity = input_identity(params, partition, source)
    if "source_index" in params:
        index, _ = validate_index(
            params["source_index"],
            partition,
            params["source_index_hash"],
            source=source,
        )
        origin = Path(params["source_index"]).parent
    else:

        cfg = SourceExport.model_validate(params["source_export"])
        store = ResultStore(config.artifact_store, work.parent, partition)
        stage_config = {
            "inputs": identity,
            "partition": partition,
            "implementation": implementation_version,
            "freeze_hash": config.frozen_config_hash,
        }

        # 执行公开事件导出并生成视图索引。
        def build_views(temporary):
            index = export_views(
                {
                    "partition": partition,
                    "public_source_manifest": str(cfg.public_source_manifest),
                    "window_ns": cfg.window_ns,
                    "graph_mode": params.get("graph_mode", "fixed"),
                    "source_config_hash": source.source_config_hash,
                    "public_source_manifest_hash": cfg.public_source_manifest_hash,
                    "database": {
                        **cfg.database.model_dump(),
                        "snapshot_id": source.snapshot_id,
                        "dump_hash": source.dump_hash,
                    },
                    "output": str(temporary),
                    "frozen_inventory": config.frozen_inventory,
                    "frozen_config_hash": config.frozen_config_hash,
                }
            )
            # Store relocatable references before the DAG atomically publishes its directory.
            for entries in index["views"].values():
                for item in entries:
                    item["path"] = str(Path(item["path"]).relative_to(temporary))
            atomic_json(temporary / "feature_views.json", index)

        _, origin = store.materialize(
            "feature_source_views", stage_config, {}, build_views
        )
        index, _ = validate_index(
            origin / "feature_views.json", partition, source=source
        )
    if index.get("frozen_config_hash") != config.frozen_config_hash:
        raise ValueError("candidate source index freeze differs from preparation")
    for entries in index["views"].values():
        for item in entries:
            if not Path(item["path"]).is_absolute():
                item["path"] = str((origin / item["path"]).resolve())
    work.mkdir(parents=True, exist_ok=True)
    result = work / "source-index.json"
    atomic_json(result, index)
    return result
