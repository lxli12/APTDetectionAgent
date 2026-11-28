"""按共享图准备、方法特征拟合及正常验证变换的顺序组织预处理。"""

from __future__ import annotations

import fcntl
import json
from pathlib import Path

import torch
from yacs.config import CfgNode
import yaml

from apt_detection_agent.detectors.features.nodlink import NodlinkFeatures
from apt_detection_agent.detectors.features.ocr_apt import (
    fit_time_bounds,
    ocr_features,
    typed_relation_vocabulary,
)
from apt_detection_agent.detectors.features.orthrus import (
    OrthrusFeatures,
    extract_msg_from_data,
)
from apt_detection_agent.detectors.features.velox import VeloxFeatures
from apt_detection_agent.preprocessing.events import (
    DARPA_RELATIONS,
    Edge,
    OPTC_RELATIONS,
)
from apt_detection_agent.preprocessing.graphs import build_graph_store, readonly_store
from apt_detection_agent.preprocessing.runtime import set_seed
from apt_detection_agent.utils.configuration import MethodPaths, load_yaml
from apt_detection_agent.utils.runtime import log_tqdm
from apt_detection_agent.utils.storage import ROOT, atomic_json, digest, file_hash


def prepare_graph(index_path, config, partition):
    """复用已准备的正常窗口图；缺失时一次构建共享 SQLite 图存储。"""
    index = json.loads(Path(index_path).read_text())
    shared = (
        config.paths(partition, "shared").artifacts
        / "graphs"
        / digest(
            {
                "snapshot": index["source_snapshot_hash"],
                "views": index["views"],
                "window_ns": index["window_ns"],
            }
        )[7:]
    )
    shared.mkdir(parents=True, exist_ok=True)
    graph_store = shared / "graph.sqlite"
    locks = config.paths(partition, "shared").runtime
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / (shared.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not graph_store.exists():
            temporary = shared / "graph.building.sqlite"
            temporary.unlink(missing_ok=True)
            build_graph_store(index_path, temporary)
            temporary.replace(graph_store)
            atomic_json(
                shared / "source.json",
                {
                    "partition": partition,
                    "source_index_hash": file_hash(index_path),
                    "source_snapshot_hash": index["source_snapshot_hash"],
                },
            )
    return graph_store


def featurize_velox(store, output, settings, partition):
    """拟合 VELOX 正常训练词向量，并生成训练及验证窗口张量。"""
    set_seed()
    torch.set_num_threads(settings["cpu_threads"])
    output = Path(output)
    cfg = load_yaml(ROOT / "configs/detectors/velox.yaml")["algorithm"]
    cfg["relation_vocabulary"] = list(
        OPTC_RELATIONS if partition.startswith("optc_") else DARPA_RELATIONS
    )
    save_algorithm_config(output, cfg)
    directory = output / "features"
    directory.mkdir(parents=True, exist_ok=True)
    with readonly_store(store) as db:
        records, ids, nodes = graph_nodes(db)
        features = VeloxFeatures(cfg, ids, partition)
        text_path = directory / "word2vec.model"
        features.fit(
            [nodes[uuid] for _, uuid, _, _, roles in records if roles & 1],
            text_path,
            settings["embedding_workers"],
        )
        graphs = {"train": [], "validation": []}
        for split, target in graphs.items():
            for _, edges in graph_windows(db, split):
                graph, _ = features.encode(edges, nodes)
                target.append(graph)
    if not all(graphs.values()):
        raise ValueError("VELOX requires nonempty benign train and validation")
    return cfg, directory, features, graphs


def featurize_orthrus(store, output, settings):
    """拟合 ORTHRUS 正常词向量并保存训练及验证的时序消息特征。"""

    set_seed()
    torch.set_num_threads(settings["cpu_threads"])
    output = Path(output)
    cfg = CfgNode(load_yaml(ROOT / "configs/detectors/orthrus.yaml")["algorithm"])
    cfg.dataset = CfgNode({"num_node_types": 3, "num_edge_types": 10})
    cfg.edge_featurization.embed_nodes.feature_word2vec.num_workers = settings[
        "embedding_workers"
    ]
    feature_dir = output / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    cfg.edge_featurization.embed_edges._edge_embeds_dir = str(feature_dir.resolve())
    save_algorithm_config(output, yaml.safe_load(cfg.dump()))
    with readonly_store(store) as db:
        records, ids, nodes = graph_nodes(db)
        features = OrthrusFeatures(cfg, ids, fuse=settings["fuse_edges"])
        # 保留原码按网络、进程、文件插入训练语料的顺序。
        train_nodes = [
            nodes[uuid]
            for kind in ("NetFlowObject", "SUBJECT_PROCESS", "FILE_OBJECT_FILE")
            for _, uuid, node_type, _, roles in records
            if node_type == kind and roles & 1
        ]
        text_path = feature_dir / "feature_word2vec.model"
        features.fit(train_nodes, text_path)
        splits = {"train": [], "val": []}
        for split, target in (("train", "train"), ("validation", "val")):
            directory = feature_dir / target
            directory.mkdir(exist_ok=True)
            for window, edges in log_tqdm(
                graph_windows(db, split), f"ORTHRUS {split} features"
            ):
                graph, _ = features.encode(edges, nodes)
                torch.save(graph, directory / f"{window:012d}.pt")
                splits[target].extend(extract_msg_from_data([graph], cfg))
    if not splits["train"] or not splits["val"]:
        raise ValueError("ORTHRUS requires nonempty benign train and validation")
    return cfg, feature_dir, text_path, ids, splits


def featurize_nodlink(store, output, settings):
    """拟合 NODLINK 正常训练文本向量、进程表示与稳定性权重。"""
    set_seed()
    torch.set_num_threads(settings["cpu_threads"])
    output = Path(output)
    cfg = load_yaml(ROOT / "configs/detectors/nodlink.yaml")["algorithm"]
    save_algorithm_config(output, cfg)
    directory = output / "features"
    features = NodlinkFeatures(cfg)
    vectors, names, stability = features.fit(
        store, directory, settings["embedding_workers"]
    )
    return cfg, directory, vectors, names, stability


def featurize_ocr(index, profile):
    """仅拟合正常训练时间范围，按窗口变换训练和验证数据。"""
    views = {
        role: [
            json.loads(Path(item["path"]).read_text()) for item in index["views"][role]
        ]
        for role in ("train", "validation")
    }
    vocabulary = views["train"][0]["relation_vocabulary"]
    if any(
        view["relation_vocabulary"] != vocabulary
        for values in views.values()
        for view in values
    ):
        raise ValueError("relation vocabulary differs across benign windows")
    profile = {
        **profile,
        "num_relations": 2 * len(typed_relation_vocabulary(vocabulary)),
    }
    time_bounds = fit_time_bounds(views["train"])
    features = {
        role: [
            ocr_features(view, time_bounds)
            for view in log_tqdm(values, f"OCR {role} features")
        ]
        for role, values in views.items()
    }
    return profile, vocabulary, time_bounds, features


def graph_nodes(db):
    """读取共享图节点及其正常数据角色，供方法各自拟合文本资源。"""
    records = list(
        db.execute(
            "SELECT i.id,n.uuid,n.type,n.attrs,n.roles FROM native_ids i JOIN nodes n ON i.uuid=n.uuid ORDER BY i.id"
        )
    )
    ids = {uuid: index for index, uuid, *_ in records}
    nodes = {
        uuid: {"node_uuid": uuid, "node_type": kind, "attributes": json.loads(attrs)}
        for _, uuid, kind, attrs, _ in records
    }
    return records, ids, nodes


def graph_windows(db, split):
    """按时间和原始事件顺序读取非空正常窗口，不合并跨窗事件。"""
    for (window,) in db.execute(
        "SELECT id FROM windows WHERE split=? ORDER BY start_ns,id", (split,)
    ):
        edges = [
            Edge(
                edge_id=row[0],
                src_uuid=row[1],
                dst_uuid=row[2],
                relation=row[3],
                event_ns=row[4],
                source_row_key=row[5],
            )
            for row in db.execute(
                "SELECT id,src,dst,relation,ns,source_row_key FROM edges WHERE window_id=? ORDER BY ns,source_order",
                (window,),
            )
        ]
        if edges:
            yield window, edges


def save_algorithm_config(output, algorithm):
    """将方法实际展开的算法参数合入唯一结果配置。"""
    path = MethodPaths.from_method_directory(output).results / "config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    settings = yaml.safe_load(path.read_text()) if path.exists() else {}
    path.write_text(
        yaml.safe_dump({**settings, "algorithm": algorithm}, sort_keys=False)
    )
