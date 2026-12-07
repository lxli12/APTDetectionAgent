"""按共享图准备、方法特征拟合及正常验证变换的顺序组织预处理。"""

from __future__ import annotations

import fcntl
import json
from pathlib import Path

import torch
from yacs.config import CfgNode
import yaml

from apt_detection_agent.environment.windows import SourceCalendar
from apt_detection_agent.detectors.features.nodlink import NodlinkFeatures
from apt_detection_agent.detectors.features.flash import FlashFeatures
from apt_detection_agent.detectors.features.magic import MagicFeatures
from apt_detection_agent.detectors.features.provfusion import ProvFusionFeatures
from apt_detection_agent.detectors.features.ocr_apt import fit_time_bounds, ocr_features, typed_relation_vocabulary
from apt_detection_agent.detectors.features.orthrus import OrthrusFeatures, extract_msg_from_data
from apt_detection_agent.detectors.features.velox import VeloxFeatures
from apt_detection_agent.preprocessing.dataset import DatasetAdapter
from apt_detection_agent.preprocessing.events import DARPA_RELATIONS, Edge, NODE_TYPES, OPTC_RELATIONS, prepare_source, source_relations
from apt_detection_agent.preprocessing.graph_data import get_rel2id
from apt_detection_agent.preprocessing.graphs import build_graph_store, readonly_store
from apt_detection_agent.preprocessing.runtime import set_seed
from apt_detection_agent.utils.configuration import MethodPaths, WINDOW_NS, load_yaml, evaluation_universe_path
from apt_detection_agent.utils.runtime import log, log_tqdm, measure_resources
from apt_detection_agent.utils.storage import ROOT, atomic_json, temporary_directory


def prepare_shared(config, datasets_name, *, universe_only=False):
    """准备共享正常数据及测试评价总体，补生成模式只执行总体准备。"""
    if not datasets_name or not set(datasets_name) <= config.partitions.keys():
        raise ValueError("select registered datasets with --datasets_name")
    execution = load_yaml(ROOT / "configs/execution.yaml")["detector_training"]
    torch.set_num_threads(execution["cpu_threads"])
    results = []
    for partition in datasets_name:
        source = config.partitions[partition]
        paths = config.paths(partition, "shared")
        paths.runtime.mkdir(parents=True, exist_ok=True)
        result = {"partition": partition, "status": "COMPLETE"}
        if not universe_only:
            params = {"source_export": {"window_ns": WINDOW_NS}, **source.parameters}
            with temporary_directory(paths.runtime, prefix=".prepare-") as work:
                with measure_resources("cpu") as cost:
                    index = prepare_source(params, partition, source, config, Path(work), build=True)
                    graph = prepare_graph(index, config, partition, build=True)
            resource_path = paths.results / "resources.json"
            if not resource_path.exists():
                atomic_json(resource_path, {"preprocessing": cost})
            result["graph"] = str(graph)
        result["universe"] = str(prepare_evaluation_universe(config, partition))
        log(f"Ready {partition}: {result}")
        results.append(result)
    return results


def prepare_evaluation_universe(config, partition):
    """持锁复用或原子发布测试节点全集，不访问标签和检测器产物。"""
    output = evaluation_universe_path(partition, config.exp_name)
    runtime = config.paths(partition, "shared").runtime
    runtime.mkdir(parents=True, exist_ok=True)
    with (runtime / "universe.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if output.exists():
            return output
        calendar = SourceCalendar.for_partition(partition)
        adapter = DatasetAdapter(partition, list(calendar.intervals), source_relations(partition), config.partitions[partition].snapshot_id)
        try:
            nodes = adapter.evaluation_nodes()
        finally:
            adapter.close()
        atomic_json(output, nodes)
    return output


def prepare_graph(index_path, config, partition, *, build=False):
    """读取共享图；只有独立共享准备入口允许在缺失时构建。"""
    shared = config.paths(partition, "shared").artifacts / "graphs"
    shared.mkdir(parents=True, exist_ok=True)
    graph_store = shared / "graph.sqlite"
    locks = config.paths(partition, "shared").runtime
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / "graphs.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not graph_store.exists():
            if not build:
                raise FileNotFoundError("shared graph is missing; run scripts/data_process.sh first")
            temporary = shared / "graph.building.sqlite"
            temporary.unlink(missing_ok=True)
            build_graph_store(index_path, temporary)
            temporary.replace(graph_store)
    return graph_store


def featurize_velox(store, output, settings, partition):
    """拟合 VELOX 正常训练词向量，并生成训练及验证窗口张量。"""
    set_seed()
    torch.set_num_threads(settings["cpu_threads"])
    output = Path(output)
    cfg = load_yaml(ROOT / "configs/detectors/velox.yaml")["algorithm"]
    cfg["relation_vocabulary"] = list(OPTC_RELATIONS if partition.startswith("optc_") else DARPA_RELATIONS)
    save_algorithm_config(output, cfg)
    directory = output / "features"
    directory.mkdir(parents=True, exist_ok=True)
    with readonly_store(store) as db:
        records, ids, nodes = graph_nodes(db)
        features = VeloxFeatures(cfg, ids, partition)
        text_path = directory / "word2vec.model"
        features.fit([nodes[uuid] for _, uuid, _, _, roles in records if roles & 1], text_path, settings["embedding_workers"])
        graphs = {"train": [], "validation": []}
        for split, target in graphs.items():
            for _, edges in log_tqdm(graph_windows(db, split), desc=f"VELOX {split} graph features", unit="window"):
                graph, _ = features.encode(edges, nodes)
                target.append(graph)
    if not all(graphs.values()):
        raise ValueError("VELOX requires nonempty benign train and validation")
    return cfg, directory, features, graphs


def featurize_orthrus(store, output, settings, partition):
    """拟合 ORTHRUS 正常词向量并保存训练及验证的时序消息特征。"""

    set_seed()
    torch.set_num_threads(settings["cpu_threads"])
    output = Path(output)
    cfg = CfgNode(load_yaml(ROOT / "configs/detectors/orthrus.yaml")["algorithm"])
    cfg.dataset = CfgNode({"name": partition, "num_node_types": len(NODE_TYPES)})
    cfg.dataset.num_edge_types = len(get_rel2id(cfg)) // 2
    cfg.edge_featurization.embed_nodes.feature_word2vec.num_workers = settings["embedding_workers"]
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
            directory = feature_dir / split
            directory.mkdir(exist_ok=True)
            for window, edges in log_tqdm(graph_windows(db, split), f"ORTHRUS {split} features", unit="window"):
                graph, _ = features.encode(edges, nodes)
                torch.save(graph, directory / f"win-{window:06d}.pt")
                splits[target].extend(extract_msg_from_data([graph], cfg))
    if not splits["train"] or not splits["val"]:
        raise ValueError("ORTHRUS requires nonempty benign train and validation")
    return cfg, feature_dir, text_path, ids, splits


def featurize_nodlink(store, output, settings, partition):
    """拟合 NODLINK 正常训练文本向量、进程表示与稳定性权重。"""
    set_seed()
    torch.set_num_threads(settings["cpu_threads"])
    output = Path(output)
    cfg = load_yaml(ROOT / "configs/detectors/nodlink.yaml")["algorithm"]
    overrides = cfg["text"].pop("command_min_count_by_partition")
    cfg["text"]["command_min_count"] = overrides.get(partition, cfg["text"]["command_min_count"])
    save_algorithm_config(output, cfg)
    directory = output / "features"
    features = NodlinkFeatures(cfg)
    vectors, names, stability = features.fit(store, directory, settings["embedding_workers"])
    return cfg, directory, vectors, names, stability


def featurize_flash(store, output, settings):
    """仅用正常训练窗口拟合 FLASH 词表，分别持久化训练和验证窗口特征。"""
    set_seed()
    torch.set_num_threads(settings["cpu_threads"])
    output = Path(output)
    cfg = load_yaml(ROOT / "configs/detectors/flash.yaml")["algorithm"]
    save_algorithm_config(output, cfg)
    directory = output / "features"
    directory.mkdir(parents=True, exist_ok=True)
    features = FlashFeatures(cfg, NODE_TYPES)
    with readonly_store(store) as db:
        _, _, nodes = graph_nodes(db)
        corpus = {}
        for _, edges in log_tqdm(graph_windows(db, "train"), "FLASH training corpus", unit="window"):
            for uuid, document in features.documents(edges, nodes).items():
                corpus.setdefault(uuid, []).extend(document)
        features.fit(list(corpus.values()), directory / "word2vec.model", settings["embedding_workers"])
        del corpus
        splits = {"train": [], "validation": []}
        for split, paths in splits.items():
            target = directory / split
            target.mkdir(exist_ok=True)
            for window, edges in log_tqdm(graph_windows(db, split), f"FLASH {split} features", unit="window"):
                graph, _ = features.encode(edges, nodes)
                path = target / f"win-{window:06d}.pt"
                torch.save(graph, path)
                paths.append(path)
    return cfg, splits


def featurize_magic(store, output, settings, partition):
    """以共享词表变换 MAGIC 正常训练和验证窗口，不拟合文本或读取测试角色。"""
    set_seed()
    torch.set_num_threads(settings["cpu_threads"])
    output = Path(output)
    cfg = load_yaml(ROOT / "configs/detectors/magic.yaml")["algorithm"]
    cfg["node_types"] = list(NODE_TYPES)
    cfg["relation_vocabulary"] = list(OPTC_RELATIONS if partition.startswith("optc_") else DARPA_RELATIONS)
    overrides = cfg["knn"].pop("neighbors_by_partition")
    cfg["knn"]["neighbors"] = overrides.get(partition, cfg["knn"]["neighbors"])
    save_algorithm_config(output, cfg)
    features = MagicFeatures(cfg["node_types"], cfg["relation_vocabulary"])
    splits = {"train": [], "validation": []}
    with readonly_store(store) as db:
        _, _, nodes = graph_nodes(db)
        for split, paths in splits.items():
            target = output / "features" / split
            target.mkdir(parents=True, exist_ok=True)
            for window, edges in log_tqdm(graph_windows(db, split), f"MAGIC {split} typed graphs", unit="window"):
                graph, _ = features.encode(edges, nodes)
                path = target / f"win-{window:06d}.pt"
                torch.save(graph, path)
                paths.append(path)
    return cfg, splits


def featurize_provfusion(store, output, settings, partition):
    """按预固定分区参数拟合正常词表，只保存正常训练和验证窗口的合并图。"""
    set_seed()
    torch.set_num_threads(settings["cpu_threads"])
    output = Path(output)
    algorithm = load_yaml(ROOT / "configs/detectors/provfusion.yaml")["algorithm"]
    profile = algorithm.pop("profiles").get(partition, {})
    for section, overrides in profile.items():
        algorithm[section].update(overrides)
    cfg = CfgNode(algorithm)
    cfg.relation_vocabulary = list(OPTC_RELATIONS if partition.startswith("optc_") else DARPA_RELATIONS)
    cfg.dataset = CfgNode({"name": partition, "num_edge_types": len(cfg.relation_vocabulary)})
    cfg.edge_featurization.embed_nodes.feature_word2vec.num_workers = settings["embedding_workers"]
    save_algorithm_config(output, yaml.safe_load(cfg.dump()))
    directory = output / "features"
    directory.mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "validation": []}
    with readonly_store(store) as db:
        records, ids, nodes = graph_nodes(db)
        features = ProvFusionFeatures(cfg, ids)
        training_nodes = [
            nodes[uuid]
            for kind in ("NetFlowObject", "SUBJECT_PROCESS", "FILE_OBJECT_FILE")
            for _, uuid, node_type, _, roles in records
            if node_type == kind and roles & 1
        ]
        features.fit(training_nodes, directory / "feature_word2vec.model")
        for split, paths in splits.items():
            target = directory / split
            target.mkdir(exist_ok=True)
            for window, edges in log_tqdm(graph_windows(db, split), f"ProvFusion {split} features", unit="window"):
                graph, _ = features.encode(edges, nodes)
                path = target / f"win-{window:06d}.pt"
                torch.save(graph, path)
                paths.append(path)
    return yaml.safe_load(cfg.dump()), splits


def featurize_ocr(index, profile):
    """仅拟合正常训练时间范围，按窗口变换训练和验证数据。"""
    views = {
        role: [
            json.loads(Path(item["path"]).read_text()) for item in log_tqdm(index["views"][role], f"OCR load {role} windows", unit="window")
        ]
        for role in ("train", "validation")
    }
    vocabulary = views["train"][0]["relation_vocabulary"]
    profile = {**profile, "num_relations": 2 * len(typed_relation_vocabulary(vocabulary))}
    log("OCR features: fitting normal training time bounds")
    time_bounds = fit_time_bounds(views["train"])
    features = {
        role: [ocr_features(view, time_bounds) for view in log_tqdm(values, f"OCR {role} features")] for role, values in views.items()
    }
    return profile, vocabulary, time_bounds, features


def graph_nodes(db):
    """读取共享图节点及其正常数据角色，供方法各自拟合文本资源。"""
    records = list(db.execute("SELECT i.id,n.uuid,n.type,n.attrs,n.roles FROM native_ids i JOIN nodes n ON i.uuid=n.uuid ORDER BY i.id"))
    ids = {uuid: index for index, uuid, *_ in records}
    nodes = {uuid: {"node_uuid": uuid, "node_type": kind, "attributes": json.loads(attrs)} for _, uuid, kind, attrs, _ in records}
    return records, ids, nodes


def graph_windows(db, split):
    """按时间和原始事件顺序读取非空正常窗口，不合并跨窗事件。"""
    for (window,) in db.execute("SELECT id FROM windows WHERE split=? ORDER BY start_ns,id", (split,)):
        edges = [
            Edge(edge_id=row[0], src_uuid=row[1], dst_uuid=row[2], relation=row[3], event_ns=row[4], source_row_key=row[5])
            for row in db.execute(
                "SELECT id,src,dst,relation,ns,source_row_key FROM edges WHERE window_id=? ORDER BY ns,source_order", (window,)
            )
        ]
        if edges:
            yield window, edges


def save_algorithm_config(output, algorithm):
    """将方法实际展开的算法参数合入唯一结果配置。"""
    path = MethodPaths.from_method_directory(output).results / "config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    settings = yaml.safe_load(path.read_text()) if path.exists() else {}
    path.write_text(yaml.safe_dump({**settings, "algorithm": algorithm}, sort_keys=False))
