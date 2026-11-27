"""VELOX 文本特征拟合、冻结向量变换和边特征构建。"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil

from gensim.models import Word2Vec
from gensim.models.doc2vec import TaggedDocument
from nltk.tokenize import word_tokenize
import numpy as np
import torch

from apt_detection_agent.preprocessing.graph_data import (
    CollatableTemporalData,
    get_node_map,
    get_rel2id,
)
from apt_detection_agent.preprocessing.runtime import set_seed
from apt_detection_agent.utils.configuration import SEED
from apt_detection_agent.utils.runtime import log, log_start, log_tqdm
from apt_detection_agent.utils.storage import load_tensor_artifact


def fit_features(cfg):
    """初始化固定随机状态并执行 VELOX 特征拟合。"""
    set_seed(cfg)
    if cfg.featurization.used_method != "word2vec":
        raise ValueError("core feature profile mismatch")
    fit(cfg)


def fit(cfg):
    """准备训练语料、拟合词向量并保存冻结特征模型。"""
    log_start(__file__)
    model_save_path = cfg.featurization._model_dir
    os.makedirs(model_save_path, exist_ok=True)

    log("Loading and tokenizing corpus from database...")

    corpus = get_corpus(cfg)

    log(f"Building feature word2vec model and save model to {model_save_path}")
    train_word2vec(corpus=corpus, cfg=cfg, model_save_path=model_save_path)


def get_corpus(cfg, doc2vec_format=False):
    """读取训练节点并对标签去重，构造分词语料。"""

    splits = get_splits_to_train_featurization(cfg)
    split2nodes = get_split2nodes(cfg)
    nodes_to_include = set().union(*(split2nodes[split] for split in splits))

    words, tags = [], []
    node_labels = set()
    indexid2msg = get_indexid2msg(cfg)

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


def get_splits_to_train_featurization(cfg):
    """仅允许正常训练划分参与词向量拟合。"""
    training_split = cfg.featurization.training_split.strip()

    if training_split == "train":
        return ["train"]

    raise ValueError(f"Invalid training split {training_split}")


def get_indexid2msg(cfg):
    """按数值索引读取当前分区的节点属性，不跨分区拼接特征。"""
    return dict(sorted(_load_node_messages(cfg).items(), key=lambda item: int(item[0])))


def get_split2nodes(cfg):
    """读取当前分区内训练、验证和测试各自的节点索引。"""
    return load_tensor_artifact(
        Path(cfg.construction._dicts_dir) / "split2nodes.pkl", weights_only=False
    )


def _load_node_messages(cfg):
    """读取当前分区已生成的节点属性缓存。"""
    return load_tensor_artifact(
        os.path.join(cfg.construction._dicts_dir, "indexid2msg.pkl"), weights_only=False
    )


def tokenize_label(node_label, node_type):
    """根据节点类型选择文本分词规则，空标签保留一个空词元。"""
    if node_label == "":
        return [""]
    elif node_type in {"subject", "file"}:
        return tokenize_path(node_label)
    elif node_type == "netflow":
        return tokenize_netflow(node_label)
    raise ValueError("Invalid node type")


def tokenize_path(sentence: str):
    """将路径分隔符规范化后按原方法切分词元。"""
    new_sentence = re.sub(r"\\+", "/", sentence)
    return word_tokenize(new_sentence.replace("/", " / "))


def tokenize_netflow(sentence: str):
    """按原方法分离网络地址和端口标点，再执行分词。"""
    return word_tokenize(sentence.replace(":", " : ").replace(".", " . "))


def train_word2vec(corpus, cfg, model_save_path):
    """按固定超参数训练词向量，保留原方法的逐轮训练与归一化顺序。"""

    emb_dim = cfg.featurization.emb_dim
    alpha = cfg.featurization.word2vec.alpha
    window_size = cfg.featurization.word2vec.window_size
    min_count = cfg.featurization.word2vec.min_count
    use_skip_gram = cfg.featurization.word2vec.use_skip_gram
    num_workers = cfg.featurization.word2vec.num_workers
    epochs = cfg.featurization.epochs
    compute_loss = cfg.featurization.word2vec.compute_loss
    negative = cfg.featurization.word2vec.negative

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


def transform_graphs(cfg):
    """按当前无结构变换方案复制输入图到特征处理目录。"""
    if cfg.transformation.used_methods != "none":
        raise ValueError("core transform profile mismatch")
    source = Path(cfg.construction._graphs_dir)
    destination = Path(cfg.transformation._graphs_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"Graph source directory is missing: {source}")
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)


def infer_features(cfg):
    """使用冻结词向量分别变换训练、验证和测试图。"""
    rel2id = get_rel2id(cfg)
    ntype2id = get_node_map()
    etype2onehot = gen_relation_onehot(rel2id=rel2id)
    ntype2onehot = gen_relation_onehot(rel2id=ntype2id)

    base_dir = cfg.transformation._graphs_dir
    split_to_files = get_split_to_files(cfg, base_dir)

    if cfg.featurization.used_method != "word2vec":
        raise ValueError("core feature profile mismatch")
    indexid2vec = embed_nodes(cfg)

    for split, sorted_paths in split_to_files.items():
        feat_inference(
            indexid2vec=indexid2vec,
            etype2oh=etype2onehot,
            ntype2oh=ntype2onehot,
            sorted_paths=sorted_paths,
            out_dir=os.path.join(cfg.feat_inference._edge_embeds_dir, f"{split}/"),
        )


def embed_nodes(cfg):
    """使用已训练词向量和位置权重生成节点文本向量。"""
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


def cal_word_weight(n, percentage):
    """计算词元位置对应的线性递减权重。"""
    d = -1 / n * percentage / 100
    a_1 = 1 / n - 0.5 * (n - 1) * d
    sequence = []
    for i in range(n):
        a_i = a_1 + i * d
        sequence.append(a_i)
    return sequence


def gen_relation_onehot(rel2id):
    """按原始类型编号创建独热向量。"""
    relvec = torch.nn.functional.one_hot(
        torch.arange(0, len(rel2id.keys()) // 2), num_classes=len(rel2id.keys()) // 2
    )
    rel2vec = {}
    for i in rel2id.keys():
        if type(i) is not int:
            rel2vec[i] = relvec[rel2id[i] - 1]
            rel2vec[relvec[rel2id[i] - 1]] = i
    return rel2vec


def get_split_to_files(cfg, base_dir):
    """分别列出当前分区训练、验证和测试日期的图文件。"""
    return {
        "train": get_all_graphs_for_dates(base_dir, cfg.dataset.train_dates),
        "val": get_all_graphs_for_dates(base_dir, cfg.dataset.val_dates),
        "test": get_all_graphs_for_dates(base_dir, cfg.dataset.test_dates),
    }


def get_all_graphs_for_dates(base_dir: str, dates: list[str]):
    """将源日期转换为图目录并读取对应文件。"""
    return get_all_files_from_folders(base_dir, [f"graph_{date}" for date in dates])


def get_all_files_from_folders(base_dir: str, folders: list[str]):
    """按文件名中的数字顺序读取指定图目录下的文件路径。"""
    paths = [
        os.path.abspath(os.path.join(base_dir, sub, f))
        for sub in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, sub)) and sub in folders
        for f in os.listdir(os.path.join(base_dir, sub))
    ]
    paths.sort(key=lambda f: int("".join(filter(str.isdigit, f))))
    return paths


def feat_inference(indexid2vec, etype2oh, ntype2oh, sorted_paths, out_dir):
    """将单个划分的图转换为带节点类型、文本向量和关系的时序边张量。"""
    for path in log_tqdm(sorted_paths, desc="Computing edge embeddings"):
        graph = load_tensor_artifact(path, weights_only=False)
        sorted_edges = graph.edges(data=True, keys=True)

        src, dst, msg, t, y = [], [], [], [], []
        for u, v, k, attr in sorted_edges:
            src.append(int(u))
            dst.append(int(v))
            t.append(int(attr["time"]))
            y.append(int(attr.get("y", 0)))

            if "label" in attr:
                edge_label = etype2oh[attr["label"]]
            else:
                edge_label = torch.zeros_like(etype2oh[list(etype2oh.keys())[0]])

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
