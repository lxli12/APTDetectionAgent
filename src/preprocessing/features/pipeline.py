"""特征准备和推理编排。"""

# 模块关系：特征链路：公开窗口图与正常训练资源 → 当前特征视角的转换／拟合 → 图张量和来源清单；成员顺序必须可还原到实体与事件。

from __future__ import annotations

from pathlib import Path
import os
import shutil

import torch

from preprocessing.datasets import get_node_map, get_rel2id, get_split_to_files
from preprocessing.features.text import embed_nodes, fit
from preprocessing.graph_data import CollatableTemporalData
from preprocessing.runtime import set_seed
from runtime_metrics import log_tqdm
from storage import load_tensor_artifact


# 用途：把关系类型编号转换为 one-hot 编码表。
# 输入：rel2id：关系名称到内部编号的映射。
# 返回：rel2vec。
def gen_relation_onehot(rel2id):

    relvec = torch.nn.functional.one_hot(
        torch.arange(0, len(rel2id.keys()) // 2), num_classes=len(rel2id.keys()) // 2
    )
    rel2vec = {}
    for i in rel2id.keys():
        if type(i) is not int:
            rel2vec[i] = relvec[rel2id[i] - 1]
            rel2vec[relvec[rel2id[i] - 1]] = i
    return rel2vec


# 用途：按配置把构图结果转成特征训练和推理所需的图表示。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：None；具体状态／文件更新见下方执行步骤。
def transform_graphs(cfg):
    if cfg.transformation.used_methods != "none":
        raise ValueError("core transform profile mismatch")
    source = Path(cfg.construction._graphs_dir)
    destination = Path(cfg.transformation._graphs_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"Graph source directory is missing: {source}")
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)


# 用途：仅在配置允许的训练划分拟合特征模型。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：None；具体状态／文件更新见下方执行步骤。
def fit_features(cfg):
    set_seed(cfg, seed=cfg.featurization.seed)
    if cfg.featurization.used_method != "word2vec":
        raise ValueError("core feature profile mismatch")
    fit(cfg)


# 用途：复用已拟合的节点向量和类型编码，为各图写出特征张量。
# 输入：indexid2vec：内部节点编号到文本向量的映射。
#       etype2oh：关系类型和实体类型的 one-hot 编码映射。
#       ntype2oh：关系类型和实体类型的 one-hot 编码映射。
#       sorted_paths：按调用方指定顺序处理的路径集合。
#       out_dir：本阶段的输出位置。
# 返回：None；具体状态／文件更新见下方执行步骤。
def feat_inference(indexid2vec, etype2oh, ntype2oh, sorted_paths, out_dir):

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


# 用途：加载冻结的特征资源并对指定划分执行特征生成。
# 输入：cfg：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：None；具体状态／文件更新见下方执行步骤。
def infer_features(cfg):
    rel2id = get_rel2id(cfg)
    ntype2id = get_node_map()
    etype2onehot = gen_relation_onehot(rel2id=rel2id)
    ntype2onehot = gen_relation_onehot(rel2id=ntype2id)

    base_dir = cfg.transformation._graphs_dir
    split_to_files = get_split_to_files(cfg, base_dir)

    # Here we get a mapping {node_id => embedding vector}
    if cfg.featurization.used_method != "word2vec":
        raise ValueError("core feature profile mismatch")
    indexid2vec = embed_nodes(cfg)

    # Create edges for Train, Val, Test sets
    for split, sorted_paths in split_to_files.items():
        feat_inference(
            indexid2vec=indexid2vec,
            etype2oh=etype2onehot,
            ntype2oh=ntype2onehot,
            sorted_paths=sorted_paths,
            out_dir=os.path.join(cfg.feat_inference._edge_embeds_dir, f"{split}/"),
        )
