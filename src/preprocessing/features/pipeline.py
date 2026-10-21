"""特征准备和推理编排。"""

from __future__ import annotations

from pathlib import Path
import os
import shutil

from preprocessing.datasets import get_node_map, get_rel2id, get_split_to_files
from preprocessing.features.text import fit, embed_nodes
from preprocessing.runtime import set_seed
from runtime_metrics import log_tqdm
from storage import load_tensor_artifact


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


def fit_features(cfg):
    set_seed(cfg, seed=cfg.featurization.seed)
    if cfg.featurization.used_method != "word2vec":
        raise ValueError("core feature profile mismatch")
    fit(cfg)


def feat_inference(indexid2vec, etype2oh, ntype2oh, sorted_paths, out_dir, cfg):
    import torch
    from preprocessing.graph_data import CollatableTemporalData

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


def get_indexid2vec(cfg):
    if cfg.featurization.used_method != "word2vec":
        raise ValueError("core feature profile mismatch")
    return embed_nodes(cfg)


def infer_features(cfg):
    return main_from_config(cfg)
