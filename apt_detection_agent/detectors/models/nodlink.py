"""NODLINK 原始 Sysdig VAE、稳定性加权评分和连续观察图。

Copyright (c) 2024 PKU-OSLAB；Research-Only MIT，见 licenses/NODLINK-Research-Only-MIT.txt。
"""

from collections import defaultdict
import json
import math

from gensim.models import FastText
from nearpy import Engine
from nearpy.hashes import RandomBinaryProjections
import networkx as nx
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from apt_detection_agent.detectors.features.nodlink import sanitize_string, text_id
from apt_detection_agent.utils.configuration import SEED
from apt_detection_agent.utils.runtime import log_tqdm


class VariationalEncoder(nn.Module):
    """原始 Sysdig 变分编码器，保留随机采样与 KL 计算公式。"""

    def __init__(self, latent_dims, device):
        """按原层顺序建立均值与尺度网络，并在目标设备上创建采样分布。"""
        super(VariationalEncoder, self).__init__()
        self.linear1 = nn.Linear(256, 128)
        self.linear2 = nn.Linear(128, 64)
        self.linear3 = nn.Linear(64, latent_dims)
        self.linear4 = nn.Linear(64, latent_dims)
        self.N = torch.distributions.Normal(0, 1)
        self.N.loc = self.N.loc.to(device)
        self.N.scale = self.N.scale.to(device)
        self.kl = 0

    def forward(self, x):
        """计算潜变量样本和当前批次的 KL 正则项。"""
        x = F.relu(self.linear1(x))
        x = F.relu(self.linear2(x))
        mu = self.linear3(x)
        sigma = torch.exp(self.linear4(x))
        z = mu + sigma * self.N.sample(mu.shape)
        self.kl = (sigma**2 + mu**2 - torch.log(sigma) - 1 / 2).sum()
        return z


class Decoder(nn.Module):
    """将潜变量依次映射回原始进程行为向量。"""

    def __init__(self, latent_dims):
        """按原方法建立三层重构网络。"""
        super(Decoder, self).__init__()
        self.linear1 = nn.Linear(latent_dims, 64)
        self.linear2 = nn.Linear(64, 128)
        self.linear3 = nn.Linear(128, 256)

    def forward(self, z):
        """执行两层 ReLU 变换及末层线性重构。"""
        z = F.relu(self.linear1(z))
        z = F.relu(self.linear2(z))
        z = self.linear3(z)
        return z


class VariationalAutoencoder(nn.Module):
    """实现 Sysdig 进程行为的变分自编码器。"""

    def __init__(self, latent_dims, device):
        """依次初始化变分编码器和重构解码器。"""
        super(VariationalAutoencoder, self).__init__()
        self.encoder = VariationalEncoder(latent_dims, device)
        self.decoder = Decoder(latent_dims)

    def forward(self, x):
        """随机编码行为向量并返回重构值。"""
        z = self.encoder(x)
        return self.decoder(z)


class NodlinkScorer:
    """训练校准与在线推理共用的稳定性加权重构评分。"""

    def __init__(self, model, stability):
        """绑定冻结 VAE 和仅从正常训练行为得到的稳定性。"""
        self.model = model
        self.stability = stability
        self.device = next(model.parameters()).device
        self.model.eval()

    @torch.no_grad()
    def score(self, vectors, nodes, progress_label=None):
        """按原次序逐进程随机重构，并统一应用正常训练稳定性权重。"""
        scores = {}
        items = vectors.items()
        if progress_label is not None:
            items = log_tqdm(items, progress_label, unit="process")
        for node, vector in items:
            value = torch.as_tensor(vector, dtype=torch.float32, device=self.device)
            loss = F.mse_loss(value, self.model(value), reduction="sum").item()
            name = nodes[node]["newname"]
            # 训练 Q80 与在线评分使用同一稳定性加权公式，避免 JSON 字符串键导致漏加权。
            if name in self.stability:
                loss /= math.log(self.stability[name]) + 1
            scores[node] = loss
        return scores


class CacheGraph:
    """保留原方法缓存图、未匹配轮数与图分数。"""

    def __init__(self, graph):
        """为新缓存图初始化年龄。"""
        self.graph = graph
        self.timestamp = 0

    def score(self):
        """读取该子图已累计的节点异常分数。"""
        return self.graph.graph["score"]


class NodlinkGraph(object):
    """连续保存原方法的过程图、异常传播、相似节点合并和图缓存。"""

    def __init__(self, resources, model, stability):
        """绑定冻结文本、对象权重与评分网络，并创建空的观察图和图缓存。"""
        self.G = nx.DiGraph()
        self.TmpG = nx.DiGraph()
        self.w2v = FastText.load(str(resources / "filepath-embedding.model"))
        self.c2v = FastText.load(str(resources / "cmdline-embedding.model"))
        self.tfidf = json.loads((resources / "tfidf.json").read_text())
        self.mean_tfidf = np.mean(list(self.tfidf.values()))
        self.AS = NodlinkScorer(model, stability)
        self.taylor_map = {}
        self.graph_cache = []
        self.node_set = set()
        self.filtered = set()
        self.nodes = defaultdict(dict)

    def add_event(self, row, key, event_type):
        """将当前时间片内的可见交互加入暂存图，并保留首次观察的节点类型。"""
        if key == "FILE":
            s_node = text_id(row["proc.cmdline"])
            if not s_node in self.nodes:
                self.nodes[s_node] = {
                    "label": row["proc.cmdline"],
                    "type": 0,
                    "score": 0,
                }
            t_node = text_id(row["fd.name"])
            if not t_node in self.nodes:
                self.nodes[t_node] = {"label": row["fd.name"], "type": 1, "score": 0}
            self.TmpG.add_node(s_node)
            self.TmpG.add_node(t_node)
            self.TmpG.add_edge(s_node, t_node, e_type=event_type)
        elif key == "PROCESS":
            Parentid = row["proc.pcmdline"]
            s_node = text_id(Parentid)
            t_node = text_id(str(row["proc.cmdline"]))
            if not s_node in self.nodes:
                self.nodes[s_node] = {
                    "label": row["proc.pcmdline"],
                    "type": 0,
                    "score": 0,
                }
            if not t_node in self.nodes:
                self.nodes[t_node] = {
                    "label": row["proc.cmdline"],
                    "type": 0,
                    "score": 0,
                }
            self.TmpG.add_node(s_node)
            self.TmpG.add_node(t_node)
            self.TmpG.add_edge(s_node, t_node, e_type=event_type)
        elif key == "NET":
            s_node = text_id(row["proc.cmdline"])
            if not s_node in self.nodes:
                self.nodes[s_node] = {
                    "label": row["proc.cmdline"],
                    "type": 0,
                    "score": 0,
                }
            t_node = text_id(row["fd.name"])
            if not t_node in self.nodes:
                self.nodes[t_node] = {"label": row["fd.name"], "type": 2, "score": 0}
            self.TmpG.add_node(s_node)
            self.TmpG.add_node(t_node)
            self.TmpG.add_edge(s_node, t_node, e_type=event_type)

    def node_label(self, node):
        """读取观察节点的原始文本标签。"""
        return self.nodes[node]["label"]

    def node_score(self, node):
        """读取节点在已观察时间片中的最高异常分数。"""
        return self.nodes[node]["score"]

    def node_type(self, node):
        """读取首次观察时确定的进程、文件或网络类型。"""
        return self.nodes[node]["type"]

    def node_tokens(self, node):
        """读取清洗后的标签，尚未编码的节点返回原方法哨兵值。"""
        try:
            x = self.nodes[node]["newname"]
        except:
            x = -1
        return x

    def embedding(self, corpus, model):
        """对指定词表中的词元向量取均值。"""
        tmp = [model.wv[i] for i in corpus]
        r = np.mean(tmp, axis=0)
        return r.tolist()

    def update(self, anomaly_cutoff, topK=20):
        """评分当前时间片，传播异常并合并缓存，再保留最高分子图。"""
        self.G = self.TmpG.copy()
        self.TmpG.clear()
        nodes = self.G.nodes()
        pnode = []
        for node in nodes:
            if self.node_type(node) == 0 and self.node_label(node) != "":
                pnode.append(node)
        self.node_set |= set(pnode)
        update_node_list = self.score_processes(pnode, anomaly_cutoff)
        if update_node_list == -1:
            return
        relabel_dic = {}
        for node in self.G.nodes():
            origion = node
            while node in self.taylor_map:
                node = self.taylor_map[node]
            if origion != node:
                self.taylor_map[origion] = node
                relabel_dic[origion] = node
        self.G = nx.relabel_nodes(self.G, relabel_dic, copy=False)
        update_node_list = list(update_node_list)
        for i, node in enumerate(update_node_list):
            if node in relabel_dic:
                update_node_list[i] = relabel_dic[node]
        update_node_list = set(update_node_list)
        self.G = nx.DiGraph(self.G)
        self.filtered |= set(update_node_list)
        connected_graph_list = self.propagation(update_node_list)
        self.update_cache(connected_graph_list, topK)

    def merge_nodes(self, g, nodes, new_node, remove_nodes_list):
        """重连待合并节点的边，传播最高分并记录相似节点映射。"""
        edge = list(g.edges(nodes, data=True))
        edge.extend(list(g.in_edges(nodes, data=True)))
        for n1, n2, data in edge:
            if (
                n1 == new_node
                or n2 == new_node
                or n1 in remove_nodes_list
                or (n2 in remove_nodes_list)
            ):
                continue
            if n1 in nodes:
                g.add_edge(new_node, n2, e_type=data["e_type"])
            elif n2 in nodes:
                g.add_edge(n1, new_node, e_type=data["e_type"])
        self.nodes[new_node]["score"] = max(
            max([self.node_score(i) for i in nodes]), self.nodes[new_node]["score"]
        )
        for i in nodes:
            self.taylor_map[i] = new_node
        return g

    def graph_taylor(self, g):
        """按原近邻哈希规则合并相似节点；保留前向遍历后、反向遍历中合并的原时序。"""
        remove_nodes_list = set()
        for node in g.nodes:
            if g.degree(node) < 5 or node in remove_nodes_list:
                continue
            merge_node = defaultdict(list)
            rbp = RandomBinaryProjections("rbp", 10, rand_seed=SEED)
            engine = Engine(256, lshashes=[rbp])
            for i in g.successors(node):
                if i in remove_nodes_list:
                    continue
                name = self.node_tokens(i)
                if name == -1:
                    continue
                v = np.array([])
                if self.node_type(i) == 0:
                    v = self.embedding(name.split("/"), self.c2v)
                else:
                    v = self.embedding(name.split("/"), self.w2v)
                candidate = engine.neighbours(np.array(v))
                if len(candidate) != 0 and candidate[0][2] < 0.01:
                    c = candidate[0][1]
                else:
                    c = name
                    engine.store_vector(np.array(v), name)
                merge_node[c].append(i)
            for i in merge_node:
                if len(merge_node[i]) >= 5:
                    g = self.merge_nodes(
                        g, merge_node[i][1:], merge_node[i][0], remove_nodes_list
                    )
                    remove_nodes_list |= set(merge_node[i][1:])
            rbp = RandomBinaryProjections("rbp", 10, rand_seed=SEED)
            engine = Engine(256, lshashes=[rbp])
            merge_node = defaultdict(list)
            for i in g.predecessors(node):
                if i in remove_nodes_list:
                    continue
                name = self.node_tokens(i)
                if name == -1:
                    continue
                v = np.array([])
                if self.node_type(i) == 0:
                    v = self.embedding(name.split("/"), self.c2v)
                else:
                    v = self.embedding(name.split("/"), self.w2v)
                candidate = engine.neighbours(np.array(v))
                if len(candidate) != 0 and candidate[0][2] < 0.01:
                    c = candidate[0][1]
                else:
                    c = name
                    engine.store_vector(np.array(v), name)
                merge_node[c].append(i)
                for i in merge_node:
                    if len(merge_node[i]) >= 5:
                        g = self.merge_nodes(
                            g, merge_node[i][1:], merge_node[i][0], remove_nodes_list
                        )
                        remove_nodes_list |= set(merge_node[i][1:])
        if len(remove_nodes_list) != 0:
            g.remove_nodes_from(remove_nodes_list)
        return g

    def score_processes(self, pnode, anomaly_cutoff):
        """聚合进程和非进程邻居的加权向量，并更新超过冻结阈值的节点分数。"""
        need_to_caculate = defaultdict(list)
        undirected_G = self.G.to_undirected(as_view=True)
        for node in pnode:
            neibor = list(undirected_G[node])
            if len(neibor) == 0:
                continue
            for nei in neibor:
                if (
                    self.node_label(nei) is not None
                    and self.node_label(nei) != "unknown"
                    and (self.node_type(nei) != 0)
                ):
                    need_to_caculate[node].append((nei, self.node_label(nei)))
        if len(need_to_caculate) == 0:
            return -1
        node_feature = defaultdict(list)
        for node in need_to_caculate.keys():
            flag = False
            cmdline = self.node_label(node)
            split_path = sanitize_string(cmdline)
            if len(split_path) == 0:
                continue
            new_name = "/".join(split_path)
            self.nodes[node]["newname"] = new_name
            tmp = []
            for l, i in enumerate(split_path):
                tmp += [self.c2v.wv[i]]
            r = np.mean(tmp, axis=0) * self.mean_tfidf
            node_feature[node] += [r.tolist()]
            process_objects = set(need_to_caculate[node])
            for id, object_name in process_objects:
                split_path = sanitize_string(object_name)
                if len(split_path) == 0:
                    continue
                flag = True
                new_name = "/".join(split_path)
                self.nodes[id]["newname"] = new_name
                tmp = []
                for l, i in enumerate(split_path):
                    tmp += [self.w2v.wv[i]]
                r = np.mean(tmp, axis=0)
                try:
                    t = self.tfidf[new_name.lower()]
                except:
                    t = self.mean_tfidf
                r = r * t
                node_feature[node] += [r.tolist()]
            if flag:
                node_feature[node] = np.mean(node_feature[node], axis=0).tolist()
            else:
                node_feature.pop(node)
        anomaly_score = self.AS.score(node_feature, self.nodes)
        update_node_list = set()
        VAE_list = set()
        for node in anomaly_score:
            if anomaly_score[node] >= anomaly_cutoff:
                VAE_list.add(node)
        update_node_list = VAE_list
        for node in update_node_list:
            self.nodes[node]["score"] = max(
                anomaly_score[node], self.nodes[node]["score"]
            )
        if len(update_node_list) == 0:
            return -1
        return update_node_list

    def backward_subgraph(self, node, depth, sense):
        """按异常分数与度比选择原方法规定的后向邻居，并限制传播深度。"""
        subgraph = set()
        if depth == 0:
            return subgraph
        score = {}
        for i in self.G.predecessors(node):
            score[i] = (
                self.node_score(i),
                self.G.out_degree(i) / (self.G.in_degree(i) + 1),
            )
        new_score = sorted(
            score.items(), key=lambda d: (d[1][0], d[1][1]), reverse=True
        )[:10]
        node_list = [i[0] for i in new_score]
        for i in node_list:
            if i in sense:
                continue
            sense.add(i)
            subgraph.add(i)
            x = self.backward_subgraph(i, depth - 1, sense)
            subgraph |= x
        return subgraph

    def forward_subgraph(self, node, depth, sense):
        """按异常分数与度比选择前向邻居，并排除已经访问的节点。"""
        subgraph = set()
        if depth == 0:
            return subgraph
        score = {}
        for i in self.G.successors(node):
            score[i] = (
                self.node_score(i),
                self.G.out_degree(i) / (self.G.in_degree(i) + 1),
            )
        new_score = sorted(
            score.items(), key=lambda d: (d[1][0], d[1][1]), reverse=True
        )[:10]
        node_list = [i[0] for i in new_score]
        for i in node_list:
            if i in sense:
                continue
            sense.add(i)
            subgraph.add(i)
            x = self.forward_subgraph(i, depth - 1, sense)
            subgraph |= x
        return subgraph

    def propagation(self, update_node_list, f_depth=5, b_depth=5, alg="sum"):
        """在限定深度内关联异常进程，按弱连通分量累计节点分数。"""
        if alg == "sum":
            subgraph_node = set(update_node_list)
            for node in update_node_list:
                sense = {node}
                local_subgraph = self.backward_subgraph(node, b_depth, sense)
                subgraph_node |= local_subgraph
                sense = {node}
                local_subgraph = self.forward_subgraph(node, f_depth, sense)
                subgraph_node |= local_subgraph
            subgraph = self.G.subgraph(list(subgraph_node)).copy()
            connected_graph = []
            for n in nx.weakly_connected_components(subgraph):
                g = subgraph.subgraph(n).copy()
                g.graph["score"] = np.sum([self.node_score(i) for i in g.nodes()])
                connected_graph.append(g)
            return connected_graph

    def connected_indices(self, mmap, x, y):
        """遍历新旧缓存图的二部关联矩阵，找出需要一起合并的图。"""
        mmap[x][y] = 0
        row = mmap[x]
        col = mmap[:, y]
        result = []
        if np.all(row == 0) and np.all(col == 0):
            return result
        for i, v in enumerate(row):
            if v == 1:
                result.append(i + mmap.shape[0])
                result += self.connected_indices(mmap, x, i)
        for i, v in enumerate(col):
            if v == 1:
                result.append(i)
                result += self.connected_indices(mmap, i, y)
        return result

    def merge_graphs(self, graph_cache, graph_list):
        """合并共享节点的新旧子图，更新未命中缓存的年龄并执行相似节点归并。"""
        connection_map = np.zeros((len(graph_cache), len(graph_list)), dtype=int)
        for i, g1 in enumerate(graph_cache):
            g1 = g1.graph
            for k, g2 in enumerate(graph_list):
                node_l1 = set(g1.nodes())
                node_l2 = set(g2.nodes())
                common_node = node_l1 & node_l2
                if len(common_node) > 0:
                    connection_map[i][k] = 1
        merged_graph_list = []
        for x in range(connection_map.shape[0]):
            row = connection_map[x]
            if np.all(row == 0):
                merged_graph_list.append(graph_cache[x])
                graph_cache[x].timestamp += 1
        for y in range(connection_map.shape[1]):
            col = connection_map[:, y]
            if np.all(col == 0):
                cache_graph = CacheGraph(graph_list[y])
                merged_graph_list.append(cache_graph)
        Merged_graph = []
        while not np.all(connection_map == 0):
            start_x, start_y = (0, 0)
            find = False
            for i in range(connection_map.shape[0]):
                for j in range(connection_map.shape[1]):
                    if connection_map[i][j] == 1:
                        start_x = i
                        start_y = j
                        find = True
                        break
                if find:
                    break
            r = self.connected_indices(connection_map, start_x, start_y)
            r.append(start_x)
            r.append(start_y + connection_map.shape[0])
            Merged_graph.append(r)
        for l in Merged_graph:
            tmp_graph_list = []
            for idx in l:
                if idx >= connection_map.shape[0]:
                    tmp_graph_list.append(graph_list[idx - connection_map.shape[0]])
                else:
                    tmp_graph_list.append(graph_cache[idx].graph)
            G = nx.compose_all(tmp_graph_list)
            G = self.graph_taylor(G)
            G.graph["score"] = np.sum([self.nodes[node]["score"] for node in G.nodes])
            merged_graph_list.append(CacheGraph(G))
        return merged_graph_list

    def update_cache(self, graph_list, topK):
        """按原大小约束筛选子图，再按累计分数保留固定数量的缓存图。"""
        merged_graph_list = self.merge_graphs(self.graph_cache, graph_list)
        merged_graph_list = [
            g
            for g in merged_graph_list
            if g.score() > 0 and g.graph.number_of_nodes() > 10
        ]
        score = [x.score() for x in merged_graph_list]
        if len(score) == 0:
            return
        # 原 Grubbs 分支只打印标签诊断，不改变节点分数或缓存；本接口不执行该诊断。
        merged_graph_list.sort(key=lambda x: x.score(), reverse=True)
        self.graph_cache = merged_graph_list[:topK]
