"""OCR-APT 子图关联、分区与去重，按官方固定版本组织为实例。

来源：CoDS-GCS/OCR-APT d927daf6 detect_anomalous_subgraphs.py（Apache-2.0）。
原固定随机种子0替换为实验seed；不改变采样权重或Louvain算法。
"""

import time
import sqlite3
from types import SimpleNamespace
import networkx as nx
import pandas as pd



class SubgraphDetector:
    def __init__(
        self,
        graph_store,
        predictions,
        config,
        seed,
        time_range=None,
        observed_edges=None,
    ):
        self.seed = seed
        self.args = SimpleNamespace(**config)
        self.max_edges = config["max_edges"]
        self.correlated_anomalies_nodes = set()
        self.anomalies_nodes = predictions[predictions.prediction == 1].rename(
            columns={"score": "Anomaly_score", "probability": "Prediction_probability"}
        )
        self.anomalies_nodes_uuid = set(self.anomalies_nodes.node_uuid)
        self.subgraph_obj = nx.MultiDiGraph()
        if observed_edges is not None:
            # 原 SPARQL DISTINCT 合并同端点/操作/时间的重复记录。
            distinct = {}
            for edge in sorted(observed_edges, key=lambda e: e["edge_id"]):
                distinct.setdefault(
                    (
                        edge["src_uuid"],
                        edge["dst_uuid"],
                        edge["relation"],
                        edge["event_ns"],
                    ),
                    edge,
                )
            for edge in sorted(
                distinct.values(),
                key=lambda e: (
                    e["event_ns"],
                    e["src_uuid"],
                    e["dst_uuid"],
                    e["relation"],
                ),
            ):
                if (
                    edge["src_uuid"] in self.anomalies_nodes_uuid
                    or edge["dst_uuid"] in self.anomalies_nodes_uuid
                ):
                    self.subgraph_obj.add_edge(
                        edge["src_uuid"],
                        edge["dst_uuid"],
                        action=edge["relation"],
                        timestamp=edge["event_ns"],
                        event_id=edge["edge_id"],
                    )
        else:
            # 与官方一跳前向/后向 SPARQL UNION 等价：至少一端异常，两端均在评价图。
            with sqlite3.connect(graph_store) as db:
                db.execute("CREATE TEMP TABLE anomalies(uuid TEXT PRIMARY KEY)")
                db.executemany(
                    "INSERT INTO anomalies VALUES(?)",
                    [(u,) for u in sorted(self.anomalies_nodes_uuid)],
                )
                query = """SELECT e.src,e.dst,e.relation,e.ns,MIN(e.id) FROM edges e
                    JOIN nodes s ON s.uuid=e.src JOIN nodes d ON d.uuid=e.dst
                    WHERE (e.role & 4)!=0 AND (s.roles & 4)!=0 AND (d.roles & 4)!=0
                    AND (e.src IN (SELECT uuid FROM anomalies) OR e.dst IN (SELECT uuid FROM anomalies))
                    GROUP BY e.src,e.dst,e.relation,e.ns
                    ORDER BY e.ns,e.src,e.dst,e.relation"""
                parameters = ()
                if time_range is not None:
                    query = query.replace("GROUP BY", "AND e.ns>=? AND e.ns<? GROUP BY")
                    parameters = time_range
                for source, target, action, timestamp, event_id in db.execute(
                    query, parameters
                ):
                    self.subgraph_obj.add_edge(
                        source,
                        target,
                        action=action,
                        timestamp=timestamp,
                        event_id=event_id,
                    )
        self.subgraph_obj.add_nodes_from(sorted(self.anomalies_nodes_uuid))

    def detect(self):
        if self.anomalies_nodes.empty:
            return (
                [],
                pd.DataFrame(
                    columns=["ID", "subgraph_anomaly_score", "severity_level"]
                ),
                [],
            )
        isolated = set(nx.isolates(self.subgraph_obj))
        candidates = self.anomalies_nodes[
            ~self.anomalies_nodes.node_uuid.isin(isolated)
        ]
        pieces = []
        for kind in candidates.node_type.unique():
            if kind.split("_")[-1].lower() not in [
                "process",
                "flow",
                "net",
                "netflowobject",
                "file",
                "module",
            ]:
                continue
            pieces.append(
                candidates[candidates.node_type == kind].nlargest(
                    self.args.top_k, "Anomaly_score"
                )
            )
        if not pieces:
            return (
                [],
                pd.DataFrame(
                    columns=["ID", "subgraph_anomaly_score", "severity_level"]
                ),
                [],
            )
        seeds = pd.concat(pieces, ignore_index=True).drop_duplicates("node_uuid")
        seeds["node_type_order"] = seeds.node_type.map(self.node_type_order)
        seeds = seeds.sort_values(
            ["Prediction_probability", "node_type_order"], ascending=[False, True]
        )
        remaining = set(candidates.node_uuid)
        graphs = []
        for node in seeds.node_uuid:
            graphs.extend(
                g for g in self.expand_subgraph_in_memory(node) if g is not None
            )
            remaining -= self.correlated_anomalies_nodes
            if not remaining:
                break
        if self.args.remove_duplicated_subgraph:
            graphs = self.remove_identicatl_subgraphs(graphs)
        rows = []
        for i, g in enumerate(graphs):
            score = float(
                self.anomalies_nodes[
                    self.anomalies_nodes.node_uuid.isin(g.nodes)
                ].Prediction_probability.sum()
            )
            level = (
                "Negligible"
                if score <= 1
                else (
                    "Minor"
                    if score <= 10
                    else (
                        "Moderate"
                        if score <= 100
                        else "Significant" if score <= 1000 else "Critical"
                    )
                )
            )
            rows.append(
                {
                    "ID": i,
                    "nodes": len(g),
                    "edges": g.number_of_edges(),
                    "subgraph_anomaly_score": score,
                    "severity_level": level,
                }
            )
        stats = pd.DataFrame(
            rows,
            columns=[
                "ID",
                "nodes",
                "edges",
                "subgraph_anomaly_score",
                "severity_level",
            ],
        )
        order = ["Negligible", "Minor", "Moderate", "Significant", "Critical"]
        level = order.index(self.args.abnormality_level)
        selected = stats[stats.severity_level.isin(order[level:])].ID.tolist()
        while not selected and level > 0:
            level -= 1
            if level <= 0:
                break
            selected = stats[stats.severity_level.isin(order[level:])].ID.tolist()
        if not selected and not stats.empty:
            selected = stats.nlargest(
                self.args.top_k_anomalous_subgraphs, "subgraph_anomaly_score"
            ).ID.tolist()
        return graphs, stats, selected

    def sample_subgraph_per_edge_type_then_get_connected_subgraphs(self, subgraph):
        print(
            "Sampling a subgraph with {} nodes and {} edges (sample from different actions)".format(
                subgraph.number_of_nodes(), subgraph.number_of_edges()
            )
        )
        subgraph_df = nx.to_pandas_edgelist(subgraph, edge_key="ekey")
        edge_type_weights = {}
        for edge_type in subgraph_df["action"].unique().tolist():
            if len(subgraph_df[subgraph_df["action"] == edge_type]) > int(
                self.max_edges / len(subgraph_df["action"].unique())
            ):
                edge_type_weights[edge_type] = int(
                    len(subgraph_df[subgraph_df["action"] == edge_type])
                    / len(subgraph_df)
                    * self.max_edges
                )
            else:
                edge_type_weights[edge_type] = int(
                    len(subgraph_df[subgraph_df["action"] == edge_type])
                )
        sample_subgraph_df = pd.concat(
            [
                subgraph_df.loc[subgraph_df["action"] == edge_type].sample(
                    edge_type_weights[edge_type], random_state=self.seed
                )
                for edge_type in subgraph_df["action"].unique().tolist()
            ]
        )
        del edge_type_weights, subgraph_df
        sample_edges = [
            tuple(edge)
            for edge in sample_subgraph_df[["source", "target", "ekey"]].values
        ]
        sampled_subgraph = subgraph.edge_subgraph(sample_edges).copy()
        sampled_subgraph_lst = [
            sampled_subgraph.subgraph(nodes).copy()
            for nodes in nx.weakly_connected_components(sampled_subgraph)
            if len(nodes) > 1
        ]
        for this_sampled_subgraph in sampled_subgraph_lst:
            print(
                "sampled a subgraph with {} nodes and {} edges".format(
                    this_sampled_subgraph.number_of_nodes(),
                    this_sampled_subgraph.number_of_edges(),
                )
            )
        del sample_edges, sample_subgraph_df
        sampled_subgraph_nodes = {
            subgraph_nodes for subgraph_nodes in list(sampled_subgraph.nodes())
        }
        subgraph.remove_nodes_from(sampled_subgraph_nodes)
        print(
            "Remains unsampled a subgraph with {} nodes and {} edges (sample from different actions)".format(
                subgraph.number_of_nodes(), subgraph.number_of_edges()
            )
        )
        connected_subgraphs_lst = [
            subgraph.subgraph(nodes).copy()
            for nodes in nx.weakly_connected_components(subgraph)
            if len(nodes) > 1
        ]
        sampled_subgraph_lst.extend(
            [
                subgraph
                for subgraph in connected_subgraphs_lst
                if 0 < subgraph.number_of_edges() <= self.max_edges
            ]
        )
        return sampled_subgraph_lst

    def partition_subgraph(self, big_subgraph):
        start_time_partition = time.time()
        print(
            "partition a graph with {} nodes and {} edges".format(
                big_subgraph.number_of_nodes(), big_subgraph.number_of_edges()
            )
        )
        communities = nx.community.louvain_communities(
            big_subgraph, resolution=1, seed=self.seed
        )
        subgraphs_lst_tmp = [
            big_subgraph.subgraph(nodes).copy()
            for nodes in communities
            if len(nodes) >= self.args.min_nodes
        ]
        min_edges = 2
        subgraphs_lst_tmp = [
            subgraph
            for subgraph in subgraphs_lst_tmp
            if subgraph.number_of_edges() > min_edges
        ]
        if len(subgraphs_lst_tmp) == 0:
            print("Couldn't partition the big subgraph")
            subgraphs_lst_tmp = [big_subgraph]
        for subgraph in subgraphs_lst_tmp:
            print(
                "partitioned a subgraph with {} nodes and {} edges".format(
                    subgraph.number_of_nodes(), subgraph.number_of_edges()
                )
            )
        subgraphs_lst = []
        for subgraph in subgraphs_lst_tmp:
            if subgraph.number_of_edges() > self.max_edges:
                subgraphs_lst.extend(
                    self.sample_subgraph_per_edge_type_then_get_connected_subgraphs(
                        subgraph
                    )
                )
            else:
                subgraphs_lst.append(subgraph)
        print("Partition time: ", time.time() - start_time_partition, "seconds.")
        return subgraphs_lst

    def filter_correlated_nodes(
        self,
        neighbour_nodes,
        visited_direct_anomalies_nodes,
    ):
        neighbour_nodes = neighbour_nodes.intersection(set(self.anomalies_nodes_uuid))
        if self.args.correlate_anomalous_once:
            neighbour_nodes = neighbour_nodes - self.correlated_anomalies_nodes
        neighbour_nodes = neighbour_nodes - visited_direct_anomalies_nodes
        return neighbour_nodes

    def expand_subgraph_in_memory(self, node):
        traverse_time = time.time()
        connected_nodes = {
            neighbour_node
            for (neighbour_node, _) in self.subgraph_obj.in_edges(node)
            if neighbour_node != node
        }
        connected_nodes.update(
            {
                neighbour_node
                for (_, neighbour_node) in self.subgraph_obj.out_edges(node)
                if neighbour_node != node
            }
        )
        if len(connected_nodes) == 0:
            yield None
            return
        subgraph_nodes = {node}
        visited_direct_anomalies_nodes = {node}
        anomalies_connected_nodes = connected_nodes.intersection(
            set(self.anomalies_nodes_uuid)
        )
        if self.args.correlate_anomalous_once:
            anomalies_connected_nodes = (
                anomalies_connected_nodes - self.correlated_anomalies_nodes
            )
        subgraph_nodes.update(anomalies_connected_nodes)
        del anomalies_connected_nodes
        visited_direct_anomalies_nodes.update(subgraph_nodes)
        if self.args.number_of_hops >= 1:
            for conn_node in sorted(connected_nodes):
                neighbour_nodes = {
                    neighbour_node
                    for (neighbour_node, _) in self.subgraph_obj.in_edges(conn_node)
                }
                anomalies_nodes_1_hop = self.filter_correlated_nodes(
                    neighbour_nodes,
                    visited_direct_anomalies_nodes,
                )
                del neighbour_nodes
                neighbour_nodes = {
                    neighbour_node
                    for (_, neighbour_node) in self.subgraph_obj.out_edges(conn_node)
                }
                anomalies_nodes_1_hop.update(
                    self.filter_correlated_nodes(
                        neighbour_nodes,
                        visited_direct_anomalies_nodes,
                    )
                )
                if len(anomalies_nodes_1_hop) > 0:
                    subgraph_nodes.update(anomalies_nodes_1_hop)
                    subgraph_nodes.add(conn_node)
                    visited_direct_anomalies_nodes.update(subgraph_nodes)
                del anomalies_nodes_1_hop, neighbour_nodes
        if self.args.expand_2_hop == "upto":
            if len(subgraph_nodes) < self.args.min_nodes:
                print("expand to 2 hop")
                visited_direct_anomalies_nodes.update(subgraph_nodes)
                second_connected_nodes = set()
                for node in sorted(connected_nodes):
                    second_connected_nodes.update(
                        {
                            neighbour_node
                            for (neighbour_node, _) in self.subgraph_obj.in_edges(node)
                            if neighbour_node != node
                        }
                    )
                    second_connected_nodes.update(
                        {
                            neighbour_node
                            for (_, neighbour_node) in self.subgraph_obj.out_edges(node)
                            if neighbour_node != node
                        }
                    )
                    second_connected_nodes = second_connected_nodes - connected_nodes
                for conn_node in sorted(second_connected_nodes):
                    neighbour_nodes = {
                        neighbour_node
                        for (neighbour_node, _) in self.subgraph_obj.in_edges(conn_node)
                    }
                    anomalies_nodes_2_hop = self.filter_correlated_nodes(
                        neighbour_nodes,
                        visited_direct_anomalies_nodes,
                    )
                    del neighbour_nodes
                    neighbour_nodes = {
                        neighbour_node
                        for (_, neighbour_node) in self.subgraph_obj.out_edges(
                            conn_node
                        )
                    }
                    anomalies_nodes_2_hop.update(
                        self.filter_correlated_nodes(
                            neighbour_nodes,
                            visited_direct_anomalies_nodes,
                        )
                    )
                    anomalies_nodes_2_hop = anomalies_nodes_2_hop - connected_nodes
                    if len(anomalies_nodes_2_hop) > 0:
                        subgraph_nodes.update(anomalies_nodes_2_hop)
                        subgraph_nodes.add(conn_node)
                        visited_direct_anomalies_nodes.update(subgraph_nodes)
                    del anomalies_nodes_2_hop, neighbour_nodes
        elif self.args.expand_2_hop == "always":
            visited_direct_anomalies_nodes.update(subgraph_nodes)
            second_connected_nodes = set()
            for node in connected_nodes:
                second_connected_nodes.update(
                    {
                        neighbour_node
                        for (neighbour_node, _) in self.subgraph_obj.in_edges(node)
                        if neighbour_node != node
                    }
                )
                second_connected_nodes.update(
                    {
                        neighbour_node
                        for (_, neighbour_node) in self.subgraph_obj.out_edges(node)
                        if neighbour_node != node
                    }
                )
                second_connected_nodes = second_connected_nodes - connected_nodes
            for conn_node in sorted(second_connected_nodes):
                neighbour_nodes = {
                    neighbour_node
                    for (neighbour_node, _) in self.subgraph_obj.in_edges(conn_node)
                }
                anomalies_nodes_2_hop = self.filter_correlated_nodes(
                    neighbour_nodes,
                    visited_direct_anomalies_nodes,
                )
                del neighbour_nodes
                neighbour_nodes = {
                    neighbour_node
                    for (_, neighbour_node) in self.subgraph_obj.out_edges(conn_node)
                }
                anomalies_nodes_2_hop.update(
                    self.filter_correlated_nodes(
                        neighbour_nodes,
                        visited_direct_anomalies_nodes,
                    )
                )
                anomalies_nodes_2_hop = anomalies_nodes_2_hop - connected_nodes
                if len(anomalies_nodes_2_hop) > 0:
                    subgraph_nodes.update(anomalies_nodes_2_hop)
                    subgraph_nodes.add(conn_node)
                    visited_direct_anomalies_nodes.update(subgraph_nodes)
                del anomalies_nodes_2_hop, neighbour_nodes
        del connected_nodes, visited_direct_anomalies_nodes
        if len(subgraph_nodes) >= self.args.min_nodes:
            subgraph = self.subgraph_obj.subgraph(subgraph_nodes).copy()
            del subgraph_nodes
            if subgraph.number_of_edges() > self.max_edges and self.max_edges != 0:
                subgraphs_lst = self.partition_subgraph(subgraph)
            else:
                subgraphs_lst = [subgraph]
            for subgraph in subgraphs_lst:
                print(
                    "Constructed a subgraph with {} nodes and {} edges".format(
                        subgraph.number_of_nodes(), subgraph.number_of_edges()
                    )
                )
                self.correlated_anomalies_nodes.update(list(subgraph.nodes()))
                yield subgraph
        else:
            print("subgraph is less than ", str(self.args.min_nodes), "nodes")
            del subgraph_nodes
            yield None
        print("The traverse time is: ", time.time() - traverse_time, "seconds.")
        return

    def check_identical(self, subgraph1, subgraph2):
        subgraph1_df = nx.to_pandas_edgelist(subgraph1, edge_key="ekey")
        subgraph2_df = nx.to_pandas_edgelist(subgraph2, edge_key="ekey")
        df_equal = subgraph1_df.equals(subgraph2_df)
        del subgraph1_df, subgraph2_df
        return df_equal

    def remove_identicatl_subgraphs(self, subgraphs_lst):
        remove_subgraphs = set()
        for i1, subgraph1 in enumerate(subgraphs_lst):
            for i2, subgraph2 in enumerate(subgraphs_lst):
                if i1 != i2 and i2 not in remove_subgraphs:
                    if (subgraph1.number_of_nodes() == subgraph2.number_of_nodes()) & (
                        subgraph1.number_of_edges() == subgraph2.number_of_edges()
                    ):
                        if self.check_identical(subgraph1, subgraph2):
                            print("subgraphs {} and {} are identical".format(i1, i2))
                            print("Remove subgraph", i1)
                            remove_subgraphs.add(i1)
                            break
        filtered_subgraphs_lst = [
            subgraph
            for (i, subgraph) in enumerate(subgraphs_lst)
            if i not in remove_subgraphs
        ]
        print("Number of removed duplicated subgraphs is", len(remove_subgraphs))
        del subgraphs_lst
        return filtered_subgraphs_lst

    def node_type_order(self, node_type):
        if node_type.lower() in ["flow", "net", "netflowobject"]:
            type_order = 1
        elif node_type.lower().split("_")[-1] == "process":
            type_order = 2
        elif node_type.lower().split("_")[0] == "file":
            type_order = 3
        else:
            type_order = 4
        return type_order


def score_window_subgraphs(
    scored, metadata, edges, config, seed, thresholds, references
):
    """离线准备和在线窗口共用真实子图构造与原始概率转换。"""
    type_names = {
        "subject": "SUBJECT_PROCESS",
        "file": "FILE_OBJECT_FILE",
        "netflow": "NetFlowObject",
    }
    predictions = []
    for row in scored:
        kind = row["node_type"]
        reference = references[kind]
        span = reference[-1] - reference[0]
        probability = (
            min(1.0, max(0.0, (row["score"] - reference[0]) / span))
            if span
            else float(row["score"] > reference[0])
        )
        predictions.append(
            {
                "node_uuid": row["node_uuids"][0],
                "node_type": type_names[kind],
                "score": row["score"],
                "prediction": int(row["score"] > thresholds[kind]),
                "probability": probability,
            }
        )
    detector = SubgraphDetector(
        None, pd.DataFrame(predictions), config, seed, observed_edges=edges
    )
    groups, statistics, selected = detector.detect()
    rows = []
    for number, graph in enumerate(groups):
        values = statistics.iloc[number]
        rows.append(
            {
                "node_uuids": sorted(graph.nodes),
                "edge_ids": sorted(
                    {attrs["event_id"] for _, _, attrs in graph.edges(data=True)}
                ),
                "required_edge_ids": metadata["input_edge_ids"],
                "event_ns": metadata["event_time_max"],
                "score_event_time": metadata["event_time_max"],
                "event_time_min": metadata["event_time_min"],
                "event_time_max": metadata["event_time_max"],
                "available_ns": metadata["available_ns"],
                "score": float(values.subgraph_anomaly_score),
                "percentile": None,
                "threshold": None,
                "observation": f"Native OCR-APT subgraph; severity {values.severity_level}; selected={number in selected}. No group-score ECDF or scalar cutoff is defined.",
                "severity": values.severity_level,
                "is_anomalous": number in selected,
            }
        )
    return rows
