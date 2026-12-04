"""复用已处理图、独立标签和检测器产物，生成实验与论文离线可视化。"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime
import json
from pathlib import Path
import textwrap
from zoneinfo import ZoneInfo

import numpy as np
import networkx as nx
from matplotlib import pyplot as plt
from matplotlib.collections import EllipseCollection, LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from apt_detection_agent.detectors.artifacts import iter_visible_rows
from apt_detection_agent.environment.windows import SourceCalendar
from apt_detection_agent.evaluation.labels import load_ground_truth
from apt_detection_agent.preprocessing.dataset import DatasetAdapter, ParquetConnection, dataset_dir
from apt_detection_agent.preprocessing.events import NODE_TYPES, source_relations
from apt_detection_agent.utils.configuration import SEED, WINDOW_NS, experiment_root, project_paths

plt.switch_backend("Agg")
COLORS = {"benign": "#729B88", "malicious": "#BF7978", "halo": "#EBD688", "ink": "#34434D"}
FIGURE_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": COLORS["ink"],
    "axes.titleweight": "normal", "pdf.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "#FFFFFF",
}
TSNE_MARKERS = {"benign": 8.0, "malicious": 72.0, "halo": 120.0}
NODE_MARKERS = {"benign": 3.0, "malicious": 96.0}
NODE_LAYOUT = {"padding": 0.03, "band_gap": 0.025, "minimum_weight_fraction": 0.06}
GRAPH_STYLE = {"edge_color": "#899AA5", "edge_alpha": 0.45, "edge_width": 0.55, "arrow_width": 0.0012}
GRAPH_MARKERS = {**NODE_MARKERS, "benign": 8.0}
TIMELINE_STYLE = {"column_width": 4.6, "row_height": 0.55, "minimum_height": 5.5, "node_size": 56, "malicious_size": 115}


def main(argv=None):
    """选择真实溯源图、窗口节点存在图或 t-SNE，复用图与保存的异常结果。"""
    parser = argparse.ArgumentParser(description="Offline figures from saved experiment outputs")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--datasets_name", required=True)
    common.add_argument("--prepare_path", required=True)
    common.add_argument("--detector-name", choices=("nodlink",), default="nodlink")
    common.add_argument("--start-window", type=int, default=8, help="1-based detector publication window; default: 8")
    common.add_argument("--window-count", type=int)
    commands = parser.add_subparsers(dest="figure", required=True)
    commands.add_parser("window-nodes", parents=[common], help="One point per active UUID in each window; display-only layout")
    graph = commands.add_parser("window-graph", parents=[common], help="Draw actual directed provenance connections and colour nodes")
    graph.add_argument("--layout-iterations", type=int, default=50)
    graph.add_argument("--node-labels", action="store_true", help="Show node indices and types; full UUIDs are in the node CSV")
    graph.add_argument("--edge-labels", action="store_true", help="Show relation types and event counts on connections")
    timeline = commands.add_parser("attack-timeline", parents=[common], help="Show one labelled attack across dashed window sections")
    timeline.add_argument("--attack", required=True, help="Exact campaign_id from labels-manifest.json")
    timeline.add_argument("--include-neighbors", action="store_true", help="Also show observed one-hop neighbors of labelled attack nodes")
    tsne = commands.add_parser("window-tsne", parents=[common], help="Plot each window's graph features with t-SNE")
    tsne.add_argument("--perplexity", type=float, default=30.0)
    tsne.add_argument("--max-iter", type=int, default=1000)
    tsne.add_argument("--redraw-only", action="store_true", help="Redraw saved coordinates without recomputing features or t-SNE")
    args = parser.parse_args(argv)
    if args.window_count is None:
        args.window_count = 1 if args.figure == "window-graph" else 5
    if args.start_window < 1 or args.window_count < 1:
        parser.error("--start-window and --window-count must be positive")
    render = {"window-nodes": plot_window_nodes, "window-graph": plot_window_graph,
              "attack-timeline": plot_attack_timeline, "window-tsne": plot_window_tsne}
    selected = redraw_window_tsne if args.figure == "window-tsne" and args.redraw_only else render[args.figure]
    print(selected(args), flush=True)


def plot_window_nodes(args):
    """每窗每个活动 UUID 画一次，仅用颜色和光晕展示标签与异常预测。"""
    experiment, bounds, truth, anomalous = load_plot_inputs(args)
    nodes = read_window_nodes(args.datasets_name, bounds)
    output = figure_directory(experiment, args)
    counts = []
    for number, start, end in bounds:
        uuids = nodes[number]
        coordinates, malicious, flagged = layout_window_nodes(uuids, truth, anomalous[number], number)
        counts.append({"window": number, "start_ns": start, "end_ns": end,
                       **node_status_counts(uuids, malicious, flagged, anomalous[number])})
        draw_window_nodes(coordinates, malicious, flagged, number, start, end, args.datasets_name, args.detector_name, output)
        with (output / f"win-{number:06d}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["node_uuid", "display_x", "display_y", "malicious", "anomalous"])
            writer.writerows(
                (uuid, float(position[0]), float(position[1]), bool(label), bool(selected))
                for uuid, position, label, selected in zip(uuids, coordinates, malicious, flagged)
            )
        print(f"win-{number:06d}: nodes={len(uuids)}, malicious={int(malicious.sum())}, anomalous={int(flagged.sum())}", flush=True)
    with (output / "counts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "window", "start_ns", "end_ns", "nodes", "benign", "malicious", "anomalous",
            "anomalous_benign", "anomalous_malicious", "predicted_outside_window",
        ])
        writer.writeheader()
        writer.writerows(counts)
    return output


def plot_window_graph(args):
    """完整读取窗口事件，按真实拓扑布局，并保存全量事件和节点状态。"""
    experiment, bounds, truth, anomalous = load_plot_inputs(args)
    output = figure_directory(experiment, args)
    counts = []
    with graph_input(args.datasets_name, bounds) as (connection, prefix, params):
        connection._db.execute("CREATE TABLE plot_events AS " + prefix + " SELECT * FROM selected", params)
        graphs = read_provenance_graphs(connection, bounds)
        for number, start, end in bounds:
            graph = graphs[number]
            uuids = sorted(graph)
            print(f"win-{number:06d}: laying out {len(uuids)} nodes, {graph.number_of_edges()} typed relations", flush=True)
            positions = nx.spring_layout(nx.Graph(graph), iterations=args.layout_iterations, weight=None, seed=SEED + number)
            coordinates = np.asarray([positions[uuid] for uuid in uuids], dtype=np.float64).reshape(-1, 2)
            malicious = np.asarray([uuid in truth for uuid in uuids], dtype=bool)
            flagged = np.asarray([uuid in anomalous[number] for uuid in uuids], dtype=bool)
            counts.append({
                "window": number, "start_ns": start, "end_ns": end,
                **node_status_counts(uuids, malicious, flagged, anomalous[number]),
                "events": int(graph.size(weight="event_count")), "typed_relations": graph.number_of_edges(),
                "drawn_connections": nx.DiGraph(graph).number_of_edges(),
            })
            draw_provenance_graph(graph, uuids, coordinates, malicious, flagged, counts[-1], args, output)
            with (output / f"win-{number:06d}-nodes.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["node_index", "node_uuid", "node_type", "graph_x", "graph_y", "malicious", "anomalous"])
                writer.writerows(
                    (index, uuid, graph.nodes[uuid]["kind"], float(position[0]), float(position[1]), bool(label), bool(selected))
                    for index, (uuid, position, label, selected) in enumerate(zip(uuids, coordinates, malicious, flagged), 1)
                )
            with (output / f"win-{number:06d}-relations.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["src_uuid", "dst_uuid", "relation", "event_count"])
                writer.writerows((src, dst, relation, data["event_count"]) for src, dst, relation, data in graph.edges(keys=True, data=True))
            with (output / f"win-{number:06d}-events.csv").open("w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["event_uuid", "source_row_key", "event_ns", "src_uuid", "dst_uuid", "relation"])
                with connection.execute(
                    "SELECT event_uuid, source_row_key, event_ns, 'node:' || src, 'node:' || dst, operation "
                    "FROM plot_events WHERE number=? ORDER BY event_ns,event_uuid,source_row_key", [number]
                ) as cursor:
                    writer.writerows(cursor)
    with (output / "counts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    return output


def plot_window_tsne(args):
    """逐窗降维全部活动节点的图特征，仅在绘图时使用标签与异常成员。"""
    experiment, bounds, truth, anomalous = load_plot_inputs(args)
    features = read_graph_features(args.datasets_name, bounds)
    output = figure_directory(experiment, args)
    for number, start, end in bounds:
        uuids, rows = features[number]
        matrix = np.asarray(rows, dtype=np.float64)
        numeric = StandardScaler().fit_transform(np.log1p(matrix[:, len(NODE_TYPES):]))
        transformed = np.column_stack((matrix[:, :len(NODE_TYPES)], numeric))
        print(f"win-{number:06d}: fitting t-SNE for {len(uuids)} nodes", flush=True)
        coordinates = TSNE(
            n_components=2, perplexity=args.perplexity, max_iter=args.max_iter,
            init="pca", learning_rate="auto", random_state=SEED,
        ).fit_transform(transformed)
        malicious = np.asarray([uuid in truth for uuid in uuids], dtype=bool)
        flagged = np.asarray([uuid in anomalous[number] for uuid in uuids], dtype=bool)
        draw_tsne(coordinates, malicious, flagged, number, start, end, args.datasets_name, args.detector_name, output)
        with (output / f"win-{number:06d}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["node_uuid", "tsne_x", "tsne_y", "malicious", "anomalous"])
            writer.writerows(
                (uuid, float(position[0]), float(position[1]), bool(label), bool(selected))
                for uuid, position, label, selected in zip(uuids, coordinates, malicious, flagged)
            )
    return output


def redraw_window_tsne(args):
    """直接复用保存的坐标和成员关系重画 PDF，不重新读取图或拟合降维。"""
    experiment, bounds = load_plot_windows(args)
    output = figure_directory(experiment, args)
    for number, start, end in bounds:
        with (output / f"win-{number:06d}.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        coordinates = np.asarray([(float(row["tsne_x"]), float(row["tsne_y"])) for row in rows])
        malicious = np.asarray([row["malicious"] == "True" for row in rows], dtype=bool)
        flagged = np.asarray([row["anomalous"] == "True" for row in rows], dtype=bool)
        draw_tsne(coordinates, malicious, flagged, number, start, end, args.datasets_name, args.detector_name, output)
        print(f"win-{number:06d}: redrawn {len(rows)} saved nodes", flush=True)
    return output


def load_plot_windows(args):
    """在绘图启动时一次读取所选发布窗口及其时间边界。"""
    experiment = experiment_root(args.datasets_name, args.prepare_path)
    telemetry = json.loads((experiment / "results" / args.detector_name / "windows.json").read_text())
    stop = args.start_window - 1 + args.window_count
    if stop > len(telemetry):
        raise ValueError(f"requested window {stop}; only {len(telemetry)} saved windows are available")
    selected = telemetry[args.start_window - 1:stop]
    ends = [item["window_end_ns"] for item in selected]
    if ends[-1] - ends[0] != (args.window_count - 1) * WINDOW_NS:
        raise ValueError("selection crosses a source-date gap; choose temporally consecutive windows")
    bounds = [(number, end - WINDOW_NS, end) for number, end in enumerate(ends, args.start_window)]
    return experiment, bounds


def load_plot_inputs(args):
    """一次读取发布窗口、评价标签及异常成员，不重新推理或改变检测器状态。"""
    experiment, bounds = load_plot_windows(args)
    prediction = experiment / "predictions" / args.detector_name
    attacks, _ = load_ground_truth(project_paths()["data"]["metadata"], args.datasets_name)
    truth = set().union(*attacks.values())
    artifact = json.loads((prediction / "scores.json").read_text())
    artifact["score_root"] = str(prediction / "windows")
    selected_ids = {f"{number:06d}" for number, _, _ in bounds}
    artifact["shards"] = [shard for shard in artifact["shards"] if Path(shard["path"]).parts[0] in selected_ids]
    anomalous = {number: set() for number, _, _ in bounds}
    for shard in artifact["shards"]:
        number = int(Path(shard["path"]).parts[0])
        for row in iter_visible_rows({**artifact, "shards": [shard]}, 2**63 - 1):
            if row["is_anomalous"]:
                anomalous[number].update(row["node_uuids"])
    return experiment, bounds, truth, anomalous


def figure_directory(experiment, args):
    """从统一实验输出根派生图种类与窗口组目录。"""
    output = experiment.parent / "pics" / args.prepare_path / args.detector_name / args.figure / f"{args.start_window:06d}-{args.window_count:03d}"
    output.mkdir(parents=True, exist_ok=True)
    return output


def read_window_nodes(dataset, bounds):
    """批量提取窗口内实际事件的端点 UUID，按窗口去重而不跨窗口合并。"""
    result = {number: [] for number, _, _ in bounds}
    with graph_input(dataset, bounds) as (connection, prefix, params):
        sql = prefix + """
            SELECT number, src AS uuid FROM selected
            UNION SELECT number, dst AS uuid FROM selected
            ORDER BY number, uuid
        """
        with connection.execute(sql, params) as cursor:
            for number, uuid in cursor:
                result[number].append("node:" + uuid)
    return result


def read_graph_features(dataset, bounds):
    """批量计算节点类型、分关系入出事件数及入出邻居数，不使用标签或评分。"""
    relations = source_relations(dataset)
    counts = [
        f"count(*) FILTER (WHERE direction={direction} AND operation='{relation}')"
        for direction in (0, 1) for relation in relations
    ]
    types = [f"CAST(any_value(kind)='{kind}' AS INTEGER)" for kind in NODE_TYPES]
    neighbors = [f"count(DISTINCT peer) FILTER (WHERE direction={direction})" for direction in (0, 1)]
    result = {number: ([], []) for number, _, _ in bounds}
    with graph_input(dataset, bounds) as (connection, prefix, params):
        sql = prefix + f""", endpoints AS (
            SELECT number, src AS uuid, src_kind AS kind, dst AS peer, operation, 0 AS direction FROM selected
            UNION ALL SELECT number, dst AS uuid, dst_kind AS kind, src AS peer, operation, 1 AS direction FROM selected
        )
        SELECT number, uuid, {', '.join(types + counts + neighbors)}
        FROM endpoints GROUP BY number, uuid ORDER BY number, uuid
        """
        with connection.execute(sql, params) as cursor:
            for number, uuid, *vector in cursor:
                result[number][0].append("node:" + uuid)
                result[number][1].append(vector)
    return result


def read_provenance_graphs(connection, bounds):
    """按有向端点和关系聚合事件次数，保留节点类型、不同关系和自环。"""
    result = {number: nx.MultiDiGraph() for number, _, _ in bounds}
    sql = """
        SELECT number,src,dst,operation,count(*),any_value(src_kind),any_value(dst_kind)
        FROM plot_events GROUP BY number,src,dst,operation ORDER BY number,src,dst,operation
    """
    with connection.execute(sql) as cursor:
        for number, src, dst, relation, count, src_kind, dst_kind in cursor:
            src, dst = "node:" + src, "node:" + dst
            graph = result[number]
            graph.add_node(src, kind=src_kind)
            graph.add_node(dst, kind=dst_kind)
            graph.add_edge(src, dst, key=relation, event_count=count)
    return result


@contextmanager
def graph_input(dataset, bounds):
    """共用回放筛选和原始索引映射，在内存连接内准备所选窗口的图查询。"""
    calendar = SourceCalendar.for_partition(dataset)
    days = " OR ".join(DatasetAdapter.SOURCE_DAY_SQL for _ in calendar.intervals)
    placeholders = ",".join("(?,?,?)" for _ in bounds)
    sql = f"""
        WITH selected_windows(number, start_ns, end_ns) AS (VALUES {placeholders}), selected AS (
            SELECT w.number, e.operation, e.event_uuid, e._id AS source_row_key, e.timestamp_rec AS event_ns,
                   s.node_uuid AS src, d.node_uuid AS dst, s.kind AS src_kind, d.kind AS dst_kind
            FROM event_table e
            JOIN selected_windows w ON e.timestamp_rec >= w.start_ns AND e.timestamp_rec < w.end_ns
            JOIN plot_nodes s ON s.index_id = e.src_index_id
            JOIN plot_nodes d ON d.index_id = e.dst_index_id
            WHERE list_contains(?, e.operation) AND ({days})
        )
    """
    params = [value for bound in bounds for value in bound]
    params += [list(source_relations(dataset)), *[value for interval in calendar.intervals for value in interval]]
    with ParquetConnection(dataset_dir(dataset)) as connection:
        connection._db.execute(
            f"CREATE TABLE plot_nodes AS SELECT index_id::VARCHAR AS index_id, node_uuid, kind FROM ({DatasetAdapter.NODE_SQL})"
        )
        yield connection, sql, params


def node_status_counts(uuids, malicious, flagged, anomalous):
    """按当前节点总体统计真实标签与异常成员，保留范围外预测数量。"""
    return {
        "nodes": len(uuids), "benign": int((~malicious).sum()), "malicious": int(malicious.sum()),
        "anomalous": int(flagged.sum()), "anomalous_benign": int((flagged & ~malicious).sum()),
        "anomalous_malicious": int((flagged & malicious).sum()),
        "predicted_outside_window": len(anomalous - set(uuids)),
    }


def layout_window_nodes(uuids, truth, anomalous, number):
    """按标签和异常状态分带生成固定排版坐标，不表达时间、相似度或数量比例。"""
    malicious = np.asarray([uuid in truth for uuid in uuids], dtype=bool)
    flagged = np.asarray([uuid in anomalous for uuid in uuids], dtype=bool)
    groups = np.where(malicious, 3 - flagged.astype(int), flagged.astype(int))
    weights = np.sqrt(np.bincount(groups, minlength=4))
    weights = np.where(weights > 0, np.maximum(weights, weights.sum() * NODE_LAYOUT["minimum_weight_fraction"]), 0)
    padding, gap = NODE_LAYOUT["padding"], NODE_LAYOUT["band_gap"]
    heights = weights * (1 - 2 * padding - 3 * gap) / max(float(weights.sum()), 1.0)
    coordinates = np.empty((len(uuids), 2), dtype=np.float64)
    rng = np.random.default_rng(SEED + number)
    bottom = padding
    for group, height in enumerate(heights):
        members = np.flatnonzero(groups == group)
        coordinates[members, 0] = rng.uniform(padding, 1 - padding, size=len(members))
        coordinates[members, 1] = rng.uniform(bottom, bottom + height, size=len(members))
        bottom += height + gap
    return coordinates, malicious, flagged


def draw_window_nodes(coordinates, malicious, flagged, number, start_ns, end_ns, dataset, detector, output):
    """每个节点画一个点，以真实标签和异常光晕展示窗口成员并明确排版含义。"""
    with plt.rc_context(FIGURE_STYLE):
        fig, ax = plt.subplots(figsize=(10.5, 6.5))
        fig.subplots_adjust(left=0.015, right=0.985, top=0.94, bottom=0.13)
        start = datetime.fromtimestamp(start_ns / 1e9, ZoneInfo("US/Eastern"))
        end = datetime.fromtimestamp(end_ns / 1e9, ZoneInfo("US/Eastern"))
        ax.set_title(f"{dataset.upper()}  |  Window {number:03d}  |  {start:%H:%M} - {end:%H:%M %Z}", loc="left", fontsize=12, pad=6)
        draw_node_marks(ax, coordinates, malicious, flagged, NODE_MARKERS)
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.set_axis_off()
        fig.legend(handles=node_legend(malicious, flagged, detector), loc="lower center", bbox_to_anchor=(0.5, 0.06), ncol=3, frameon=False, fontsize=9)
        fig.text(0.025, 0.035, "One point per node in this window. Positions and band areas are display-only: not time, similarity or counts.", fontsize=8.5, color="#70808B")
        fig.text(0.025, 0.013, "Colour bands are assigned by label and anomaly status; they are not clusters discovered by the detector.", fontsize=8.5, color="#70808B")
        fig.savefig(output / f"win-{number:06d}.pdf", dpi=300, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)


def draw_provenance_graph(graph, uuids, coordinates, malicious, flagged, counts, args, output):
    """画出全部真实有向连接和自环，节点颜色不参与布局或边异常判定。"""
    with plt.rc_context(FIGURE_STYLE):
        fig, ax = plt.subplots(figsize=(9, 9.7))
        fig.subplots_adjust(left=0.015, right=0.985, top=1 - 0.35 / 9.7, bottom=0.65 / 9.7)
        start = datetime.fromtimestamp(counts["start_ns"] / 1e9, ZoneInfo("US/Eastern"))
        end = datetime.fromtimestamp(counts["end_ns"] / 1e9, ZoneInfo("US/Eastern"))
        ax.set_title(f"{args.datasets_name.upper()}  |  Window {counts['window']:03d}  |  {start:%H:%M} - {end:%H:%M %Z}", loc="left", fontsize=12, pad=6)
        indices = {uuid: index for index, uuid in enumerate(uuids)}
        connections = nx.DiGraph(graph)
        pairs = np.asarray([(indices[src], indices[dst]) for src, dst in connections.edges()], dtype=int).reshape(-1, 2)
        segments = coordinates[pairs]
        ax.add_collection(LineCollection(segments, colors=GRAPH_STYLE["edge_color"],
                                        linewidths=GRAPH_STYLE["edge_width"], alpha=GRAPH_STYLE["edge_alpha"], rasterized=True, zorder=0))
        ordinary = pairs[:, 0] != pairs[:, 1]
        vectors = segments[:, 1] - segments[:, 0]
        if ordinary.any():
            bases = segments[ordinary, 0] + vectors[ordinary] * 0.65
            arrows = vectors[ordinary] * 0.14
            ax.quiver(bases[:, 0], bases[:, 1], arrows[:, 0], arrows[:, 1], angles="xy", scale_units="xy", scale=1,
                      width=GRAPH_STYLE["arrow_width"], color=GRAPH_STYLE["edge_color"], alpha=GRAPH_STYLE["edge_alpha"], rasterized=True, zorder=0)
        loops = pairs[~ordinary, 0]
        if len(loops):
            ax.add_collection(EllipseCollection(np.full(len(loops), 0.06), np.full(len(loops), 0.09), np.zeros(len(loops)),
                                               units="xy", offsets=coordinates[loops] + [0, 0.045], offset_transform=ax.transData,
                                               facecolors="none", edgecolors=GRAPH_STYLE["edge_color"], linewidths=0.6,
                                               alpha=GRAPH_STYLE["edge_alpha"], rasterized=True, zorder=0))
        draw_node_marks(ax, coordinates, malicious, flagged, GRAPH_MARKERS)
        positions = dict(zip(uuids, coordinates))
        if args.node_labels:
            labels = {uuid: f"n{index}:{graph.nodes[uuid]['kind']}" for index, uuid in enumerate(uuids, 1)}
            nx.draw_networkx_labels(graph, positions, labels=labels, ax=ax, font_size=5, font_family="DejaVu Sans", font_color=COLORS["ink"])
        if args.edge_labels:
            labels = {
                (src, dst): " / ".join(f"{relation}:{data['event_count']}" for relation, data in graph[src][dst].items())
                for src, dst in connections.edges()
            }
            nx.draw_networkx_edge_labels(connections, positions, edge_labels=labels, ax=ax, font_size=5,
                                         font_family="DejaVu Sans", font_color=COLORS["ink"], label_pos=0.65, rotate=False)
        ax.margins(0.06)
        ax.autoscale_view()
        ax.set_aspect("auto")
        ax.set_axis_off()
        fig.legend(handles=node_legend(malicious, flagged, args.detector_name), loc="lower center",
                   bbox_to_anchor=(0.5, 0.037), ncol=3, frameon=False, fontsize=9)
        fig.text(0.025, 0.022, f"{counts['events']:,} events | {counts['typed_relations']:,} typed relations | {counts['drawn_connections']:,} connection glyphs. Full events are in CSV.", fontsize=8, color="#70808B")
        fig.text(0.025, 0.006, "Gray arrows show observed connectivity; circles show self-loops. Colours and halos classify nodes, not individual events.", fontsize=8, color="#70808B")
        fig.savefig(output / f"win-{counts['window']:06d}.pdf", dpi=300, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)


def draw_node_marks(ax, coordinates, malicious, flagged, sizes):
    """共用节点标记：普通绿点、较大红三角及仅覆盖异常节点的淡黄光晕。"""
    halo_size = np.where(malicious[flagged], sizes["malicious"] * 2.5, sizes["benign"] * 7)
    ax.scatter(coordinates[flagged, 0], coordinates[flagged, 1], s=halo_size, c=COLORS["halo"],
               alpha=0.22, edgecolors="none", rasterized=True, zorder=1)
    ax.scatter(coordinates[~malicious, 0], coordinates[~malicious, 1], s=sizes["benign"],
               c=COLORS["benign"], alpha=0.7, linewidths=0, rasterized=True, zorder=2)
    ax.scatter(coordinates[malicious, 0], coordinates[malicious, 1], s=sizes["malicious"], marker="^",
               c=COLORS["malicious"], edgecolors="white", linewidths=0.55, rasterized=True, zorder=3)


def node_legend(malicious, flagged, detector):
    """共用真实节点计数图例，区分真实标签和节点级异常预测。"""
    return [
        Line2D([], [], marker="o", linestyle="none", color=COLORS["benign"], markersize=5,
               label=f"Benign ({int((~malicious).sum()):,})"),
        Line2D([], [], marker="^", linestyle="none", color=COLORS["malicious"], markersize=9,
               label=f"Malicious ({int(malicious.sum()):,})"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=COLORS["halo"], markeredgecolor="none",
               alpha=0.5, markersize=11, label=f"{detector.upper()} anomalous nodes ({int(flagged.sum()):,})"),
    ]


def draw_tsne(coordinates, malicious, flagged, number, start_ns, end_ns, dataset, detector, output):
    """紧凑展示真实降维坐标，以较大红三角和逐点黄色光晕区分标签与异常。"""
    with plt.rc_context(FIGURE_STYLE):
        extent = np.ptp(coordinates, axis=0)
        height = 8.73 * extent[1] / extent[0] + 0.68
        fig, ax = plt.subplots(figsize=(9, height))
        fig.subplots_adjust(left=0.015, right=0.985, top=1 - 0.34 / height, bottom=0.34 / height)
        start = datetime.fromtimestamp(start_ns / 1e9, ZoneInfo("US/Eastern"))
        end = datetime.fromtimestamp(end_ns / 1e9, ZoneInfo("US/Eastern"))
        ax.set_title(f"{dataset.upper()}  |  Window {number:03d}  |  {start:%H:%M} - {end:%H:%M %Z}", loc="left", fontsize=12, pad=6)
        for scale, alpha in ((1, 0.18), (0.6, 0.20)):
            ax.scatter(
                coordinates[flagged, 0], coordinates[flagged, 1], s=TSNE_MARKERS["halo"] * scale,
                c=COLORS["halo"], alpha=alpha, edgecolors="none", rasterized=True, zorder=0,
            )
        ax.scatter(
            coordinates[~malicious, 0], coordinates[~malicious, 1], s=TSNE_MARKERS["benign"], marker="o",
            c=COLORS["benign"], alpha=0.65, linewidths=0, rasterized=True, zorder=1,
        )
        ax.scatter(
            coordinates[malicious, 0], coordinates[malicious, 1], s=TSNE_MARKERS["malicious"], marker="^",
            c=COLORS["malicious"], alpha=1, edgecolors="white", linewidths=0.55, rasterized=True, zorder=2,
        )
        padding = extent * 0.025
        lower, upper = coordinates.min(axis=0) - padding, coordinates.max(axis=0) + padding
        ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        handles = [
            Line2D([], [], linestyle="none", marker="o", color=COLORS["benign"], markersize=5,
                   label=f"Benign ({int((~malicious).sum()):,})"),
            Line2D([], [], linestyle="none", marker="^", color=COLORS["malicious"], markersize=8,
                   label=f"Malicious ({int(malicious.sum()):,})"),
            Line2D([], [], linestyle="none", marker="o", markerfacecolor=COLORS["halo"], markeredgecolor="none",
                   alpha=0.5, markersize=11, label=f"{detector.upper()} anomaly ({int(flagged.sum()):,})"),
        ]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=3, frameon=False, fontsize=9)
        fig.savefig(output / f"win-{number:06d}.pdf", dpi=300, bbox_inches="tight", pad_inches=0.025)
        plt.close(fig)


if __name__ == "__main__":
    main()
