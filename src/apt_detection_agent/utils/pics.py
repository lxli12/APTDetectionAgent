"""复用已处理图、独立标签和检测器产物，生成实验与论文离线可视化。"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import textwrap
from zoneinfo import ZoneInfo

import numpy as np
import networkx as nx
from matplotlib import pyplot as plt
from matplotlib.collections import EllipseCollection, LineCollection
from matplotlib.font_manager import FontProperties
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
TIMELINE_STYLE = {"column_width": 7.6, "row_height": 1.0, "minimum_height": 9,
                  "node_size": 110, "malicious_size": 190, "node_font": 14, "edge_font": 13}
ACTIVITY_CODES = {"EVENT_OPEN": "O", "EVENT_READ": "R", "EVENT_WRITE": "W", "EVENT_EXECUTE": "X",
                  "EVENT_CLONE": "C", "EVENT_CONNECT": "N", "EVENT_SENDTO": "S", "EVENT_RECVFROM": "V",
                  "EVENT_SENDMSG": "SM", "EVENT_RECVMSG": "VM"}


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
    timeline.add_argument("--max-nodes", type=int, default=24, help="Overview cap by distinct connectivity; 0 keeps all nodes")
    timeline.add_argument("--node-uuids", nargs="+", help="Explicit observed UUIDs for a curated overview; overrides --max-nodes")
    timeline.add_argument("--layout-json", type=Path, help="Figure layout: positions, shared_nodes, label_offsets, curves, figsize and ylim")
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


def plot_attack_timeline(args):
    """提取一个标注攻击的实际活动，以虚线分窗并保留同一实体的跨窗对应。"""
    experiment, bounds = load_plot_windows(args)
    attacks, _ = load_ground_truth(project_paths()["data"]["metadata"], args.datasets_name)
    truth = set().union(*attacks.values())
    anomalous = load_node_predictions(experiment, bounds, args.detector_name)
    seeds = attacks[args.attack]
    payload = read_attack_timeline(args.datasets_name, bounds, seeds, args.include_neighbors)
    payload.update({"dataset": args.datasets_name, "attack": args.attack, "detector": args.detector_name,
                    "include_neighbors": args.include_neighbors, "attack_nodes": sorted(seeds)})
    for uuid, node in payload["nodes"].items():
        node["malicious"] = uuid in truth
    for window in payload["windows"]:
        window["anomalous"] = sorted(set(window["nodes"]) & anomalous[window["number"]])
    select_timeline_nodes(payload, args.max_nodes, args.node_uuids)
    if args.layout_json is not None:
        payload["layout"] = json.loads(args.layout_json.read_text())
    output = figure_directory(experiment, args) / Path(args.attack).stem.removeprefix("node_")
    output.mkdir(parents=True, exist_ok=True)
    (output / "attack-timeline.json").write_text(json.dumps(payload, indent=2))
    draw_attack_timeline(payload, output / "attack-timeline.pdf")
    print(f"attack: {len(payload['nodes'])}/{payload['selection']['available_nodes']} selected in-scope nodes, "
          f"{sum(len(window['relations']) for window in payload['windows'])} window relations", flush=True)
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
    attacks, _ = load_ground_truth(project_paths()["data"]["metadata"], args.datasets_name)
    truth = set().union(*attacks.values())
    anomalous = load_node_predictions(experiment, bounds, args.detector_name)
    return experiment, bounds, truth, anomalous


def load_node_predictions(experiment, bounds, detector_name):
    """仅读取所选窗口已有的节点级异常分片，供各类离线图复用。"""
    prediction = experiment / "predictions" / detector_name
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
    return anomalous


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


def read_attack_timeline(dataset, bounds, seeds, include_neighbors):
    """批量读取攻击节点的真实事件、节点属性与窗口内关系次数，不补造跨窗边。"""
    raw_seeds = [uuid.removeprefix("node:") for uuid in sorted(seeds)]
    with graph_input(dataset, bounds, node_attributes=True) as (connection, prefix, params):
        connection._db.execute("CREATE TABLE attack_seeds AS SELECT unnest(?) AS uuid", [raw_seeds])
        connection._db.execute(
            "CREATE TABLE attack_events AS " + prefix + " SELECT * FROM selected "
            "WHERE src IN (SELECT uuid FROM attack_seeds) OR dst IN (SELECT uuid FROM attack_seeds)", params
        )
        member_filter = "" if include_neighbors else " WHERE uuid IN (SELECT uuid FROM attack_seeds)"
        connection._db.execute(
            "CREATE TABLE attack_members AS SELECT DISTINCT number,uuid FROM ("
            "SELECT number,src AS uuid FROM attack_events UNION SELECT number,dst AS uuid FROM attack_events)" + member_filter
        )
        nodes = {}
        with connection.execute(
            "SELECT node_uuid,kind,attrs FROM plot_nodes WHERE node_uuid IN (SELECT uuid FROM attack_members) ORDER BY node_uuid"
        ) as cursor:
            for uuid, kind, attrs in cursor:
                nodes["node:" + uuid] = {"kind": kind, "attrs": json.loads(attrs)}
        windows = {number: {"number": number, "start_ns": start, "end_ns": end, "nodes": [], "relations": []}
                   for number, start, end in bounds}
        with connection.execute("SELECT number,uuid FROM attack_members ORDER BY number,uuid") as cursor:
            for number, uuid in cursor:
                windows[number]["nodes"].append("node:" + uuid)
        relation_filter = "" if include_neighbors else (
            " WHERE src IN (SELECT uuid FROM attack_seeds) AND dst IN (SELECT uuid FROM attack_seeds)"
        )
        with connection.execute(
            "SELECT number,src,dst,operation,count(*),min(event_ns),max(event_ns) FROM attack_events" + relation_filter +
            " GROUP BY number,src,dst,operation ORDER BY number,min(event_ns),src,dst,operation"
        ) as cursor:
            for number, src, dst, relation, count, first_ns, last_ns in cursor:
                windows[number]["relations"].append({"src": "node:" + src, "dst": "node:" + dst,
                    "relation": relation, "count": count, "first_ns": first_ns, "last_ns": last_ns})
    return {"nodes": nodes, "windows": list(windows.values())}


@contextmanager
def graph_input(dataset, bounds, *, node_attributes=False):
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
        attributes = ", attrs" if node_attributes else ""
        connection._db.execute(f"CREATE TABLE plot_nodes AS SELECT index_id::VARCHAR AS index_id, node_uuid, kind{attributes} FROM ({DatasetAdapter.NODE_SQL})")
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


def select_timeline_nodes(payload, max_nodes, node_uuids=None):
    """按不同邻居数、事件次数和 UUID 稳定排序生成概览，明确记录省略规模。"""
    graph = nx.Graph()
    graph.add_nodes_from(payload["nodes"])
    totals = dict.fromkeys(graph, 0)
    for window in payload["windows"]:
        for edge in window["relations"]:
            graph.add_edge(edge["src"], edge["dst"])
            totals[edge["src"]] += edge["count"]
            totals[edge["dst"]] += edge["count"]
    ranked = sorted(graph, key=lambda uuid: (-len(graph[uuid]), -totals[uuid], uuid))
    selected = set(graph) & set(node_uuids) if node_uuids is not None else set(ranked[:max_nodes] if max_nodes else ranked)
    payload["selection"] = {"available_nodes": len(graph), "displayed_nodes": len(selected),
                            "max_nodes": None if node_uuids is not None else max_nodes,
                            "rule": "explicit UUID selection" if node_uuids is not None else
                            "distinct-neighbor degree descending, event count descending, UUID ascending"}
    payload["nodes"] = {uuid: node for uuid, node in payload["nodes"].items() if uuid in selected}
    for window in payload["windows"]:
        window["available_nodes"] = len(window["nodes"])
        window["available_relations"] = len(window["relations"])
        window["nodes"] = [uuid for uuid in window["nodes"] if uuid in selected]
        window["anomalous"] = [uuid for uuid in window["anomalous"] if uuid in selected]
        window["relations"] = [edge for edge in window["relations"] if edge["src"] in selected and edge["dst"] in selected]


def timeline_node_label(index, node):
    """从真实属性生成紧凑节点名称，显示编号对应完整 JSON 属性。"""
    attrs = node["attrs"]
    if node["kind"] == "netflow":
        name = f"{attrs['dst_addr']}:{attrs['dst_port']}"
    else:
        name = attrs.get("path") or attrs.get("cmd") or node["kind"]
        name = str(name)
        if node["kind"] == "subject":
            name = Path(name).name
    if node["kind"] == "file" and len(name) > 28:
        name = Path(name).name
    lines = textwrap.wrap(name, width=28, break_long_words=True, break_on_hyphens=False)
    display = "\n".join(lines[:3])
    if len(lines) > 3:
        display += "..."
    return f"{display}\n(n{index})"


def draw_attack_timeline(payload, destination):
    """展开真实窗口活动链，共享实体可在分隔线处合并绘制而不补造事件。"""
    windows, nodes = payload["windows"], payload["nodes"]
    graph = nx.Graph()
    graph.add_nodes_from(sorted(nodes))
    for window in windows:
        graph.add_edges_from((edge["src"], edge["dst"]) for edge in window["relations"])
    order = list(nx.dfs_preorder_nodes(graph))
    ranks = {uuid: index for index, uuid in enumerate(order)}
    indices = {uuid: index for index, uuid in enumerate(sorted(nodes), 1)}
    rows = max((math.ceil(len(window["nodes"]) / 2) for window in windows), default=1)
    height = max(TIMELINE_STYLE["minimum_height"], rows * TIMELINE_STYLE["row_height"] + 2)
    width = TIMELINE_STYLE["column_width"] * len(windows)
    layout = payload.get("layout", {})
    style = {**TIMELINE_STYLE, **layout.get("style", {})}
    width, height = layout.get("figsize", [width, height])
    shared = set(layout.get("shared_nodes", []))
    identity_nodes = set(layout["identity_nodes"]) if "identity_nodes" in layout else None
    compact = layout.get("compact", False)
    with plt.rc_context(FIGURE_STYLE):
        fig, ax = plt.subplots(figsize=(width, height))
        fig.subplots_adjust(left=0.02 if compact else 0.035, right=0.98 if compact else 0.965,
                            top=1 - (0.6 if compact else 1.5) / height, bottom=(1.05 if compact else 2.0) / height)
        ax.set(xlim=layout.get("xlim", [0, len(windows)]), ylim=layout.get("ylim", [-0.65, rows - 0.45]), aspect="auto")
        ax.set_axis_off()
        for segment in layout.get("separators", []):
            segment = np.asarray(segment)
            ax.plot(segment[:, 0], segment[:, 1], color="#798894", linestyle=(0, (5, 5)), linewidth=1, zorder=0)
        positions, previous = {}, {}
        edge_labels, node_labels = [], []
        drawn_shared = set()
        drawn_identity = False
        for column, window in enumerate(windows):
            active = sorted(window["nodes"], key=ranks.__getitem__)
            for index, uuid in enumerate(active):
                positions[column, uuid] = (column + (0.23 if index % 2 == 0 else 0.73), rows - 1 - index // 2)
            for uuid, position in layout.get("positions", {}).get(str(window["number"]), {}).items():
                positions[column, uuid] = tuple(position)
        for column, window in enumerate(windows):
            for uuid in window["nodes"]:
                here = positions[column, uuid]
                identity = identity_nodes is None or uuid in identity_nodes
                if uuid in previous and uuid not in shared and identity and layout.get("identity_links", True):
                    previous_number, previous_position = previous[uuid]
                    route_key = f"{previous_number}|{window['number']}|{uuid}"
                    route = np.asarray([previous_position, *layout.get("identity_routes", {}).get(route_key, []), here])
                    ax.plot(route[:, 0], route[:, 1],
                            linestyle=(0, (4, 3)), color="#6589A5", alpha=0.9, linewidth=1.7, zorder=0)
                    drawn_identity = True
                previous[uuid] = (window["number"], here)
            if column and "separators" not in layout:
                ax.axvline(column, color="#798894", linestyle=(0, (5, 5)), linewidth=1, zorder=0)
            start = datetime.fromtimestamp(window["start_ns"] / 1e9, ZoneInfo("US/Eastern"))
            end = datetime.fromtimestamp(window["end_ns"] / 1e9, ZoneInfo("US/Eastern"))
            header = layout.get("header_positions", {}).get(str(window["number"]))
            ax.text(*(header if header is not None else [column + 0.5, 1.035]),
                    f"Window {window['number']:03d} | {start:%Y-%m-%d}\n{start:%H:%M} - {end:%H:%M %Z}",
                    transform=ax.transData if header is not None else ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=15)
            pairs = {}
            for edge in window["relations"]:
                pairs.setdefault((edge["src"], edge["dst"]), []).append(edge)
            for (src, dst), edges in pairs.items():
                origin, target = positions[column, src], positions[column, dst]
                curve = 0.12 if (dst, src) in pairs else 0
                curve = layout.get("curves", {}).get(str(window["number"]), {}).get(src + "|" + dst, curve)
                if src == dst:
                    target = (origin[0] + 0.055, origin[1] + 0.07)
                    curve = 2.8
                arrow = FancyArrowPatch(origin, target, arrowstyle="-|>", connectionstyle=f"arc3,rad={curve}",
                                        mutation_scale=15, shrinkA=10, shrinkB=10, color="#52636D", linewidth=1.2, alpha=0.9, zorder=1)
                ax.add_patch(arrow)
                label = "/".join(ACTIVITY_CODES.get(edge["relation"], edge["relation"].removeprefix("EVENT_")) for edge in edges)
                total = sum(edge["count"] for edge in edges)
                if total > 1:
                    label += f" x{total}"
                if src in shared and dst in shared:
                    label = f"{window['number']}: {label}"
                segment = next(segment for segment, _ in arrow.get_path().iter_bezier() if segment.degree == 2)
                section_origin = layout.get("section_origins", {}).get(str(window["number"]), column)
                edge_labels.append((section_origin, segment, label))
            for uuid in window["nodes"]:
                if uuid in drawn_shared:
                    continue
                x, y = positions[column, uuid]
                node = nodes[uuid]
                malicious = node["malicious"]
                flagged = any(uuid in item["anomalous"] for item in windows) if uuid in shared else uuid in window["anomalous"]
                if flagged:
                    ax.scatter([x], [y], s=style.get("halo_size", 470), color=COLORS["halo"], alpha=0.5, linewidths=0, zorder=2)
                tracked = identity_nodes is not None and uuid in identity_nodes
                ax.scatter([x], [y], s=style["malicious_size"] if malicious else style["node_size"],
                           marker="^" if malicious else "o", color=COLORS["malicious"] if malicious else COLORS["benign"],
                           edgecolors="#6589A5" if tracked else "#394C58", linewidths=1.8 if tracked else 0.8, zorder=3)
                node_labels.append(ax.annotate(
                    timeline_node_label(indices[uuid], node), (x, y),
                    xytext=layout.get("label_offsets", {}).get(uuid, [0, -13]), textcoords="offset points",
                    ha="center", va="top", fontsize=style["node_font"], color=COLORS["ink"],
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 0.25}, zorder=5))
                if uuid in shared:
                    drawn_shared.add(uuid)
        place_timeline_edge_labels(fig, ax, edge_labels, node_labels, list(positions.values()), style["edge_font"])
        title = Path(payload["attack"]).stem.removeprefix("node_").replace("_", " ")
        fig.suptitle(f"{payload['dataset'].upper()}  |  {title}", x=0.035, ha="left", y=0.985, fontsize=18)
        handles = [Line2D([], [], marker="^", linestyle="none", color=COLORS["malicious"], label="Ground-truth malicious"),
                   Line2D([], [], marker="o", linestyle="none", color=COLORS["benign"], label="Benign (evaluation labels)"),
                   Line2D([], [], marker="o", linestyle="none", color=COLORS["halo"], label="NODLINK anomalous node"),
                   Line2D([], [], color="#697982", label="Observed directed activity"),
                   Line2D([], [], color="#6589A5", linestyle="--", linewidth=1.7, label="Same UUID across windows (not an event)")]
        if not drawn_identity:
            handles = handles[:-1]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, (0.67 if compact else 1.33) / height),
                   ncol=len(handles) if compact else (2 if len(windows) < 3 else 4), frameon=False, fontsize=12)
        codes = "O open   R read   W write   X execute   C clone   N connect   S sendto   V recvfrom   SM sendmsg   VM recvmsg; xN = combined event count"
        fig.text(0.02 if compact else 0.035, (0.42 if compact else 0.95) / height,
                 textwrap.fill(codes, width=int(width * 9)), fontsize=11 if compact else 12, color=COLORS["ink"])
        selection = payload["selection"]
        strategy = "explicit UUID selection" if selection["rule"] == "explicit UUID selection" else "connectivity, then event count"
        caption = (f"Overview: {selection['displayed_nodes']} / {selection['available_nodes']} in-scope nodes; {strategy}. "
                   "Only observed edges between displayed endpoints are drawn. Dashed vertical lines separate windows. "
                   "Within-window positions are layout only. Repeated n-identifiers denote the same UUID; dotted links are not events. "
                   "Network labels show destinations. Counts combine repeated activities; colours classify nodes, not activities.")
        if shared:
            caption = (f"Selected overview: {selection['displayed_nodes']} nodes. Shared files on the divider are the same UUIDs observed in both windows, drawn once. "
                       "Shared files do not establish process-to-process attack causality. Green means outside the malicious label set. "
                       "Halos flag nodes, not activities. Layout inside a window does not encode event order; network labels show destinations.")
        elif not layout.get("identity_links", True):
            caption = (f"Selected overview: {selection['displayed_nodes']} / {selection['available_nodes']} nodes. "
                       "Read windows in ascending number. Repeated n-identifiers are the same UUID. "
                       "Green with a yellow halo means a false alarm under the evaluation labels. Only observed one-hop attack-context activities are shown; "
                       "node labels and shared libraries do not establish that each activity is malicious. Network labels show destinations.")
        if compact:
            caption = (f"Selected overview: {selection['displayed_nodes']} nodes. Blue dashed links / outlines identify the same UUID; they are not activities. "
                       + layout.get("continuity_note", "") + " "
                       "Green + yellow halo = false alarm under evaluation labels. Merged-node halos mean flagged in at least one window. "
                       "Arrows are observed activities; layout is not exact event time.")
        fig.text(0.02 if compact else 0.035, (0.04 if compact else 0.18) / height,
                 textwrap.fill(caption, width=int(width * (14 if compact else 11))), fontsize=9.5 if compact else 11, va="bottom", color="#70808B")
        fig.savefig(destination, bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)


def place_timeline_edge_labels(fig, ax, labels, node_labels, positions, font_size):
    """在曲线附近选择低重叠标签位置，必要时用细引线对应实际活动边。"""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [label.get_window_extent(renderer).expanded(1.06, 1.08).extents for label in node_labels]
    for position in positions:
        x, y = ax.transData.transform(position)
        boxes.append(np.array([x - 9, y - 9, x + 9, y + 9]))
    offsets = np.array([(0, 0), (0, 12), (0, -12), (0, 24), (0, -24), (18, 0), (-18, 0), (0, 36), (0, -36)])
    for column, segment, label in labels:
        width, height, _ = renderer.get_text_width_height_descent(label, FontProperties(size=font_size), False)
        half = np.array([width / 2 + 4, height / 2 + 4])
        anchors = ax.transData.transform(segment(np.array([0.5, 0.3, 0.7, 0.2, 0.8])))
        candidates = (anchors[:, None, :] + offsets[None, :, :]).reshape(-1, 2)
        left = ax.transData.transform((column + 0.02, 0))[0] + half[0]
        right = ax.transData.transform((column + 0.98, 0))[0] - half[0]
        candidates[:, 0] = np.clip(candidates[:, 0], left, right)
        rectangles = np.column_stack((candidates - half, candidates + half))
        obstacles = np.asarray(boxes).reshape(-1, 4)
        overlap = np.maximum(0, np.minimum(rectangles[:, None, 2:], obstacles[None, :, 2:]) -
                             np.maximum(rectangles[:, None, :2], obstacles[None, :, :2])).prod(axis=2).sum(axis=1)
        distances = ((candidates - anchors[0]) ** 2).sum(axis=1)
        best = int(np.argmin(overlap * 10000 + distances))
        boxes.append(rectangles[best])
        point = ax.transData.inverted().transform(candidates[best])
        anchor = ax.transData.inverted().transform(anchors[best // len(offsets)])
        ax.annotate(label, anchor, xytext=point, textcoords="data", fontsize=font_size, ha="center", va="center", color="#425764",
                    bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.96},
                    arrowprops={"arrowstyle": "-", "color": "#899AA5", "linewidth": 0.4}, zorder=4)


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
