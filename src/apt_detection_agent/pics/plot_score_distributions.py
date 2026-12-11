"""根据独立检测器的已发布评分绘制节点分数分布，并保存图注。"""

# 学校服务器用法：在宿主机的 tmux 会话内进入容器。
#   sudo /usr/bin/docker exec -it --user 0 --workdir /workspace lexin_docker /bin/bash
# 容器内将下方 OUTPUTS_ROOT 设为 "/workspace/APTDetectionAgent/outputs"，
# 对应宿主机的 "/data1/lexinLi/APTDetectionAgent/outputs"。
#   cd /workspace/APTDetectionAgent/src
#   ../.venv/bin/python apt_detection_agent/pics/plot_score_distributions.py

import csv
import json
from pathlib import Path

from matplotlib.backends.backend_pdf import FigureCanvasPdf
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, LogFormatterMathtext, LogLocator
import numpy as np


DATASET = "theia_e3"
EXPERIMENT = "26112802"
DETECTORS = ("magic", "velox", "orthrus", "nodlink")
OUTPUTS_ROOT = "/data1/lexinLi/APTDetectionAgent/outputs"
METADATA_DIR = ""  # 留空时读取项目的 data/metadata。
OUTPUT_DIR = ""  # 留空时保存到 OUTPUTS_ROOT 下的对应数据集目录。

BENIGN_COLORS = ("#d4e2f4", "#6c91ba")
MALICIOUS_COLORS = ("#a56671", "#8b2e42")
VALIDATION_COLOR = "#4d6177"
CALIBRATION_LABELS = {
    "benign_validation": "Threshold from benign validation",
    "benign_train": "Threshold from benign training",
}


def main():
    """从脚本顶部读取配置，为每个检测器保存一个 PDF 和同名 JSON。"""
    outputs = Path(OUTPUTS_ROOT)
    experiment = outputs / DATASET / EXPERIMENT
    metadata = Path(METADATA_DIR) if METADATA_DIR else outputs.parent / "data" / "metadata"
    destination = Path(OUTPUT_DIR) if OUTPUT_DIR else outputs / DATASET
    universe = set(read_json(experiment / "artifacts" / "shared" / "universe.json"))
    malicious = load_malicious_nodes(metadata, DATASET) & universe
    destination.mkdir(parents=True, exist_ok=True)
    for detector in DETECTORS:
        prediction_dir = experiment / "predictions" / detector
        scores = load_node_scores(prediction_dir)
        calibration = read_json(experiment / "artifacts" / detector / "calibration.json")
        results = experiment / "results" / detector
        windows = read_json(results / "windows.json")
        metrics = read_json(results / "metrics.json")["node_metrics"]
        grouped_scores = {False: [], True: []}
        for node, score in scores.items():
            grouped_scores[node in malicious].append(score)
        benign_scores = np.asarray(grouped_scores[False])
        malicious_scores = np.asarray(grouped_scores[True])
        nodes = {
            "benign": {"scored": int(benign_scores.size), "total": len(universe) - len(malicious)},
            "malicious": {"scored": int(malicious_scores.size), "total": len(malicious)},
        }
        window_scope = {
            "count": len(windows),
            "first_end_ns": windows[0]["window_end_ns"],
            "last_end_ns": windows[-1]["window_end_ns"],
        }
        recall_line = find_recall_line(benign_scores, malicious_scores, len(malicious))
        description = describe_plot(detector, nodes, window_scope, calibration, metrics, recall_line)
        stem = destination / f"{DATASET}_{EXPERIMENT}_{detector}_score_distribution"
        bins, counts = score_histogram(benign_scores, malicious_scores, calibration["threshold"])
        draw_plot(stem.with_suffix(".pdf"), bins, counts, description)
        stem.with_suffix(".json").write_text(json.dumps(description, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(stem.with_suffix(".pdf"))


def read_json(path):
    """读取现有产物中的 JSON。"""
    return json.loads(path.read_text(encoding="utf-8"))


def load_malicious_nodes(metadata, dataset):
    """按标签清单合并该数据集的攻击节点 UUID。"""
    manifest = read_json(metadata / "labels-manifest.json")
    partition = next(item for item in manifest["partitions"] if item["partition"] == dataset)
    root = metadata / "Ground_Truth" / "orthrus"
    nodes = set()
    for campaign in partition["campaigns"]:
        with (root / campaign["campaign_id"]).open(encoding="utf-8", newline="") as handle:
            nodes.update(f"node:{row[0]}" for row in csv.reader(handle) if row)
    return nodes


def load_node_scores(prediction_dir):
    """只读评分分片，保留每个节点的最高分，包含边评分行的各端点。"""
    index = read_json(prediction_dir / "scores.json")
    windows = prediction_dir / "windows"
    scores = {}
    for shard in index["shards"]:
        with (windows / shard["path"]).open("rb") as handle:
            for line in handle:
                row = json.loads(line)
                score = row["score"]
                for node in row["node_uuids"]:
                    if score > scores.get(node, -np.inf):
                        scores[node] = score
    return scores


def find_recall_line(benign_scores, malicious_scores, malicious_total):
    """找到能覆盖至少一半恶意节点的最高阈值，并纳入所有边界同分节点。"""
    half_count = (malicious_total + 1) // 2
    if not half_count or malicious_scores.size < half_count:
        return None
    rank = malicious_scores.size - half_count
    score = float(np.partition(malicious_scores, rank)[rank])
    recalled = int(np.count_nonzero(malicious_scores >= score))
    return {
        "score": score,
        "malicious_nodes": recalled,
        "benign_nodes": int(np.count_nonzero(benign_scores >= score)),
        "recall": recalled / malicious_total,
    }


def describe_plot(detector, nodes, window_scope, calibration, metrics, recall_line):
    """组装图注、覆盖范围和两条线的描述，供论文排版时调用。"""
    threshold_source = calibration["source"]
    threshold_label = CALIBRATION_LABELS[threshold_source]
    return {
        "dataset": DATASET,
        "experiment": EXPERIMENT,
        "detector": detector,
        "windows": window_scope,
        "nodes": nodes,
        "red_dashed_line": (
            {"label": "At ≥50% malicious-node recall", "comparison": ">=", **recall_line}
            if recall_line else None
        ),
        "gray_dotted_line": {
            "label": threshold_label,
            "score": calibration["threshold"],
            "source": threshold_source,
            "rule": calibration["rule"],
            "comparison": ">=" if detector == "nodlink" else ">",
            "malicious_nodes": metrics["tp"],
            "benign_nodes": metrics["fp"],
        },
        "caption": (
            f"Node-level anomaly scores on {DATASET.upper().replace('_', ' ')} across {window_scope['count']} scored test windows. "
            "Each scored node contributes its maximum published score. Nodes outside the attack ground truth are counted "
            "as benign. Bins are uniform in log10(1 + score). Node counts are shown on a log scale. "
            + (
                "The red dashed line marks the highest cutoff that reaches at least 50% recall, including all ties. "
                if recall_line
                else "At least 50% recall is unattainable with the available scores, so the red line is omitted. "
            )
            + f"The gray dotted line marks the {threshold_label.lower()}."
        ),
    }


def score_histogram(benign_scores, malicious_scores, threshold):
    """使用同一组对数分箱汇总良性和恶意节点计数。"""
    upper = max(benign_scores.max(initial=0), malicious_scores.max(initial=0))
    bins = np.linspace(0, max(np.log10(1 + upper), np.log10(1 + threshold), 0.125) * 1.045, 31)
    return bins, tuple(np.histogram(np.log10(1 + scores), bins=bins)[0] for scores in (benign_scores, malicious_scores))


def draw_plot(path, bins, histograms, description):
    """保存只含直方图、图例、坐标轴和阈值线的矢量 PDF。"""
    fig = Figure(figsize=(10.2, 3.45))
    FigureCanvasPdf(fig)
    ax = fig.subplots()
    fig.subplots_adjust(left=.096, right=.972, top=.965, bottom=.15)
    ax.set_yscale("log")
    ax.set_xlim(bins[0], bins[-1])
    ax.grid(axis="y", color="#e8edf3", linewidth=.65)
    peak = 1
    for counts, (fill, edge) in zip(histograms, (BENIGN_COLORS, MALICIOUS_COLORS)):
        peak = max(peak, counts.max())
        present = counts > 0
        ax.bar(
            bins[:-1][present], counts[present] - .76, bottom=.76, width=np.diff(bins)[present], align="edge",
            color=fill, edgecolor=edge, linewidth=.6, zorder=2,
        )
    recall_line = description["red_dashed_line"]
    if recall_line:
        cutoff = np.log10(1 + recall_line["score"])
        ax.axvspan(cutoff, bins[-1], color="#faeff0", zorder=0)
        ax.axvline(cutoff, color=MALICIOUS_COLORS[1], linewidth=1.3, linestyle=(0, (4, 3)), zorder=3)
    threshold = np.log10(1 + description["gray_dotted_line"]["score"])
    ax.axvline(threshold, color=VALIDATION_COLOR, linewidth=1.05, linestyle=(0, (2, 2)), zorder=3)
    ax.set_ylim(.76, peak * 4)
    ax.xaxis.set_major_locator(anomaly_score_locator(bins[-1]))
    ax.xaxis.set_major_formatter(FuncFormatter(format_anomaly_score))
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=9))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.set_xlabel("Anomaly score", labelpad=10, fontsize=10.5, weight="bold")
    ax.set_ylabel("Node count (log scale)", labelpad=10, fontsize=10.5, weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9, which="major", length=3, width=.65)
    ax.tick_params(axis="y", which="minor", length=0)
    legend = [
        Patch(facecolor=fill, edgecolor=edge, label=f"{name} ({counts.sum():,})")
        for name, (fill, edge), counts in zip(("Benign", "Malicious"), (BENIGN_COLORS, MALICIOUS_COLORS), histograms)
    ]
    ax.legend(handles=legend, loc="upper right", fontsize=9, facecolor="white", edgecolor="#d5dfe9", framealpha=1)
    fig.savefig(path, format="pdf")


def anomaly_score_locator(upper):
    """为压缩后的分数轴布置易读的原始分数刻度。"""
    ticks = (0, .1, .25, .5, 1, 2, 3, 5, 8, 12, 20) if upper < .5 else (
        (0, .5, 1, 2, 3, 5, 8, 12, 20) if upper < 1.6 else (0, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000)
    )
    return FixedLocator([np.log10(1 + tick) for tick in ticks if np.log10(1 + tick) <= upper])


def format_anomaly_score(transformed, _position):
    """将刻度还原为原始异常分数。"""
    return f"{round(10**transformed - 1, 5):,}".removesuffix(".0")


if __name__ == "__main__":
    main()
