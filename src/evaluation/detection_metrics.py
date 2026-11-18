"""节点检测指标与评分排序评价。"""

# 模块关系：独立评价链路：读取已保存运行及必要标签 → 对齐评价范围 → 计算指标并写出报告；本模块的标签与结果不得回流调查上下文。

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from math import isfinite, sqrt
from pathlib import Path
from threading import Lock
import argparse
import csv
import hashlib
import json
import sys
import time

from artifacts import refresh_result_index, update_run
from config import CANDIDATE_METADATA, CORE
from detectors.inference import score_is_anomalous
from detectors.artifacts import (
    iter_visible_rows,
    load_deployment,
    read_score_stream,
    score_release_end,
)
from evaluation.ground_truth import load_ground_truth
from preprocessing.datasets import source_TRAIN as TRAIN
from runtime_metrics import log_tqdm
from storage import atomic_json, canonical, digest, file_hash


# 用途：安全计算比率；分母为零时按评价合同返回约定结果。
# 输入：numerator：比率的分子与分母。
#       denominator：比率的分子与分母。
# 返回：numerator / denominator if denominator else None。
def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


# 用途：由 TP、FP、FN、TN 计算二分类指标。
# 输入：tp：混淆矩阵的真阳性、假阳性、真阴性、假阴性计数。
#       fp：混淆矩阵的真阳性、假阳性、真阴性、假阴性计数。
#       tn：混淆矩阵的真阳性、假阳性、真阴性、假阴性计数。
#       fn：混淆矩阵的真阳性、假阳性、真阴性、假阴性计数。
# 返回：字典（tp, fp, tn, fn, precision, recall, f1, accuracy, mcc, false_positive_nodes）。
def confusion_metrics(tp, fp, tn, fn):
    if any(not isinstance(n, int) or n < 0 for n in (tp, fp, tn, fn)):
        raise ValueError("confusion counts must be nonnegative integers")
    denominator = sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": ratio(tp + tn, tp + fp + tn + fn),
        "mcc": ratio(tp * tn - fp * fn, denominator),
        "false_positive_nodes": fp,
    }


# 用途：将预测与标签节点集合对齐后计算节点级指标。
# 输入：universe：评价使用的节点全集或各分区全集。
#       truth：独立评价的真实标签／攻击集合，禁止进入 Agent 输入。
#       prediction：模型给出的预测值或预测节点集合。
# 返回：confusion_metrics(len(prediction & truth), len(prediction - truth), len(universe
# - (prediction | truth)), len(truth - prediction))。
def node_metrics(universe, truth, prediction):
    universe, truth, prediction = set(universe), set(truth), set(prediction)
    if not truth <= universe or not prediction <= universe:
        raise ValueError(
            "submission or ground truth contains a node outside the test universe"
        )
    return confusion_metrics(
        len(prediction & truth),
        len(prediction - truth),
        len(universe - (prediction | truth)),
        len(truth - prediction),
    )


# 用途：确定本次可评价的节点与时间范围，避免把未覆盖数据计入分母。
# 输入：universe：评价使用的节点全集或各分区全集。
#       attacks：独立评价的真实标签／攻击集合，禁止进入 Agent 输入。
# 返回：(truth, {'policy': 'fixed_graph_population', 'universe_hash':
# digest(sorted(universe)), 'source_nodes': len(universe), 'original_gt_nodes':
# len(ori…。
def evaluation_scope(universe, attacks):
    """Fixed graph population shared by Agent and baselines, independent of scores.

    References PIDSMaker node_evaluation.py at the pinned source commit: labels
    are assigned within the evaluated population. Unlike a method-specific score
    population, this project freezes one complete graph population for all methods.
    Original campaign sets remain intact for campaign-level reporting.
    """

    universe = set(universe)
    original = (
        set().union(*(set(nodes) for nodes in attacks.values())) if attacks else set()
    )
    truth = original & universe
    return truth, {
        "policy": "fixed_graph_population",
        "universe_hash": digest(sorted(universe)),
        "source_nodes": len(universe),
        "original_gt_nodes": len(original),
        "evaluated_gt_nodes": len(truth),
        "excluded_gt_nodes": len(original - universe),
    }


# 检测器效果、误报、排名与覆盖明细。


# 生成候选检测器在训练分区上的私有准入证据。


# 输入：无显式参数；使用本模块声明的配置或进程参数。
# 返回：row_digest。
def _row_digest_factory():
    """逐窗口共享只读输入编码，保留原始完整行哈希；可供多个线程使用。"""
    inputs = {}
    lock = Lock()

    # 用途：把一条评分加入增量摘要，供跨产物一致性核验。
    # 输入：row：当前处理的一条记录或序列元素。
    # 返回：'sha256:' + value.hexdigest()。
    def row_digest(row):
        required = row["required_edge_ids"]
        with lock:
            identity = id(required)
            if identity not in inputs:
                inputs[identity] = (required, canonical(required).encode())
            encoded = inputs[identity][1]
        value = hashlib.sha256()
        value.update(b"{")
        for index, key in enumerate(sorted(row)):
            if index:
                value.update(b",")
            value.update(canonical(key).encode())
            value.update(b":")
            value.update(
                encoded if key == "required_edge_ids" else canonical(row[key]).encode()
            )
        value.update(b"}")
        return "sha256:" + value.hexdigest()

    return row_digest


# 用途：按一个评分窗口的排序计算异常排名统计。
# 输入：rows：当前操作的记录序列；是否为图事件或轨迹事件由所属模块决定。
#       executor：当前同名工具的执行回调。
# 返回：sorted(rows, key=lambda value: (-(value[1]['percentile'] if
# value[1]['percentile'] is not None else value[1]['score']), value[0],
# hashes[id(value[1…。
def _rank_window(rows, executor):
    row_digest = _row_digest_factory()
    hashes = {
        id(row): value
        for (_, row), value in zip(
            rows, executor.map(row_digest, (row for _, row in rows))
        )
    }
    return sorted(
        rows,
        key=lambda value: (
            -(
                value[1]["percentile"]
                if value[1]["percentile"] is not None
                else value[1]["score"]
            ),
            value[0],
            hashes[id(value[1])],
        ),
    )


# ── 评分覆盖与调查成本 ──
# 用途：按窗口和校准排名累计异常卡覆盖及调查成本。
# 输入：artifacts：已经发布的评分或模型资源集合。
#       universe：评价使用的节点全集或各分区全集。
#       attacks：独立评价的真实标签／攻击集合，禁止进入 Agent 输入。
#       include_curve：是否保留完整排名曲线；默认 False。
#       workers：离线计算并行工作数；默认 1。
# 返回：字典（node_metrics, evaluation_scope, campaign_hits, first_hit,
# false_positive_nodes, candidate_count, selection, ranking）。
def summarize_ranked_scores(
    artifacts, universe, attacks, *, include_curve=False, workers=1
):
    """Chronological windows, descending calibrated rank within each window.

    One score row is one potential AnomalyCard, as in FrozenDetectorRegistry.
    A card is indivisible: its UUID cost is measured after opening the whole card,
    never by ordering its nodes using labels. Repeated nodes count once. Points
    with the same UUID cost are retained because an additional card can still
    consume work. No-hit position is null, not an invented budget+1 penalty.
    """
    by_window = defaultdict(list)
    universe = set(universe)
    truth, scope = evaluation_scope(universe, attacks)
    for artifact in artifacts:
        if artifact.get("artifact_kind") == "runtime_resources":
            raise ValueError(
                "offline evaluation requires a separate preparation with offline_scoring=true"
            )
        if artifact["score_hash"] != digest(
            artifact.get("rows", artifact.get("shards"))
        ):
            raise ValueError("qualification score checksum mismatch")
        if not artifact.get("weights_hash") or not artifact.get("calibration_hash"):
            raise ValueError("qualification requires trained and calibrated artifacts")
        thresholds = artifact["threshold"]
        if not all(
            isfinite(value)
            for value in (
                thresholds.values() if isinstance(thresholds, dict) else [thresholds]
            )
        ):
            raise ValueError("invalid calibrated threshold")
        total = (
            len(artifact["rows"])
            if "rows" in artifact
            else sum(shard["count"] for shard in artifact["shards"])
        )
        for row in log_tqdm(
            iter_visible_rows(artifact, 2**63 - 1),
            f"Evaluating {artifact['template_id']} scores",
            total=total,
            unit="row",
        ):
            nodes = set(row["node_uuids"])
            event = row.get("score_event_time", row["event_ns"])
            event_max = row.get("event_time_max", event)
            if (
                not nodes
                or not nodes <= universe
                or not row["required_edge_ids"]
                or row["available_ns"] < event_max
                or event_max < event
                or not isfinite(row["score"])
                or row["percentile"] is not None
                and (not isfinite(row["percentile"]) or not 0 <= row["percentile"] <= 1)
            ):
                raise ValueError(
                    "candidate lacks source UUID/time/input lineage or finite scores"
                )
            if row["percentile"] is None and len(artifacts) > 1:
                raise ValueError(
                    "Cross-method ranking requires comparable calibration; native subgraphs have no group-score ECDF"
                )
            if not score_is_anomalous(row, thresholds):
                continue
            release_end = score_release_end(row)
            by_window[release_end].append((artifact["template_id"], row))

    predicted, evidence_edges, hits = set(), set(), set()
    curve = [
        {
            "cards": 0,
            "unique_uuids": 0,
            "unique_edges": 0,
            "detected_campaigns": 0,
            "false_positive_nodes": 0,
        }
    ]
    first_hits = {}
    card_count = 0
    false_positive_count = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for window, rows in sorted(by_window.items()):
            # 保留原来的内容哈希排序，只并行计算共享输入的完整行哈希。
            for template, row in _rank_window(rows, executor):
                card_count += 1
                new_nodes = set(row["node_uuids"]) - predicted
                false_positive_count += sum(node not in truth for node in new_nodes)
                predicted.update(new_nodes)
                evidence_edges.update(row.get("edge_ids", []))
                new_hits = {
                    key for key, nodes in attacks.items() if nodes & predicted
                } - hits
                point = {
                    "cards": card_count,
                    "unique_uuids": len(predicted),
                    "unique_edges": len(evidence_edges),
                    "detected_campaigns": len(hits | new_hits),
                    "false_positive_nodes": false_positive_count,
                    "window_end_ns": window,
                }
                for key in sorted(new_hits):
                    first_hits[key] = {
                        "cards": point["cards"],
                        "unique_uuids": point["unique_uuids"],
                        "window_end_ns": window,
                    }
                hits.update(new_hits)
                if include_curve:
                    curve.append(point)
    return {
        "node_metrics": node_metrics(universe, truth, predicted),
        "evaluation_scope": scope,
        "campaign_hits": sorted(hits),
        "first_hit": {key: first_hits.get(key) for key in sorted(attacks)},
        "false_positive_nodes": sorted(predicted - truth),
        "candidate_count": card_count,
        **({"curve": curve} if include_curve else {}),
        "selection": "method_native_selection_or_benign_threshold_no_truncation",
        "ranking": "Chronological windows; benign ECDF where defined, otherwise within-method native score; content-hash ties.",
    }


# 用途：成对比较候选结果并输出描述性差异。
# 输入：candidate：候选产物、轨迹或方案。
#       core：原生检测器核心实现或参考结果。
#       seeds：查询起始实体集合或实验随机种子集合，由所属模块区分。
# 返回：字典（status, paired_results）。
def compare_results(candidate, core, seeds):
    """Paired descriptive evidence; A/B admission is deliberately not inferred."""
    evidence = []
    for partition in sorted(TRAIN):
        for seed in map(str, seeds):
            run, baseline = candidate[partition][seed], core[partition][seed]
            errors, base_errors = set(run["false_positive_nodes"]), set(
                baseline["false_positive_nodes"]
            )
            union = errors | base_errors
            evidence.append(
                {
                    "partition": partition,
                    "seed": seed,
                    "additional_campaigns": sorted(
                        set(run["campaign_hits"]) - set(baseline["campaign_hits"])
                    ),
                    "missing_core_campaigns": sorted(
                        set(baseline["campaign_hits"]) - set(run["campaign_hits"])
                    ),
                    "error_jaccard": (
                        len(errors & base_errors) / len(union) if union else None
                    ),
                    "candidate_cards": run["candidate_count"],
                    "core_cards": baseline["candidate_count"],
                }
            )
    return {
        "status": "evidence_only_awaiting_admission_decision",
        "paired_results": evidence,
    }


# ── Agent-Train 检测器资格评价 ──
# 用途：执行候选评分覆盖与成本评估并汇总证据。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：字典（protocol_hash, seeds, split_role, status, reports, artifacts,
# paired_core_results, paired_candidate_results, timing）。
def run_qualification(config):
    if "budget" in config or set(config["protocol"]) != {"seeds"}:
        raise ValueError(
            "qualification reports use no fixed budget or automatic admission thresholds"
        )
    seeds = config["protocol"]["seeds"]
    if seeds != [12, 42, 3407, 2026, 2027]:
        raise ValueError("qualification requires the five user-confirmed seeds")
    if set(config["partitions"]) != set(TRAIN):
        raise ValueError(
            "qualification report requires all eight Agent-Train partitions"
        )
    manifest = json.loads(Path(config["expected_manifest"]).read_text())
    core, candidates, identities = {}, defaultdict(dict), []
    # 遍历分区与种子读取冻结评分并生成私有资格报告。
    for partition, item in config["partitions"].items():
        if set(item["seeds"]) != set(map(str, seeds)):
            raise ValueError("paired fixed seeds missing")
        resource = item["universe"]
        if file_hash(resource["path"]) != resource["hash"]:
            raise ValueError("source universe changed")
        universe = json.loads(Path(resource["path"]).read_text())
        attacks, _ = load_ground_truth(config["upstream"], partition, manifest)
        core[partition] = {}
        for seed, paths in item["seeds"].items():
            artifacts = {}
            for template, resource in paths.items():
                if template not in {*CORE, *CANDIDATE_METADATA}:
                    raise ValueError("unknown candidate/core template")
                if file_hash(resource["path"]) != resource["hash"]:
                    raise ValueError("qualification artifact changed")
                artifact = json.loads(Path(resource["path"]).read_text())
                if (
                    artifact["partition"],
                    artifact["template_id"],
                    str(artifact["seed"]),
                ) != (partition, template, seed):
                    raise ValueError("qualification artifact identity mismatch")
                artifacts[template] = artifact
                identities.append(
                    {
                        "partition": partition,
                        "seed": seed,
                        "template": template,
                        "hash": resource["hash"],
                    }
                )
            if not CORE.keys() <= artifacts.keys():
                raise ValueError(
                    "both core scorers are required for paired qualification"
                )
            core[partition][seed] = summarize_ranked_scores(
                [artifacts[key] for key in sorted(CORE)], universe, attacks
            )
            for template in CANDIDATE_METADATA:
                if template in artifacts:
                    candidates[template].setdefault(partition, {})[seed] = (
                        summarize_ranked_scores(
                            [artifacts[template]], universe, attacks
                        )
                    )
    reports = {}
    for template in CANDIDATE_METADATA:
        results = candidates.get(template, {})
        if set(results) != set(TRAIN) or any(
            set(values) != set(map(str, seeds)) for values in results.values()
        ):
            reports[template] = {
                "status": "incomplete",
                "reason": "missing paired real scorer artifacts",
            }
        else:
            reports[template] = compare_results(results, core, seeds)
    return {
        "protocol_hash": digest(config["protocol"]),
        "seeds": seeds,
        "split_role": "agent_train",
        "status": "evidence_only_awaiting_admission_decision",
        "reports": reports,
        "artifacts": identities,
        "paired_core_results": core,
        "paired_candidate_results": dict(candidates),
        "timing": "Use measured cold-execution reports; ranking evaluation does not measure inference latency.",
    }


# 用途：解析资格评估参数并保存私有报告。
# 输入：argv：CLI 参数序列；None 时由 argparse 读取进程参数；默认 None。
# 返回：None；具体状态／文件更新见下方执行步骤。
def qualification_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate detector outputs against private ground truth"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--private-report", type=Path, required=True)
    args = parser.parse_args(argv)
    atomic_json(
        args.private_report, run_qualification(json.loads(args.config.read_text()))
    )
    args.private_report.chmod(0o600)


# 判断两组评分是否满足等价性要求。


# 遍历公开窗口收集冷推理耗时与缓存对照证据。


# 获取私有准备阶段需要测量的检测器描述。


# 解析测量参数并保存真实窗口执行证据。


# ── 独立效果评价与发布 ──
# 输入：out：当前计算的输出位置或结果映射。
#       result：本次工具／模型／阶段的实际返回值。
# 返回：summary。
def write_effectiveness(out, result):
    """小型指标与逐点明细分开保存；单事件阶跃图无额外信息，不再绘制。"""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        k: v for k, v in result.items() if k not in ("curve", "false_positive_nodes")
    }
    summary["details"] = {"false_positive_nodes": "false-positive-nodes.csv"}
    with (out / "false-positive-nodes.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["node_uuid"])
        writer.writerows((node,) for node in result["false_positive_nodes"])
    atomic_json(out / "metrics.json", summary, indent=2)
    return summary


# 用途：读取已准备评分并生成检测效果结果。
# 输入：base：配置合并的基础层与优先覆盖层。
#       runs：待汇总或评价的运行目录集合。
#       workers：离线计算并行工作数；默认 1。
# 返回：None；具体状态／文件更新见下方执行步骤。
def evaluate_prepared(base, runs, *, workers=1):
    source = base / "data/evaluation/source-metadata"
    manifest_path = source / "source_manifest.json"
    source_manifest = json.loads(manifest_path.read_text())
    for run in runs:
        artifact, manifest = load_deployment(run / "run.json")
        partition = artifact["partition"]
        ref_path = base / "data/evaluation/universes" / (partition + ".json")
        ref = json.loads(ref_path.read_text())
        if file_hash(ref["path"]) != ref["hash"]:
            raise ValueError("evaluation universe changed")
        universe = json.loads(Path(ref["path"]).read_text())
        attacks, _ = load_ground_truth(source, partition, source_manifest)
        out = run / "evaluation"
        target = out / "metrics.json"
        if target.exists():
            raise FileExistsError(target)
        start = time.perf_counter()
        result = summarize_ranked_scores([artifact], universe, attacks, workers=workers)
        if artifact.get("stages"):
            stages = {"native_subgraphs": result["node_metrics"]}
            for name, path in artifact["stages"].items():
                stage = summarize_ranked_scores(
                    [read_score_stream(path)], universe, attacks, workers=workers
                )
                write_effectiveness(out / "stages" / name, stage)
                stages[name] = stage["node_metrics"]
            result["stages"] = stages
        write_effectiveness(out, result)
        update_run(
            run,
            evaluation={
                "effectiveness": "complete",
                "partition": partition,
                "seed": artifact["seed"],
                "method": artifact["template_id"],
                "deployment_hash": manifest["deployment_hash"],
                "universe_hash": ref["hash"],
                "labels_hash": file_hash(manifest_path),
                "report_generation_seconds": time.perf_counter() - start,
                "workers": workers,
                "implementation_hash": file_hash(__file__),
            },
        )
        refresh_result_index(base, result_root=run.parents[4])
        print(
            json.dumps(
                {
                    "run": str(run),
                    "metrics": {
                        k: v
                        for k, v in result.items()
                        if k not in ("curve", "false_positive_nodes")
                    },
                }
            ),
            flush=True,
        )


# 用途：读取独立检测器运行并执行公开评价入口。
# 输入：argv：CLI 参数序列；None 时由 argparse 读取进程参数；默认 None。
# 返回：evaluate_prepared(args.base, args.runs, workers=args.workers)。
def detector_evaluation_main(argv=None):
    # 评价进程独立加载私有标签，不与策略进程共享输入。
    import os

    parser = argparse.ArgumentParser(description="Evaluate prepared detector scores")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--workers", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "1"))
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    return evaluate_prepared(args.base, args.runs, workers=args.workers)


if __name__ == "__main__":

    if sys.argv[1:2] == ["qualify"]:
        qualification_main(sys.argv[2:])
    else:
        raise SystemExit("usage: detection_metrics qualify [arguments]")
