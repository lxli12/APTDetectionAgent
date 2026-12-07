"""复用项目节点、攻击、告警图与成本指标，明确区分流式和事后取证。"""

import json

from apt_detection_agent.evaluation.labels import load_ground_truth, load_label_manifest, load_evaluation_universe
from apt_detection_agent.evaluation.metrics import _alerts, alert_graph_metrics, evaluate_run, evaluate_node_submission, graph_matching, summarize_usage, write_effectiveness
from apt_detection_agent.utils.configuration import load_yaml, project_paths


def evaluate(paths):
    """只对已完成的无标签运行加载真值，离线结果不伪造告警时间。"""
    status = json.loads((paths.results / "run.json").read_text())
    if status["status"] != "complete":
        raise ValueError("only a completed unlabeled baseline run can be evaluated")
    settings = load_yaml(paths.results / "config.yaml")
    partition = settings["partition"]
    metadata = project_paths()["data"]["metadata"]
    attacks, starts = load_ground_truth(metadata, partition)
    investigation = json.loads((paths.predictions / "investigation.json").read_text())
    universe = load_evaluation_universe(partition, settings["prepare_path"])
    usage = json.loads((paths.results / "resources.json").read_text())["runtime"]
    if settings["protocol"] == "streaming":
        campaigns = next(row["campaigns"] for row in load_label_manifest(metadata)["partitions"] if row["partition"] == partition)
        result = evaluate_run(universe, attacks, investigation["alerts"], investigation["alert_history"], starts, usage,
                              campaign_ends={row["campaign_id"]: row["attack_end_ns"] for row in campaigns})
    else:
        result = evaluate_offline(universe, attacks, investigation["alerts"], usage)
    result["metadata"] = {"baseline": paths.method, "partition": partition, "protocol": settings["protocol"],
                          "llm_model": settings["model_name"], "cti": settings["baseline"].get("cti", {}).get("mode", "not_used"),
                          "detector_source": settings.get("detector_source"), "evaluation_period": "full_fixed_test_graph_population"}
    truth = set().union(*(set(nodes) for nodes in attacks.values())) & set(universe)
    prediction = set().union(*(set(row["predicted_malicious_nodes"]) for row in investigation["alerts"] if row["status"] == "active"))
    result.update(positive_nodes=sorted(truth & prediction), false_positive_nodes=sorted(prediction - truth), false_negative_nodes=sorted(truth - prediction))
    result["evaluation_status"] = "complete"
    write_effectiveness(paths.results, result)
    return result["node"]


def evaluate_offline(universe, attacks, final_alerts, usage):
    """计算相同最终节点和告警集合指标，将在线 TTD 与实时性明确置为不可用。"""
    attacks = {key: set(nodes) for key, nodes in attacks.items()}
    active = _alerts(final_alerts)
    predictions = [set(alert["predicted_malicious_nodes"]) for alert in active]
    result = evaluate_node_submission(universe, attacks, set().union(*predictions) if predictions else set())
    campaigns = sorted(attacks)
    matches = graph_matching(predictions, [attacks[key] for key in campaigns])
    result["alert_graph"] = alert_graph_metrics(active, attacks, matches)
    result["alert_graph_matching"] = [{"alert_id": active[i]["alert_id"], "campaign_id": campaigns[j]} for i, j in matches]
    result["prediction_policy"] = "final_active_alert_node_union"
    result["agent_cost"], efficiency = summarize_usage(usage)
    result["streaming"] = {**efficiency, "agent_window_seconds": None, "real_time_factor": None,
                           "ttd_clock": None, "ttd_release_interval_seconds": None, "status": "not_available_offline_protocol"}
    result["per_attack_ttd"] = [{"campaign_id": key, "ttd_seconds": None, "status": "not_available_offline_protocol"} for key in campaigns]
    result["metric_availability"] = {"online_ttd": "not_available_offline_protocol", "complete_chain_delay_seconds": None,
                                     "edge_attack_classification": "not_scored_without_edge_labels"}
    return result
