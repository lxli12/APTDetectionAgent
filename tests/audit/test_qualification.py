# 回归测试：全评分流的覆盖曲线与候选资格证据。
"""Full-stream qualification evidence: no research-budget/admission defaults."""

from unittest.mock import patch
import pytest
from storage import atomic_json, digest, file_hash
from env.schemas import AGENT_WINDOW_NS
from preprocessing.datasets import source_TRAIN as TRAIN
from config import CORE
from evaluation.detection_metrics import (
    summarize_ranked_scores as _summarize_ranked_scores,
    run_qualification,
)


def summarize_ranked_scores(*args, **kwargs):
    return _summarize_ranked_scores(*args, include_curve=True, **kwargs)


# 将测试评分行封装为带校验和的检测器产物。
def artifact(rows, template="velox_edge_semantic"):
    return {
        "template_id": template,
        "rows": rows,
        "score_hash": digest(rows),
        "weights_hash": "fixture",
        "calibration_hash": "benign-only",
        "threshold": 7,
    }


# 构造具有可用时间和源事件引用的测试评分行。
def row(nodes, score=8, percentile=0.9, event=5):
    return {
        "node_uuids": nodes,
        "required_edge_ids": ["edge:input"],
        "edge_ids": ["edge:evidence"],
        "event_ns": event,
        "available_ns": event + 1,
        "score": score,
        "percentile": percentile,
    }


# 验证覆盖曲线保留所有完整卡片且不按标签排序。
def test_curve_keeps_every_card_and_counts_whole_cards_without_label_order():
    rows = [
        row(["node:benign"], 9, 0.99),
        row(["node:attack", "node:benign2"]),
        row(["node:attack"], 8, 0.8),
    ]
    result = summarize_ranked_scores(
        [artifact(rows)],
        ["node:benign", "node:attack", "node:benign2"],
        {"attack": {"node:attack"}},
    )
    assert result["candidate_count"] == 3
    assert [p["unique_uuids"] for p in result["curve"]] == [0, 1, 3, 3]
    assert [p["detected_campaigns"] for p in result["curve"]] == [0, 0, 1, 1]
    assert result["first_hit"]["attack"]["unique_uuids"] == 3
    assert result["node_metrics"]["fp"] == 2
    assert "admitted" not in result


# 验证覆盖曲线按时间排序且无命中时返回空值。
def test_curve_is_time_ordered_and_no_hit_is_null():
    result = summarize_ranked_scores(
        [
            artifact(
                [
                    row(["node:late"], 10, 1, AGENT_WINDOW_NS + 1),
                    row(["node:early"], 8, 0.8),
                ]
            )
        ],
        ["node:late", "node:early"],
        {"outside-graph": {"node:excluded"}},
    )
    assert result["curve"][1]["window_end_ns"] == AGENT_WINDOW_NS
    assert result["curve"][2]["window_end_ns"] == AGENT_WINDOW_NS * 2
    assert result["first_hit"]["outside-graph"] is None
    assert result["evaluation_scope"]["original_gt_nodes"] == 1


# 验证等于阈值不算异常且错误来源关联被拒绝。
def test_equal_threshold_is_not_an_anomaly_and_bad_lineage_fails():
    assert (
        summarize_ranked_scores([artifact([row(["node:a"], 7)])], ["node:a"], {})[
            "candidate_count"
        ]
        == 0
    )
    with pytest.raises(ValueError, match="lineage"):
        summarize_ranked_scores([artifact([row(["node:outside"])])], ["node:a"], {})


# 验证旧预算与自动准入阈值配置被拒绝。
def test_legacy_budget_and_admission_thresholds_are_rejected():
    for config in [
        {"protocol": {"seeds": [12, 42, 3407, 2026, 2027]}, "budget": {}},
        {
            "protocol": {
                "seeds": [12, 42, 3407, 2026, 2027],
                "maximum_error_jaccard": 0.5,
            }
        },
    ]:
        with pytest.raises(ValueError, match="no fixed budget"):
            run_qualification(config)


# 验证完整核心网格报告缺失候选且不自动发布注册表。
def test_complete_core_grid_reports_missing_candidates_without_publishing_registry(
    tmp_path,
):
    manifest = tmp_path / "source.json"
    universe = tmp_path / "universe.json"
    atomic_json(manifest, {})
    atomic_json(universe, ["node:source"])
    seeds = [12, 42, 3407, 2026, 2027]
    config = {
        "upstream": "/not-read",
        "expected_manifest": str(manifest),
        "protocol": {"seeds": seeds},
        "partitions": {},
    }
    for partition in TRAIN:
        item = {
            "universe": {"path": str(universe), "hash": file_hash(universe)},
            "seeds": {},
        }
        for seed in seeds:
            resources = {}
            for template in CORE:
                value = {**artifact([], template), "partition": partition, "seed": seed}
                path = tmp_path / f"{partition}-{template}-{seed}.json"
                atomic_json(path, value)
                resources[template] = {"path": str(path), "hash": file_hash(path)}
            item["seeds"][str(seed)] = resources
        config["partitions"][partition] = item
    with patch(
        "evaluation.detection_metrics.load_ground_truth",
        return_value=({}, {}),
    ):
        report = run_qualification(config)
    assert all(r["status"] == "incomplete" for r in report["reports"].values())
    assert not {"templates", "registry_hash", "admitted"} & report.keys()
    assert report["status"] == "evidence_only_awaiting_admission_decision"


def test_row_digest_preserves_full_canonical_hash_and_reuses_input_encoding():
    from storage import canonical
    from evaluation.detection_metrics import _row_digest_factory

    shared = ["edge:中文", 'edge:"\\', "edge:换\n行"]
    rows = [
        {**row(["node:a"], score=1e-9), "required_edge_ids": shared},
        {**row(["node:b"], score=-0.0), "required_edge_ids": shared},
        {**row(["node:c"]), "required_edge_ids": list(shared)},
        {**row(["node:d"]), "required_edge_ids": shared},
    ]
    encode_calls = []

    def record(value):
        if isinstance(value, list) and value == shared:
            encode_calls.append(value)
        return canonical(value)

    digest_row = _row_digest_factory()
    with patch("evaluation.detection_metrics.canonical", side_effect=record):
        actual = [digest_row(value) for value in rows]
    assert actual == [digest(value) for value in rows]
    assert len(encode_calls) == 3
