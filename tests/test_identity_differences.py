# 回归测试：节点评分见证差异与严格结构身份。
from copy import deepcopy
import pytest
from tests.helpers.identity_differences import compare_node_rows


# 构造用于比较身份差异的单节点评分行。
def row(node="node:a"):
    return dict(
        node_uuids=[node],
        batch_index=1,
        available_ns=10,
        event_ns=3,
        edge_ids=["edge:a"],
        required_input_ref="sha256:input",
        score=0.5,
        percentile=0.2,
    )


# 验证见证差异仍按严格身份不一致处理。
def test_witness_difference_remains_strict_failure():
    a = row()
    b = deepcopy(a)
    b.update(edge_ids=["edge:b"], event_ns=4, score=0.50000001)
    result = compare_node_rows([a], [b])
    assert result["matched_rows"] == 1
    assert result["strict_identity_equal"] is False
    assert result["changed_fields"] == {"edge_ids": 1, "event_ns": 1, "score": 1}
    assert len(result["structural_changes"]) == 1


# 验证缺失节点不会按数组位置错误配对。
def test_missing_nodes_not_paired_by_position():
    result = compare_node_rows([row()], [row("node:b")])
    assert result["matched_rows"] == 0
    assert result["cold_only_keys"] == [("node:a", 1, 10)]
    assert result["cached_only_keys"] == [("node:b", 1, 10)]
    assert result["strict_identity_equal"] is False


# 验证重复节点对齐键被拒绝。
def test_duplicate_keys_rejected():
    with pytest.raises(ValueError, match="ambiguous"):
        compare_node_rows([row(), row()], [row()])


# 验证输入引用变化仍计为结构差异。
def test_input_reference_change_remains_structural():
    a, b = row(), row()
    b["required_input_ref"] = "sha256:other"
    assert compare_node_rows([a], [b])["strict_identity_equal"] is False


# 验证缺失字段与显式空值被区分。
def test_absent_and_null_fields_are_distinct():
    a, b = row(), row()
    b["extra"] = None
    result = compare_node_rows([a], [b])
    assert result["strict_identity_equal"] is False
    assert (
        result["structural_changes"][0]["differences"]["extra"]["cold_present"] is False
    )


from tests.helpers.identity_differences import compare_aligned_outcomes


def test_aligned_alarm_boundary_despite_changed_witness():
    a, b = row(), row()
    a.update(score=0.5, percentile=0.5)
    b.update(score=0.50000001, percentile=0.5, edge_ids=["edge:b"])
    result = compare_aligned_outcomes([a], [b], 0.5, [0.5, 1.0])
    assert result["identity"]["strict_identity_equal"] is False
    assert result["alarm_changed_rows"] == 1
    assert result["numeric_failed_rows"] == 0
    assert result["percentiles_valid"] is True


def test_aligned_cdf_jump_and_bad_percentile():
    a, b = row(), row()
    a.update(score=0.499999999, percentile=0.0)
    b.update(score=0.5, percentile=0.5)
    result = compare_aligned_outcomes([a], [b], 1, [0.5, 1])
    assert result["percentile_changed_rows"] == 1
    assert result["percentiles_valid"] is True
    b["percentile"] = 0.0
    assert compare_aligned_outcomes([a], [b], 1, [0.5, 1])["percentiles_valid"] is False


def test_unmatched_outcomes_are_not_silently_comparable():
    result = compare_aligned_outcomes([row()], [row("node:b")], 1, [0.5])
    assert result["comparable"] is False
    assert "alarm_changed_rows" not in result


@pytest.mark.parametrize(
    "threshold,calibration", [(float("nan"), [1]), (1, []), (1, [2, 1])]
)
def test_bad_outcome_calibration_rejected(threshold, calibration):
    with pytest.raises(ValueError):
        compare_aligned_outcomes([row()], [row()], threshold, calibration)
