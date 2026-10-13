# 回归测试：设计审查发现的节点粒度与信用掩码回归问题。
"""Regression cases identified by design review; runtime execution pending audit closure."""

import pytest
from env.schemas import AnomalyCard
from config import DetectorSpec
from config import CANDIDATE_METADATA
from learning.dec_grpo import evidence_credit


# 验证进程节点使用声明的节点级粒度。
def test_process_node_uses_documented_node_granularity():
    assert CANDIDATE_METADATA["nodlink_process_reconstruction"]["granularity"] == "node"
    assert (
        "process"
        not in AnomalyCard.model_json_schema()["properties"]["granularity"]["enum"]
    )
    assert (
        "process"
        not in DetectorSpec.model_json_schema()["properties"]["output_granularity"][
            "enum"
        ]
    )


# 验证决策信用计算拒绝截断的可训练掩码。
def test_dec_credit_rejects_truncated_trainable_mask():
    for mask in ([True], [True, True, True], [1, 0]):
        with pytest.raises(ValueError, match="align"):
            evidence_credit(
                [0.0, 1.0], [[], []], [[], []], [[], []], [[], []], trainable=mask
            )
