# 回归测试：共享评分输入的单次存储与校验。
import json
import pytest
from storage import write_score_shards, iter_visible_rows


# 验证共享窗口输入只存储一次且内容可验证。
def test_shared_window_inputs_stored_once_and_verified(tmp_path):
    shared = ["edge:" + str(i) for i in range(2000)]
    rows = [
        {
            "event_ns": i,
            "available_ns": 2000,
            "required_edge_ids": shared,
            "score": float(i),
        }
        for i in range(1000)
    ]
    artifact = write_score_shards(tmp_path, rows, max_rows=100)
    inputs = list((tmp_path / "inputs").glob("*.json"))
    assert len(inputs) == 1
    assert sum(p.stat().st_size for p in tmp_path.rglob("*") if p.is_file()) < 500000
    first = json.loads((tmp_path / "scores-000000.jsonl").read_text().splitlines()[0])
    assert "required_edge_ids" not in first
    restored = list(iter_visible_rows(artifact, 2000))
    assert restored == rows
    assert restored[0]["required_edge_ids"] is restored[-1]["required_edge_ids"]
    assert not list(iter_visible_rows(artifact, 1999))
    inputs[0].write_text("[]")
    with pytest.raises(ValueError):
        list(iter_visible_rows(artifact, 2000))
