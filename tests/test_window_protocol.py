# 回归测试：公共回放时钟的边界、分页和恢复协议。
"""Boundary, paging and resume checks for the sole public replay protocol."""

from dataclasses import fields
import pytest
from env.schemas import AGENT_WINDOW_NS as W, EpisodeTask, Edge, Node
from preprocessing.datasets import Visibility, DatasetAdapter
from env.environment import TimeGatedReplayEngine
from tests.fixtures import FixtureDatasetAdapter


# 构造可覆盖时间边界字段的回放测试任务。
def task(**changes):
    return EpisodeTask(
        run_id="r",
        partition="fixture",
        host="h",
        split_role="agent_train",
        resource_hashes={},
        **{"start_ns": 0, "end_ns": 3 * W, **changes},
    )


# 构造指定纳秒时间的原始事件边。
def edge(identifier, timestamp):
    return Edge(
        edge_id=f"edge:{identifier}",
        src_uuid="node:a",
        dst_uuid="node:b",
        relation="write",
        event_ns=timestamp,
        source_row_key=str(identifier),
    )


# 用两个固定节点和给定事件构造内存数据适配器。
def adapter(edges):
    return FixtureDatasetAdapter(
        "fixture",
        [
            Node(node_uuid="node:a", node_type="subject"),
            Node(node_uuid="node:b", node_type="file"),
        ],
        edges,
    )


# 验证左闭右开窗口正确处理两端事件与空窗口。
def test_half_open_edges_both_boundaries_and_empty_windows():
    data = adapter([edge(1, 0), edge(2, W - 1), edge(3, W), edge(4, 3 * W)])
    replay = TimeGatedReplayEngine(data, task(), page_size=1)
    first = replay.advance()
    assert first["new_edges"] == 2 and first["visible_until_exclusive"] == W
    assert replay.edges == {"edge:1", "edge:2"}
    assert data.edge("edge:3", replay.visible) is None
    assert replay.advance()["new_edges"] == 1
    empty = replay.advance()
    assert empty["new_edges"] == 0 and empty["window_start"] == 2 * W
    assert replay.advance() is None and replay.done
    assert "edge:4" not in replay.edges
    assert [f.name for f in fields(Visibility)] == ["event_ns"]


# 验证内部数据库分页不产生额外公共子窗口。
def test_internal_pages_never_create_public_subwindows():
    data = adapter([edge(i, 1) for i in range(10003)])
    replay = TimeGatedReplayEngine(data, task(), page_size=127)
    manifest = replay.advance()
    assert manifest["new_edges"] == 10003
    assert replay.sequence == 1 and replay.visible.event_ns == W
    assert set(manifest) == {
        "window_start",
        "window_end",
        "visible_until_exclusive",
        "release_sequence",
        "new_nodes",
        "new_edges",
        "edge_type_counts",
        "node_type_counts",
    }


# 验证恢复后下一窗口一致且伪造前沿被拒绝。
def test_resume_same_next_window_and_reject_forged_frontier():
    data = adapter([edge(1, 0), edge(2, W)])
    replay = TimeGatedReplayEngine(data, task())
    replay.advance()
    restored = TimeGatedReplayEngine(data, task(), page_size=1)
    restored.restore(replay.snapshot())
    assert restored.advance() == replay.advance()
    assert restored.snapshot() == replay.snapshot()
    bad = replay.snapshot()
    bad["visible"]["event_ns"] += 1
    with pytest.raises(ValueError, match="frontier"):
        restored.restore(bad)


# 验证仅接受对齐十五分钟边界的任务。
def test_only_aligned_fifteen_minute_episodes_are_accepted():
    for override in (
        {"start_ns": 1},
        {"end_ns": W + 1},
        {"interval_ns": 300_000_000_000},
        {"high_volume_edge_cap": 1},
    ):
        with pytest.raises(ValueError):
            task(**override)


# 验证SQL 在键集分页前过滤右开时间边界。
def test_sql_filters_exclusive_time_before_keyset_pagination():
    # 捕获 SQL 与参数以检查时间过滤和键集分页。
    class Connection:
        # 保存执行参数并返回模拟查询游标。
        def execute(self, sql, params):
            self.sql, self.params = sql, params
            return self

        # 返回空查询结果以避免访问真实数据库。
        def fetchall(self):
            return []

    source = DatasetAdapter.__new__(DatasetAdapter)
    source.date_intervals = [(0, 3 * W)]
    source.relations = ("write",)
    source.connection = Connection()
    source.scan(0, W, (1, "edge:x"), 100)
    assert "e.timestamp_rec >= %s" in source.connection.sql
    assert "e.timestamp_rec < %s" in source.connection.sql
    assert "e.timestamp_rec <= %s" not in source.connection.sql
    assert source.connection.params[:2] == [0, W]


# 验证来源初始化查询失败时关闭连接。
@pytest.mark.parametrize("failure_at", [0, 1, 2, None])
def test_source_initialization_closes_connection_on_query_failure(
    monkeypatch, failure_at
):
    from unittest.mock import Mock
    import psycopg

    connection = Mock()
    responses = [Mock(), Mock(), Mock()]
    responses[1].fetchone.return_value = (False, False, False)
    responses[2].fetchone.return_value = (False,)
    calls = 0

    # 在指定初始化查询位置注入失败并记录调用次数。
    def execute(*args, **kwargs):
        nonlocal calls
        position = calls
        calls += 1
        if position == failure_at:
            raise RuntimeError("database check interrupted")
        return responses[min(position, 2)]

    connection.execute.side_effect = execute
    monkeypatch.setattr(psycopg, "connect", lambda dsn: connection)
    args = ("unused", "fixture", [(0, W)], ["write"], "snapshot", "sha256:" + "0" * 64)
    if failure_at is not None:
        with pytest.raises(RuntimeError, match="database check interrupted"):
            DatasetAdapter(*args)
        connection.close.assert_called_once_with()
    else:
        source = DatasetAdapter(*args)
        connection.close.assert_not_called()
        source.close()
        connection.close.assert_called_once_with()
