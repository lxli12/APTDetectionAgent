# 回归测试：跨日期完整图总体及原始节点身份。
"""Regression checks for the fixed evaluation population, without reading GT."""

import pytest
from preprocessing.datasets import collect_day
from preprocessing.datasets import source_relations


# 用内存结果模拟节点总体查询连接。
class Connection:
    # 初始化 Connection 的依赖与内部状态。
    def __init__(self, rows=(), boundary=0):
        self.rows, self.boundary, self.calls = rows, boundary, []

    # 记录 SQL 与参数并返回自身作为查询结果。
    def execute(self, sql, params):
        self.calls.append((sql, params))
        return self

    # 返回测试所需的单行查询结果。
    def fetchone(self):
        return (self.boundary,)

    # 返回可迭代的模拟数据库游标。
    def cursor(self, name):
        assert name == "graph_universe_day"
        return self

    # 返回模拟连接供上下文管理器使用。
    def __enter__(self):
        return self

    # 提供无需关闭真实连接的上下文退出接口。
    def __exit__(self, *args):
        return False

    # 迭代预设的节点总体查询结果。
    def __iter__(self):
        return iter(self.rows)


# 验证跨日累计完整图总体中的原始 UUID。
def test_population_accumulates_original_uuid_across_days():
    nodes = {"node:previous"}
    conn = Connection([("1", "original-src"), ("2", "original-dst")])
    assert collect_day(conn, 100, 200, ["EVENT_READ"], nodes) == 2
    assert nodes == {"node:previous", "node:original-src", "node:original-dst"}
    sql, params = conn.calls[-1]
    assert "(e.src_index_id),(e.dst_index_id)" in sql
    assert "LEFT JOIN nodes" in sql
    assert params == (100, 200, ["EVENT_READ"])
    assert "ground_truth" not in sql


# 验证缺失或歧义的原始节点身份导致失败。
@pytest.mark.parametrize("rows", [[("1", None)], [("1", "")], [("1", "a"), ("1", "b")]])
def test_missing_or_ambiguous_original_identity_fails(rows):
    with pytest.raises(ValueError):
        collect_day(Connection(rows), 100, 200, ["EVENT_READ"], set())


# 验证源日期排除端点而查询窗口保持左闭右开。
def test_source_day_is_open_but_query_window_remains_half_open():
    from preprocessing.datasets import DatasetAdapter

    conn = Connection([])
    collect_day(conn, 100, 200, ["EVENT_READ"], set())
    assert DatasetAdapter.SOURCE_DAY_SQL in conn.calls[-1][0]
    assert "e.timestamp_rec > %s" in conn.calls[-1][0]
    adapter = object.__new__(DatasetAdapter)
    adapter.date_intervals = [(0, 1000)]
    adapter.relations = ["EVENT_READ"]

    # 提供返回空事件列表的查询连接替身。
    class QueryConnection(Connection):
        # 返回空结果以检查查询条件构造。
        def fetchall(self):
            return []

    adapter.connection = QueryConnection()
    adapter.scan(100, 200)
    sql, args = adapter.connection.calls[-1]
    assert "e.timestamp_rec >= %s" in sql
    assert DatasetAdapter.SOURCE_DAY_SQL in sql
    assert args[:5] == [100, 200, ["EVENT_READ"], 0, 1000]


# 验证关系词表排除 CADETS 已过滤事件类型。
def test_relation_vocabulary_excludes_known_cadets_filtered_events():
    rels = source_relations("CADETS_E3")
    assert "EVENT_READ" in rels
    assert not {"EVENT_FORK", "EVENT_ACCEPT", "EVENT_EXIT"} & set(rels)
    with pytest.raises(ValueError):
        source_relations("unknown")
