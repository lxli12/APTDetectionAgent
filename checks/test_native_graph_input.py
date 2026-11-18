"""实际数据库列形状的原生构图回归；数字索引不能冒充公开 UUID。"""

# 模块关系：夹具与模拟输入 → 调用真实实现 → 核验状态、边界和返回合同；通过检查不代表真实攻击检测效果。

from types import SimpleNamespace

import pytest
import torch

from env.schemas import AGENT_WINDOW_NS, Edge
from preprocessing import graphs
from preprocessing.datasets import date_bounds, fuse_window


# 用途：验证原生整数编号构图不放宽公共事件 ID 合同。
# 输入：tmp_path：pytest 提供的独立临时目录，结束后由测试框架管理。
#       monkeypatch：pytest 替换依赖的夹具，测试结束自动还原。
#       fuse：是否融合窗口内连续同类关系边。
# 返回：None；断言失败抛 AssertionError，缺少声明的依赖时由 pytest 跳过。
@pytest.mark.parametrize("fuse", [True, False])
def test_database_indices_build_native_graph_without_relaxing_public_edge_contract(
    tmp_path, monkeypatch, fuse
):
    start = date_bounds("2018-04-02")[0]
    endpoints = [
        ("155323", "379471", "EVENT_READ"),
        ("155323", "999999", "EVENT_WRITE"),
        ("155323", "379471", "EVENT_READ"),
        ("155323", "379471", "EVENT_WRITE"),
        ("155323", "379471", "EVENT_READ"),
        ("379471", "155323", "EVENT_READ"),
    ]
    # src_node/dst_node 是原始 hash；真实构图端点取 index_id，不能把 hash 当 UUID。
    rows = [
        (
            "raw-source-hash",
            source,
            relation,
            "raw-target-hash",
            target,
            f"event-{i}",
            start + i + 1,
            i,
        )
        for i, (source, target, relation) in enumerate(endpoints)
    ]
    rows += [
        (
            "raw-source-hash",
            "155323",
            "EVENT_READ",
            "raw-target-hash",
            "379471",
            "event-next",
            start + AGENT_WINDOW_NS + 1,
            6,
        )
    ]

    class Cursor:
        # 用途：记录合成数据库查询及参数，模拟游标执行接口。
        # 输入：sql：本测试参数化提供的 sql 场景值，具体取值见对应装饰器或调用点。
        # 返回：None；结果通过本函数中的状态更新、文件写入或调用副作用交付。
        def execute(self, sql):
            assert "timestamp_rec>" in sql and "timestamp_rec<" in sql

        # 用途：返回预设源数据行，供数据库到图编号映射核验。
        # 输入：无外部参数，使用函数内明确构造的测试数据。
        # 返回：rows。
        def fetchall(self):
            return rows

    connection = SimpleNamespace(closed=False)
    connection.close = lambda: setattr(connection, "closed", True)
    monkeypatch.setattr(
        graphs, "init_database_connection", lambda cfg: (Cursor(), connection)
    )
    monkeypatch.setattr(graphs, "get_dates_from_cfg", lambda cfg: ["2018-04-02"])
    monkeypatch.setattr(
        graphs, "get_rel2id", lambda cfg: {"EVENT_READ": 1, "EVENT_WRITE": 2}
    )
    cfg = SimpleNamespace(
        construction=SimpleNamespace(
            mimicry_edge_num=0, fuse_edge=fuse, _graphs_dir=str(tmp_path)
        )
    )
    messages = {
        "155323": ["subject", "synthetic command"],
        "379471": ["file", "/synthetic/input"],
        "999999": ["file", "/synthetic/other"],
    }
    graphs.gen_edge_fused_tw(messages, cfg)
    assert connection.closed
    files = sorted((tmp_path / "graph_2018-04-02").iterdir())
    assert len(files) == 2
    first, second = [torch.load(path, weights_only=False) for path in files]
    assert set(first.nodes) == set(messages)
    assert first.nodes["155323"] == {
        "node_type": "subject",
        "label": "synthetic command",
    }
    # 与相同真实端点双射下的公开 UUID 融合严格同序、同保留事件。
    mapping = {
        "155323": "node:synthetic-process",
        "379471": "node:synthetic-file",
        "999999": "node:synthetic-other",
    }
    public = [
        Edge(
            edge_id=f"edge:{row[5]}:{row[7]:020d}",
            src_uuid=mapping[row[1]],
            dst_uuid=mapping[row[4]],
            relation=row[2],
            event_ns=row[6],
            source_row_key=row[5],
        )
        for row in rows[:6]
    ]
    expected = [edge.edge_id for edge in fuse_window(public, fuse)]
    assert [
        edge["edge_id"] for edge in first.graph["native"]["retained_edges"]
    ] == expected
    assert first.graph["native"]["required_edge_ids"] == [e.edge_id for e in public]
    assert first.graph["native"]["start_ns"] == start
    assert first.graph["native"]["end_ns"] == start + AGENT_WINDOW_NS
    assert second.graph["native"]["start_ns"] == start + AGENT_WINDOW_NS
    assert len(second.edges) == 1
    with pytest.raises(ValueError, match="node:"):
        Edge(
            edge_id="edge:invalid",
            src_uuid="155323",
            dst_uuid="379471",
            relation="EVENT_READ",
            event_ns=start,
            source_row_key="invalid",
        )
