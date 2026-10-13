# 提供仅供本地合同测试使用的合成数据、环境和审阅回执。
"""Private local contract fixtures; excluded from production distribution."""

from storage import digest


# 用显式小型图数据模拟只读数据适配器。
class FixtureDatasetAdapter:
    """Small explicit test fixture, never accepted by production preflight."""

    production = False

    # 初始化 FixtureDatasetAdapter 的依赖与内部状态。
    def __init__(self, partition, nodes, edges):
        self.partition = partition
        self.nodes = {n.node_uuid: n for n in nodes}
        self.edges = sorted(edges, key=lambda e: (e.event_ns, e.edge_id))
        self.relations = sorted({e.relation for e in edges})

    # 按时间和游标筛选合成事件并限制返回数量。
    def scan(self, start, end, after=None, limit=100):
        return [
            e
            for e in self.edges
            if start <= e.event_ns < end
            and (after is None or (e.event_ns, e.edge_id) > after)
        ][:limit]

    # 按可见性、方向、关系和游标筛选合成事件。
    def query(
        self,
        visible,
        start,
        end,
        seeds=None,
        direction="both",
        relations=(),
        after=None,
        limit=100,
    ):
        return [
            e
            for e in self.edges
            if start <= e.event_ns < end
            and visible.allows(e)
            and (after is None or (e.event_ns, e.edge_id) > after)
            and (not relations or e.relation in relations)
            and (
                seeds is None
                or (direction in ("both", "forward") and e.src_uuid in seeds)
                or (direction in ("both", "backward") and e.dst_uuid in seeds)
            )
        ][:limit]

    # 仅在节点参与可见事件时返回其记录。
    def node(self, uuid, visible):
        if not any(
            visible.allows(e) and uuid in (e.src_uuid, e.dst_uuid) for e in self.edges
        ):
            raise ValueError("entity is not visible")
        return self.nodes[uuid]

    # 查找指定标识的可见合成事件。
    def edge(self, edge_id, visible):
        return next(
            (e for e in self.edges if e.edge_id == edge_id and visible.allows(e)), None
        )

    # 提供无需释放外部资源的测试关闭接口。
    def close(self):
        pass


# 构建包含合成节点、事件和检测评分的测试环境。
def fixture_environment():
    """Explicit synthetic contract exercise, never a substitute for real data."""
    from env.schemas import EpisodeTask, Node, Edge
    from detectors.service import FrozenDetectorRegistry
    from env.environment import APTStreamEnv

    nodes = [
        Node(node_uuid=f"node:{i}", node_type="subject" if i == 0 else "file")
        for i in range(4)
    ]
    edges = [
        Edge(
            edge_id=f"edge:{i}",
            src_uuid="node:0",
            dst_uuid=f"node:{i}",
            relation="EVENT_WRITE",
            event_ns=i * 1_000_000_000,
            source_row_key=str(i),
        )
        for i in range(1, 4)
    ]
    rows = [
        {
            "event_ns": edge.event_ns,
            "available_ns": edge.event_ns,
            "required_edge_ids": [edge.edge_id],
            "node_uuids": [edge.src_uuid, edge.dst_uuid],
            "edge_ids": [edge.edge_id],
            "score": 1.0,
            "percentile": 1.0,
        }
        for edge in edges
    ]
    artifact = {
        "partition": "fixture",
        "rows": rows,
        "score_hash": digest(rows),
        "threshold": 0.5,
    }
    manager = FrozenDetectorRegistry("fixture", {"velox_edge_semantic": artifact})
    env = APTStreamEnv(FixtureDatasetAdapter("fixture", nodes, edges), manager)
    task = EpisodeTask(
        run_id="fixture-smoke",
        partition="fixture",
        host="fixture-host",
        split_role="agent_train",
        start_ns=0,
        end_ns=1_800_000_000_000,
        resource_hashes={
            "tool_registry": env.registry.hash,
            "detector_registry": manager.hash,
        },
    )
    return env, task


# 生成隔离测试使用的合成审阅回执字段。
def fixture_review_fields():
    """Synthetic review receipt for isolated contract/optimizer tests only."""
    from learning.trajectory_generation.filter import review_packet, pending_receipt

    manifest = {
        "source_span_hashes": ["sha256:fixture-span"],
        "quality_policy_hash": "sha256:fixture-quality",
    }
    candidate = {
        "trajectory_id": "fixture",
        "run_path": "/fixture",
        "teacher": {"family": "fixture"},
        "quality": {"primary_type": "fixture"},
        "spans": [{"span_hash": "sha256:fixture-span"}],
    }
    packet = review_packet([candidate], manifest, count=1)
    receipt = pending_receipt(packet)
    receipt.update(
        reviewer="fixture-not-real-human-approval",
        reviewed_at_utc="2026-01-01T00:00:00+00:00",
    )
    receipt["decisions"][0]["verdict"] = "approve"
    return {**manifest, "trajectory_review": {"packet": packet, "receipt": receipt}}
