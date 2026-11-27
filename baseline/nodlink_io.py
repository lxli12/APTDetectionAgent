"""公开进程、文件和网络属性到原始 Sysdig NODLINK 的可审计投影。"""

import ast
from collections import Counter, defaultdict
import hashlib

from baseline.common import SPLITS, readonly_store
from apt_detection_agent.utils.runtime import log_tqdm

from apt_detection_agent.detectors.features.nodlink import project_event


def projected_events(store, role, nodes, coverage, aliases):
    """事件保留原次序；别名只来自实际投影端点，不添加 UUID 到特征。"""
    by_uuid = {n["uuid"]: {**n, "id": int(i)} for i, n in nodes.items()}
    with readonly_store(store) as db:
        split = {bit: name for name, bit in SPLITS.items()}[role]
        total = db.execute(
            "SELECT COUNT(*) FROM edges WHERE role=?", (role,)
        ).fetchone()[0]
        rows = db.execute(
            "SELECT id,src,dst,relation,ns,source_row_key FROM edges WHERE role=? ORDER BY ns,window_id,source_order",
            (role,),
        )
        for eid, source, target, relation, ns, source_row in log_tqdm(
            rows, f"NODLINK {split} events", total=total, unit="event"
        ):
            projected, reason = project_event(
                by_uuid[source], by_uuid[target], relation
            )
            coverage["input_events"] += 1
            coverage[relation + ":" + (reason or "included")] += 1
            if reason:
                continue
            key, row, pairs = projected
            event_aliases = defaultdict(set)
            for native_id, text in pairs:
                hashed = hashlib.md5(text.encode("utf8")).hexdigest()
                aliases[hashed].add(native_id)
                event_aliases[hashed].add(native_id)
            coverage["included_events"] += 1
            yield ns, key, row, {
                "edge_id": eid,
                "source_row_key": source_row,
                "aliases": event_aliases,
            }


def training_prefix(source):
    """执行原训练和 Q80 校准，排除随后依赖测试标签的分析后缀。"""
    tree = ast.parse(source)
    found = 0
    for node in tree.body:
        if (
            not isinstance(node, ast.If)
            or ast.unparse(node.test) != "__name__ == '__main__'"
        ):
            continue
        body = []
        for statement in node.body:
            if isinstance(statement, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "test_data"
                for t in statement.targets
            ):
                break
            body.append(statement)
        else:
            raise ValueError("Pinned NODLINK test-analysis boundary not found")
        if not any(
            isinstance(s, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "anomaly_cutoff" for t in s.targets
            )
            for s in body
        ):
            raise ValueError(
                "Pinned NODLINK calibration is missing before test analysis"
            )
        node.body = body
        found += 1
    if found != 1:
        raise ValueError("Expected one pinned NODLINK training main")
    return ast.fix_missing_locations(tree)


def coverage_dict():
    return Counter(), defaultdict(set)
