"""公开进程、文件和网络属性到原始 Sysdig NODLINK 的可审计投影。"""

import ast
from collections import Counter, defaultdict
import hashlib

from baseline.common import readonly_store

FILE_OPERATIONS = {
    "read",
    "readv",
    "write",
    "writev",
    "fcntl",
    "rmdir",
    "rename",
    "chmod",
}
PROCESS_OPERATIONS = {"clone", "pipe", "fork", "execve"}
NETWORK_OPERATIONS = {"sendmsg", "recvmsg", "recvfrom", "send", "sendto"}


def observed_text(value):
    if value is None or str(value).strip() in {"", "None", "NA", "null"}:
        return None
    return str(value)


def label(node):
    attributes = node["attributes"]
    if node["type"] == "subject":
        return observed_text(attributes.get("cmd")) or observed_text(
            attributes.get("path")
        )
    if node["type"] == "file":
        return observed_text(attributes.get("path"))
    endpoints = []
    for side in ("src", "dst"):
        address = observed_text(attributes.get(side + "_addr"))
        port = observed_text(attributes.get(side + "_port"))
        if address:
            endpoints.append(address + (":" + port if port else ""))
    return "->".join(endpoints) or None


def project_event(source, target, relation):
    operation = relation.removeprefix("EVENT_").lower()
    if operation == "execute":
        operation = "execve"
    if operation in PROCESS_OPERATIONS:
        if source["type"] != "subject" or target["type"] != "subject":
            return None, "missing_parent_or_child_process"
        left, right = source, target
        key = "PROCESS"
    elif operation in FILE_OPERATIONS | NETWORK_OPERATIONS:
        expected = "file" if operation in FILE_OPERATIONS else "netflow"
        if source["type"] == "subject" and target["type"] == expected:
            left, right = source, target
        elif target["type"] == "subject" and source["type"] == expected:
            left, right = target, source
        else:
            return None, "unsupported_endpoint_types"
        key = "FILE" if expected == "file" else "NET"
    else:
        return None, "unsupported_native_operation"
    first, second = label(left), label(right)
    if first is None or second is None:
        return None, "missing_observed_attributes"
    if any(c in value for value in (first, second) for c in ("\n", "\r")):
        return None, "unsupported_multiline_label"
    row = {
        "evt.type": operation,
        "proc.cmdline": second if key == "PROCESS" else first,
        "proc.pcmdline": first if key == "PROCESS" else None,
        "fd.name": None if key == "PROCESS" else second,
    }
    return (key, row, ((left["id"], first), (right["id"], second))), None


def projected_events(store, role, nodes, coverage, aliases):
    """事件保留原次序；别名只来自实际投影端点，不添加 UUID 到特征。"""
    by_uuid = {n["uuid"]: {**n, "id": int(i)} for i, n in nodes.items()}
    with readonly_store(store) as db:
        for eid, source, target, relation, ns, source_row in db.execute(
            "SELECT id,src,dst,relation,ns,source_row_key FROM edges WHERE role=? ORDER BY ns,window_id,source_order",
            (role,),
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
