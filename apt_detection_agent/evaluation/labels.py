"""管理独立评估的节点总体、真实标签加载与标签覆盖核对。"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

from apt_detection_agent.preprocessing import dataset
from apt_detection_agent.preprocessing.dataset import (
    DatasetAdapter,
    dataset_schema_text,
    date_bounds,
    public_dataset,
    source_TEST as TEST,
    source_TRAIN as TRAIN,
)
from apt_detection_agent.preprocessing.events import source_relations
from apt_detection_agent.utils.artifacts import ArtifactStore
from apt_detection_agent.utils.configuration import project_paths, resolve_root_paths
from apt_detection_agent.utils.storage import (
    atomic_json,
    file_hash,
    require_test_inputs,
)


def universe_main(argv=None):
    """解析公开节点总体导出参数，并保存评估引用文件。"""
    parser = argparse.ArgumentParser(
        description="Export the evaluation universe from a verified raw snapshot"
    )
    parser.add_argument(
        "--source", type=Path, required=True, help="Ready source receipt"
    )
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--artifact-store", type=Path)
    parser.add_argument(
        "--output", type=Path, help="Evaluation universe reference JSON"
    )
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args(argv))))
    paths = project_paths(data_root=args.data_root)
    data_root = paths["data_root"]
    artifact_store = args.artifact_store or paths["data"]["processed"]
    receipt = json.loads(args.source.read_text())
    output = (
        args.output
        or paths["data"]["evaluation_universes"] / f"{receipt['partition']}.json"
    )
    if data_root.resolve() not in output.resolve().parents or output.is_symlink():
        parser.error("--output must be a regular reference file below data_root")
    reference = export_universe(args.source, artifact_store, data_root)
    if output.exists() and json.loads(output.read_text()) != reference:
        raise ValueError(
            "Existing evaluation universe differs; choose a fresh output path"
        )
    atomic_json(output, reference)
    print(json.dumps(reference))


def export_universe(source_path, store_root, data_root):
    """构建不依赖攻击标签的完整节点集合，供独立评估确定节点总体。"""
    root = Path(data_root).resolve()
    store_root = Path(store_root).resolve()
    if root not in store_root.parents:
        raise ValueError("data-disk artifact root required")
    source = json.loads(Path(source_path).read_text())
    partition = source["partition"]
    if partition not in TRAIN or source.get("status") not in {
        "RESTORED_VERIFIED",
        "PARQUET_READY",
    }:
        raise ValueError("ready Agent-Train source receipt required")
    dates = [date_bounds(d) for d in public_dataset(partition)["test_dates"]]
    relations = source_relations(partition)
    identity = {
        "snapshot_id": source["snapshot_id"],
        "partition": partition,
        "dates": dates,
        "relations": relations,
        "implementation_hash": file_hash(__file__),
        "adapter_hash": file_hash(dataset.__file__),
    }
    store = ArtifactStore(store_root)
    key = store.key("mixed_graph_universe", identity, {})
    if store.state(key) == "COMPLETE":
        path, _ = store.read(key)
        return {
            "key": key,
            "path": str(path / "nodes.json"),
            "hash": file_hash(path / "nodes.json"),
        }
    adapter = DatasetAdapter(partition, dates, relations, source["snapshot_id"])
    try:
        with store.build("mixed_graph_universe", identity, {}) as (_, work):
            if dataset_schema_text(partition) != source["schema"]:
                raise ValueError("dataset schema changed")
            nodes, days = set(), []
            for start, end in dates:
                count = collect_day(adapter.connection, start, end, relations, nodes)
                days.append(
                    {"start_ns": start, "end_ns": end, "endpoint_indices": count}
                )
                print(
                    json.dumps(
                        {
                            "partition": partition,
                            "day_completed": start,
                            "unique_nodes_so_far": len(nodes),
                        }
                    ),
                    flush=True,
                )
            if not nodes:
                raise ValueError("complete mixed graph has no nodes")
            atomic_json(work / "nodes.json", sorted(nodes))
            atomic_json(
                work / "scope.json",
                {
                    **identity,
                    "node_count": len(nodes),
                    "days": days,
                    "uses_ground_truth": False,
                    "uses_predictions": False,
                    "source_day_boundary": "open",
                    "replay_window_boundary": "half_open",
                },
            )
    finally:
        adapter.close()
    path, _ = store.read(key)
    return {
        "key": key,
        "path": str(path / "nodes.json"),
        "hash": file_hash(path / "nodes.json"),
    }


def collect_day(connection, start, end, relations, nodes):
    """收集源日内符合关系白名单的端点 UUID，并检查原始索引歧义。"""
    sql = f"WITH endpoints AS (\n        SELECT DISTINCT src_index_id AS index_id FROM event_table e\n        WHERE {DatasetAdapter.SOURCE_DAY_SQL}\n          AND list_contains(?, e.operation)\n        UNION\n        SELECT DISTINCT dst_index_id FROM event_table e\n        WHERE {DatasetAdapter.SOURCE_DAY_SQL}\n          AND list_contains(?, e.operation)\n    ), nodes AS ({DatasetAdapter.NODE_SQL})\n    SELECT e.index_id,n.node_uuid FROM endpoints e\n    LEFT JOIN nodes n ON n.index_id::text=e.index_id"
    indices = set()
    with connection.cursor() as cursor:
        cursor.itersize = 10000
        cursor.execute(sql, [start, end, list(relations)] * 2)
        for index_id, uuid in cursor:
            if uuid is None or not isinstance(uuid, str) or not uuid:
                raise ValueError("source event endpoint has no original UUID")
            if index_id in indices:
                raise ValueError("ambiguous endpoint index across original node tables")
            indices.add(index_id)
            nodes.add("node:" + uuid)
    return len(indices)


def load_label_manifest(root: str | Path) -> dict:
    """读取已有标签清单，核对其分区角色与实验划分一致。"""
    manifest = json.loads((Path(root) / "labels-manifest.json").read_text())
    expected = {
        **dict.fromkeys(TRAIN, "agent_train"),
        **dict.fromkeys(TEST, "agent_test"),
    }
    actual = {p["partition"]: p["split_role"] for p in manifest["partitions"]}
    if actual != expected or len(actual) != len(manifest["partitions"]):
        raise ValueError("label manifest does not match experiment partitions")
    return manifest


def load_ground_truth(implementation_root, partition, expected_manifest=None):
    """读取已有标签清单和 CSV；仅供评估与训练奖励使用。"""
    manifest = load_label_manifest(implementation_root)
    if expected_manifest is not None and manifest != expected_manifest:
        raise ValueError("source/ground-truth manifest changed since experiment freeze")
    matches = [p for p in manifest["partitions"] if p["partition"] == partition]
    if len(matches) != 1:
        raise ValueError("partition is outside the frozen Agent split")
    item = matches[0]
    attacks, starts = {}, {}
    root = Path(implementation_root) / "Ground_Truth" / "orthrus"
    for campaign in item["campaigns"]:
        identifier = campaign["campaign_id"]
        path = (root / identifier).resolve()
        if root.resolve() not in path.parents:
            raise ValueError("ground-truth file path escapes label directory")
        with path.open(newline="") as handle:
            nodes = {f"node:{row[0]}" for row in csv.reader(handle) if row}
        if len(nodes) != campaign["uuid_count"]:
            raise ValueError("ground-truth row count mismatch")
        attacks[identifier] = nodes
        starts[identifier] = campaign["attack_start_ns"]
    return attacks, starts


def preflight_main(argv=None):
    """解析标签覆盖检查参数并保存独立评估报告。"""
    parser = argparse.ArgumentParser(
        description="Prepare and inspect private evaluation labels"
    )
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--expected-manifest", type=Path, required=True)
    parser.add_argument(
        "--universes",
        type=Path,
        required=True,
        help="private JSON partition -> {path,hash}",
    )
    parser.add_argument(
        "--split-role", choices=["agent_train", "agent_test"], default="agent_train"
    )
    parser.add_argument(
        "--excluded-partitions",
        type=Path,
        help="Explicit JSON partition -> reason; never changes the 17/6 split",
    )
    parser.add_argument("--frozen-inventory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.split_role == "agent_test":
        if not args.frozen_inventory:
            parser.error("Agent-Test coverage requires the test input manifest")

        require_test_inputs(args.frozen_inventory)
    result = coverage_report(
        args.upstream,
        json.loads(args.expected_manifest.read_text()),
        json.loads(args.universes.read_text()),
        args.split_role,
        excluded_partitions=(
            json.loads(args.excluded_partitions.read_text())
            if args.excluded_partitions
            else None
        ),
    )
    atomic_json(args.output, result)
    args.output.chmod(0o600)
    return 0 if result["ok"] else 1


def coverage_report(
    upstream,
    expected_manifest,
    universes,
    split_role="agent_train",
    *,
    excluded_partitions=None,
):
    """核对真实攻击节点在评估总体及来源审计中的覆盖范围。"""
    if split_role not in {"agent_train", "agent_test"}:
        raise ValueError("invalid split role")
    required = TRAIN if split_role == "agent_train" else TEST
    excluded = dict(excluded_partitions or {})
    if (
        not set(excluded) <= set(required)
        or set(excluded) & set(universes)
        or any(
            not isinstance(reason, str) or not reason.strip()
            for reason in excluded.values()
        )
        or set(excluded) == set(required)
    ):
        raise ValueError(
            "exclusions require explicit reasons and a nonempty remaining scope"
        )
    selected = set(required) - set(excluded)
    if set(universes) != selected:
        raise ValueError(
            "coverage preflight requires exactly every partition of the requested split"
        )
    rows = []
    # 逐分区核对真实攻击节点与冻结图总体的覆盖。
    for partition in sorted(selected):
        resource = universes[partition]
        path = Path(resource["path"])
        if (
            not path.is_absolute()
            or path.is_symlink()
            or file_hash(path) != resource["hash"]
        ):
            raise ValueError("source graph universe integrity mismatch")
        raw = json.loads(path.read_text())
        if len(raw) != len(set(raw)) or any(not n.startswith("node:") for n in raw):
            raise ValueError("graph universe must contain unique canonical UUIDs")
        universe = set(raw)
        attacks, _ = load_ground_truth(upstream, partition, expected_manifest)
        truth = set().union(*attacks.values()) if attacks else set()
        missing = truth - universe

        mapping_verified = not missing
        proof = resource.get("source_coverage_report")
        if missing and proof:
            proof_path = Path(proof["path"])
            if (
                not proof_path.is_absolute()
                or proof_path.is_symlink()
                or file_hash(proof_path) != proof["hash"]
            ):
                raise ValueError("raw UUID audit integrity mismatch")
            audit = json.loads(proof_path.read_text())
            if (
                audit.get("partition") != partition
                or not audit.get("ok")
                or audit.get("unmapped_nodes") != 0
                or audit.get("gt_nodes") != len(truth)
                or audit.get("outside_mixed_graph") != len(missing)
            ):
                raise ValueError("graph exclusions differ from raw UUID audit")
            mapping_verified = True
        rows.append(
            {
                "partition": partition,
                "universe_hash": resource["hash"],
                "source_nodes": len(universe),
                "gt_nodes": len(truth),
                "unmapped_gt_nodes": 0 if mapping_verified else len(missing),
                "raw_mapping_verified": mapping_verified,
                "excluded_graph_gt_nodes": len(missing),
                "evaluated_gt_nodes": len(truth & universe),
                "ok": mapping_verified,
            }
        )
    ok = all(row["ok"] for row in rows)
    return {
        "ok": ok,
        "split_role": split_role,
        "partitions": rows,
        "excluded_partitions": excluded,
        "declared_partition_count": len(required),
        "verified_partition_count": len(rows),
        "full_split_coverage": ok and not excluded,
        "complete_agent_train": split_role == "agent_train" and ok and not excluded,
        "complete_agent_test": split_role == "agent_test" and ok and not excluded,
    }


def snapshot_audit_main():
    """执行标签来源核验并将含攻击标识的报告写入私有目录。"""
    parser = argparse.ArgumentParser(
        description="Prepare and inspect private evaluation labels"
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if args.output.parent.stat().st_mode & 0o077 or args.output.exists():
        raise PermissionError("fresh evaluator-private output required")
    result = audit(args.source, args.upstream)
    old_umask = os.umask(0o077)
    try:
        atomic_json(args.output, result)
    finally:
        os.umask(old_umask)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "partition",
                    "ok",
                    "gt_nodes",
                    "unmapped_nodes",
                    "outside_mixed_graph",
                )
            }
        )
    )
    return 0 if result["ok"] else 1


def audit(source_path, upstream):
    """核对攻击 UUID 的原始节点映射及其在公开混合图中的可见性。"""
    source = json.loads(Path(source_path).read_text())
    partition = source["partition"]
    if partition not in TRAIN or source.get("status") not in {
        "RESTORED_VERIFIED",
        "PARQUET_READY",
    }:
        raise ValueError("ready official training dataset receipt required")
    manifest = load_label_manifest(upstream)
    attacks, _ = load_ground_truth(upstream, partition, manifest)
    raw = sorted(n.removeprefix("node:") for nodes in attacks.values() for n in nodes)
    raw = sorted(set(raw))
    dates = [date_bounds(day) for day in public_dataset(partition)["test_dates"]]
    relations = source_relations(partition)
    adapter = DatasetAdapter(partition, dates, relations, source["snapshot_id"])
    started = time.perf_counter()
    try:
        connection = adapter.connection
        if dataset_schema_text(partition) != source["schema"]:
            raise ValueError("dataset schema differs from source receipt")
        intervals = " OR ".join(DatasetAdapter.SOURCE_DAY_SQL for _ in dates)

        branches = [
            f"(SELECT 1 FROM event_table e WHERE e.{endpoint}=n.index_id::text "
            f"AND list_contains(?, e.operation) AND ({intervals}) "
            "ORDER BY e.timestamp_rec LIMIT 1)"
            for endpoint in ("src_index_id", "dst_index_id")
        ]
        sql = f"""WITH nodes AS ({adapter.NODE_SQL})
            SELECT n.node_uuid, EXISTS ({' UNION ALL '.join(branches)})
            FROM nodes n WHERE list_contains(?, n.node_uuid)"""
        found, incident = set(), set()
        for start in range(0, len(raw), 100):
            rows = connection.execute(
                sql,
                [
                    *([relations, *[x for pair in dates for x in pair]] * 2),
                    raw[start : start + 100],
                ],
            ).fetchall()
            for uuid, in_graph in rows:
                if uuid in found:
                    raise ValueError("GT UUID has ambiguous node-table identity")
                found.add(uuid)
                if in_graph:
                    incident.add(uuid)
        campaigns = [
            {
                "campaign_id": key,
                "gt_nodes": len(nodes),
                "mapped_nodes": sum(n.removeprefix("node:") in found for n in nodes),
                "mixed_graph_nodes": sum(
                    n.removeprefix("node:") in incident for n in nodes
                ),
            }
            for key, nodes in sorted(attacks.items())
        ]
        return {
            "partition": partition,
            "split_role": "agent_train",
            "scope": "all_ground_truth_UUIDs_in_official_mixed_graph",
            "snapshot_id": source["snapshot_id"],
            "schema_verified": True,
            "dataset_verified": True,
            "gt_nodes": len(raw),
            "unmapped_nodes": len(set(raw) - found),
            "outside_mixed_graph": len(set(raw) - incident),
            "campaigns": campaigns,
            "ok": set(raw) == found,
            "coverage_policy": "raw_UUID_mapping_required_graph_exclusions_reported",
            "elapsed_seconds": time.perf_counter() - started,
            "graph_universe_exported": False,
            "source_day_boundary": "open",
        }
    finally:
        adapter.close()


if __name__ == "__main__":
    if sys.argv[1:2] == ["preflight"]:
        preflight_main(sys.argv[2:])
    elif sys.argv[1:2] == ["snapshot"]:
        sys.argv.pop(1)
        snapshot_audit_main()
    else:
        raise SystemExit("usage: ground_truth {preflight,snapshot} [arguments]")
