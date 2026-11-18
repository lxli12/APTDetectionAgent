"""评价专用标签、攻击范围与标注对齐。"""

# 模块关系：独立评价链路：读取已保存运行及必要标签 → 对齐评价范围 → 计算指标并写出报告；本模块的标签与结果不得回流调查上下文。

from __future__ import annotations

from pathlib import Path
import argparse
import csv
import json
import os
import sys
import time

from psycopg.conninfo import make_conninfo

from preprocessing.datasets import (
    DatasetAdapter,
    build_split_manifest,
    date_bounds,
    public_dataset,
    source_PIN as PIN,
    source_SOURCE_CONFIG_HASH as SOURCE_CONFIG_HASH,
    source_TEST as TEST,
    source_TRAIN as TRAIN,
    source_relations,
)
from storage import atomic_json, file_hash, require_test_inputs

# 仅为评估或准备进程加载固定版本的真实攻击标签。


# ── 独立加载私有标签 ──
# 用途：按官方配置和指纹读取有效标签及攻击起始时间。
# 输入：implementation_root：原生实现源码目录。
#       partition：数据分区标识；不能与其他分区的资源混用。
#       expected_manifest：调用方预期的来源清单；默认 None。
# 返回：(attacks, starts)。
def load_ground_truth(implementation_root, partition, expected_manifest=None):
    """Load exactly the effective labels pinned by official source configuration.

    This callable is used by the separately permissioned evaluator process.
    Keeping a module separate does NOT establish OS-level isolation; launchers
    must enforce the UID/file/DB grant boundary and run its negative preflight.
    """
    manifest = build_split_manifest(implementation_root)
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
        if (
            root.resolve() not in path.parents
            or file_hash(path) != campaign["file_hash"]
        ):
            raise ValueError("ground-truth file path or checksum mismatch")
        with path.open(newline="") as handle:
            nodes = {f"node:{row[0]}" for row in csv.reader(handle) if row}
        if len(nodes) != campaign["uuid_count"]:
            raise ValueError("ground-truth row count mismatch")
        attacks[identifier] = nodes
        starts[identifier] = campaign["attack_start_ns"]
    return attacks, starts


# 私有核验攻击 UUID 映射及其在固定图总体中的覆盖情况。


# ── 标签覆盖范围 ──
# 用途：比较真实标签、原始节点映射与图事件总体。
# 输入：upstream：本阶段身份与上游依赖身份。
#       expected_manifest：调用方预期的来源清单。
#       universes：评价使用的节点全集或各分区全集。
#       split_role：Agent 训练／测试任务角色，不改变原数据训练／验证／测试日期；默认 'agent_train'。
#       excluded_partitions：不允许进入当前训练或选择的分区；默认 None。
# 返回：字典（ok, split_role, partitions, excluded_partitions, declared_partition_count,
# verified_partition_count, full_split_coverage, complete_agent_train, …。
def coverage_report(
    upstream,
    expected_manifest,
    universes,
    split_role="agent_train",
    *,
    excluded_partitions=None,
):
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
        # Out-of-graph GT is allowed only with a pinned, successful raw-UUID audit.
        # Merely shrinking a universe file must not silently relax coverage.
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


# 用途：解析私有来源参数并生成标签覆盖报告。
# 输入：argv：CLI 参数序列；None 时由 argparse 读取进程参数；默认 None。
# 返回：0 if result['ok'] else 1。
def preflight_main(argv=None):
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


# 核验训练快照中真实攻击节点的原表映射与混合图覆盖。


# ── 来源和快照审计 ──
# 用途：逐项检查标签 UUID 在原始节点和白名单事件中的出现情况。
# 输入：source_path：待读取、写入或核验的路径。
#       credentials：数据库等连接凭据，不写入公开配置。
#       upstream：本阶段身份与上游依赖身份。
#       statement_timeout_ms：数据库查询或导出超时，单位毫秒；默认 600000。
# 返回：字典（partition, split_role, scope, source_receipt_hash, snapshot_id, dump_hash,
# upstream_commit, source_config_hash, schema_verified, read_only_role_…。
def audit(source_path, credentials, upstream, statement_timeout_ms=600000):
    if type(statement_timeout_ms) is not int or statement_timeout_ms <= 0:
        raise ValueError("positive statement timeout required")
    source = json.loads(Path(source_path).read_text())
    partition = source["partition"]
    if (
        partition not in TRAIN
        or source.get("status") != "RESTORED_VERIFIED"
        or source.get("upstream_commit") != PIN
        or source.get("source_config_hash") != SOURCE_CONFIG_HASH
    ):
        raise ValueError("verified official training snapshot required")
    if file_hash(source["dump_path"]) != source["dump_hash"]:
        raise ValueError("source dump differs from restored snapshot receipt")
    auth_path = Path(credentials)
    if auth_path.stat().st_mode & 0o077:
        raise PermissionError("private credential file required")
    auth = json.loads(auth_path.read_text())
    dsn = make_conninfo(
        host="127.0.0.1",
        port=5432,
        dbname=source["database"],
        user=auth["user"],
        password=auth["password"],
        options=f"-c statement_timeout={statement_timeout_ms}",
    )
    manifest = build_split_manifest(upstream)
    attacks, _ = load_ground_truth(upstream, partition, manifest)
    raw = sorted(n.removeprefix("node:") for nodes in attacks.values() for n in nodes)
    raw = sorted(set(raw))
    dates = [date_bounds(day) for day in public_dataset(partition)["test_dates"]]
    relations = source_relations(partition)
    adapter = DatasetAdapter(
        dsn, partition, dates, relations, source["snapshot_id"], source["dump_hash"]
    )
    started = time.perf_counter()
    try:
        connection = adapter.connection
        schema = connection.execute(
            "SELECT table_name,column_name,data_type FROM information_schema.columns "
            "WHERE table_schema='public' ORDER BY table_name,ordinal_position"
        ).fetchall()
        schema_text = "\n".join("|".join(row) for row in schema)
        if schema_text != source["schema"]:
            raise ValueError("snapshot schema differs from restored receipt")
        intervals = " OR ".join(DatasetAdapter.SOURCE_DAY_SQL for _ in dates)
        # Separate endpoint branches let PostgreSQL use each endpoint/time index.
        # A combined OR can choose a full event-table scan for every GT node.
        # Ordered LIMIT preserves existence semantics but also makes the
        # endpoint/time index useful when EXISTS estimates favour an early
        # sequential hit on a very large archive (observed on TRACE).
        branches = [
            f"(SELECT 1 FROM event_table e WHERE e.{endpoint}=n.index_id::text "
            f"AND e.operation=ANY(%s) AND ({intervals}) "
            "ORDER BY e.timestamp_rec LIMIT 1)"
            for endpoint in ("src_index_id", "dst_index_id")
        ]
        sql = f"""WITH nodes AS NOT MATERIALIZED ({adapter.NODE_SQL})
            SELECT n.node_uuid, EXISTS ({' UNION ALL '.join(branches)})
            FROM nodes n WHERE n.node_uuid=ANY(%s)"""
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
            "source_receipt_hash": file_hash(source_path),
            "snapshot_id": source["snapshot_id"],
            "dump_hash": source["dump_hash"],
            "upstream_commit": PIN,
            "source_config_hash": SOURCE_CONFIG_HASH,
            "schema_verified": True,
            "read_only_role_verified": True,
            "gt_nodes": len(raw),
            "unmapped_nodes": len(set(raw) - found),
            "outside_mixed_graph": len(set(raw) - incident),
            "campaigns": campaigns,
            "ok": set(raw) == found,
            "coverage_policy": "raw_UUID_mapping_required_graph_exclusions_reported",
            "statement_timeout_ms": statement_timeout_ms,
            "elapsed_seconds": time.perf_counter() - started,
            "graph_universe_exported": False,
            "source_day_boundary": "open",
        }
    finally:
        adapter.close()


# 用途：读取私有审计参数并保存快照覆盖结果。
# 输入：无显式参数；使用本模块声明的配置或进程参数。
# 返回：0 if result['ok'] else 1。
def snapshot_audit_main():
    parser = argparse.ArgumentParser(
        description="Prepare and inspect private evaluation labels"
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--credentials", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--statement-timeout-ms", type=int, default=600000)
    args = parser.parse_args()
    # Evaluator receipts contain campaign IDs and must remain private.
    args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if args.output.parent.stat().st_mode & 0o077 or args.output.exists():
        raise PermissionError("fresh evaluator-private output required")
    result = audit(
        args.source, args.credentials, args.upstream, args.statement_timeout_ms
    )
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


if __name__ == "__main__":

    if sys.argv[1:2] == ["preflight"]:
        preflight_main(sys.argv[2:])
    elif sys.argv[1:2] == ["snapshot"]:
        sys.argv.pop(1)
        snapshot_audit_main()
    else:
        raise SystemExit("usage: ground_truth {preflight,snapshot} [arguments]")
