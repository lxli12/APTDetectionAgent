# 诊断冷推理与缓存评分的节点见证差异，保留严格身份要求。
"""Explain node witness changes without relaxing execution identity checks."""

import argparse
from collections import Counter
import json
from pathlib import Path
from storage import file_hash


# 按节点、批次及可用时间对齐评分并列出结构差异。
def compare_node_rows(cold, cached):
    # 为单节点评分建立唯一键索引并拒绝重复项。
    def index(rows):
        result = {}
        for row in rows:
            nodes = row.get("node_uuids", [])
            if len(nodes) != 1:
                raise ValueError("diagnostic requires singleton node rows")
            key = (nodes[0], row["batch_index"], row["available_ns"])
            if key in result:
                raise ValueError("ambiguous node/batch/availability alignment")
            result[key] = row
        return result

    left, right = index(cold), index(cached)
    counts, changed = Counter(), []
    for key in sorted(left.keys() & right.keys()):
        a, b = left[key], right[key]
        fields = sorted(
            k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k]
        )
        counts.update(fields)
        structural = [k for k in fields if k not in ("score", "percentile")]
        if structural:
            changed.append(
                {
                    "node_uuid": key[0],
                    "batch_index": key[1],
                    "available_ns": key[2],
                    "differences": {
                        k: {
                            "cold": a.get(k),
                            "cached": b.get(k),
                            "cold_present": k in a,
                            "cached_present": k in b,
                        }
                        for k in fields
                    },
                }
            )
    return {
        "diagnostic_only": True,
        "alignment": ["node_uuid", "batch_index", "available_ns"],
        "cold_rows": len(cold),
        "cached_rows": len(cached),
        "cold_only_keys": sorted(left.keys() - right.keys()),
        "cached_only_keys": sorted(right.keys() - left.keys()),
        "matched_rows": len(left.keys() & right.keys()),
        "changed_fields": dict(sorted(counts.items())),
        "structural_changes": changed,
        "strict_identity_equal": left.keys() == right.keys() and not changed,
        "note": "No equivalence/admission decision; missing keys are not silently paired. "
        "Witness changes do not prove floating-point causation. "
        "Alarm and calibration validation require separate frozen artifacts.",
    }


# Independently quantify aligned outcomes without overriding strict identity.
def compare_aligned_outcomes(cold, cached, threshold, calibration):
    import math
    from bisect import bisect_right

    identity = compare_node_rows(cold, cached)
    if (
        not math.isfinite(threshold)
        or not calibration
        or any(not math.isfinite(x) for x in calibration)
        or any(a > b for a, b in zip(calibration, calibration[1:]))
    ):
        raise ValueError("finite threshold and sorted nonempty calibration required")
    if identity["cold_only_keys"] or identity["cached_only_keys"]:
        return {
            "diagnostic_only": True,
            "comparable": False,
            "reason": "unmatched node/batch/availability keys",
            "identity": identity,
        }

    def key(row):
        return (row["node_uuids"][0], row["batch_index"], row["available_ns"])

    left, right = sorted(cold, key=key), sorted(cached, key=key)
    if any(
        not math.isfinite(row[field])
        for row in left + right
        for field in ("score", "percentile")
    ):
        raise ValueError("finite scores and percentiles required")
    pairs = list(zip(left, right))
    return {
        "diagnostic_only": True,
        "comparable": True,
        "identity": identity,
        "threshold": threshold,
        "rows": len(pairs),
        "alarm_changed_rows": sum(
            (a["score"] > threshold) != (b["score"] > threshold) for a, b in pairs
        ),
        "percentile_changed_rows": sum(
            a["percentile"] != b["percentile"] for a, b in pairs
        ),
        "percentiles_valid": all(
            row["percentile"]
            == bisect_right(calibration, row["score"]) / len(calibration)
            for row in left + right
        ),
        "numeric_failed_rows": sum(
            abs(a["score"] - b["score"]) > 1e-8 + 1e-5 * abs(b["score"])
            for a, b in pairs
        ),
        "max_score_difference": max(
            (abs(a["score"] - b["score"]) for a, b in pairs), default=0.0
        ),
    }


# 读取诊断载荷或同目录引用，生成带输入指纹的差异报告。
def audit(path):
    path = Path(path)
    payload = json.loads(path.read_text())
    reference_hash = file_hash(path)
    if "diagnostic_file" in payload:
        name = payload["diagnostic_file"]
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("diagnostic reference must be a same-directory filename")
        path = path.parent / name
        if path.is_symlink():
            raise ValueError("diagnostic reference must not be a symlink")
        payload = json.loads(path.read_text())
    return {
        "input_hash": reference_hash,
        "payload_hash": file_hash(path),
        "window_start_ns": payload["window_start_ns"],
        "window_end_ns": payload["window_end_ns"],
        "detectors": {
            name: compare_node_rows(rows["cold"], rows["cached"])
            for name, rows in payload["detectors"].items()
        },
    }


# 解析诊断输入并在新文件中保存审计结果。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.input)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


# 直接运行本文件时启动命令行入口。
if __name__ == "__main__":
    main()
