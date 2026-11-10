"""版本化调查记录及其可重建读视图；原始观察由不可变卡片仓库保存。"""

import copy

from storage import digest

MAPPINGS = (
    "cases",
    "hypotheses",
    "gaps",
    "alerts",
    "entities",
    "candidates",
    "notes",
    "tasks",
)


def append_versions(records, state, *, source, event_time):
    latest = {}
    for row in records:
        latest[(row["collection"], row["record_id"])] = row
    for collection in MAPPINGS:
        current = getattr(state, collection)
        previous_ids = {key for name, key in latest if name == collection}
        for key in sorted(previous_ids | set(current)):
            value = current.get(key)
            previous = latest.get((collection, key))
            if previous and previous["value_hash"] == digest(value):
                continue
            row = {
                "sequence": len(records) + 1,
                "collection": collection,
                "record_id": key,
                "version": previous["version"] + 1 if previous else 1,
                "source": source,
                "event_time": event_time,
                "value": copy.deepcopy(value),
                "value_hash": digest(value),
                "previous_hash": records[-1]["hash"] if records else None,
            }
            row["hash"] = digest(row)
            records.append(row)


def rebuild_views(records):
    views = {name: {} for name in MAPPINGS}
    previous = None
    for sequence, row in enumerate(records, 1):
        if (
            row["sequence"] != sequence
            or row["previous_hash"] != previous
            or row["hash"] != digest({k: v for k, v in row.items() if k != "hash"})
            or row["value_hash"] != digest(row["value"])
        ):
            raise ValueError("investigation record integrity mismatch")
        store = views[row["collection"]]
        if row["value"] is None:
            store.pop(row["record_id"], None)
        else:
            store[row["record_id"]] = copy.deepcopy(row["value"])
        previous = row["hash"]
    return views
