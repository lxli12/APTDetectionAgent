"""版本化调查记录及其可重建读视图；原始观察由不可变卡片仓库保存。"""

# 模块关系：当前四类调查读视图 → 仅追加变化版本与哈希链；恢复时反向校验版本记录并重建读视图。原始工具证据由事件／卡片存储负责。

import copy

from storage import digest

MAPPINGS = (
    "cases",
    "alerts",
    "notes",
    "tasks",
)


# 用途：对比当前读视图与最后版本，仅为改变或删除的对象追加哈希链接版本。
# 输入：records：当前操作的记录序列；是否为图事件或轨迹事件由所属模块决定。
#       state：已捕获的运行状态或待恢复快照。
#       source：来源对象／源实体与目标实体，具体结构由调用点决定。
#       event_time：事件时间或版本记录关联的数据时间，UTC 整数纳秒。
# 返回：None；仅把实际变化追加到传入 records 列表，不覆盖旧版本。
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


# 用途：验证版本序号、前序哈希和内容哈希后重建四类调查记录的当前视图。
# 输入：records：当前操作的记录序列；是否为图事件或轨迹事件由所属模块决定。
# 返回：cases、alerts、notes、tasks 四个映射；链损坏时抛 ValueError。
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
