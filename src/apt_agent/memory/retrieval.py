"""实际选择案件与当前问题；最新结果完整交付，不做第二次选卡。"""

# 模块关系：先判断任务 readiness，再在案件内选择当前任务，最后选择焦点案件；此模块负责实际调度，不执行文本 BM25 检索。

from env.schemas import TERMINAL_CASE_STATUSES


# 用途：判断任务是否 ready，或时间唤醒条件是否已到；实体唤醒由触发索引处理。
# 输入：task：一次调查任务，包含数据边界、身份、工具限制与总预算。
#       now：当前允许公开数据的 UTC 纳秒上界，右端不含。
# 返回：bool；ready 或时间条件已到返回 True，实体条件须先由 wake 置 ready。
def task_ready(task, now):
    if task["state"] == "ready":
        return True
    if task["state"] != "waiting":
        return False
    from apt_agent.validation import utc_ns

    wake = task["wake"]
    if "after" in wake:
        return now >= utc_ns(wake["after"])
    return False  # 实体活动由 MemoryController.wake 实际匹配后变为 ready。


# 用途：在指定案件可执行任务中优先返回 current_task_id 对应项，否则使用首个可执行项。
# 输入：memory：调查记忆控制器或其受限视图。
#       cid：现有调查案件标识。
#       now：当前允许公开数据的 UTC 纳秒上界，右端不含。
# 返回：可执行任务字典，若无可执行项返回 None。
def current_task(memory, cid, now):
    tasks = [
        t for t in memory.tasks.values() if t["case_id"] == cid and task_ready(t, now)
    ]
    preferred = memory.cases[cid].get("current_task_id")
    return next(
        (t for t in tasks if t["task_id"] == preferred), tasks[0] if tasks else None
    )


# 类型职责：实际选择当前焦点案件；任务 readiness 与案件优先级共同决定候选。
class Scheduler:
    # 用途：从未关闭且可继续调查的案件中保留有效焦点，否则按优先级、复查时间和 ID 选择。
    # 输入：memory：调查记忆控制器或其受限视图。
    #       now：当前允许公开数据的 UTC 纳秒上界，右端不含。
    # 返回：选中的 case_id；没有候选时返回 None，不直接改写 memory.focus。
    def select(self, memory, now):
        cases = [
            c
            for c in memory.cases.values()
            if c["status"] not in TERMINAL_CASE_STATUSES
        ]
        cases = [
            c
            for c in cases
            if current_task(memory, c["case_id"], now)
            or not any(
                t["case_id"] == c["case_id"] and t["state"] == "waiting"
                for t in memory.tasks.values()
            )
        ]
        if memory.focus in {c["case_id"] for c in cases}:
            return memory.focus
        return (
            min(cases, key=lambda c: (-c["priority"], c["last_review"], c["case_id"]))[
                "case_id"
            ]
            if cases
            else None
        )
