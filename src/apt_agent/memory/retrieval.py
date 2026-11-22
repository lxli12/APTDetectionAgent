"""维护 Agent 已选择的调查焦点；新唤醒任务由目录交付。"""

# 模块关系：检查任务状态 → 核对已选任务 → 保留有效焦点；不替 Agent 选择其他案件，也不执行检索。

from env.schemas import TERMINAL_CASE_STATUSES


# 用途：读取已由 wake 更新的任务状态，不自行推断是否满足唤醒条件。
# 输入：task：持久调查任务，包含 state；now 保持调度接口的公开时间参数。
#       now：当前允许公开数据的 UTC 纳秒上界，右端不含。
# 返回：bool；只有 ready 状态返回 True。
def task_ready(task, now):
    return task["state"] == "ready"  # 时间和实体条件均由 wake 匹配并记录具体依据。


# 用途：返回指定案件中 Agent 已选择且处于 ready 状态的任务。
# 输入：memory：调查记忆控制器或其受限视图。
#       cid：现有调查案件标识。
#       now：当前允许公开数据的 UTC 纳秒上界，右端不含。
# 返回：可执行任务字典，若无可执行项返回 None。
def current_task(memory, cid, now):
    tasks = [
        t for t in memory.tasks.values() if t["case_id"] == cid and task_ready(t, now)
    ]
    preferred = memory.cases[cid].get("current_task_id")
    return next((t for t in tasks if t["task_id"] == preferred), None)


# 类型职责：保留有效调查焦点，不自动切换到其他 ready 任务。
class Scheduler:
    # 用途：保留未关闭且可继续调查的当前案件；否则返回 None，等待 Agent 选择。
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
        return None  # 其他 ready 任务通过目录交付，由 Agent 明确选择。
