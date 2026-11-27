"""维护 Agent 已选择的调查焦点；新唤醒任务由目录交付。"""


from apt_detection_agent.environment.schemas import TERMINAL_CASE_STATUSES


def task_ready(task, now):
    return task["state"] == "ready"  # 时间和实体条件均由 wake 匹配并记录具体依据。


def current_task(memory, cid, now):
    tasks = [
        t for t in memory.tasks.values() if t["case_id"] == cid and task_ready(t, now)
    ]
    preferred = memory.cases[cid].get("current_task_id")
    return next((t for t in tasks if t["task_id"] == preferred), None)


class Scheduler:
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
