"""公开命令分派入口。"""

# 模块关系：公开命令分派入口。

from importlib import import_module
import sys

# 命令边界加载所属可选依赖，帮助信息与远程 Agent 不加载训练库。
COMMANDS = {
    "agent": ("apt_agent.cli", "app"),
    "export-trace": ("apt_agent.cli", "export_app"),
    "evaluate-detectors": ("evaluation.detection_metrics", "detector_evaluation_main"),
    "qualify-detectors": ("evaluation.detection_metrics", "qualification_main"),
    "measure": ("evaluation.system_metrics", "measure_main"),
    "agent-jobs": ("apt_agent.commands", "agent_jobs_main"),
    "detector": ("detectors.commands", "detectorctl_main"),
    "control": ("env.commands", "control_main"),
}


# 用途：解析本模块命令行入口，按参数执行对应数据处理／训练／评价流程。
# 输入：无显式参数；使用本模块声明的配置或进程参数。
# 返回：None；或 getattr(import_module(module), function)()。
def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("usage: main.py {" + ",".join(COMMANDS) + "} [arguments]")
        return
    action = sys.argv.pop(1)
    if action not in COMMANDS:
        raise SystemExit("unknown command: " + action)
    module, function = COMMANDS[action]
    return getattr(import_module(module), function)()


if __name__ == "__main__":
    raise SystemExit(main())
