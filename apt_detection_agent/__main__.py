"""公开命令分派入口。"""

from importlib import import_module
import sys

# 按命令加载所属模块；总帮助不加载模型与数据处理依赖。
COMMANDS = {
    "export-universe": ("apt_detection_agent.evaluation.labels", "universe_main"),
    "agent": ("apt_detection_agent.agent.commands", "app"),
    "export-trace": ("apt_detection_agent.agent.commands", "export_app"),
    "evaluate-detectors": (
        "apt_detection_agent.evaluation.metrics",
        "detector_evaluation_main",
    ),
    "qualify-detectors": (
        "apt_detection_agent.evaluation.metrics",
        "qualification_main",
    ),
    "measure": ("apt_detection_agent.evaluation.evaluation", "measure_main"),
    "agent-jobs": ("apt_detection_agent.agent.commands", "agent_jobs_main"),
    "detector": ("apt_detection_agent.detectors.commands", "detectorctl_main"),
    "control": ("apt_detection_agent.environment.commands", "control_main"),
}


def main():
    """将命令分派到所属功能模块，保持统一的包执行入口。"""
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("usage: apt_detection_agent {" + ",".join(COMMANDS) + "} [arguments]")
        return
    action = sys.argv.pop(1)
    if action not in COMMANDS:
        raise SystemExit("unknown command: " + action)
    module, function = COMMANDS[action]
    return getattr(import_module(module), function)()


if __name__ == "__main__":
    raise SystemExit(main())
