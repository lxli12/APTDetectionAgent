"""公开命令分派入口。"""


from importlib import import_module
import sys

# 命令边界加载所属可选依赖，帮助信息与远程 Agent 不加载训练库。
COMMANDS = {
    "agent": ("apt_detection_agent.agent.cli", "app"),
    "export-trace": ("apt_detection_agent.agent.cli", "export_app"),
    "evaluate-detectors": ("apt_detection_agent.evaluation.detection_metrics", "detector_evaluation_main"),
    "qualify-detectors": ("apt_detection_agent.evaluation.detection_metrics", "qualification_main"),
    "measure": ("apt_detection_agent.evaluation.system_metrics", "measure_main"),
    "agent-jobs": ("apt_detection_agent.agent.commands", "agent_jobs_main"),
    "detector": ("apt_detection_agent.detectors.commands", "detectorctl_main"),
    "control": ("apt_detection_agent.environment.commands", "control_main"),
}


def main():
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
