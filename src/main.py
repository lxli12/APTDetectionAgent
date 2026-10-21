"""公开命令分派入口。"""

from __future__ import annotations

import sys

from apt_agent.commands import agent_jobs_main
from detectors.commands import (
    detectorctl_main,
    detector_evaluation_main,
    detector_measurement_main,
)
from env.commands import build_knowledge_main, control_main


def cli_main():
    from apt_agent.cli import app

    app()


def export_trace_main():
    from apt_agent.cli import export_app

    export_app()


def main():
    """统一入口；Bash只负责环境和启动，YAML保存实验参数。"""

    actions = {
        "agent": cli_main,
        "export-trace": export_trace_main,
        "evaluate-detectors": detector_evaluation_main,
        "measure": detector_measurement_main,
        "agent-jobs": agent_jobs_main,
        "detector": detectorctl_main,
        "control": control_main,
        "knowledge": build_knowledge_main,
    }
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(
            "usage: main.py {agent,agent-jobs,detector,evaluate-detectors,measure,control,knowledge} [arguments]"
        )
        return
    action = sys.argv.pop(1)
    if action not in actions:
        raise SystemExit("unknown command: " + action)
    return actions[action]()


if __name__ == "__main__":
    raise SystemExit(main())
