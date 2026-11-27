"""评价、测量及奖励服务命令分派。"""


import sys

from apt_detection_agent.evaluation.report import evaluate_main, report_main
from apt_detection_agent.evaluation.reward import worker_main
from apt_detection_agent.evaluation.system_metrics import measure_main

if __name__ == "__main__":

    if sys.argv[1:2] in (["serve"], ["client"]):
        worker_main()
    elif sys.argv[1:2] == ["measure"]:
        measure_main(sys.argv[2:])
    elif sys.argv[1:2] == ["report"]:
        report_main(sys.argv[2:])
    else:
        evaluate_main()
