"""评价、测量及奖励服务命令分派。"""

# 模块关系：独立评价链路：读取已保存运行及必要标签 → 对齐评价范围 → 计算指标并写出报告；本模块的标签与结果不得回流调查上下文。

import sys

from evaluation.report import evaluate_main, report_main
from evaluation.reward import worker_main
from evaluation.system_metrics import measure_main

if __name__ == "__main__":

    if sys.argv[1:2] in (["serve"], ["client"]):
        worker_main()
    elif sys.argv[1:2] == ["measure"]:
        measure_main(sys.argv[2:])
    elif sys.argv[1:2] == ["report"]:
        report_main(sys.argv[2:])
    else:
        evaluate_main()
