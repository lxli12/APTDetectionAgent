"""仅在完整 Agent 调查及评价成功后关闭当前 AutoDL 实例。"""

from pathlib import Path
import argparse
import json
import os
import subprocess

from env.trace import investigation_completed


def completion_reason(job, output):
    """退出码0也可能是预算停止，必须检查语义完成状态。"""
    try:
        if any(
            (job / "logs" / name).read_text().strip() != "0"
            for name in ("agent.exit", "evaluation.exit")
        ):
            return "execution_or_evaluation_failed"
        manifest = json.loads(
            (
                output
                / ("run.json" if (output / "run.json").exists() else "manifest.json")
            ).read_text()
        )
        if manifest.get("termination_reason") != "stream_exhausted":
            return "stream_not_completed"
        if not investigation_completed(manifest):
            return "run_not_completed"
        metrics = json.loads((output / "metrics.json").read_text())
        if not metrics or (
            (output / "run.json").exists()
            and metrics.get("evaluation_status") != "complete"
        ):
            return "evaluation_missing"
        if not any(
            (output / name).is_file()
            for name in ("investigation.json", "final_alerts.json")
        ):
            return "alerts_missing"
    except (OSError, ValueError):
        return "results_not_ready"
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Check completed Agent evaluation before authorized shutdown"
    )
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Shut down the instance; the default only checks readiness",
    )
    args = parser.parse_args()
    reason = completion_reason(args.job, args.output)
    if reason:
        print("Shutdown withheld: " + reason, flush=True)
        return 2
    print("Complete stream and evaluation saved; shutdown eligible.", flush=True)
    if args.execute:
        os.sync()
        # AutoDL 官方容器关机入口：关闭实例，不释放或删除实例。
        subprocess.run(["/bin/bash", "/usr/bin/shutdown"], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
