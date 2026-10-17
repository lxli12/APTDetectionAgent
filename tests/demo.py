"""合成图上的最小环境/工具示例；不调用模型、数据库或远程 API。"""

import argparse
import json
from pathlib import Path
import yaml
from env.schemas import ToolCall
from tests.fixtures import fixture_environment


def main():
    parser = argparse.ArgumentParser(
        description="Run a synthetic provenance environment example"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().with_name("demo.yaml"),
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    size = config["sample_size"]
    if type(size) is not int or size < 1:
        parser.error("sample_size must be a positive integer")
    env, task = fixture_environment()
    try:
        env.reset(task)
        env.invocation()
        result = env.step(
            ToolCall(
                tool_name="sample_background",
                arguments={
                    "time_range": {"start": task.start_ns, "end": task.interval_ns},
                    "sample_size": size,
                },
            )
        )
        # 使用真实环境/工具实现，只替换数据输入为仓库测试夹具。
        result = env.last_result
        assert result.status == "ok"
        print(
            json.dumps(
                {
                    "example": "synthetic_environment",
                    "status": result.status,
                    "observed_nodes": len(env.observed_nodes),
                    "evidence_cards": len(env.evidence),
                },
                indent=2,
            )
        )
    finally:
        env.adapter.close()


if __name__ == "__main__":
    main()
