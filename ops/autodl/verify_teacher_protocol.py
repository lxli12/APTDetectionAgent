# 用合成输入验证官方双教师协议并记录真实调用版本。
"""Record actual official teacher calls and version provenance, without dataset input."""

import argparse
import json
import os
from pathlib import Path
from datetime import datetime, timezone
import yaml
from storage import atomic_json, digest
from apt_agent.policy import APIClient


# 校验协议与凭据，执行合成教师请求并保存版本回执。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--credentials", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("version receipts are append-only; choose a fresh output")
    if args.credentials.stat().st_mode & 0o077:
        raise PermissionError("teacher credential file must be private")
    protocol = yaml.safe_load(args.protocol.read_text())
    credentials = json.loads(args.credentials.read_text())
    required = {
        "qwen35": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "deepseek4pro": "https://api.deepseek.com",
    }
    if set(protocol["providers"]) != set(required):
        raise ValueError("expected both approved official teachers")
    receipt = {
        "schema_version": 1,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_hash": digest(protocol),
        "purpose": "synthetic_json_preflight_not_trajectory",
        "providers": {},
    }
    # 对每个官方教师发送合成请求并记录实际版本来源。
    for family, config in protocol["providers"].items():
        if config["base_url"].rstrip("/") != required[family]:
            raise ValueError("endpoint is not the approved official provider")
        os.environ[config["api_key_env"]] = credentials[config["api_key_env"]]
        client = APIClient(**config)
        result = client.act(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": 'Return exactly this JSON object: {"probe":"ok"}. Do not add text.',
                    }
                ]
            },
            [],
        )
        row = {
            "model": config["model"],
            "endpoint": config["base_url"],
            "policy_hash": client.policy_hash,
            "provider_metadata": result["provider_metadata"],
            "usage": result["usage"],
            "json_probe_passed": result["decision"] == {"probe": "ok"},
        }
        receipt["providers"][family] = row
        atomic_json(args.output, receipt)
        if not row["json_probe_passed"]:
            raise ValueError("teacher returned a mismatched/incomplete synthetic probe")
    receipt["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    receipt["complete"] = True
    atomic_json(args.output, receipt)
    print(
        json.dumps(
            {
                "complete": True,
                "receipt_hash": digest(receipt),
                "providers": list(receipt["providers"]),
            }
        )
    )


if __name__ == "__main__":
    main()
