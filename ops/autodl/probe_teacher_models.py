#!/usr/bin/env python3
# 检查官方教师模型列表并可发送不含数据集内容的合成请求。
"""Check official teacher model inventories without sending dataset content."""

import argparse
import json
from pathlib import Path
import urllib.request
import urllib.error
from datetime import datetime, timezone

# 声明官方教师服务地址、凭据字段与预期模型。
PROVIDERS = {
    "qwen35": (
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "DASHSCOPE_API_KEY",
        "qwen3.5-397b-a17b",
    ),
    "deepseek4pro": ("https://api.deepseek.com", "DEEPSEEK_API_KEY", "deepseek-v4-pro"),
}


# 读取教师凭据，探测模型可用性并保存实际响应记录。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--credentials", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--generation",
        action="store_true",
        help="Also send a synthetic JSON request; no dataset content.",
    )
    args = parser.parse_args()
    credentials = json.loads(args.credentials.read_text())
    results = {}
    # 逐提供商核对官方模型列表并保存探测结果。
    for name, (base, key, expected) in PROVIDERS.items():
        request = urllib.request.Request(
            base + "/models",
            headers={
                "Authorization": "Bearer " + credentials[key],
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                body = json.load(response)
            ids = sorted(row["id"] for row in body.get("data", []))
            results[name] = {
                "base_url": base,
                "model_ids": ids,
                "required_model": expected,
                "listed": expected in ids,
                "note": "Inventory is not proof of a successful generation or immutable snapshot.",
            }
            if args.generation and expected in ids:
                options = (
                    {"enable_thinking": False, "temperature": 0.7, "top_p": 0.8}
                    if name == "qwen35"
                    else {
                        "thinking": {"type": "enabled"},
                        "reasoning_effort": "high",
                        "top_p": 0.95,
                    }
                )
                payload = {
                    "model": expected,
                    "messages": [
                        {
                            "role": "user",
                            "content": 'Interface preflight only. Return exactly this JSON object: {"status":"ok"}',
                        }
                    ],
                    "response_format": {"type": "json_object"},
                    "max_tokens": 2048,
                    **options,
                }
                request = urllib.request.Request(
                    base + "/chat/completions",
                    data=json.dumps(payload).encode(),
                    headers={
                        "Authorization": "Bearer " + credentials[key],
                        "Content-Type": "application/json",
                    },
                )
                with urllib.request.urlopen(request, timeout=180) as response:
                    reply = json.load(response)
                choice = reply["choices"][0]
                try:
                    valid = json.loads(choice["message"]["content"]) == {"status": "ok"}
                except (TypeError, ValueError):
                    valid = False
                results[name]["generation"] = {
                    "reported_model": reply.get("model"),
                    "request_id": reply.get("id"),
                    "finish_reason": choice.get("finish_reason"),
                    "usage": reply.get("usage"),
                    "valid_json": valid and choice.get("finish_reason") == "stop",
                    "generation_options": options,
                    "note": "Synthetic connectivity check only; not trajectory or model quality validation.",
                }
        except urllib.error.HTTPError as exc:
            results[name] = {
                "base_url": base,
                "http_status": exc.code,
                "status": "authentication_or_endpoint_error",
            }
        except (OSError, ValueError) as exc:
            results[name] = {
                "base_url": base,
                "status": "probe_failed",
                "error_type": type(exc).__name__,
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"time_utc": datetime.now(timezone.utc).isoformat(), "providers": results},
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                name: {k: v for k, v in row.items() if k != "model_ids"}
                for name, row in results.items()
            }
        )
    )


if __name__ == "__main__":
    main()
