"""Baseline API 配置读取；密钥只在调用时加载，不进入 YAML 或实验快照。"""

import json
import os
from pathlib import Path


def api_key(config):
    """优先使用环境变量，否则读取用户指定的独立凭据文件。"""
    variable = config["api_key_env"]
    value = os.environ.get(variable)
    if value:
        return value
    filename = config.get("credentials_file")
    if filename:
        path = Path(filename).expanduser()
        if path.stat().st_mode & 0o077:
            raise PermissionError(
                "API credentials file must not be group/world accessible"
            )
        value = json.loads(path.read_text()).get(variable)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError(f"Missing API configuration: {variable}")
