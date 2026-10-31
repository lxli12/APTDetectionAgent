"""已发布资源与配置默认值；不依赖领域合同。"""

from pathlib import Path
from functools import lru_cache
import copy
import sys

import yaml

ROOT = Path(__file__).resolve().parent


def resource_root():
    """源码运行和安装包运行共用同一配置/来源清单，不依赖当前工作目录。"""
    candidates = (
        ROOT.parent,
        ROOT / "share/apt_agent",
        ROOT.parent / "share/apt_agent",
        Path(sys.prefix) / "share/apt_agent",
    )
    for root in candidates:
        if (root / "configs/detectors/profiles/default.yml").is_file() and (
            root / "docs/detector-source-manifest.json"
        ).is_file():
            return root
    raise FileNotFoundError(
        "installed detector profiles and source manifest are missing"
    )


@lru_cache(maxsize=1)
def _agent_defaults():
    return yaml.safe_load((resource_root() / "configs/agent.yaml").read_text())[
        "defaults"
    ]


def agent_defaults():
    """返回独立副本；运行配置仍须冻结并记录实际覆盖值。"""
    return copy.deepcopy(_agent_defaults())
