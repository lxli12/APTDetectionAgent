# TEMP-EXPERIMENT: 正式实验前删除或移出主实现；现有中断续跑保留（development/release-cleanup.txt）。
"""Exact, repository-versioned compatibility receipts for runtime-only upgrades.

No user-provided hash override is accepted. All source files must match the
audited target inventory. Dataset, knowledge contents, model, rules and budgets
retain their original resource identities; the trace records the code boundary.
"""

import json
from functools import lru_cache
from pathlib import Path

from storage import digest, file_hash


@lru_cache(maxsize=1)
def receipt():
    source = Path(__file__).resolve().parents[1]
    path = source.parent / "configs/runtime-compatibility.json"
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    actual = {
        str(p.relative_to(source)): file_hash(p)
        for folder in ("apt_agent", "env")
        for p in sorted((source / folder).rglob("*.py"))
    }
    if value.get("schema_version") != 1 or actual != value.get("target_sources"):
        return None
    auxiliary = {
        str(p.relative_to(source)): file_hash(p)
        for p in sorted(source.rglob("*.py"))
        if not str(p.relative_to(source)).startswith(("apt_agent/", "env/"))
    }
    if auxiliary != value.get("target_auxiliary_sources"):
        return None
    if digest(actual) != value.get("target_runner_hash"):
        return None
    env_sources = {k[4:]: v for k, v in actual.items() if k.startswith("env/")}
    if digest(env_sources) != value.get("target_knowledge_hash"):
        return None
    return value


def compatible_settings(old, new):
    value = receipt()
    return bool(
        value
        and old.get("implementation_hash")
        in {
            value["source_runner_hash"],
            *value.get("compatible_runner_commits", {}).values(),
        }
        and new.get("implementation_hash") == value["target_runner_hash"]
        and {k: v for k, v in old.items() if k != "implementation_hash"}
        == {k: v for k, v in new.items() if k != "implementation_hash"}
    )


def compatible_knowledge(old_hash, current_hash):
    value = receipt()
    return bool(
        value
        and old_hash == value["source_knowledge_hash"]
        and current_hash == value["target_knowledge_hash"]
    )
