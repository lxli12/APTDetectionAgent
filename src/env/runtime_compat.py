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
    if value.get("target_prompt_hash") != file_hash(
        source.parent / "prompts/agent.txt"
    ):
        return None
    if digest(actual) != value.get("target_runner_hash"):
        return None
    env_sources = {k[4:]: v for k, v in actual.items() if k.startswith("env/")}
    if digest(env_sources) != value.get("target_knowledge_hash"):
        return None
    return value


def compatible_settings(old, new):
    value = receipt()
    migration = value.get("settings_migration", {}) if value else {}
    if (
        value
        and digest(old) == migration.get("source_settings_hash")
        and digest(new) == migration.get("target_settings_hash")
    ):
        return True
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


# TEMP-EXPERIMENT: 仅供本次中断实验迁移；正式新实验前删除。
def contract_upgrade(task, registry_hash):
    value = receipt()
    upgrade = value.get("contract_upgrade", {}) if value else {}
    if (
        # Cross-policy continuation keeps the original tool resource identity.
        # Authorize only complete task hashes listed in the reviewed receipt;
        # changing a budget, source checkpoint, seed or time bound still fails.
        digest(task.model_dump())
        in {
            upgrade.get("task_hash"),
            *upgrade.get("continuation_task_hashes", []),
        }
        and task.resource_hashes.get("tool_registry")
        == upgrade.get("source_tool_registry")
        and registry_hash == upgrade.get("target_tool_registry")
    ):
        return upgrade
    return None


def registry_matches(task, registry_hash):
    return task.resource_hashes.get("tool_registry") == registry_hash or bool(
        contract_upgrade(task, registry_hash)
    )


# TEMP-EXPERIMENT: 精确匹配已定位的第96窗日期枚举故障，不重试其他工具错误。
def recover_calendar_error(task, registry_hash, counters):
    upgrade = contract_upgrade(task, registry_hash)
    return bool(upgrade and digest(counters) == upgrade.get("failed_counters_hash"))


# TEMP-EXPERIMENT: 正式新实验前删除；仅恢复已复现并修复的案件摘要故障。
def recover_case_digest_error(task, counters):
    value = receipt()
    recovery = value.get("case_digest_error_recovery", {}) if value else {}
    return bool(
        digest(task.model_dump()) == recovery.get("task_hash")
        and digest(counters) == recovery.get("failed_counters_hash")
    )
