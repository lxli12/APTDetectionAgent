#!/usr/bin/env python3
# TEMP-EXPERIMENT: 正式实验前删除或移出主实现；现有中断续跑保留（development/release-cleanup.txt）。
"""Build an exact source receipt for a reviewed runtime-only upgrade.

Run in the source checkout after tests/formatting. No checkpoint, knowledge file,
resource hash, data range, threshold or budget is rewritten by this command.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from storage import digest, file_hash

ALLOWED = {
    "apt_agent/context.py",
    "apt_agent/validation.py",
    "env/schemas.py",
    "env/tools/registry.py",
    "preprocessing/calendar.py",
    "preprocessing/datasets.py",
    "evaluation/system_metrics.py",
    "runtime_metrics.py",
    "apt_agent/agent.py",
    "apt_agent/loop.py",
    "apt_agent/interfaces.py",
    "apt_agent/checkpoint_journal.py",
    "apt_agent/memory/controller.py",
    "env/tools/feedback.py",
    "env/trace.py",
    "env/environment.py",
    "env/tools/server.py",
    "env/tools/executors.py",
    "env/knowledge.py",
    "env/pipeline.py",
    "env/performance.py",
    "env/checkpoint_store.py",
    "env/runtime_compat.py",
    "detectors/service.py",
}


def build(base, compatible_runners=()):
    paths = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", base, "src"], cwd=ROOT, text=True
    ).splitlines()
    old = {
        p[4:]: subprocess.check_output(["git", "show", f"{base}:{p}"], cwd=ROOT)
        for p in paths
        if p.endswith(".py")
    }
    new = {
        str(p.relative_to(ROOT / "src")): p.read_bytes()
        for p in (ROOT / "src").rglob("*.py")
    }
    changed = {p for p in old.keys() | new.keys() if old.get(p) != new.get(p)}
    if changed - ALLOWED:
        raise ValueError(f"unreviewed source changes: {sorted(changed-ALLOWED)}")

    # The only knowledge change is the exact-fingerprint compatibility guard.
    def knowledge_semantics(raw):
        tree = ast.parse(raw)
        tree.body = [
            n
            for n in tree.body
            if not (isinstance(n, ast.FunctionDef) and n.name == "verify_artifact")
        ]
        return ast.dump(tree, include_attributes=False)

    if knowledge_semantics(old["env/knowledge.py"]) != knowledge_semantics(
        new["env/knowledge.py"]
    ):
        raise ValueError("knowledge normalization/retrieval implementation changed")
    hashes = lambda values: {
        p: "sha256:" + hashlib.sha256(v).hexdigest() for p, v in sorted(values.items())
    }
    old_runner = hashes(
        {p: v for p, v in old.items() if p.startswith(("apt_agent/", "env/"))}
    )
    target = hashes(
        {p: v for p, v in new.items() if p.startswith(("apt_agent/", "env/"))}
    )
    additional = {}
    for ref in compatible_runners:
        prior_paths = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", ref, "src"], cwd=ROOT, text=True
        ).splitlines()
        prior = {
            p[4:]: subprocess.check_output(["git", "show", f"{ref}:{p}"], cwd=ROOT)
            for p in prior_paths
            if p.endswith(".py")
        }
        if {
            p for p in old.keys() | prior.keys() if old.get(p) != prior.get(p)
        } - ALLOWED:
            raise ValueError("compatible predecessor includes unaudited source changes")
        commit = subprocess.check_output(
            ["git", "rev-parse", ref], cwd=ROOT, text=True
        ).strip()
        additional[commit] = digest(
            hashes(
                {p: v for p, v in prior.items() if p.startswith(("apt_agent/", "env/"))}
            )
        )
    return {
        "_development_notice": "TEMP-EXPERIMENT: 正式实验前删除此固定版本迁移收据；现有中断续跑保留。详见 development/release-cleanup.txt。",
        "schema_version": 1,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", base], cwd=ROOT, text=True
        ).strip(),
        "source_runner_hash": digest(old_runner),
        "compatible_runner_commits": additional,
        "target_runner_hash": digest(target),
        "source_knowledge_hash": digest(
            {p[4:]: v for p, v in old_runner.items() if p.startswith("env/")}
        ),
        "target_knowledge_hash": digest(
            {p[4:]: v for p, v in target.items() if p.startswith("env/")}
        ),
        "target_sources": target,
        "target_auxiliary_sources": hashes(
            {p: v for p, v in new.items() if not p.startswith(("apt_agent/", "env/"))}
        ),
        "target_prompt_hash": file_hash(ROOT / "prompts/agent.txt"),
        "changed_paths": sorted(changed),
        "scope": "Exact reviewed runtime upgrade; any tool-contract migration is separately recorded. Original model, data selection, detector rules and budgets unchanged. Mixed implementation functional experiment, not a frozen test score.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--compatible-runner", action="append", default=[])
    p.add_argument(
        "--output", type=Path, default=ROOT / "configs/runtime-compatibility.json"
    )
    a = p.parse_args()
    a.output.write_text(
        json.dumps(build(a.base, a.compatible_runner), indent=2, ensure_ascii=False)
        + "\n"
    )
