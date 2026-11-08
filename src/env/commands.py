"""环境准备与知识构建命令。"""

from __future__ import annotations

from pathlib import Path
import argparse
import json

from env.environment import (
    build_environment as control_build_environment,
    data_preflight,
)
from env.knowledge import (
    build_index,
    identity,
    load_config as build_knowledge_load_config,
    normalize_to_disk,
    verify_artifact,
)
from env.tools.registry import default_registry
from preprocessing.datasets import build_split_manifest, public_partition
from storage import (
    atomic_json,
    canonical,
    digest,
    read_json,
    require_test_inputs,
    resource_inventory,
    verify_input_manifest,
)


def build_knowledge_main():
    parser = argparse.ArgumentParser(
        description="APT investigation and detector commands"
    )
    parser.add_argument("command", choices=["normalize", "index", "verify"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--model-cache", type=Path)
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Explicitly download pinned encoder/reranker into --model-cache during index",
    )
    args = parser.parse_args()
    config = build_knowledge_load_config(args.config)
    if args.output_root:
        config.output_root = args.output_root.resolve()
    if args.download_models and (args.command != "index" or not args.model_cache):
        parser.error("--download-models requires index and an explicit --model-cache")
    # 根据子命令执行规范化、索引构建或已有产物校验。
    if args.command == "normalize":
        result = {
            "normalized_path": str(normalize_to_disk(config)),
            "status": "NORMALIZED",
        }
    elif args.command == "index":
        path = build_index(
            config, cache_dir=args.model_cache, download_models=args.download_models
        )
        result = {
            "artifact_path": str(path),
            "knowledge_manifest_hash": digest(verify_artifact(path)),
            "status": "COMPLETE",
        }
    else:
        path = config.output_root / digest(identity(config))[7:]
        result = {
            "artifact_path": str(path),
            "knowledge_manifest_hash": digest(verify_artifact(path)),
            "status": "COMPLETE",
        }
    print(canonical(result))


def control_main(argv=None):
    parser = argparse.ArgumentParser(
        description="APT investigation and detector commands"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    split = sub.add_parser(
        "split", help="evaluator/preparation-only: fixed source split metadata"
    )
    split.add_argument("--upstream", type=Path, required=True)
    split.add_argument(
        "--output", type=Path, required=True, help="private evaluator manifest"
    )
    split.add_argument("--public-output", type=Path, required=True)
    command = sub.add_parser("preflight")
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument(
        "--universe-output",
        type=Path,
        help="private preparation-only complete graph UUID inventory",
    )
    inputs = sub.add_parser(
        "prepare-inputs", help="record actual test inputs, without stage dependencies"
    )
    inputs.add_argument(
        "--resources", type=Path, required=True, help="JSON name -> absolute path"
    )
    inputs.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("check-inputs")
    check.add_argument("inventory", type=Path)
    reference = sub.add_parser(
        "prepare-reference",
        help="fit auxiliary reference from normal training windows only",
    )
    reference.add_argument("--config", type=Path, required=True)
    reference.add_argument("--output", type=Path, required=True)
    schemas = sub.add_parser("tool-registry")
    schemas.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    # 分派公开数据准备、预检和输入管理命令。
    if args.command == "split":

        manifest = build_split_manifest(args.upstream)
        atomic_json(args.output, manifest)
        args.output.chmod(0o600)
        atomic_json(
            args.public_output,
            {
                "upstream_commit": manifest["upstream_commit"],
                "source_config_hash": manifest["source_config_hash"],
                "partitions": [
                    public_partition(partition) for partition in manifest["partitions"]
                ],
            },
        )
        print("Wrote separate private and public source manifests.")
    elif args.command == "preflight":
        env, task = control_build_environment(read_json(args.config))
        try:
            result = data_preflight(env, task, args.universe_output)
            atomic_json(args.output, result)
            print(
                json.dumps(
                    {key: value for key, value in result.items() if key != "results"}
                )
            )
            return 0 if result["ok"] else 1
        finally:
            env.close()
    elif args.command == "prepare-inputs":

        if args.output.exists():
            raise FileExistsError("use a new input manifest path")
        body = {
            "split_role": "agent_test",
            "resources": {
                name: resource_inventory(path)
                for name, path in read_json(args.resources).items()
            },
        }
        manifest = {**body, "freeze_hash": digest(body)}
        verify_input_manifest(manifest)
        atomic_json(args.output, manifest, indent=2)
        print(manifest["freeze_hash"])
    elif args.command == "check-inputs":

        print(require_test_inputs(args.inventory))
    elif args.command == "prepare-reference":
        from detectors.preparation import prepare_normal_reference

        print(prepare_normal_reference(read_json(args.config), args.output))
    elif args.command == "tool-registry":

        registry = default_registry()
        atomic_json(
            args.output,
            {
                "tool_registry_hash": registry.hash,
                "tools": [value.model_dump() for value in registry.specs.values()],
            },
        )
        print(registry.hash)
    return 0
