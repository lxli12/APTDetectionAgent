"""环境准备命令。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apt_detection_agent.detectors.training import prepare_normal_reference
from apt_detection_agent.environment.apt_env import build_environment, data_preflight
from apt_detection_agent.environment.tools.registry import default_registry
from apt_detection_agent.utils.configuration import (
    MethodPaths,
    experiment_root,
    agent_root,
    load_yaml,
    resolve_root_paths,
)
from apt_detection_agent.utils.storage import (
    atomic_json,
    digest,
    read_json,
    require_test_inputs,
    resource_inventory,
    verify_input_manifest,
)


def control_main(argv=None):
    """分派环境预检、冻结输入登记、正常参考准备和工具合同导出。"""
    parser = argparse.ArgumentParser(
        description="APT investigation and detector commands"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("preflight")
    command.add_argument("--datasets_name", required=True)
    command.add_argument("--exp_name", required=True)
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
    reference.add_argument("--datasets_name", required=True)
    reference.add_argument("--exp_name", required=True)
    schemas = sub.add_parser("tool-registry")
    schemas.add_argument("--output", type=Path, required=True)
    args = argparse.Namespace(**resolve_root_paths(vars(parser.parse_args(argv))))
    # 分派公开数据准备、预检和输入管理命令。
    if args.command == "preflight":
        root = agent_root(args.datasets_name, args.exp_name)
        config = load_yaml(MethodPaths(root, "agent").results / "config.yaml")
        env, task = build_environment(config["environment"])
        try:
            result = data_preflight(env, task, args.universe_output)
            atomic_json(root / "runtime/environment/preflight.json", result)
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
                for name, path in resolve_root_paths(read_json(args.resources)).items()
            },
        }
        manifest = {**body, "freeze_hash": digest(body)}
        verify_input_manifest(manifest)
        atomic_json(args.output, manifest, indent=2)
        print(manifest["freeze_hash"])
    elif args.command == "check-inputs":
        print(require_test_inputs(args.inventory))
    elif args.command == "prepare-reference":
        config = load_yaml(args.config)
        if config["partition"] != args.datasets_name:
            parser.error("normal reference differs from selected dataset")
        output = (
            experiment_root(args.datasets_name, args.exp_name)
            / "artifacts/shared/normal_profiles.json"
        )
        print(prepare_normal_reference(config, output))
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
