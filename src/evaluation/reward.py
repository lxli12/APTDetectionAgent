"""训练奖励计算与独立奖励服务。"""

from __future__ import annotations

from pathlib import Path
import argparse
import json
import os
import socket
import struct

from evaluation.ground_truth import load_ground_truth
from evaluation.investigation_metrics import maximum_weight_matching
from evaluation.report import read_completed_run
from storage import atomic_json, canonical, digest, file_hash

MAX_REQUEST = 16384
MAX_RESPONSE = 4 * 1024 * 1024


def incident_reward(predicted_incidents, attack_node_sets):
    """v3 §11.2 soft Dice/Hungarian reward. Never report as a test metric."""
    predictions = [set(nodes) for nodes in predicted_incidents]
    attacks = [set(nodes) for nodes in attack_node_sets]
    if any(not nodes for nodes in attacks):
        raise ValueError("ground-truth attacks must contain nodes")
    if not attacks:
        return 0.0 if predictions else 1.0
    if not predictions:
        return 0.0
    scores = [
        [2 * len(p & g) / (len(p) + len(g)) for g in attacks] for p in predictions
    ]
    matched = sum(scores[i][j] for i, j in maximum_weight_matching(scores))
    # Equivalent to the harmonic mean of matched/n_pred and matched/n_attack.
    return 2 * matched / (len(predictions) + len(attacks))


def score_provisional_snapshots(
    attack_node_sets, snapshots, decision_count, initial_incidents=()
):
    """Score mutation snapshots and forward-fill unmodified decisions (§11.6).

    decision_index is zero based. Returned potentials include the initial
    value at index 0 and one value per completed decision thereafter. Deltas
    have length decision_count; multiple snapshots at one decision use the
    last snapshot in recorded order. Non-monotonic inputs are rejected.
    """
    if not isinstance(decision_count, int) or decision_count < 0:
        raise ValueError("invalid decision count")
    latest, previous = {}, -1
    for value in snapshots:
        row = value.model_dump(mode="json") if hasattr(value, "model_dump") else value
        index = row["decision_index"]
        if (
            not isinstance(index, int)
            or not 0 <= index < decision_count
            or index < previous
        ):
            raise ValueError("snapshot decision order or range is invalid")
        latest[index] = row["predicted_incidents"]
        previous = index
    potentials = [incident_reward(initial_incidents, attack_node_sets)]
    for index in range(decision_count):
        potentials.append(
            incident_reward(latest[index], attack_node_sets)
            if index in latest
            else potentials[-1]
        )
    return {
        "potentials": potentials,
        "deltas": [after - before for before, after in zip(potentials, potentials[1:])],
    }


def training_signals(run, partition_attacks, universe):
    universe = set(universe)
    if any(
        not isinstance(node, str) or not node.startswith("node:") for node in universe
    ):
        raise ValueError("episode universe requires source UUIDs")
    attacks = [set(nodes) & universe for nodes in partition_attacks.values()]
    attacks = [nodes for nodes in attacks if nodes]
    predictions = [row["predicted_malicious_nodes"] for row in run["alerts"]]
    for prediction in (
        predictions
        + run.get("initial_incidents", [])
        + [nodes for row in run["snapshots"] for nodes in row["predicted_incidents"]]
    ):
        if not set(prediction) <= universe:
            raise ValueError("prediction lies outside the complete episode universe")
    signal = score_provisional_snapshots(
        attacks,
        run["snapshots"],
        len(run["decisions"]),
        run.get("initial_incidents", []),
    )
    result = {
        "run_id": run["manifest"]["task"]["run_id"],
        "policy_hash": run["manifest"]["policy_hash"],
        "source_run_hash": run["source_run_hash"],
        "terminal_reward": incident_reward(predictions, attacks),
        **signal,
    }
    result["signal_hash"] = digest(result)
    return result


def _confined_path(path, root):
    path, root = Path(path), Path(root).resolve(strict=True)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("run requires a confined absolute path")
    resolved = path.resolve(strict=True)
    if resolved == root or root not in resolved.parents:
        raise ValueError("run is outside the registered completed-run root")
    current = path
    while current != root:
        if current.is_symlink():
            raise ValueError("run path cannot contain symlinks")
        current = current.parent
        if current == current.parent and current != root:
            raise ValueError("run path is not below the configured root")
    return resolved


class RewardService:
    def __init__(self, config):
        self.config = config
        self.root = Path(config["run_root"]).resolve(strict=True)
        self.manifest = json.loads(Path(config["expected_manifest"]).read_text())
        self.tasks = {}
        for item in config["authorized_tasks"]:
            task = item["task"]
            if task["split_role"] != "agent_train":
                raise ValueError(
                    "reward service accepts only preregistered Agent-Train tasks"
                )
            identity = digest(task)
            if identity in self.tasks:
                raise ValueError("duplicate registered task")
            path = Path(item["universe_path"])
            if (
                not path.is_absolute()
                or path.is_symlink()
                or file_hash(path) != item["universe_hash"]
            ):
                raise ValueError("coordinator episode-universe integrity mismatch")
            self.tasks[identity] = item
        if not self.tasks:
            raise ValueError("no authorized reward tasks")
        self.scored = {}
        self.attacks = {}

    # 校验预注册任务与已完成运行后返回训练奖励。
    def score(self, path):
        root = _confined_path(path, self.root)
        run = read_completed_run(root)
        task = run["manifest"]["task"]
        item = self.tasks.get(digest(task))
        if item is None:
            raise ValueError("task was not preregistered by the coordinator")
        if run["manifest"].get("production_data") is not True:
            raise ValueError("production reward worker rejects fixture data")
        key = task["run_id"]
        if key in self.scored:
            previous = self.scored[key]
            if previous["source_run_hash"] != run["source_run_hash"]:
                raise ValueError("a completed run cannot be changed and rescored")
            return previous
        universe_path = Path(item["universe_path"])
        if file_hash(universe_path) != item["universe_hash"]:
            raise ValueError("episode universe changed")
        partition = task["partition"]
        if partition not in self.attacks:
            self.attacks[partition], _ = load_ground_truth(
                self.config["upstream"], partition, self.manifest
            )
        result = training_signals(
            run, self.attacks[partition], json.loads(universe_path.read_text())
        )
        self.scored[key] = result
        return result

    # 验证连接身份并循环处理奖励请求。
    def serve(self, path, allowed_uids):
        if not hasattr(socket, "SO_PEERCRED") or os.geteuid() == 0:
            raise ValueError(
                "production evaluator service requires Linux and a non-root evaluator UID"
            )
        allowed = set(allowed_uids)
        if not allowed or 0 in allowed or os.geteuid() in allowed:
            raise ValueError("trainer/teacher must have a distinct non-root UID")
        path = Path(path)
        if not path.is_absolute() or path.exists() or path.is_symlink():
            raise ValueError("socket must be a new absolute path")
        # 绑定私有服务套接字并核对请求进程身份。
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(path))
            os.chmod(path, 0o660)
            server.listen(4)
            try:
                while True:
                    conn, _ = server.accept()
                    with conn:
                        conn.settimeout(300)
                        _, uid, _ = struct.unpack(
                            "3i",
                            conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12),
                        )
                        if uid not in allowed:
                            continue
                        with conn.makefile("rwb") as stream:
                            try:
                                raw = stream.readline(MAX_REQUEST + 1)
                                if not raw or len(raw) > MAX_REQUEST:
                                    raise ValueError("request too large")
                                request = json.loads(raw)
                                if set(request) != {"run"}:
                                    raise ValueError("unsupported reward request")
                                response = {"result": self.score(request["run"])}
                            except (ValueError, KeyError, OSError, TypeError):
                                # Error details could disclose label/resource paths.
                                response = {"error": "rejected_completed_run"}
                            stream.write((canonical(response) + "\n").encode())
                            stream.flush()
            finally:
                path.unlink(missing_ok=True)


def request_reward(socket_path, run, expected_uid):
    if (
        not hasattr(socket, "SO_PEERCRED")
        or not isinstance(expected_uid, int)
        or expected_uid <= 0
        or expected_uid == os.geteuid()
    ):
        raise ValueError("reward client requires Linux and the distinct evaluator UID")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(300)
        conn.connect(str(socket_path))
        _, server_uid, _ = struct.unpack(
            "3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        )
        if server_uid != expected_uid:
            raise ValueError(
                "reward socket is not owned by the expected evaluator process"
            )
        with conn.makefile("rwb") as stream:
            stream.write(
                (canonical({"run": str(Path(run).absolute())}) + "\n").encode()
            )
            stream.flush()
            raw = stream.readline(MAX_RESPONSE + 1)
            if not raw or len(raw) > MAX_RESPONSE:
                raise ValueError("invalid reward response size")
            response = json.loads(raw)
    if set(response) != {"result"}:
        raise ValueError("independent evaluator rejected completed run")
    result = response["result"]
    body = {key: value for key, value in result.items() if key != "signal_hash"}
    if result.get("signal_hash") != digest(body):
        raise ValueError("reward response integrity mismatch")
    return result


def worker_main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate system performance, investigation outcomes and detection delays"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--config", type=Path, required=True)
    serve.add_argument("--socket", type=Path, required=True)
    serve.add_argument("--allowed-uid", type=int, action="append", required=True)
    client = sub.add_parser("client")
    client.add_argument("--socket", type=Path, required=True)
    client.add_argument("--evaluator-uid", type=int, required=True)
    client.add_argument("--run", type=Path, required=True)
    client.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "serve":
        RewardService(json.loads(args.config.read_text())).serve(
            args.socket, args.allowed_uid
        )
    else:
        atomic_json(
            args.output, request_reward(args.socket, args.run, args.evaluator_uid)
        )
