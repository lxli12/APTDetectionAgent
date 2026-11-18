"""训练奖励计算与独立奖励服务。"""

# 模块关系：独立评价链路：读取已保存运行及必要标签 → 对齐评价范围 → 计算指标并写出报告；本模块的标签与结果不得回流调查上下文。

from __future__ import annotations

from pathlib import Path
import argparse
import json
import os
import socket

from env.tools.server import peer_uid, read_json_line, write_json_line
from evaluation.ground_truth import load_ground_truth
from evaluation.investigation_metrics import maximum_weight_matching
from evaluation.report import read_completed_run
from storage import atomic_json, digest, file_hash

MAX_REQUEST = 16384
MAX_RESPONSE = 4 * 1024 * 1024


# 用途：根据攻击集合匹配结果计算训练奖励，不把标签注入调查上下文。
# 输入：predicted_incidents：模型提交的恶意节点集合或按攻击分组的集合。
#       attack_node_sets：独立评价的真实标签／攻击集合，禁止进入 Agent 输入。
# 返回：0.0 if predictions else 1.0；或 0.0；或 2 * matched / (len(predictions) +
# len(attacks))。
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


# 用途：逐个评价轨迹中的暂定恶意节点快照，供动作信用分配。
# 输入：attack_node_sets：独立评价的真实标签／攻击集合，禁止进入 Agent 输入。
#       snapshots：调查过程中的暂定恶意节点状态序列。
#       decision_count：该轨迹的模型决策数量。
#       initial_incidents：续跑开始前已存在的攻击节点判断；默认 ()。
# 返回：字典（potentials, deltas）。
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


# 用途：从评价记录构造策略训练使用的奖励与增量信号。
# 输入：run：当前运行的状态集合或实验目录。
#       partition_attacks：独立评价的真实标签／攻击集合，禁止进入 Agent 输入。
#       universe：评价使用的节点全集或各分区全集。
# 返回：result。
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


# 用途：把请求路径限制在约定训练产物根目录，拒绝越界访问。
# 输入：path：待读取、写入或核验的路径。
#       root：所属组件的根目录或产物存储对象。
# 返回：resolved。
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


# 类型职责：隔离的奖励评价服务；按允许任务和调用身份读取标签，返回训练信号。
class RewardService:
    # 用途：初始化 RewardService 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
    # 返回：None；依赖引用与初始状态保存在实例上。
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

    # 用途：校验预注册任务与已完成运行后返回训练奖励。
    # 输入：path：待读取、写入或核验的路径。
    # 返回：previous；或 result。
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

    # 用途：验证连接身份并循环处理奖励请求。
    # 输入：path：待读取、写入或核验的路径。
    #       allowed_uids：允许调用隔离服务的本地 UID 集合。
    # 返回：None；具体状态／文件更新见下方执行步骤。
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
                        uid = peer_uid(conn)
                        if uid not in allowed:
                            continue
                        with conn.makefile("rwb") as stream:
                            try:
                                request = read_json_line(
                                    stream, MAX_REQUEST, size_error="request too large"
                                )
                                if set(request) != {"run"}:
                                    raise ValueError("unsupported reward request")
                                response = {"result": self.score(request["run"])}
                            except (ValueError, KeyError, OSError, TypeError):
                                # Error details could disclose label/resource paths.
                                response = {"error": "rejected_completed_run"}
                            write_json_line(stream, response)
            finally:
                path.unlink(missing_ok=True)


# 用途：向隔离评价进程请求奖励，不在模型上下文中暴露标签。
# 输入：socket_path：本地 Unix 域套接字路径。
#       run：当前运行的状态集合或实验目录。
#       expected_uid：隔离执行身份或允许连接的本地用户 UID。
# 返回：result。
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
        server_uid = peer_uid(conn)
        if server_uid != expected_uid:
            raise ValueError(
                "reward socket is not owned by the expected evaluator process"
            )
        with conn.makefile("rwb") as stream:
            write_json_line(stream, {"run": str(Path(run).absolute())})
            response = read_json_line(
                stream, MAX_RESPONSE, size_error="invalid reward response size"
            )
    if set(response) != {"result"}:
        raise ValueError("independent evaluator rejected completed run")
    result = response["result"]
    body = {key: value for key, value in result.items() if key != "signal_hash"}
    if result.get("signal_hash") != digest(body):
        raise ValueError("reward response integrity mismatch")
    return result


# 用途：解析隔离奖励服务入口并启动评价工作循环。
# 输入：argv：CLI 参数序列；None 时由 argparse 读取进程参数；默认 None。
# 返回：None；具体状态／文件更新见下方执行步骤。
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
