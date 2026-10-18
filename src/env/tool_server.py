"""工具请求的进程隔离、传输协议和远程环境代理。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import argparse
import gzip
import json
import os
import socket
import stat
import struct
import sys
import uuid

from env.schemas import (
    AnomalyCard,
    Edge,
    EpisodeTask,
    EvidenceCard,
    KnowledgeCard,
    Node,
    ToolCall,
    ToolResult,
)
from preprocessing.datasets import Visibility
from env.tools import public_validation_error
from storage import atomic_json, canonical, digest, verify_input_manifest

# 工具进程与远程代理共用同一传输协议，集中在此维护；权限隔离仍由部署配置落实。
# 通过受限 JSON Unix 套接字隔离工具资源与策略进程。


MAX_REQUEST = 4 * 1024 * 1024


# 从连接读取并解析单条 JSON 消息。
def _read(stream):
    line = stream.readline(MAX_REQUEST + 1)
    if not line or len(line) > MAX_REQUEST:
        raise ValueError("RPC message size")
    return json.loads(line)


# ── 工具进程与共享状态快照 ──
# 持有真实环境并处理白名单工具请求。
class ToolWorker:
    def __init__(self, env, task, state_root, allowed_tasks=None):
        self.env, self.task = env, task
        self.root = Path(state_root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.allowed_tasks = {
            digest(t.model_dump()): t for t in (allowed_tasks or [task])
        }
        for permitted in self.allowed_tasks.values():
            if (
                permitted.partition != task.partition
                or permitted.split_role != task.split_role
                or permitted.resource_hashes != task.resource_hashes
                or permitted.budgets != task.budgets
                or permitted.tool_limits != task.tool_limits
            ):
                raise ValueError(
                    "worker task manifest crosses frozen partition/resource boundary"
                )
        env.reset(task)

    # 将不随调查动作变化的大块状态按内容单独保存；公开快照身份仍取完整状态。
    def _save_state(self, state):
        key = digest(state)
        target = self.root / (key[7:] + ".json")
        if target.exists():
            return key
        references = {}
        for field in ("replay", "detector_runtime"):
            value = state[field]
            component = digest(value)
            path = self.root / "components" / (component[7:] + ".json.gz")
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
                try:
                    # 共享图与评分中的重复结构采用无损压缩，原始内容指纹保持不变。
                    with gzip.open(
                        temporary, "wt", encoding="utf-8", compresslevel=1
                    ) as stream:
                        json.dump(
                            value,
                            stream,
                            ensure_ascii=False,
                            allow_nan=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                    with temporary.open("rb") as stream:
                        os.fsync(stream.fileno())
                    os.replace(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)
            references[field] = component
        atomic_json(
            target,
            {
                "format": "shared_worker_state_v1",
                "state": {k: v for k, v in state.items() if k not in references},
                "components": references,
            },
        )
        return key

    # 重建并校验完整状态，同时继续读取旧版未拆分的 JSON 检查点。
    def _load_state(self, key):
        def valid(ref):
            return (
                isinstance(ref, str)
                and ref.startswith("sha256:")
                and len(ref) == 71
                and all(c in "0123456789abcdef" for c in ref[7:])
            )

        if not valid(key):
            raise ValueError("invalid state ref")
        state = json.loads((self.root / (key[7:] + ".json")).read_text())
        if state.get("format") == "shared_worker_state_v1":
            refs = state["components"]
            state = state["state"]
            if set(refs) != {"replay", "detector_runtime"} or set(refs) & state.keys():
                raise ValueError("worker checkpoint corrupt")
            for field, ref in refs.items():
                if not valid(ref):
                    raise ValueError("invalid state ref")
                with gzip.open(
                    self.root / "components" / (ref[7:] + ".json.gz"),
                    "rt",
                    encoding="utf-8",
                ) as stream:
                    value = json.load(stream)
                if digest(value) != ref:
                    raise ValueError("worker checkpoint component corrupt")
                state[field] = value
        if digest(state) != key:
            raise ValueError("worker checkpoint corrupt")
        return state

    # 提取允许向策略发送的已释放环境状态。
    def public_state(self):
        e = self.env
        return {
            "observation": e.observe(),
            "calls": e.calls,
            "decisions": e.decisions,
            "input_tokens": e.input_tokens,
            "version": e.version,
            "done": e.done,
            "reason": e.reason,
            "window_started_monotonic": e.window_started_monotonic,
            "previous_window_finished_monotonic": e.previous_window_finished_monotonic,
            "detector_window_timings": e.detector_window_timings,
            "observed_nodes": sorted(e.observed_nodes),
            "observed_edges": sorted(e.observed_edges),
            "evidence": {k: v.model_dump() for k, v in e.evidence.items()},
            "anomalies": {k: v.model_dump() for k, v in e.anomalies.items()},
            "knowledge": {k: v.model_dump() for k, v in e.knowledge.items()},
            "visible": vars(e.replay.visible),
            "registry_hash": e.registry.hash,
            "detector_registry_hash": e.detectors.hash,
            "production": e.adapter.production,
        }

    # 校验请求方法与参数并调用受限环境接口。
    def dispatch(self, method, args):
        e = self.env
        # 只分派明确允许的远程方法并校验各方法参数。
        if method == "reset":
            key = digest(args["task"])
            if key not in self.allowed_tasks:
                raise ValueError("task is absent from coordinator episode manifest")
            self.task = self.allowed_tasks[key]
            e.reset(self.task)
            result = e.observe()
        elif method == "warm_start":
            key = digest(args["task"])
            if key not in self.allowed_tasks:
                raise ValueError("continuation task not approved")
            self.task = self.allowed_tasks[key]
            ref = self.task.initial_environment_ref
            if args["state"]["worker_state_ref"] != ref:
                raise ValueError("continuation state not approved")
            state = self._load_state(ref)
            result = e.start_from_snapshot(state, self.task)
        elif method == "observe":
            result = e.observe()
        elif method == "invocation":
            result = e.invocation(args.get("input_tokens", 0))
        elif method == "add_input_tokens":
            e.input_tokens += args["count"]
            result = None
        elif method == "validate":
            e.validate(ToolCall.model_validate(args["call"]))
            result = None
        elif method == "step":
            result = e.step(args["call"], args.get("forced_error"))
        elif method == "case_digest":
            case = args["case"]
            e.memory_reader = lambda cid: case if cid == case["case_id"] else None
            result = e.step(args["call"])
            e.memory_reader = None
        elif method == "reject":
            result = e.reject(
                args.get("intended"), args.get("error", "invalid decision")
            )
        elif method == "stop":
            e.stop(args["reason"], args.get("kind"))
            result = None
        elif method == "node":
            if args["uuid"] not in e.observed_nodes:
                raise ValueError("unobserved entity")
            result = e.adapter.node(args["uuid"], e.replay.visible).model_dump()
        elif method == "edge":
            if args["edge_id"] not in e.observed_edges:
                raise ValueError("unobserved edge")
            edge = e.adapter.edge(args["edge_id"], e.replay.visible)
            result = edge.model_dump() if edge else None
        elif method == "snapshot":
            state = e.snapshot()
            key = self._save_state(state)
            result = {
                "worker_state_ref": key,
                "task": self.task.model_dump(),
                "counters": state["counters"],
                "released_unique_nodes": state["released_unique_nodes"],
                "released_unique_edges": state["released_unique_edges"],
                "detector_window_timings": state["detector_window_timings"],
            }
        elif method == "restore":
            key = args["state"]["worker_state_ref"]
            state = self._load_state(key)
            retry = args.get("retry_policy_error", False)
            if type(retry) is not bool:
                raise ValueError("retry_policy_error must be boolean")
            e.restore(state, retry_policy_error=retry)
            result = None
        elif method == "wake":
            # Predicate-only matching on newly released events. Returns reasons,
            # never unrequested new raw events or inferred security conclusions.
            result = {}
            for case in args["cases"]:
                reasons = []
                now = e.replay.visible.event_ns
                if case.get("review_at") is not None and now >= case["review_at"]:
                    reasons.append("review_deadline")
                triggers = case["wake_triggers"] + [
                    t
                    for g in args["gaps"]
                    if g["case_id"] == case["case_id"] and g["status"] == "open"
                    for t in g["wake_triggers"]
                ]
                for t in triggers:
                    if (
                        t["type"] == "time_deadline"
                        and t.get("review_at") is not None
                        and now >= t["review_at"]
                    ):
                        reasons.append("time_deadline")
                    for edge in e.replay.batch:
                        if t["type"] == "entity_activity" and t["node_uuid"] in (
                            edge.src_uuid,
                            edge.dst_uuid,
                        ):
                            reasons.append("entity_activity")
                        if (
                            t["type"] == "relation"
                            and t["relation"] == edge.relation
                            and (
                                not t.get("node_uuid")
                                or t["node_uuid"] in (edge.src_uuid, edge.dst_uuid)
                            )
                        ):
                            reasons.append("relation")
                        if t["type"] == "attribute_match" and any(
                            digest(
                                e.adapter.node(n, e.replay.visible).attributes.get(
                                    t["field"]
                                )
                            )
                            == t["value_hash"]
                            for n in (edge.src_uuid, edge.dst_uuid)
                        ):
                            reasons.append("attribute_match")
                if case["status"] == "alerted" and any(
                    set((x.src_uuid, x.dst_uuid)) & set(case["frontier"])
                    for x in e.replay.batch
                ):
                    reasons.append("alert_activity")
                if reasons:
                    result[case["case_id"]] = sorted(set(reasons))
        else:
            raise ValueError("RPC method is not allowed")
        return {"result": result, "state": self.public_state()}

    # 验证对端身份后循环处理工具进程请求。
    def serve(self, path, allowed_uid):
        if self.env.adapter.production and (
            sys.platform != "linux"
            or not hasattr(socket, "SO_PEERCRED")
            or os.geteuid() == 0
            or allowed_uid in (0, os.geteuid())
        ):
            raise ValueError(
                "production tool RPC requires Linux and distinct non-root UIDs"
            )
        path = Path(path)
        if path.exists():
            raise FileExistsError("worker socket already exists")
        # 监听受限套接字并在处理请求前核验对端 UID。
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(path))
            os.chmod(path, 0o660)
            server.listen(4)
            while True:
                conn, _ = server.accept()
                with conn:
                    conn.settimeout(300)
                    if hasattr(socket, "SO_PEERCRED"):
                        _, uid, _ = struct.unpack(
                            "3i",
                            conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12),
                        )
                        if uid != allowed_uid:
                            continue
                    stream = conn.makefile("rwb")
                    try:
                        request = _read(stream)
                        response = self.dispatch(
                            request["method"], request.get("arguments", {})
                        )
                    except Exception as exc:
                        response = {
                            "error": type(exc).__name__,
                            "validation_error": public_validation_error(exc),
                        }
                    stream.write((canonical(response) + "\n").encode())
                    stream.flush()


# 为策略提供仅能读取已公开记录的适配器视图。
class _RemoteAdapter:
    def __init__(self, proxy):
        self.proxy = proxy

    # 暴露远程数据源是否为正式数据的标记。
    @property
    def production(self):
        return self.proxy._state["production"]

    # 请求工具进程解析当前允许访问的节点。
    def node(self, uuid, visible):
        return Node.model_validate(self.proxy.rpc("node", uuid=uuid))

    # 请求工具进程读取当前允许访问的事件边。
    def edge(self, edge_id, visible):
        result = self.proxy.rpc("edge", edge_id=edge_id)
        return Edge.model_validate(result) if result else None

    # 提供远程适配器的统一关闭接口。
    def close(self):
        pass


# ── 策略侧远程环境接口 ──
# 以远程调用实现调查循环所需的环境接口。
class RemoteEnvironment:
    def __init__(self, socket_path, task, expected_uid=None, timeout_seconds=300):
        from env.tools import default_registry

        if not 0 < timeout_seconds <= 7200:
            raise ValueError("tool timeout must be in (0, 7200] seconds")
        self.timeout_seconds = timeout_seconds
        self.socket_path = str(socket_path)
        self.task = task
        self.registry = default_registry(task.tool_limits)
        self.adapter = _RemoteAdapter(self)
        self.expected_uid = expected_uid
        self.memory_reader = None
        self._state = {}
        self.rpc("observe")
        if self._state["production"] and expected_uid is None:
            raise ValueError("production tool server UID must be configured")
        if self._state["registry_hash"] != self.registry.hash:
            raise ValueError("remote tool registry differs")

    # 发送白名单请求并同步工具进程返回的公开状态。
    def rpc(self, method, **arguments):
        # 核验服务端身份后发送请求并读取公开返回值。
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(self.timeout_seconds)
            conn.connect(self.socket_path)
            if self.expected_uid is not None:
                if sys.platform != "linux" or not hasattr(socket, "SO_PEERCRED"):
                    raise ValueError("peer UID verification requires Linux")
                _, uid, _ = struct.unpack(
                    "3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
                )
                if uid != self.expected_uid or uid in (0, os.geteuid()):
                    raise ValueError("tool server UID mismatch")
            stream = conn.makefile("rwb")
            stream.write(
                (canonical({"method": method, "arguments": arguments}) + "\n").encode()
            )
            stream.flush()
            # Responses can contain retrieved evidence; still bounded by run budget.
            line = stream.readline(
                self.task.budgets.max_tool_output_bytes + MAX_REQUEST
            )
            response = json.loads(line)
        if "error" in response:
            raise ValueError(
                public_validation_error(response.get("validation_error", ""))
            )
        self._state = response["state"]
        self._sync()
        return response["result"]

    # 将远程公开状态更新到本地代理。
    def _sync(self):
        s = self._state
        for k in ("calls", "decisions", "version", "done", "reason"):
            setattr(self, k, s[k])
        self._input_tokens = s["input_tokens"]
        self.observed_nodes = set(s["observed_nodes"])
        self.observed_edges = set(s["observed_edges"])
        self.knowledge = {
            k: KnowledgeCard.model_validate(v) for k, v in s["knowledge"].items()
        }
        self.evidence = {
            k: EvidenceCard.model_validate(v) for k, v in s["evidence"].items()
        }
        self.anomalies = {
            k: AnomalyCard.model_validate(v) for k, v in s["anomalies"].items()
        }
        self.detectors = SimpleNamespace(hash=s["detector_registry_hash"])
        self.replay = SimpleNamespace(visible=Visibility(**s["visible"]), batch=[])
        for key in (
            "window_started_monotonic",
            "previous_window_finished_monotonic",
            "detector_window_timings",
        ):
            setattr(self, key, s[key])
        self.last_result = (
            ToolResult.model_validate(s["observation"]["last_result"])
            if s["observation"]["last_result"]
            else None
        )

    # 读取或同步当前累计输入令牌数。
    @property
    def input_tokens(self):
        return self._input_tokens

    # 读取或同步当前累计输入令牌数。
    @input_tokens.setter
    def input_tokens(self, value):
        difference = value - self._input_tokens
        if difference < 0:
            raise ValueError("token counters cannot decrease")
        self.rpc("add_input_tokens", count=difference)

    # 请求工具进程校验并重置任务状态。
    def reset(self, task):
        return self.rpc("reset", task=task.model_dump())

    # 获取工具进程当前公开观测。
    def observe(self):
        return self.rpc("observe")

    # 向工具进程登记一次策略调用。
    def invocation(self, input_tokens=0):
        return self.rpc("invocation", input_tokens=input_tokens)

    # 请求工具进程校验待执行动作。
    def validate(self, call):
        return self.rpc("validate", call=call.model_dump())

    # 远程执行工具动作并更新公开状态。
    def step(self, call, forced_error=None):
        call = call.model_dump() if hasattr(call, "model_dump") else call
        # Memory read is resolved against the current local structured state, never
        # served by the DB worker which intentionally does not own case memory.
        if call["tool_name"] == "fetch_case_digest":
            if self.memory_reader is None:
                raise ValueError("missing memory reader")
            case = self.memory_reader(call["arguments"]["case_id"])
            # Worker counts the attempt via its regular method; case payload is
            # provided in a bounded, typed public request, no database access.
            return self.rpc("case_digest", call=call, case=case)
        return self.rpc("step", call=call, forced_error=forced_error)

    # 向远程环境记录无效动作。
    def reject(self, intended=None, error="invalid decision"):
        if hasattr(intended, "model_dump"):
            intended = intended.model_dump()
        return self.rpc("reject", intended=intended, error=error)

    # 请求远程环境终止调查。
    def stop(self, reason, kind=None):
        return self.rpc("stop", reason=reason, kind=kind)

    # 请求生成可用于恢复的环境快照。
    def snapshot(self):
        return self.rpc("snapshot")

    # 请求远程环境恢复指定快照。
    def restore(self, state, retry_policy_error=False):
        return self.rpc("restore", state=state, retry_policy_error=retry_policy_error)

    # 在工具进程中检查案件唤醒条件。
    def match_wake(self, cases, gaps):
        return self.rpc("wake", cases=cases, gaps=gaps)

    # 请求从已验证快照启动后续任务。
    def start_from_snapshot(self, state, task):
        return self.rpc("warm_start", state=state, task=task.model_dump())

    # 在关闭接口中返回远程环境快照，保留当前运行状态。
    def close(self):
        return self.snapshot()


# ── 隔离角色的公开资源凭证 ──
# 产生仅含公开资源身份的环境回执。
def issue_public_freeze_receipt(inventory_path, output, runtime_uid):
    """Privileged coordinator verifies private resources before dropping UID.

    Only hashes and role ownership leave this boundary; no resource paths,
    campaign metadata, labels, or future score rows are put in the receipt.
    The coordinator and runtime must be distinct OS users.
    """
    if (
        not isinstance(runtime_uid, int)
        or runtime_uid <= 0
        or runtime_uid == os.geteuid()
    ):
        raise ValueError("receipt requires a distinct unprivileged runtime UID")
    inventory = json.loads(Path(inventory_path).read_text())
    freeze_hash = verify_input_manifest(inventory)
    output = Path(output)
    if not output.is_absolute() or output.exists() or output.is_symlink():
        raise ValueError("receipt output must be a new absolute regular file")
    public_categories = {
        "policy_base",
        "policy_sft_final",
        "policy_rl_final",
        "prompt",
        "tool_registry",
        "detector_registry",
        "decision_schema",
        "memory_schema",
        "evaluator",
        "source_manifest",
        "data_snapshots",
        "knowledge_manifest_hash",
    }
    receipt = {
        "receipt_version": 1,
        "freeze_hash": freeze_hash,
        "coordinator_uid": os.geteuid(),
        "runtime_uid": runtime_uid,
        "resource_hashes": {
            name: digest(resource["files"])
            for name, resource in inventory["resources"].items()
            if name in public_categories
        },
    }
    receipt["receipt_hash"] = digest(receipt)
    output.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(output, flags, 0o644)
    try:
        with os.fdopen(descriptor, "w") as handle:
            json.dump(receipt, handle, sort_keys=True, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return receipt


# 核验公开环境回执的来源和内容。
def verify_public_receipt(path, expected_hash, expected_owner_uid=0):
    """Unprivileged worker verifies a coordinator-owned receipt, without GT access."""
    path = Path(path)
    if not path.is_absolute() or path.is_symlink() or os.geteuid() == 0:
        raise ValueError(
            "runtime must be unprivileged and use an absolute regular receipt"
        )
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(descriptor, "r") as handle:
        metadata = os.fstat(handle.fileno())
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_uid != expected_owner_uid
            or metadata.st_uid == os.geteuid()
            or metadata.st_mode & 0o022
        ):
            raise ValueError(
                "receipt must be coordinator-owned and not runtime/group/world writable"
            )
        receipt = json.load(handle)
    body = {key: value for key, value in receipt.items() if key != "receipt_hash"}
    if (
        receipt.get("receipt_hash") != digest(body)
        or receipt.get("receipt_version") != 1
        or receipt.get("freeze_hash") != expected_hash
        or receipt.get("coordinator_uid") != expected_owner_uid
        or receipt.get("runtime_uid") != os.geteuid()
    ):
        raise ValueError("public freeze receipt identity or runtime scope mismatch")
    if set(receipt) != {
        "receipt_version",
        "receipt_hash",
        "freeze_hash",
        "coordinator_uid",
        "runtime_uid",
        "resource_hashes",
    }:
        raise ValueError("unexpected metadata in public receipt")
    return receipt


# ── 命令入口：解析参数后调用上述公开流程 ──
# 读取任务与环境配置并启动隔离工具服务。
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--socket", required=True)
    p.add_argument("--state-root", required=True)
    p.add_argument("--allowed-uid", type=int, required=True)
    a = p.parse_args()
    from env.environment import build_environment

    cfg = json.loads(Path(a.config).read_text())
    env, task = build_environment(cfg)
    permitted = [
        EpisodeTask.model_validate(t)
        for t in cfg.get("allowed_tasks", [task.model_dump()])
    ]
    ToolWorker(env, task, a.state_root, permitted).serve(a.socket, a.allowed_uid)


if __name__ == "__main__":
    main()
