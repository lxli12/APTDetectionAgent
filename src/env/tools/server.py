"""工具请求的进程隔离、传输协议和远程环境代理。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import argparse
import gzip
import json
import logging
import os
import socket
import stat
import struct
import sys
import uuid

from env.tools.feedback import (
    PublicValidationError,
    public_validation_error,
    is_contract_error,
)
from env.performance import measured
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
from storage import atomic_json, canonical, digest, verify_input_manifest

# 工具进程与远程代理共用同一传输协议，集中在此维护；权限隔离仍由部署配置落实。
# 通过受限 JSON Unix 套接字隔离工具资源与策略进程。


MAX_REQUEST = 4 * 1024 * 1024


def worker_state_digest(state):
    references = {
        field: digest(state[field]) for field in ("replay", "detector_runtime")
    }
    return digest(
        {
            "format": "shared_worker_state_v2",
            "state": {k: v for k, v in state.items() if k not in references},
            "components": references,
        }
    )


def peer_uid(connection) -> int:
    """读取 Linux SO_PEERCRED；平台与 UID 授权条件由调用服务检查。"""
    _, uid, _ = struct.unpack(
        "3i", connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
    )
    return uid


class RPCProtocolError(ValueError):
    """A framed-message error; messages never include request/response payloads."""

    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


class RPCTransportError(RuntimeError):
    def __init__(self, method, code):
        self.method, self.code = method, code
        super().__init__(
            f"RPC {method} failed [{code}]; inspect role logs and runtime.exit.json"
        )


class RPCExecutionError(RuntimeError):
    """固定服务端错误码；不把私有请求或响应正文带到策略侧。"""

    def __init__(self, method, code):
        self.method, self.code = method, code
        super().__init__(
            f"Tool worker RPC failed [{method}:{code}]; inspect tool-debug.log."
        )


def read_json_line(stream, max_bytes: int, *, size_error: str):
    line = stream.readline(max_bytes + 1)
    if not line:
        raise RPCProtocolError(
            "peer_closed", "RPC peer closed before sending a response"
        )
    if len(line) > max_bytes:
        raise RPCProtocolError(
            "message_too_large", f"{size_error}: exceeds {max_bytes} bytes"
        )
    if not line.endswith(b"\n"):
        raise RPCProtocolError(
            "truncated_response", "RPC message ended without a newline"
        )
    return json.loads(line)


def write_json_line(stream, value) -> None:
    stream.write((canonical(value) + "\n").encode())
    stream.flush()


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
        self._component_cache = None
        self._rpc_failure = None
        self.writer = None
        self._pending_tickets = {}
        self._sealed_states = {}
        # TEMP-EXPERIMENT: 正式实验前删除或移出主实现；现有中断续跑保留（development/release-cleanup.txt）。
        mode = os.environ.get("APT_CHECKPOINT_MODE", "legacy_v2")
        if mode not in ("legacy_v2", "incremental_async"):
            raise ValueError("unsupported checkpoint mode")
        if mode == "incremental_async":
            self._reset_writer()
        env.reset(task)

    def _reset_writer(self):
        from env.checkpoint_store import WindowWriter

        if self.writer is not None:
            self.env._stop_prefetch()
            self.writer.close()
        self.writer = WindowWriter(self.root / "v3")
        self.env.checkpoint_writer = self.writer

    # TEMP-EXPERIMENT: 正式实验前删除或移出主实现；现有中断续跑保留（development/release-cleanup.txt）。
    def _save_component(self, value):
        with measured("checkpoint.component_hash"):
            component = digest(value)
        path = self.root / "components" / (component[7:] + ".json.gz")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
            try:
                with measured("checkpoint.component_write"):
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
        return component

    # TEMP-EXPERIMENT: 正式实验前删除或移出主实现；现有中断续跑保留（development/release-cleanup.txt）。
    def _save_state(self, state, references=None):
        # v2 hashes the authenticated component references, not their full content
        # on every decision. Components are verified independently on restore.
        if references is None:
            references = {
                field: self._save_component(state[field])
                for field in ("replay", "detector_runtime")
            }
        document = {
            "format": "shared_worker_state_v2",
            "state": {k: v for k, v in state.items() if k not in references},
            "components": references,
        }
        with measured("checkpoint.manifest_hash"):
            key = digest(document)
        with measured("checkpoint.manifest_write"):
            atomic_json(self.root / (key[7:] + ".json"), document)
        return key

    def _snapshot(self):
        e = self.env
        frontier = (e.replay.sequence, e.replay.window_end)
        if self.writer is not None:
            from env.checkpoint_store import durable_json

            ticket = self.writer.ticket(frontier)
            if ticket is None:
                ticket = self.writer.stage(
                    frontier, e.replay.snapshot(), e.detectors.snapshot(binary=True)
                )
            state = e.snapshot(include_components=False)
            document = {
                "format": (
                    "pending_worker_state_v3"
                    if ticket.get("pending")
                    else "shared_worker_state_v3"
                ),
                "state": state,
                "ticket": ticket,
            }
            key = digest(document)
            path = self.root / (key[7:] + ".json")
            durable_json(path, document)
            stat = path.stat()
            self._pending_tickets[key] = (
                (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size),
                ticket,
            )
            return state, key
        # TEMP-EXPERIMENT: 正式实验前删除或移出主实现；现有中断续跑保留（development/release-cleanup.txt）。
        if self._component_cache is None or self._component_cache[0] != frontier:
            with measured("checkpoint.component_snapshot", window=e.replay.sequence):
                components = {
                    "replay": e.replay.snapshot(),
                    "detector_runtime": e.detectors.snapshot(),
                }
            references = {k: self._save_component(v) for k, v in components.items()}
            self._component_cache = (frontier, references)
        with measured("checkpoint.public_snapshot"):
            state = e.snapshot(include_components=False)
        return state, self._save_state(state, self._component_cache[1])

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
        if state.get("format") == "pending_worker_state_v3":
            raise FileNotFoundError("published window capture is not durable")
        if state.get("format") == "shared_worker_state_v3":
            if digest(state) != key or self.writer is None:
                raise ValueError("v3 checkpoint corrupt or mode disabled")
            return {**state["state"], **self.writer.load(state["ticket"])}
        # TEMP-EXPERIMENT: 正式实验前删除或移出主实现；现有中断续跑保留（development/release-cleanup.txt）。
        merkle = state.get("format") == "shared_worker_state_v2"
        if merkle and digest(state) != key:
            raise ValueError("worker checkpoint corrupt")
        if state.get("format") in {"shared_worker_state_v1", "shared_worker_state_v2"}:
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
        if not merkle and digest(state) != key:
            raise ValueError("worker checkpoint corrupt")
        return state

    def _checkpoint_ready(self, key):
        from env.checkpoint_store import valid_ref

        if self.writer is None or not valid_ref(key):
            raise ValueError("invalid asynchronous checkpoint ref")
        if key in self._sealed_states:
            sealed = self._sealed_states[key]
            document = json.loads((self.root / (sealed[7:] + ".json")).read_text())
            if digest(document) != sealed:
                raise ValueError("checkpoint manifest corrupt")
            return {"worker_state_ref": sealed}
        path = self.root / (key[7:] + ".json")
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
        cached = self._pending_tickets.get(key)
        if cached is None or cached[0] != stamp:
            document = json.loads(path.read_text())
            if digest(document) != key or document.get("format") not in {
                "shared_worker_state_v3",
                "pending_worker_state_v3",
            }:
                raise ValueError("checkpoint manifest corrupt")
            self._pending_tickets[key] = (stamp, document["ticket"])
        ticket = self._pending_tickets[key][1]
        if not ticket.get("pending"):
            return self.writer.ready(ticket)
        actual = self.writer.resolve(ticket)
        if actual is None:
            return False
        # 仅在完整窗口落盘后生成带签名的恢复引用。临时引用从不进入持久检查点。
        from env.checkpoint_store import durable_json, sync_directory

        document = json.loads(path.read_text())
        if digest(document) != key:
            raise ValueError("checkpoint manifest corrupt")
        document.update(format="shared_worker_state_v3", ticket=actual)
        sealed = digest(document)
        durable_json(self.root / (sealed[7:] + ".json"), document)
        self._sealed_states[key] = sealed
        path.unlink()
        sync_directory(self.root)
        self._pending_tickets.pop(key, None)
        return {"worker_state_ref": sealed}

    def _recover_checkpoint(self, state, base):
        """Recompute only missing detector state; retain the saved Agent decisions.

        Every visible score/input identity must match the journal. A mismatch fails
        closed, leaving the journal and original checkpoint untouched.
        """
        key = state["worker_state_ref"]
        resolved = self._checkpoint_ready(key)
        if resolved:
            return self._load_state(
                resolved["worker_state_ref"] if isinstance(resolved, dict) else key
            )
        document = json.loads((self.root / (key[7:] + ".json")).read_text())
        if document.get("format") == "pending_worker_state_v3":
            raise ValueError(
                "published capture is not durable; restore the last committed checkpoint"
            )
        target = document["state"]
        e = self.env
        e._stop_prefetch()
        if base is not None:
            e.restore(self._load_state(base["worker_state_ref"]))
        else:
            e.reset(self.task)
        end = target["counters"]["manifest"]["window_end"]
        if e.replay.window_end > end:
            raise ValueError("checkpoint recovery base is ahead of journal")
        while e.replay.window_end < end:
            e._advance_window()
        replay, detector = e.replay.snapshot(), e.detectors.snapshot(binary=True)
        # Recompute data/state, retain the original recorded processing timings.
        # Reconstructed wall-clock values are not new experimental observations.
        detector["windows"] = target["detector_window_timings"]
        self.writer.repair(document["ticket"], replay, detector)
        return {**target, "replay": replay, "detector_runtime": detector}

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
            "async_checkpoints": self.writer is not None,
        }

    # 校验请求方法与参数并调用受限环境接口。
    def dispatch(self, method, args):
        e = self.env
        # 故障后只保留观察与停止入口，不能继续执行或提交不完整状态。
        if method not in {"observe", "stop"}:
            if self._rpc_failure is not None:
                raise RuntimeError(
                    "tool service requires recovery"
                ) from self._rpc_failure
            if self.writer is not None:
                self.writer.check()
        # 只分派明确允许的远程方法并校验各方法参数。
        if method == "reset":
            key = digest(args["task"])
            if key not in self.allowed_tasks:
                raise ValueError("task is absent from coordinator episode manifest")
            self.task = self.allowed_tasks[key]
            self._component_cache = None
            if self.writer is not None:
                self._reset_writer()
            e.reset(self.task)
            result = e.observe()
        elif method == "warm_start":
            self._component_cache = None
            key = digest(args["task"])
            if key not in self.allowed_tasks:
                raise ValueError("continuation task not approved")
            self.task = self.allowed_tasks[key]
            ref = self.task.initial_environment_ref
            if args["state"]["worker_state_ref"] != ref:
                raise ValueError("continuation state not approved")
            state = self._load_state(ref)
            if self.writer is not None:
                result = e.start_from_snapshot(state, self.task, verified_state_ref=ref)
            else:
                result = e.start_from_snapshot(state, self.task)
        elif method == "observe":
            result = e.observe()
        elif method == "invocation":
            if os.environ.get("APT_DETECTOR_PREFETCH") == "1":
                e.enable_prefetch()
            result = e.invocation(args.get("input_tokens", 0))
        elif method == "add_input_tokens":
            e.input_tokens += args["count"]
            result = None
        elif method == "validate":
            try:
                e.validate(ToolCall.model_validate(args["call"]))
            except Exception as exc:
                if not is_contract_error(exc):
                    raise
                return {
                    "error": {
                        "kind": "invalid",
                        "message": public_validation_error(exc),
                    }
                }
            result = None
        elif method == "step":
            result = e.step(args["call"], args.get("forced_error"))
        elif method == "case_digest":
            case = args["case"]
            prior_reader = e.memory_reader
            e.memory_reader = lambda cid: case if cid == case["case_id"] else None
            try:
                result = e.step(args["call"])
            finally:
                e.memory_reader = prior_reader
        elif method == "reject":
            result = e.reject(
                args.get("intended"), args.get("error", "invalid decision")
            )
        elif method == "record_memory_commit":
            result = e.record_memory_commit(args["operation_count"])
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
            with measured("checkpoint.total"):
                state, key = self._snapshot()
            result = {
                "worker_state_ref": key,
                **(
                    {"checkpoint_recovery": "last_durable"}
                    if self.writer is not None
                    and getattr(e, "_window_pipeline", None) is not None
                    else {}
                ),
                "task": self.task.model_dump(),
                "counters": state["counters"],
                "released_unique_nodes": state["released_unique_nodes"],
                "released_unique_edges": state["released_unique_edges"],
                "detector_window_timings": state["detector_window_timings"],
            }
        elif method == "checkpoint_ready":
            # Readiness polling must not repeatedly serialize the entire public view.
            return {"result": self._checkpoint_ready(args["state_ref"]), "state": {}}
        elif method == "recover_checkpoint":
            state = self._recover_checkpoint(args["state"], args.get("base"))
            e.restore(state, retry_policy_error=args.get("retry_policy_error", False))
            result = None
        elif method == "restore":
            key = args["state"]["worker_state_ref"]
            state = self._load_state(key)
            retry = args.get("retry_policy_error", False)
            if type(retry) is not bool:
                raise ValueError("retry_policy_error must be boolean")
            self._component_cache = None
            e.restore(state, retry_policy_error=retry)
            result = None
        elif method == "match_triggers":
            from apt_agent.memory.triggers import TriggerIndex

            index = getattr(self, "trigger_index", None)
            if index is None or index.records != args["records"]:
                index = self.trigger_index = TriggerIndex(args["records"])
            matches = index.match(
                e.replay.batch,
                e.replay.visible.event_ns,
                lambda node: e.adapter.node(node, e.replay.visible),
            )
            result = {"records": index.records, "matches": matches}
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
                        uid = peer_uid(conn)
                        if uid != allowed_uid:
                            continue
                    with conn.makefile("rwb") as stream:
                        try:
                            request = read_json_line(
                                stream, MAX_REQUEST, size_error="RPC message size"
                            )
                            response = self.dispatch(
                                request["method"], request.get("arguments", {})
                            )
                        except Exception:
                            logging.getLogger("apt_agent.tool_worker").exception(
                                "Tool worker RPC failed"
                            )
                            response = {
                                "error": {
                                    "kind": "runtime_error",
                                    "message": "Tool worker RPC failed; inspect tool-debug.log.",
                                }
                            }
                        try:
                            write_json_line(stream, response)
                        except (TypeError, ValueError, UnicodeError) as exc:
                            # 编码失败前没有发送字节；返回固定错误，不重试已执行动作。
                            self._rpc_failure = exc
                            logging.getLogger("apt_agent.tool_worker").exception(
                                "Tool worker response encoding failed"
                            )
                            try:
                                write_json_line(
                                    stream,
                                    {
                                        "error": {
                                            "kind": "response_encoding_error",
                                            "message": "Tool response could not be encoded; recovery required.",
                                        }
                                    },
                                )
                            except OSError:
                                logging.getLogger("apt_agent.tool_worker").warning(
                                    "RPC client disconnected after encoding failure"
                                )
                        except OSError:
                            # A disconnected client must not terminate the tool server.
                            logging.getLogger("apt_agent.tool_worker").warning(
                                "RPC client disconnected while sending response"
                            )


# ── 策略侧远程环境接口 ──
# 以远程调用实现调查循环所需的环境接口。
class RemoteEnvironment:
    def __init__(self, socket_path, task, expected_uid=None, timeout_seconds=300):
        from env.tools.registry import default_registry

        if not 0 < timeout_seconds <= 7200:
            raise ValueError("tool timeout must be in (0, 7200] seconds")
        self.timeout_seconds = timeout_seconds
        self.socket_path = str(socket_path)
        self.task = task
        self.registry = default_registry(task.tool_limits)
        self.expected_uid = expected_uid
        self.memory_reader = None
        self.ablations = {}
        self._state = {}
        self.rpc("observe")
        if self._state["production"] and expected_uid is None:
            raise ValueError("production tool server UID must be configured")
        if self._state["registry_hash"] != self.registry.hash:
            raise ValueError("remote tool registry differs")

    # 发送白名单请求并同步工具进程返回的公开状态。
    def rpc(self, method, *, _update_state=True, **arguments):
        # 核验服务端身份后发送请求并读取公开返回值。
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.settimeout(self.timeout_seconds)
                conn.connect(self.socket_path)
                if self.expected_uid is not None:
                    if sys.platform != "linux" or not hasattr(socket, "SO_PEERCRED"):
                        raise ValueError("peer UID verification requires Linux")
                    uid = peer_uid(conn)
                    if uid != self.expected_uid or uid in (0, os.geteuid()):
                        raise ValueError("tool server UID mismatch")
                with conn.makefile("rwb") as stream:
                    write_json_line(stream, {"method": method, "arguments": arguments})
                    response = read_json_line(
                        stream,
                        self.task.budgets.max_tool_output_bytes + MAX_REQUEST,
                        size_error="RPC response size",
                    )
        except RPCProtocolError as exc:
            raise RPCTransportError(
                method,
                "response_too_large" if exc.code == "message_too_large" else exc.code,
            ) from None
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise RPCTransportError(method, "invalid_json") from None
        except TimeoutError:
            raise RPCTransportError(method, "timeout") from None
        except OSError:
            raise RPCTransportError(method, "connection_error") from None
        if not isinstance(response, dict) or (
            "error" not in response
            and (
                "result" not in response or not isinstance(response.get("state"), dict)
            )
        ):
            raise RPCTransportError(method, "invalid_response")
        if "error" in response:
            error = response["error"]
            if (
                method == "validate"
                and isinstance(error, dict)
                and error.get("kind") == "invalid"
                and isinstance(error.get("message"), str)
            ):
                raise PublicValidationError(error["message"])
            code = error.get("kind") if isinstance(error, dict) else None
            if code not in {"runtime_error", "response_encoding_error"}:
                raise RPCTransportError(method, "invalid_response")
            raise RPCExecutionError(method, code)
        if _update_state:
            self._state = response["state"]
            self._sync()
        return response["result"]

    def _sync(self):
        s = self._state
        self.async_checkpoints = s.get("async_checkpoints", False)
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
    def record_memory_commit(self, operation_count):
        return self.rpc("record_memory_commit", operation_count=operation_count)

    # 请求远程环境终止调查。
    def stop(self, reason, kind=None):
        return self.rpc("stop", reason=reason, kind=kind)

    # 请求生成可用于恢复的环境快照。
    def snapshot(self):
        return self.rpc("snapshot")

    # 请求远程环境恢复指定快照。
    def restore(self, state, retry_policy_error=False):
        return self.rpc("restore", state=state, retry_policy_error=retry_policy_error)

    def checkpoint_ready(self, state_ref):
        # Publisher thread must never overwrite the foreground observation/counters.
        return self.rpc("checkpoint_ready", state_ref=state_ref, _update_state=False)

    def recover_checkpoint(self, state, base, retry_policy_error=False):
        return self.rpc(
            "recover_checkpoint",
            state=state,
            base=base,
            retry_policy_error=retry_policy_error,
        )

    def match_triggers(self, records):
        return self.rpc("match_triggers", records=records)

    # 请求从已验证快照启动后续任务。
    def start_from_snapshot(self, state, task):
        return self.rpc("warm_start", state=state, task=task.model_dump())

    @property
    def visible_until(self):
        return self._state["visible"]["event_ns"]

    @property
    def production_data(self):
        return self._state["production"]

    def node(self, node_id):
        return Node.model_validate(self.rpc("node", uuid=node_id))

    def edge(self, edge_id):
        result = self.rpc("edge", edge_id=edge_id)
        return Edge.model_validate(result) if result else None

    def close(self):
        """RPC 连接按调用关闭；worker 生命周期由启动器持有。"""
        pass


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
    # TEMP-DEVELOPMENT：本次原生崩溃定位；正式新实验前按清理清单审查。
    if os.environ.get("APT_DEBUG_NATIVE_FAULTS") == "1":
        import faulthandler

        faulthandler.enable(all_threads=True)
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
    from apt_agent.logging import attach_file_handler, detach_file_handler

    handler = attach_file_handler(Path(a.state_root).parent / "logs/tool-debug.log")
    try:
        ToolWorker(env, task, a.state_root, permitted).serve(a.socket, a.allowed_uid)
    except BaseException:
        # 先保存首异常，再等待后台清理；清理失败不能替换故障起点。
        logging.getLogger("apt_agent.tool_worker").exception("Tool service stopped")
        try:
            env.close()
        except BaseException:
            logging.getLogger("apt_agent.tool_worker").exception("Tool cleanup failed")
        raise
    else:
        try:
            env.close()
        except BaseException:
            logging.getLogger("apt_agent.tool_worker").exception("Tool cleanup failed")
            raise
    finally:
        detach_file_handler(handler)


if __name__ == "__main__":
    main()
