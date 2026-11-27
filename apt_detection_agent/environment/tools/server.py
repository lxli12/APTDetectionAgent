"""工具请求的进程隔离、传输协议和远程环境代理。"""


from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path
from threading import BoundedSemaphore
from types import SimpleNamespace
import argparse
import json
import logging
import os
import socket
import stat
import struct
import sys

from apt_detection_agent.agent.logging import attach_file_handler, detach_file_handler
from apt_detection_agent.agent.memory.triggers import TriggerIndex
from apt_detection_agent.environment.event_store import durable_json, valid_ref
from apt_detection_agent.environment.schemas import (
    AnomalyCard,
    Edge,
    EpisodeTask,
    EvidenceCard,
    Node,
    ToolCall,
    ToolResult,
)
from apt_detection_agent.environment.tools.feedback import (
    PublicValidationError,
    is_contract_error,
    public_validation_error,
)
from apt_detection_agent.environment.tools.registry import configure_investigation, default_registry
from runtime_metrics import measured
from storage import canonical, digest, verify_input_manifest

# 工具进程与远程代理共用同一传输协议，集中在此维护；权限隔离仍由部署配置落实。
# 通过受限 JSON Unix 套接字隔离工具资源与策略进程。


MAX_REQUEST = 4 * 1024 * 1024
RPC_PROGRESS_INTERVAL = 10.0


# 返回类型：int：uid。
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
                or permitted.tool_execution != task.tool_execution
            ):
                raise ValueError(
                    "worker task manifest crosses frozen partition/resource boundary"
                )
        self._rpc_failure = None
        env.configure_storage(self.root / "detector" / digest(task.model_dump())[7:])
        env.reset(task)

    def _snapshot(self):

        state = self.env.snapshot()
        key = digest(state)
        durable_json(self.root / (key[7:] + ".json"), state)
        return state, key

    def _load_state(self, key):

        if not valid_ref(key):
            raise ValueError("invalid worker state reference")
        state = json.loads((self.root / (key[7:] + ".json")).read_text())
        if digest(state) != key:
            raise ValueError("worker state integrity differs")
        return state

    # window_started_monotonic, previous_window_finished_monotonic, detector_windo…。
    def public_state(self, *, full=True):
        e = self.env
        result = e.last_result

        def cards(name, ids):
            values = getattr(e, name)
            selected = values if full else {key: values[key] for key in ids}
            return {key: card.model_dump() for key, card in selected.items()}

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
            "replace_cards": full,
            "evidence": cards("evidence", result.evidence_card_ids if result else []),
            "anomalies": cards("anomalies", result.anomaly_card_ids if result else []),
            "visible": vars(e.replay.visible),
            "registry_hash": e.registry.hash,
            "detector_registry_hash": e.detectors.hash,
            "production": e.adapter.production,
            "pending_advance": e.pending_advance,
        }

    def dispatch(self, method, args):
        e = self.env
        # 故障后只保留观察与停止入口，不能继续执行或提交不完整状态。
        if method not in {"observe", "stop"}:
            if self._rpc_failure is not None:
                raise RuntimeError(
                    "tool service requires recovery"
                ) from self._rpc_failure
        # 只分派明确允许的远程方法并校验各方法参数。
        if method == "reset":
            key = digest(args["task"])
            if key not in self.allowed_tasks:
                raise ValueError("task is absent from coordinator episode manifest")
            self.task = self.allowed_tasks[key]
            e.configure_storage(self.root / "detector" / key[7:])
            e.reset(self.task, defer_window=args.get("defer_window", False))
            result = e.observe()
        elif method == "warm_start":
            key = digest(args["task"])
            if key not in self.allowed_tasks:
                raise ValueError("continuation task not approved")
            self.task = self.allowed_tasks[key]
            e.configure_storage(self.root / "detector" / key[7:])
            ref = self.task.initial_environment_ref
            if args["state"]["worker_state_ref"] != ref:
                raise ValueError("continuation state not approved")
            state = self._load_state(ref)
            result = e.start_from_snapshot(state, self.task, verified_state_ref=ref)
        elif method == "observe":
            result = e.observe()
        elif method == "present_result":
            result = e.present_result(args["result"], args["action"], args["limit"])
        elif method == "invocation":
            result = e.invocation(args.get("input_tokens", 0))
        elif method == "add_input_tokens":
            result = e.record_input_tokens(args["count"])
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
            result = e.step(
                args["call"],
                args.get("forced_error"),
                memory_committed=args.get("memory_committed", False),
            )
        elif method == "read_memory":
            case = args["case"]
            prior_reader = e.memory_reader
            e.memory_reader = lambda arguments: case
            try:
                result = e.step(
                    args["call"], memory_committed=args.get("memory_committed", False)
                )
            finally:
                e.memory_reader = prior_reader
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
            with measured("checkpoint.total"):
                state, key = self._snapshot()
            result = {
                "worker_state_ref": key,
                "pending_advance": state["pending_advance"],
                "task": self.task.model_dump(),
                "counters": state["counters"],
                "released_unique_nodes": state["released_unique_nodes"],
                "released_unique_edges": state["released_unique_edges"],
                "detector_window_timings": state["detector_window_timings"],
            }
        elif method == "open_next_window":
            result = e.open_next_window()
        elif method == "restore":
            key = args["state"]["worker_state_ref"]
            with measured("checkpoint.restore_load"):
                state = self._load_state(key)
            retry = args.get("retry_execution_error", False)
            if type(retry) is not bool:
                raise ValueError("retry_execution_error must be boolean")
            with measured("checkpoint.restore_apply"):
                e.restore(state, retry_execution_error=retry)
            result = None
        elif method == "match_triggers":

            index = getattr(self, "trigger_index", None)
            if index is None or index.records != args["records"]:
                index = self.trigger_index = TriggerIndex(args["records"])
            matches = index.match(
                e.replay.batch,
                e.replay.visible.event_ns,
            )
            result = {"records": index.records, "matches": matches}
        else:
            raise ValueError("RPC method is not allowed")
        return {
            "result": result,
            "state": self.public_state(
                full=method in {"reset", "restore", "warm_start"}
                or args.get("initial", False)
            ),
        }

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
        # 单个执行线程修改 Agent 视图；后台 detector 由窗口流水线独占。
        slots = BoundedSemaphore(4)
        with (
            socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server,
            ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="tool-mutation"
            ) as mutations,
            ThreadPoolExecutor(
                max_workers=4, thread_name_prefix="tool-connection"
            ) as clients,
        ):
            server.bind(str(path))
            os.chmod(path, 0o660)
            server.listen(4)
            while True:
                slots.acquire()
                try:
                    conn, _ = server.accept()
                    conn.settimeout(300)
                    if hasattr(socket, "SO_PEERCRED") and peer_uid(conn) != allowed_uid:
                        conn.close()
                        slots.release()
                        continue
                    future = clients.submit(self._serve_connection, conn, mutations)
                    future.add_done_callback(lambda _: slots.release())
                except BaseException:
                    slots.release()
                    raise

    def _rpc_response(self, method, arguments):
        try:
            response = self.dispatch(method, arguments)
        except Exception:
            logging.getLogger("apt_detection_agent.tool_worker").exception(
                "Tool worker RPC failed"
            )
            return {
                "error": {
                    "kind": "runtime_error",
                    "message": "Tool worker RPC failed; inspect tool-debug.log.",
                }
            }
        try:
            # Fail closed before the next mutating request can start.
            canonical(response)
        except (TypeError, ValueError, UnicodeError) as exc:
            self._rpc_failure = exc
            logging.getLogger("apt_detection_agent.tool_worker").exception(
                "Tool worker response encoding failed"
            )
            return {
                "error": {
                    "kind": "response_encoding_error",
                    "message": "Tool response could not be encoded; recovery required.",
                }
            }
        return response

    def _serve_connection(self, conn, mutations):
        with conn, conn.makefile("rwb") as stream:
            try:
                request = read_json_line(
                    stream, MAX_REQUEST, size_error="RPC message size"
                )
                method, arguments = request["method"], request.get("arguments", {})
                interval = request.get("progress_interval", RPC_PROGRESS_INTERVAL)
                if (
                    type(interval) not in (int, float)
                    or not 0.001 <= interval <= RPC_PROGRESS_INTERVAL
                ):
                    raise ValueError("invalid RPC progress interval")
                future = mutations.submit(self._rpc_response, method, arguments)
                while True:
                    try:
                        response = future.result(timeout=interval)
                        break
                    except FutureTimeout:
                        if request.get("progress") is True:
                            # Transport liveness only; no model observation or
                            # assertion that the operation has completed.
                            write_json_line(stream, {"rpc_progress": method})
                write_json_line(stream, response)
            except OSError:
                # Never retry an action whose execution may already have started.
                logging.getLogger("apt_detection_agent.tool_worker").warning(
                    "RPC client disconnected while sending response"
                )
            except Exception:
                logging.getLogger("apt_detection_agent.tool_worker").exception(
                    "Tool worker request framing failed"
                )
                try:
                    write_json_line(
                        stream,
                        {
                            "error": {
                                "kind": "runtime_error",
                                "message": "Tool worker RPC failed; inspect tool-debug.log.",
                            }
                        },
                    )
                except OSError:
                    pass


# ── 策略侧远程环境接口 ──
# 以远程调用实现调查循环所需的环境接口。
class RemoteEnvironment:
    def __init__(self, socket_path, task, expected_uid=None, timeout_seconds=300):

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
        self.rpc("observe", initial=True)
        if self._state["production"] and expected_uid is None:
            raise ValueError("production tool server UID must be configured")
        if self._state["registry_hash"] != self.registry.hash:
            raise ValueError("remote tool registry differs")

    def configure_investigation(self, ablations, memory_reader=None):
        configure_investigation(self, ablations, memory_reader)

    def present_result(self, result, action, limit):
        return self.rpc("present_result", result=result, action=action, limit=limit)

    def record_input_tokens(self, count):
        return self.rpc("add_input_tokens", count=count)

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
                    write_json_line(
                        stream,
                        {
                            "method": method,
                            "arguments": arguments,
                            "progress": True,
                            "progress_interval": max(
                                0.001,
                                min(RPC_PROGRESS_INTERVAL, self.timeout_seconds / 3),
                            ),
                        },
                    )
                    while True:
                        response = read_json_line(
                            stream,
                            self.task.budgets.tool_output_byte_limit + MAX_REQUEST,
                            size_error="RPC response size",
                        )
                        if isinstance(response, dict) and set(response) == {
                            "rpc_progress"
                        }:
                            if response["rpc_progress"] != method:
                                raise RPCProtocolError(
                                    "invalid_response", "RPC progress method differs"
                                )
                            continue
                        break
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

    # detectors, last_result。
    def _sync(self):
        s = self._state
        self.pending_advance = s.get("pending_advance", False)
        for k in ("calls", "decisions", "version", "done", "reason"):
            setattr(self, k, s[k])
        self._input_tokens = s["input_tokens"]
        self.observed_nodes = set(s["observed_nodes"])
        self.observed_edges = set(s["observed_edges"])
        for name, model in (
            ("evidence", EvidenceCard),
            ("anomalies", AnomalyCard),
        ):
            current = {} if s["replace_cards"] else getattr(self, name, {})
            current.update(
                {key: model.model_validate(value) for key, value in s[name].items()}
            )
            setattr(self, name, current)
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

    @property
    def input_tokens(self):
        return self._input_tokens

    def reset(self, task, *, defer_window=False):
        return self.rpc("reset", task=task.model_dump(), defer_window=defer_window)

    def observe(self):
        return self.rpc("observe")

    def invocation(self, input_tokens=0):
        return self.rpc("invocation", input_tokens=input_tokens)

    def validate(self, call):
        return self.rpc("validate", call=call.model_dump())

    # memory_committed=memory_committed)；或 self.rpc('step', call=call,
    # forced_error=forced_error, memory_committed=memory_committed)。
    def step(self, call, forced_error=None, *, memory_committed=False):
        call = call.model_dump() if hasattr(call, "model_dump") else call
        # Memory read is resolved against the current local structured state, never
        # served by the DB worker which intentionally does not own case memory.
        if call["tool_name"] == "read_memory":
            if self.memory_reader is None:
                raise ValueError("missing memory reader")
            case = self.memory_reader(call["arguments"])
            # Worker counts the attempt via its regular method; case payload is
            # provided in a bounded, typed public request, no database access.
            return self.rpc(
                "read_memory", call=call, case=case, memory_committed=memory_committed
            )
        return self.rpc(
            "step",
            call=call,
            forced_error=forced_error,
            memory_committed=memory_committed,
        )

    def reject(self, intended=None, error="invalid decision"):
        if hasattr(intended, "model_dump"):
            intended = intended.model_dump()
        return self.rpc("reject", intended=intended, error=error)

    def stop(self, reason, kind=None):
        return self.rpc("stop", reason=reason, kind=kind)

    def snapshot(self):
        return self.rpc("snapshot")

    # retry_execution_error=retry_execution_error)。
    def restore(self, state, retry_execution_error=False):
        return self.rpc(
            "restore", state=state, retry_execution_error=retry_execution_error
        )

    def configure_storage(self, root):
        # 工具进程拥有独立存储目录，不能采用策略侧提供的任意路径。
        pass

    def open_next_window(self):
        return self.rpc("open_next_window")

    def match_triggers(self, records):
        return self.rpc("match_triggers", records=records)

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
    }
    receipt = {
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
        or receipt.get("freeze_hash") != expected_hash
        or receipt.get("coordinator_uid") != expected_owner_uid
        or receipt.get("runtime_uid") != os.geteuid()
    ):
        raise ValueError("public freeze receipt identity or runtime scope mismatch")
    if set(receipt) != {
        "receipt_hash",
        "freeze_hash",
        "coordinator_uid",
        "runtime_uid",
        "resource_hashes",
    }:
        raise ValueError("unexpected metadata in public receipt")
    return receipt


# ── 命令入口：解析参数后调用上述公开流程 ──
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--socket", required=True)
    p.add_argument("--state-root", required=True)
    p.add_argument("--allowed-uid", type=int, required=True)
    a = p.parse_args()
    from apt_detection_agent.environment.environment import build_environment

    cfg = json.loads(Path(a.config).read_text())
    env, task = build_environment(cfg)
    permitted = [
        EpisodeTask.model_validate(t)
        for t in cfg.get("allowed_tasks", [task.model_dump()])
    ]

    handler = attach_file_handler(Path(a.state_root).parent / "logs/tool-debug.log")
    try:
        ToolWorker(env, task, a.state_root, permitted).serve(a.socket, a.allowed_uid)
    except BaseException:
        # 先保存首异常，再等待后台清理；清理失败不能替换故障起点。
        logging.getLogger("apt_detection_agent.tool_worker").exception("Tool service stopped")
        try:
            env.close()
        except BaseException:
            logging.getLogger("apt_detection_agent.tool_worker").exception("Tool cleanup failed")
        raise
    else:
        try:
            env.close()
        except BaseException:
            logging.getLogger("apt_detection_agent.tool_worker").exception("Tool cleanup failed")
            raise
    finally:
        detach_file_handler(handler)


if __name__ == "__main__":
    main()
