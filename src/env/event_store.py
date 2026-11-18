"""原始事件与检查点的增量持久化、完整性校验和已提交前缀恢复。"""

# 模块关系：大正文内容寻址 → 顺序事件哈希链 → 可读导出；二进制状态分块编码 → 检查点提交／恢复。模型输入与人读导出各有用途，不互为事实源。

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from weakref import WeakKeyDictionary
import copy
import fcntl
import hashlib
import json
import os
import shutil
import sys
import uuid

from env.schemas import task_inputs
from runtime_metrics import measured
from storage import atomic_json, canonical, digest, file_hash


# 输入：root：所属组件的根目录或产物存储对象。
#       value：待转换、校验或计算的输入值。
# 返回：原始结构或还原后的正文；路径、字节数或哈希不符时拒绝加载。
def hydrate(root, value):
    """还原嵌套内容引用，并校验每份原始产物。"""
    if isinstance(value, list):
        return [hydrate(root, item) for item in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {"$artifact"}:
        ref = value["$artifact"]
        path = (Path(root) / ref["path"]).resolve()
        if not path.is_relative_to(Path(root).resolve()):
            raise ValueError("artifact reference escapes episode")
        raw = path.read_bytes()
        if len(raw) != ref["bytes"]:
            raise ValueError("artifact size mismatch")
        payload = json.loads(raw)
        if digest(payload) != ref["hash"]:
            raise ValueError("artifact integrity mismatch")
        return payload
    return {key: hydrate(root, item) for key, item in value.items()}


# 用途：按事件类型把大正文保存为内容寻址产物，事件链仅保留可核验引用。
# 输入：root：所属组件的根目录或产物存储对象。
#       kind：当前记录／资源／阶段的类别标识。
#       payload：待编码、解析或提交的结构化正文。
# 返回：小记录正文或带 $artifact 的内容引用；不重复保存相同内容。
def store_payload(root, kind, payload):
    # 用途：按内容哈希保存单份正文并返回路径、哈希和字节数引用。
    # 输入：folder：正文分类存储目录。
    #       value：待转换、校验或计算的输入值。
    # 返回：字典（$artifact）。
    def artifact(folder, value):
        identity = digest(value)
        relative = f"{folder}/{identity[7:]}.json"
        path = Path(root) / relative
        if not path.exists():
            atomic_json(path, value)
        return {
            "$artifact": {
                "path": relative,
                "hash": identity,
                "bytes": path.stat().st_size,
            }
        }

    payload = copy.deepcopy(payload)
    if kind in ("tool", "llm", "cards", "model_response_error"):
        return artifact(
            {
                "tool": "observations",
                "llm": "responses",
                "cards": "records",
                "model_response_error": "responses",
            }[kind],
            payload,
        )
    if kind == "decision_start":
        payload["context"] = artifact("contexts", payload["context"])
    if kind == "decision_end" and payload.get("result") is not None:
        payload["result"] = artifact("observations", payload["result"])
    return payload


# 输入：root：所属组件的根目录或产物存储对象。
#       events：当前操作的记录序列；是否为图事件或轨迹事件由所属模块决定。
# 返回：None；具体状态／文件更新见下方执行步骤。
def seed_events(root, events):
    """校验后的新合同前缀导入独立分支，保留原身份和原始观察。"""
    root = Path(root)
    if (root / "events.jsonl").exists():
        raise ValueError("seed requires a fresh episode")
    with (root / "events.jsonl").open("xb") as handle:
        for row in events:
            stored = {
                **row,
                "payload": store_payload(root, row["kind"], row["payload"]),
            }
            handle.write((canonical(stored) + "\n").encode())
        handle.flush()
        os.fsync(handle.fileno())
    read_events(root / "events.jsonl")


# 用途：还原事件正文并逐条校验序号与哈希链，返回完整已读取事件。
# 输入：path：待读取、写入或核验的路径。
# 返回：按真实序号排列且已校验哈希链的事件列表。
def read_events(path):
    path = Path(path)
    records, previous = [], None
    with path.open() as handle:
        for line in handle:
            row = hydrate(path.parent, json.loads(line))
            body = {k: v for k, v in row.items() if k != "span_hash"}
            if (
                row["sequence_id"] != len(records) + 1
                or row["previous_hash"] != previous
                or digest(body) != row["span_hash"]
            ):
                raise ValueError("event order or integrity mismatch")
            records.append(row)
            previous = row["span_hash"]
    return records


# 类型职责：单运行事件链写入器；持锁、单调序号、内容哈希和已提交前缀恢复。
class EventRecorder:
    # 用途：初始化 EventRecorder 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：root：所属组件的根目录或产物存储对象。
    #       run_id：一次运行的唯一标识。
    #       resource_refs：来源证据或资源身份引用。
    #       recover_sequence：检查点承诺的事件序号或当前编码序号；默认 None。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, root, run_id, resource_refs, recover_sequence=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "events.jsonl"
        self.run_id, self.resources = run_id, resource_refs
        self.attempt_id = uuid.uuid4().hex
        self._lock = (self.root / ".event-writer.lock").open("a+")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if recover_sequence is not None:
                self._recover(recover_sequence)
            rows = self.read()
            if rows and any(
                r["rollout_id"] != run_id or r["resource_refs"] != resource_refs
                for r in rows
            ):
                raise ValueError("event identity differs")
            self.sequence = len(rows)
            self.previous = rows[-1]["span_hash"] if rows else None
        except BaseException:
            self.close()
            raise

    # 用途：校验检查点指向的事件前缀，把未提交尾部隔离后恢复写入位置。
    # 输入：sequence：检查点承诺的事件序号或当前编码序号。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def _recover(self, sequence):
        raw = self.path.read_bytes() if self.path.exists() else b""
        lines = raw.splitlines(keepends=True)
        if len(lines) < sequence:
            raise ValueError("checkpoint ahead of durable events")
        previous = None
        for i, line in enumerate(lines[:sequence]):
            row = hydrate(self.root, json.loads(line))
            if (
                row["sequence_id"] != i + 1
                or row["previous_hash"] != previous
                or digest({k: v for k, v in row.items() if k != "span_hash"})
                != row["span_hash"]
            ):
                raise ValueError("checkpoint event prefix corrupt")
            previous = row["span_hash"]
        if len(lines) > sequence:
            directory = self.root / "interrupted"
            directory.mkdir(exist_ok=True)
            tail = directory / (self.attempt_id + ".jsonl")
            with tail.open("xb") as handle:
                handle.write(b"".join(lines[sequence:]))
                handle.flush()
                os.fsync(handle.fileno())
            with self.path.open("r+b") as handle:
                handle.truncate(sum(map(len, lines[:sequence])))
                handle.flush()
                os.fsync(handle.fileno())

    # 用途：读取当前存储对象的记录并保留其身份校验要求。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：当前完整事件列表；事件文件尚不存在时返回空列表。
    def read(self):
        return read_events(self.path) if self.path.exists() else []

    # 用途：持久追加带父引用和哈希链的真实执行事件，大正文按内容寻址保存。
    # 输入：kind：当前记录／资源／阶段的类别标识。
    #       payload：待编码、解析或提交的结构化正文。
    #       parent：所属上下文或父事件的引用；默认 None。
    # 返回：新事件 span_id；只有成功写入并同步后才更新 recorder 游标。
    # 状态：更新实例字段 sequence, previous。
    def append(self, kind, payload, parent=None):
        sequence = self.sequence + 1
        row = {
            "rollout_id": self.run_id,
            "attempt_id": self.attempt_id,
            "sequence_id": sequence,
            "span_id": f"SPAN-{sequence:08}",
            "parent_span_id": parent,
            "kind": kind,
            "resource_refs": self.resources,
            "previous_hash": self.previous,
            "payload": copy.deepcopy(payload),
        }
        row["span_hash"] = digest(row)
        stored = {**row, "payload": store_payload(self.root, kind, payload)}
        with self.path.open("ab") as handle:
            handle.write((canonical(stored) + "\n").encode())
            handle.flush()
            os.fsync(handle.fileno())
        self.sequence, self.previous = sequence, row["span_hash"]
        return row["span_id"]

    # 用途：将指定名称的报告原子写入当前记录器根目录。
    # 输入：name：当前对象、资源或字段的名称。
    #       value：待转换、校验或计算的输入值。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def write(self, name, value):
        atomic_json(self.root / name, value)

    # 用途：释放当前对象持有的连接、文件或模型资源，供正常结束和异常清理复用。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 _lock。
    def close(self):
        if getattr(self, "_lock", None) is not None:
            self._lock.close()
            self._lock = None


# 用途：从原始事件导出供人阅读的轨迹视图，不作为模型运行输入。
# 输入：root：所属组件的根目录或产物存储对象。
#       output：本阶段的输出位置；默认 None。
# 返回：人读导出文件路径；原事件与模型输入仍以原始引用为准。
def export_readable(root, output=None):
    root = Path(root)
    steps = []
    for event in read_events(root / "events.jsonl"):
        if (
            event["kind"] in ("decision_start", "initial_state", "local_recovery")
            or not steps
        ):
            steps.append({"step": len(steps) + 1, "events": []})
        steps[-1]["events"].append(event)
    target = Path(output) if output else root / "trace.json"
    atomic_json(target, {"steps": steps})
    return target


# 用途：检查引用是否指向本运行内允许读取的内容寻址产物。
# 输入：ref：内容寻址引用或记录标识。
# 返回：isinstance(ref, str) and len(ref) == 71 and ref.startswith('sha256:') and all((c
# in '0123456789abcdef' for c in ref[7:]))。
def valid_ref(ref):
    return (
        isinstance(ref, str)
        and len(ref) == 71
        and ref.startswith("sha256:")
        and all(c in "0123456789abcdef" for c in ref[7:])
    )


# 用途：对目录执行同步，确保已提交文件名在恢复时可见。
# 输入：path：待读取、写入或核验的路径。
# 返回：None；具体状态／文件更新见下方执行步骤。
def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


# 用途：写入并同步 JSON 及父目录，供检查点提交使用。
# 输入：path：待读取、写入或核验的路径。
#       value：待转换、校验或计算的输入值。
# 返回：None；具体状态／文件更新见下方执行步骤。
def durable_json(path, value):
    atomic_json(path, value, indent=None)
    sync_directory(Path(path).parent)


# 类型职责：受信任内部二进制快照包装；深拷贝复用不可变字节。
@dataclass(frozen=True, eq=False)
class BinaryState:
    """Owned immutable bytes, never sent to the policy or decoded as code here."""

    # 字段：data — 当前模型或预处理阶段使用的图／特征对象。
    data: bytes

    # 用途：复用不可变二进制状态对象，避免快照深拷贝重复大块数据。
    # 输入：memo：deepcopy 协议的已复制对象缓存；本实现不读取此参数，保留统一回调／协议签名。
    # 返回：self。
    def __deepcopy__(self, memo):
        return self


# 类型职责：以声明字段保存 _StoredBlock 配置／状态；字段含义见下方逐项说明。
@dataclass(frozen=True)
class _StoredBlock:
    # 字段：ref — 内容寻址引用或记录标识。
    ref: str


# 用途：解码快照 JSON 并恢复其中专用状态对象。
# 输入：raw：尚未规范化的记录或原始图表示。
# 返回：value(json.loads(raw, object_hook=object_hook))。
def _decode_json(raw):
    # Graph IDs recur across independently decoded leaves. Intern only short
    # immutable strings, leaving every mutable container independently owned.
    # The interpreter's intern table releases dynamically interned strings when
    # their owners are gone; a separate cache would retain unused IDs or thrash.
    # 用途：编码 JSON 字符串供增量状态编码器使用。
    # 输入：value：待转换、校验或计算的输入值。
    # 返回：sys.intern(value) if len(value) <= 256 else value。
    def string(value):
        return sys.intern(value) if len(value) <= 256 else value

    # 用途：按对象类型编码状态值，并处理二进制或内容引用。
    # 输入：item：当前处理的一条记录或序列元素。
    # 返回：string(item)；或 item。
    def value(item):
        if isinstance(item, str):
            return string(item)
        if isinstance(item, list):
            for index, child in enumerate(item):
                item[index] = value(child)
        # Nested dictionaries have already passed through object_hook.
        return item

    # 用途：解码时识别专用状态标记并恢复对应对象。
    # 输入：item：当前处理的一条记录或序列元素。
    # 返回：item。
    def object_hook(item):
        for key, child in item.items():
            item[key] = value(child)
        return item

    return value(json.loads(raw, object_hook=object_hook))


# 类型职责：把大检测状态拆成内容寻址块，主检查点仅引用已经保存的块。
class BlockStore:
    # 用途：初始化 BlockStore 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：root：所属组件的根目录或产物存储对象。
    #       binary_chunk_bytes：二进制状态每块的字节数；默认 4 * 1024 * 1024。
    #       list_items：分块列表中的元素；默认 1024。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, root, *, binary_chunk_bytes=4 * 1024 * 1024, list_items=1024):
        if binary_chunk_bytes <= 0 or list_items <= 0:
            raise ValueError("checkpoint block sizes must be positive")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        sync_directory(self.root.parent)
        self.binary_chunk_bytes, self.list_items = binary_chunk_bytes, list_items
        self._known = set()
        self._binary_refs = WeakKeyDictionary()
        self._lock = Lock()

    # 用途：根据状态块身份定位存储路径。
    # 输入：ref：内容寻址引用或记录标识。
    # 返回：self.root / ref[7:]。
    def _path(self, ref):
        if not valid_ref(ref):
            raise ValueError("invalid checkpoint block ref")
        return self.root / ref[7:]

    # 用途：把不可变状态块写入内容寻址仓库，返回可恢复引用。
    # 输入：raw：尚未规范化的记录或原始图表示。
    #       stats：编码或执行的统计信息。
    # 返回：ref。
    def _put(self, raw, stats):
        ref = "sha256:" + hashlib.sha256(raw).hexdigest()
        path = self._path(ref)
        with self._lock:
            if ref not in self._known:
                if path.exists():
                    if file_hash(path) != ref:
                        raise ValueError("checkpoint block corrupt")
                else:
                    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
                    try:
                        with tmp.open("xb") as f:
                            f.write(raw)
                            f.flush()
                            os.fsync(f.fileno())
                        os.replace(tmp, path)
                        sync_directory(path.parent)
                        stats["written_bytes"] += len(raw)
                        stats["written_blocks"] += 1
                    finally:
                        tmp.unlink(missing_ok=True)
                self._known.add(ref)
        stats["logical_bytes"] += len(raw)
        stats["blocks"] += 1
        return ref

    # 用途：保存当前状态或训练检查点，供后续恢复／发布消费。
    # 输入：value：待转换、校验或计算的输入值。
    # 返回：(ref, stats)。
    def save(self, value):
        stats = dict(
            logical_bytes=0,
            binary_bytes=0,
            reused_binary_bytes=0,
            written_bytes=0,
            blocks=0,
            written_blocks=0,
        )

        # 用途：构造或读取编码中的独立内容块，避免重复写入相同状态。
        # 输入：node：目标实体记录或 node: 前缀的实体标识。
        # 返回：self._put(canonical(node).encode(), stats)。
        def block(node):
            return self._put(canonical(node).encode(), stats)

        # 用途：递归保留可序列化的 JSON 表示，专用状态另由编码器处理。
        # 输入：item：当前处理的一条记录或序列元素。
        # 返回：False；或 all((json_only(v) for v in item.values()))；或 all((json_only(v)
        # for v in item))；或 其他分支见函数内 return。
        def json_only(item):
            if isinstance(item, BinaryState):
                return False
            if isinstance(item, dict):
                return all(json_only(v) for v in item.values())
            if isinstance(item, list):
                return all(json_only(v) for v in item)
            return True

        # 用途：递归处理当前嵌套列表／字典，按外层函数的规则收集或投影字段。
        # 输入：item：当前处理的一条记录或序列元素。
        # 返回：item.ref；或 self._binary_refs[item]；或 ref；或 其他分支见函数内 return。
        def visit(item):
            if isinstance(item, _StoredBlock):
                return item.ref
            if isinstance(item, BinaryState):
                stats["binary_bytes"] += len(item.data)
                if item in self._binary_refs:
                    stats["reused_binary_bytes"] += len(item.data)
                    return self._binary_refs[item]
                raw = item.data
                chunks = [
                    self._put(raw[i : i + self.binary_chunk_bytes], stats)
                    for i in range(0, len(raw), self.binary_chunk_bytes)
                ]
                ref = block(["binary", len(raw), chunks])
                self._binary_refs[item] = ref
                return ref
            if isinstance(item, dict):
                return block(["dict", [[k, visit(v)] for k, v in sorted(item.items())]])
            if isinstance(item, list):
                # Fixed-size leaves preserve the references of the unchanged prefix.
                chunks = []
                for i in range(0, len(item), self.list_items):
                    leaf = item[i : i + self.list_items]
                    chunks.append(
                        block(["json", leaf])
                        if json_only(leaf)
                        else block(["items", [visit(v) for v in leaf]])
                    )
                return block(["list", len(item), chunks])
            # Inline scalars in one small JSON leaf; never one file per tensor value.
            return block(["json", item])

        with measured("checkpoint.v3_encode_write"):
            ref = visit(value)
        return ref, stats

    # 用途：读取已保存状态或资源，按本组件合同恢复对象。
    # 输入：ref：内容寻址引用或记录标识。
    # 返回：visit(ref)。
    def load(self, ref):
        # 仅缓存少量已校验原始块，避免与完整解码状态同时保留整份输入字节。
        verified = OrderedDict()
        cached_bytes = 0
        cache_limit = 16 * 1024 * 1024

        # 用途：取得编码对象的原始状态表示，供持久化层处理。
        # 输入：key：映射键或内容寻址身份。
        # 返回：verified[key]；或 data。
        def raw(key):
            nonlocal cached_bytes
            if key in verified:
                verified.move_to_end(key)
                return verified[key]
            data = self._path(key).read_bytes()
            if "sha256:" + hashlib.sha256(data).hexdigest() != key:
                raise ValueError("checkpoint block corrupt")
            if len(data) <= cache_limit:
                while cached_bytes + len(data) > cache_limit:
                    _, discarded = verified.popitem(last=False)
                    cached_bytes -= len(discarded)
                verified[key] = data
                cached_bytes += len(data)
            return data

        # 用途：递归处理当前嵌套列表／字典，按外层函数的规则收集或投影字段。
        # 输入：key：映射键或内容寻址身份。
        # 返回：node[1]；或 按推导式整理的映射；或 values；或 其他分支见函数内 return。
        def visit(key):
            node = _decode_json(raw(key))
            kind = node[0]
            if kind == "json" and len(node) == 2:
                return node[1]
            if kind == "dict" and len(node) == 2:
                pairs = node[1]
                if len({p[0] for p in pairs}) != len(pairs):
                    raise ValueError("duplicate checkpoint key")
                return {k: visit(v) for k, v in pairs}
            if kind in ("items", "list"):
                values = (
                    [visit(k) for k in node[1]]
                    if kind == "items"
                    else [v for k in node[2] for v in visit(k)]
                )
                if kind == "list" and len(values) != node[1]:
                    raise ValueError("checkpoint list length differs")
                return values
            if kind == "binary" and len(node) == 3:
                data = b"".join(raw(k) for k in node[2])
                if len(data) != node[1]:
                    raise ValueError("checkpoint binary length differs")
                return BinaryState(data)
            raise ValueError("unsupported checkpoint block")

        return visit(ref)


# 类型职责：单写者窗口存储；结果不可变，续算状态独立于 Agent 提交位置。
class DetectorWindowStore:
    """单写者窗口存储；结果不可变，续算状态独立于 Agent 提交位置。"""

    # 用途：初始化 DetectorWindowStore 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：root：所属组件的根目录或产物存储对象。
    #       identity：本阶段身份与上游依赖身份。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, root, identity):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.blocks = BlockStore(self.root / "objects")
        self.identity = identity
        self.cache = OrderedDict()
        self.cache_lock = Lock()
        manifest = self.root / "identity.json"
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            if "task" in saved:
                saved["task"] = task_inputs(saved["task"])
            expected = dict(identity)
            if "task" in expected:
                expected["task"] = task_inputs(expected["task"])
            if saved != expected:
                raise ValueError("detector window store identity differs")
        else:
            durable_json(manifest, identity)
        path = self.root / "latest.json"
        self.latest = json.loads(path.read_text()) if path.exists() else None

    # 用途：记录窗口边界与其检测状态，形成可恢复的提交单元。
    # 输入：sequence：检查点承诺的事件序号或当前编码序号。
    # 返回：self.cache[sequence]。
    def window(self, sequence):
        with self.cache_lock:
            if sequence not in self.cache:
                path = self.root / f"{sequence:08}.json"
                ref = json.loads(path.read_text())["ref"]
                self.cache[sequence] = self.blocks.load(ref)
                while len(self.cache) > 2:
                    self.cache.popitem(last=False)
            return self.cache[sequence]

    # 输入：sequence：检查点承诺的事件序号或当前编码序号。
    #       window：当前固定窗口的边界及处理清单。
    #       state：已捕获的运行状态或待恢复快照。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 latest。
    def commit(self, sequence, window, state):
        """先落盘全部组件，最后发布完成位置；未发布组件不会用于恢复。"""
        ref, _ = self.blocks.save(window)
        state_store = BlockStore(self.root / "state" / str(sequence))
        state_ref, _ = state_store.save(state)
        durable_json(
            self.root / f"{sequence:08}.json",
            {
                "ref": ref,
                "start": window["manifest"]["window_start"],
                "end": window["manifest"]["window_end"],
            },
        )
        latest = {"sequence": sequence, "state_ref": state_ref}
        durable_json(self.root / "latest.json", latest)
        previous = self.latest
        self.latest = latest
        if previous and previous["sequence"] != sequence:
            shutil.rmtree(self.root / "state" / str(previous["sequence"]))
        with self.cache_lock:
            self.cache[sequence] = window
            while len(self.cache) > 2:
                self.cache.popitem(last=False)

    # 用途：从调用方提供的快照还原状态，并执行本实现的身份或一致性检查。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；或 store.load(self.latest['state_ref'])。
    def restore(self):
        if not self.latest:
            return None
        store = BlockStore(self.root / "state" / str(self.latest["sequence"]))
        return store.load(self.latest["state_ref"])

    # 输入：root：所属组件的根目录或产物存储对象。
    #       identity：本阶段身份与上游依赖身份。
    # 返回：target。
    def fork(self, root, identity):
        """显式创建后续任务时复制必要引用；来源运行不再参与写入。"""
        target = DetectorWindowStore(root, identity)
        if target.latest is not None:
            raise ValueError("continuation output already exists")
        for sequence in range(1, self.latest["sequence"] + 1):
            window = self.window(sequence)
            ref, _ = target.blocks.save(window)
            durable_json(
                target.root / f"{sequence:08}.json",
                {
                    "ref": ref,
                    "start": window["manifest"]["window_start"],
                    "end": window["manifest"]["window_end"],
                },
            )
        sequence = self.latest["sequence"]
        state = BlockStore(target.root / "state" / str(sequence))
        ref, _ = state.save(self.restore())
        durable_json(
            target.root / "latest.json", {"sequence": sequence, "state_ref": ref}
        )
        return target

    # 输入：detector：待训练、评价或显示的检测模型。
    #       start：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    #       end：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    #       visible：携带公开时间上界的 Visibility 对象。
    # 返回：迭代产出：row。
    def rows(self, detector, start, end, visible):
        """只读取查询范围内已提交窗口；后台位置不改变调用者的可见性。"""
        sequence = self.latest["sequence"] if self.latest else 0
        for index in range(1, sequence + 1):
            path = self.root / f"{index:08}.json"
            # 窗口边界索引很小，评分正文按需加载。
            meta = json.loads(path.read_text())
            if "start" in meta and (
                meta["end"] > visible or meta["end"] <= start or meta["start"] >= end
            ):
                continue
            window = self.window(index)
            if window["manifest"]["window_end"] <= visible:
                for row in window["scores"].get(detector, []):
                    if start <= row.get("score_event_time", row["event_ns"]) < end:
                        yield row

    # 用途：释放当前对象持有的连接、文件或模型资源，供正常结束和异常清理复用。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def close(self):
        self.cache.clear()
