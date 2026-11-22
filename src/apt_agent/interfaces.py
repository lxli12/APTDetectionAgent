"""调查组件的结构化接口；实现通过依赖注入组合，无需继承公共基类。"""

# 模块关系：先定义单步与模型响应，再声明 Agent／Model／Formatter／Memory／Environment 协议；Protocol
# 约定输入输出，真正行为由具体实现承担。

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


# 类型职责：一次 Agent.step 的返回合同：observation 为公开观察，done 为终止标志，reason 为停止原因。
@dataclass(frozen=True)
class StepResult:
    # 字段：observation — 最新公开环境观察，供下一步构建上下文。
    observation: dict
    # 字段：done — 环境是否终止；不等于完整数据流已完成。
    done: bool
    # 字段：reason — 终止或状态转换原因；完整完成应核对具体原因。
    reason: str | None


# 类型职责：整次调查生命周期协议，具体实现必须提供初始化、单步、收尾和清理。
class Agent(Protocol):
    # 用途：清空本对象的运行状态，按新任务或初始资源重新建立起点。
    # 输入：task：一次调查任务，包含数据边界、身份、工具限制与总预算。
    #       resume：是否在同一输出目录从已提交检查点恢复；默认 False。
    #       source_checkpoint：独立续跑所引用的已验证来源检查点；默认 None。
    # 返回：初始化／恢复后的公开观察字典；不执行模型决策。
    def reset(self, task, *, resume: bool = False, source_checkpoint=None) -> dict: ...

    # 用途：执行一次当前组件的动作并更新公开观察，终止状态由结果显式表示。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：StepResult，含 observation、done 与 reason。
    def step(self) -> StepResult: ...

    # 用途：在运行已终止后汇总并写出结果；未终止时不能把部分运行标为完成。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：已终止运行的结果字典。
    def finish(self) -> dict: ...

    # 用途：释放当前对象持有的连接、文件或模型资源，供正常结束和异常清理复用。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；释放本实现持有的资源。
    def close(self) -> None: ...


# 类型职责：模型适配层返回值：决策、原响应、用量、供应商身份和可选训练 token 轨迹；不等于业务校验通过。
@dataclass(frozen=True)
class ModelResponse:
    """适配器已解析的跨组件响应；业务校验由 Validator 执行。"""

    # 字段：decision — 模型解析后的提议；仍须经过业务校验。
    decision: dict
    # 字段：raw_response — 供应商／本地模型实际输出，供原始审计。
    raw_response: Any = None
    # 字段：usage — 模型或工具实际返回的用量统计。
    usage: dict = field(default_factory=dict)
    # 字段：provider_metadata — 供应商返回的模型版本与请求元数据。
    provider_metadata: dict = field(default_factory=dict)
    # 字段：token_trace — 可选生成 token 与概率轨迹，仅训练及审计消费。
    token_trace: dict | None = None


# 类型职责：模型生成协议；API 与本地策略通过 act 返回同一种响应，采样状态可独立恢复。
class Model(Protocol):
    # 字段：policy_hash — 模型策略身份摘要。
    policy_hash: str

    # 字段：last_raw_response — 最近实际模型响应，错误时仍用于审计。
    last_raw_response: Any

    # 用途：根据传入上下文产生一次模型响应；不直接执行其中的工具提议。
    # 输入：context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
    # 返回：ModelResponse，含 decision、raw_response、usage 和可选 token_trace。
    def act(self, context: dict) -> ModelResponse: ...

    # 用途：清空本对象的运行状态，按新任务或初始资源重新建立起点。
    # 输入：task：一次调查任务，包含数据边界、身份、工具限制与总预算。
    # 返回：None；初始化策略采样状态。
    def reset(self, task) -> None: ...

    # 用途：捕获恢复所需的当前状态，交给调用方持久化，不推进数据窗口。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：可序列化策略状态；无状态策略返回 None。
    def snapshot(self) -> dict | None: ...

    # 用途：从调用方提供的快照还原状态，并执行本实现的身份或一致性检查。
    # 输入：state：已捕获的运行状态或待恢复快照。
    #       events：检查点已提交的模型／动作事件列表，供策略恢复校验。
    # 返回：None；恢复采样状态并校验已保存响应。
    def restore(self, state: dict | None, events: list[dict]) -> None: ...

    # 用途：释放当前对象持有的连接、文件或模型资源，供正常结束和异常清理复用。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；释放模型适配器资源。
    def close(self) -> None: ...


# 类型职责：消息格式协议；将上下文正文和同轮工具目录转换为实际模型输入。
class Formatter(Protocol):

    # 用途：把上下文和工具合同格式化成模型消息，保持系统指令与用户数据分离。
    # 输入：context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
    #       tools：本轮实际允许使用的模型工具合同列表。
    #       system：系统提示词文本。
    # 返回：模型 messages 列表，每条包含聊天角色及内容。
    def format(self, context: dict, tools: list[dict], system: str) -> list[dict]: ...


# 类型职责：调查状态协议；涵盖读视图、原子事务、查询历史、触发唤醒与恢复。
class Memory(Protocol):
    """当前调查读模型与事务合同；存储实现负责维护这些版本化视图。"""

    # 字段：version — 可恢复记录的版本号，不是时间窗口编号。
    version: int
    # 字段：focus — 当前选中的调查案件标识。
    focus: str | None
    # 字段：cases — 按 case_id 保存的案件当前视图。
    cases: dict
    # 字段：notes — 按 note_id 保存的发现／假设记录。
    notes: dict
    # 字段：tasks — 按 task_id 保存的未决问题、状态及唤醒条件。
    tasks: dict
    # 字段：presented_records — 已向模型展示过的记录 ID，控制可引用资格。
    presented_records: set
    # 字段：presented_members — 每条记录已展示的实体／事件成员覆盖，防止引用未读成员。
    presented_members: dict
    # 字段：summaries — 带来源哈希的历史压缩摘要，不替代 notes 或原始轨迹。
    summaries: dict
    # 字段：alerts — 按 alert_id 保存的当前告警记录。
    alerts: dict
    # 字段：evidence — 按 record_id 保存的不可变原始证据卡。
    evidence: dict
    # 字段：anomalies — 按 record_id 保存的不可变检测异常卡。
    anomalies: dict
    # 字段：queries — 模型真实动作、补全参数和工具反馈的连续历史。
    queries: list
    # 字段：alert_history — 所有告警版本的历史。
    alert_history: list
    # 字段：provisional_snapshots — 逐决策暂定攻击节点快照，供隔离训练评价。
    provisional_snapshots: list

    # 用途：取得供上下文使用的记忆投影视图，保留权威状态不被裁剪。
    # 输入：start：当前组件处理范围的起止边界；事件范围使用 UTC 纳秒且右端不含。
    # 返回：仅用于本轮上下文的隔离记忆视图。
    def context_view(self, start: int) -> "Memory": ...

    # 用途：设置焦点案件并更新复查时间。
    # 输入：case_id：现有调查案件标识。
    #       now：当前允许公开数据的 UTC 纳秒上界，右端不含。
    # 返回：None；更新当前案件焦点和复查时间。
    def set_focus(self, case_id: str, now: int) -> None: ...

    # 输入：成功读取的任务 ID 和公开时间；更新所属案件的当前任务并发布记忆投影。
    # 返回：None；不执行任务，也不更改完成状态。
    def select_task(self, task_id: str, now: int) -> None: ...

    # 输入：已有任务 ID；返回任务、相关笔记与明确来源记录，供选中任务时直接读取。
    def task_records(self, task_id: str) -> list: ...

    # 输入：已选工作集、读取操作及页上限；返回冻结页与可由 read_memory 使用的续页令牌。
    def page_records(self, arguments: dict, rows: list, size: int) -> dict: ...

    # 输入：记忆工具结果和展示上限；返回同一查询的小页，不重新检索。
    def present_result(self, result: dict, size: int) -> dict: ...

    # 用途：返回当前组件实际公开的能力元数据，供装配和上下文目录使用。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：实际记忆能力与触发限制的字典。
    def capabilities(self) -> dict: ...

    # 用途：捕获恢复所需的当前状态，交给调用方持久化，不推进数据窗口。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：可恢复的完整记忆状态字典。
    def snapshot(self) -> dict: ...

    # 用途：从调用方提供的快照还原状态，并执行本实现的身份或一致性检查。
    # 输入：data：当前模型或预处理阶段使用的图／特征对象。
    # 返回：None；恢复版本链及各读视图。
    def restore(self, data: dict) -> None: ...

    # 用途：接收环境已产生的不可变证据与异常卡片，新增观察才更新记忆版本。
    # 输入：env：实现 Environment 合同的当前调查环境。
    # 返回：None；接收已生成的证据和异常卡片。
    def ingest(self, env) -> None: ...

    # 用途：在隔离副本上预演记忆事务，成功后返回可检查的事务后视图。
    # 输入：operations：按顺序原子提交的内部记忆操作。
    #       env：实现 Environment 合同的当前调查环境。
    #       context_ids：本轮实际允许引用的记录与成员标识集合。
    #       decision_id：由执行层生成的决策标识，用于事务幂等及轨迹关联。
    # 返回：事务后的隔离记忆视图；失败不得修改正式状态。
    def preview(self, operations, env, context_ids, decision_id): ...

    # 用途：按决策身份幂等提交整组记忆操作；任一操作失败则恢复事务前快照。
    # 输入：operations：按顺序原子提交的内部记忆操作。
    #       env：实现 Environment 合同的当前调查环境。
    #       context_ids：本轮实际允许引用的记录与成员标识集合。
    #       decision_id：由执行层生成的决策标识，用于事务幂等及轨迹关联；默认 None。
    #       decision_index：当前轨迹中的决策位置，供训练快照定位；默认 None。
    # 返回：None；原子提交或回滚，按 decision_id 保持幂等。
    def transaction(
        self, operations, env, context_ids, decision_id=None, decision_index=None
    ): ...

    # 用途：保存真实模型动作及反馈供连续上下文使用，不自动创建调查结论。
    # 输入：decision：已解析的动作信封或当前待校验的模型决策。
    #       result：本次工具／模型／阶段的实际返回值。
    #       context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
    #       visible_until：当前允许公开数据的 UTC 纳秒上界，右端不含。
    #       requested：模型原始提议或服务响应，不应在补全时原地改写；默认 None。
    #       result_ref：已保存原始工具反馈的内容引用；默认 None。
    #       memory_changes：本次事务实际修改的记忆记录摘要；默认 None。
    # 返回：None；追加真实动作／反馈历史并更新版本。
    def record_query(
        self,
        decision,
        result,
        context,
        visible_until,
        requested=None,
        result_ref=None,
        memory_changes=None,
    ): ...

    # 用途：匹配新公开窗口中的订阅条件并唤醒等待任务。
    # 输入：env：实现 Environment 合同的当前调查环境。
    # 返回：案件到实际触发命中的映射，并更新等待任务状态。
    def wake(self, env): ...

    # 用途：返回当前仍有效的告警副本，撤回告警只保留在历史中。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：有效告警列表副本。
    def active_alerts(self): ...

    # 用途：读取调查记忆的案件详情或文本检索结果，续页使用首次查询冻结结果。
    # 输入：arguments：当前函数或工具操作的入参集合。
    #       size：本次读取／处理的数量限制；其具体单位由当前函数定义；默认 None。
    # 返回：records 页、可选案件信息及 next_page_token。
    def read_memory(self, arguments: dict, size: int | None = None) -> dict: ...


MemoryFactory = Callable[[str, str], Memory]


# 类型职责：时间门控环境协议；公开观察与工具执行统一经此接口，数据读取由适配器实现。
class Environment(Protocol):
    """模型无关环境合同；具体数据读取由 adapter 实现。"""

    # 字段：done — 环境是否终止；不等于完整数据流已完成。
    done: bool
    # 字段：pending_advance — 当前窗口已请求结束、尚待 checkpoint 后真正开下一窗。
    pending_advance: bool
    # 字段：reason — 终止或状态转换原因；完整完成应核对具体原因。
    reason: str | None
    # 字段：registry — 当前工具或检测器注册表。
    registry: Any
    # 字段：task — 一次调查任务，包含数据边界、身份、工具限制与总预算。
    task: Any
    # 字段：ablations — 控制记忆、历史、压缩和检测器的消融开关。
    ablations: dict
    # 字段：memory_reader — 读取调查记忆的回调；禁用记忆时不可提供可调用入口。
    memory_reader: Callable | None
    # 字段：last_result — 最近一次工具执行或拒绝的结构化 ToolResult。
    last_result: Any
    # 字段：input_tokens — 模型实际消耗的输入 token 数。
    input_tokens: int
    # 字段：decisions — 当前环境累计的模型调用／决策计数。
    decisions: int
    # 字段：calls — 累计尝试的工具调用数。
    calls: int
    # 字段：observed_nodes — 环境已经释放且可引用的实体集合。
    observed_nodes: set
    # 字段：observed_edges — 已公开并可引用的不同原始事件 ID。
    observed_edges: set
    # 字段：evidence — 证据／异常记录或其引用集合；不表示真实攻击标签。
    evidence: dict
    # 字段：anomalies — 证据／异常记录或其引用集合；不表示真实攻击标签。
    anomalies: dict
    # 字段：window_started_monotonic — 当前调查窗口开始的单调时钟时间。
    window_started_monotonic: float
    # 字段：previous_window_finished_monotonic — 上一个调查窗口结束的单调时钟时间。
    previous_window_finished_monotonic: float | None
    # 字段：detector_window_timings — 各数据窗口检测过程的实际耗时与资源记录。
    detector_window_timings: list[dict]

    # 用途：注入消融开关及记忆读取回调，决定实际可用工具和调查行为。
    # 输入：ablations：控制记忆、历史、压缩和检测器的消融开关。
    #       memory_reader：读取调查记忆的回调；禁用记忆时不可提供可调用入口；默认 None。
    # 返回：None；安装消融配置和记忆读取入口。
    def configure_investigation(
        self, ablations: dict[str, bool], memory_reader: Callable | None = None
    ) -> None: ...

    # 用途：累计真实模型输入 token；达到总预算时停止后续调用。
    # 输入：count：本次实际输入 token 数或待累计数量。
    # 返回：bool，是否仍允许继续使用模型输入预算。
    def record_input_tokens(self, count: int) -> bool: ...

    # 用途：设置检测状态与快照的持久化位置，不创建新的实验身份。
    # 输入：root：所属组件的根目录或产物存储对象。
    # 返回：None；绑定检测状态的持久化位置。
    def configure_storage(self, root) -> None: ...

    # 用途：在本窗已提交后公开下一数据窗口；末尾返回终止观察。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：新的公开观察；当前窗口必须先被标为待推进。
    def open_next_window(self) -> dict: ...

    # 用途：读取当前已公开数据的 UTC 纳秒右端，右端事件不包含在内。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：当前公开上界，UTC 整数纳秒且右端不含。
    @property
    def visible_until(self) -> int: ...

    # 用途：报告当前数据适配器是否属于真实生产数据，测试夹具不能伪装成正式数据。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：bool，是否为真实数据而非测试夹具。
    @property
    def production_data(self) -> bool: ...

    # 用途：读取指定已可见实体的类型与属性；不可见对象不能穿透时间门控。
    # 输入：node_id：目标实体记录或 node: 前缀的实体标识。
    # 返回：指定公开实体的 Node 或实现定义的实体表示。
    def node(self, node_id): ...

    # 用途：按事件标识读取已经公开的事件，不存在或不可见时按适配器合同处理。
    # 输入：edge_id：目标事件记录或 edge: 前缀的事件标识。
    # 返回：指定公开事件的 Edge；不可读取时按适配器合同返回或拒绝。
    def edge(self, edge_id): ...

    # 用途：将新窗口事件交给触发匹配，返回实际命中与触发状态。
    # 输入：records：当前操作的记录序列；是否为图事件或轨迹事件由所属模块决定。
    # 返回：触发记录状态及实际命中集合。
    def match_triggers(self, records: dict) -> dict: ...

    # 用途：用经身份核验的来源环境状态初始化新的续跑任务。
    # 输入：state：已捕获的运行状态或待恢复快照。
    #       task：一次调查任务，包含数据边界、身份、工具限制与总预算。
    # 返回：新运行以来源快照为起点后的公开观察。
    def start_from_snapshot(self, state: dict, task) -> dict: ...

    # 用途：释放当前对象持有的连接、文件或模型资源，供正常结束和异常清理复用。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；关闭数据库、后台计算或 RPC 资源。
    def close(self) -> None: ...

    # 用途：清空本对象的运行状态，按新任务或初始资源重新建立起点。
    # 输入：task：一次调查任务，包含数据边界、身份、工具限制与总预算。
    #       defer_window：初始化时是否延迟开放第一个窗口，供恢复使用；默认 False。
    # 返回：初始化后的公开观察；defer_window 可延迟首次检测。
    def reset(self, task, *, defer_window: bool = False) -> dict: ...

    # 用途：返回当前环境的公开状态，不触发额外模型调用。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：当前窗口、最新工具结果、预算和能力元数据。
    def observe(self) -> dict: ...

    # 输入：原工具反馈、动作和展示上限；返回带可靠续页的展示副本，不执行检测或取证。
    def present_result(self, result: dict, action: dict, limit: int) -> dict: ...

    # 用途：验证当前对象合同、参数与可用范围，成功才允许后续执行。
    # 输入：action：工具名与参数组成的调用对象。
    # 返回：None；合同错误抛出而不执行工具。
    def validate(self, action) -> None: ...

    # 用途：执行一次当前组件的动作并更新公开观察，终止状态由结果显式表示。
    # 输入：action：工具名与参数组成的调用对象。
    #       memory_committed：当前调用对应的记忆事务是否已经由 Agent 成功提交；默认 False。
    # 返回：工具执行后的公开观察；last_result 保存结构化反馈。
    def step(self, action, *, memory_committed: bool = False) -> dict: ...

    # 用途：记录动作拒绝和准确错误反馈，请求工具不执行。
    # 输入：action：工具名与参数组成的调用对象。
    #       error：待分类或向调用方传播的异常。
    # 返回：含拒绝反馈的公开观察；请求工具不执行。
    def reject(self, action, error: str) -> dict: ...

    # 用途：核对并占用模型调用额度，预算已尽时返回不可继续。
    # 输入：input_tokens：模型实际消耗的输入 token 数；默认 0。
    # 返回：bool，是否允许新一次模型调用；实际更新调用计数。
    def invocation(self, input_tokens: int = 0) -> bool: ...

    # 用途：设置明确停止原因及预算类别，不伪造任务完成。
    # 输入：reason：状态转换、拒绝或停止的原因。
    #       kind：当前记录／资源／阶段的类别标识；默认 None。
    # 返回：None；设置明确的停止原因和预算分类。
    def stop(self, reason: str, kind=None) -> None: ...

    # 用途：捕获恢复所需的当前状态，交给调用方持久化，不推进数据窗口。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：完整可恢复环境状态。
    def snapshot(self) -> dict: ...

    # 用途：从调用方提供的快照还原状态，并执行本实现的身份或一致性检查。
    # 输入：state：已捕获的运行状态或待恢复快照。
    #       retry_execution_error：是否允许恢复已记录的执行故障状态；默认 False。
    # 返回：None；核对身份并还原环境状态。
    def restore(self, state, retry_execution_error=False) -> None: ...
