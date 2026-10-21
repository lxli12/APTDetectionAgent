"""教师轨迹生成、批次计划与失败恢复。"""

# 延迟解析类型标注，避免类型声明造成运行时循环依赖。
from __future__ import annotations

# 复制嵌套配置或状态，避免共享可变对象。
from copy import deepcopy

# 引入 datetime, timezone，供本模块下面的接口使用。
from datetime import datetime, timezone

# 以路径对象处理资源和产物位置。
from pathlib import Path

# 解析公开命令参数。
import argparse

# 对教师批次的写入施加进程锁。
import fcntl

# 读写结构化配置和轨迹记录。
import json

# 加载和保存有效实验配置。
import yaml

# 引入 AgentRunner，供本模块下面的接口使用。
from apt_agent.loop import AgentRunner

# 引入 APIClient，供本模块下面的接口使用。
from apt_agent.policy import APIClient

# 引入 trace_to_decisions，供本模块下面的接口使用。
from learning.sft_dataset import trace_to_decisions

# 引入 source_TRAIN，供本模块下面的接口使用。
from preprocessing.datasets import source_TRAIN as TRAIN

# 引入 apt_agent.context 的共享接口，避免在业务分支中重复导入。
from apt_agent.context import resolve_context

# 引入 apt_agent.memory 的共享接口，避免在业务分支中重复导入。
from apt_agent.memory import MemoryController

# 引入 env.schemas 的共享接口，避免在业务分支中重复导入。
from env.schemas import (
    AGENT_WINDOW_NS,
    DecisionEnvelope,
    EpisodeTask,
    TERMINAL_CASE_STATUSES,
)

# 引入 env.trace 的共享接口，避免在业务分支中重复导入。
from env.trace import export_checkpoint, load_checkpoint, validate_trace

# 引入 learning.trajectory_generation.filter 的共享接口，避免在业务分支中重复导入。
from learning.trajectory_generation.filter import (
    # 引入 MINIMUM 共享接口。
    MINIMUM,
    # 引入 QUOTAS 共享接口。
    QUOTAS,
    # 引入 assess 共享接口。
    assess,
    # 引入 pending_receipt 共享接口。
    pending_receipt,
    # 引入 review_packet 共享接口。
    review_packet,
    # 引入 select_corpus 共享接口。
    select_corpus,
    # 引入 verify_corpus_review 共享接口。
    verify_corpus_review,
    # 引入 version_inventory 共享接口。
    version_inventory,
)

# 引入 storage 的共享接口，避免在业务分支中重复导入。
from storage import atomic_json, canonical, digest, file_hash

# 提供教师轨迹生成、批处理、语料筛选和 SFT 导出命令。


# 使用统一调查循环生成教师轨迹并支持校验后的分支重执行。

# 将generator_TEACHERS设为按字段组织的记录。
generator_TEACHERS = {
    # 字段 qwen35：记录 'Qwen3.5-397B-A17B'。
    "qwen35": "Qwen3.5-397B-A17B",
    # 字段 deepseek4pro：记录 'DeepSeek-V4-Pro'。
    "deepseek4pro": "DeepSeek-V4-Pro",
}


# ── 教师生成与共享 Agent 循环 ──
# 在训练分区中调用指定教师执行完整调查。
def generate(
    # 参数 task：调查任务。
    task,
    # 参数 teacher：教师标识。
    teacher,
    # 参数 provider：模型服务配置。
    provider,
    # 参数 env：交互环境。
    env,
    # 参数 output：由调用方传入，供下面逻辑使用。
    output,
    # 参数 context_builder：由调用方传入，供下面逻辑使用。
    context_builder=None,
    # 参数 source_checkpoint：由调用方传入，供下面逻辑使用。
    source_checkpoint=None,
    # 参数 resume：由调用方传入，供下面逻辑使用。
    resume=False,
):
    # 满足以下条件时处理该分支：调查任务.数据分区 不属于 TRAIN 或 调查任务.split_role 不同于 'agent_train'。
    if task.partition not in TRAIN or task.split_role != "agent_train":
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("teacher generation cannot run Agent-Test")
    # 满足以下条件时处理该分支：教师标识 不属于 generator_TEACHERS 或 模型服务配置['model'] 不同于 generator_TEACHERS[教师标识]。
    if (
        # 取值：教师标识 不属于 generator_TEACHERS。
        teacher not in generator_TEACHERS
        # 继续限定当前结果的迭代或筛选条件：or provider["model"] != generator_TEACHERS[teacher]。
        or provider["model"] != generator_TEACHERS[teacher]
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("teacher model mismatch")
    # 一次完整调查始终使用同一教师客户端。
    policy = APIClient(**provider, seed=task.seed)
    # 将result设为AgentRunner(env, policy, output, context_builder).run 的返回值。
    result = AgentRunner(
        # 教师轨迹需导出历史状态，用于设计规定的分支训练。
        env,
        policy,
        output,
        context_builder,
        retain_checkpoints=True,
    ).run(
        # 参数 resume：使用 resume。
        task,
        # 沿用调用方指定的恢复模式。
        resume=resume,
        # 传入来源检查点以恢复真实调查前缀。
        source_checkpoint=source_checkpoint,
    )
    # 将result['teacher']设为按字段组织的记录。
    result["teacher"] = {
        # 字段 family：记录 教师标识。
        "family": teacher,
        # 字段 snapshot：记录 模型服务配置['snapshot']。
        "snapshot": provider["snapshot"],
        # 字段 version_kind：记录 模型服务配置中键'version_kind'的值或默认值。
        "version_kind": provider.get("version_kind", "provider_snapshot"),
        # 字段 model：记录 模型服务配置['model']。
        "model": provider["model"],
    }
    # 满足以下条件时处理该分支：不满足（result['environment']['counters']['done']）。
    if not result["environment"]["counters"]["done"]:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("incomplete teacher rollout")
    # 返回result。
    return result


# ── 审阅修订后的真实重执行 ──
# 从已验证的决策前快照替换动作并重新执行后续轨迹。
def revise_and_reexecute(runner, task, checkpoint, corrected_action):
    """从完整性检查通过的决策前快照分支，并重新执行后续全部动作。"""

    # 调用 DecisionEnvelope.model_validate；目标为 DecisionEnvelope。
    DecisionEnvelope.model_validate(corrected_action)
    # 将来源检查点包设为json.loads 的返回值。
    bundle = json.loads(Path(checkpoint).read_text())
    # 将state设为来源检查点包['state']。
    state = bundle["state"]
    # 将输入前缀长度或对话列表设为来源检查点包['source_spans']。
    prefix = bundle["source_spans"]
    # 满足以下条件时处理该分支：state的内容指纹 不同于 来源检查点包['state_hash']。
    if digest(state) != bundle["state_hash"]:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("review checkpoint changed")
    # 满足以下条件时处理该分支：state['environment']['task'] 不同于 调查任务的结构化字段。
    if state["environment"]["task"] != task.model_dump():
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("review task mismatch")

    # 调用 validate_trace。
    validate_trace(prefix)
    # 满足以下条件时处理该分支：输入前缀长度或对话列表的数量 不同于 state['trace_sequence']。
    if len(prefix) != state["trace_sequence"]:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("review must start after a complete decision")
    # 将output设为Path 的返回值。
    output = Path(runner.output)
    # 满足以下条件时处理该分支：output.exists 的返回值 且 以下条件至少一项成立。
    if output.exists() and any(output.iterdir()):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("review reexecution needs a fresh output directory")
    # 建立所需输出目录；目标为 output。
    output.mkdir(parents=True, exist_ok=True)
    # 审阅续跑采用同一份可读轨迹格式。
    if state.get("runner_settings", {}).get("trajectory_schema_version") != 3:
        raise ValueError("historical checkpoint cannot resume under the new contract")
    from env.event_store import seed_events

    seed_events(output, prefix)
    # 最新检查点放入状态目录。
    atomic_json(output / "state/checkpoint.json", state)
    # 将runner.策略模型.first_corrected_decision设为审阅后的替换动作。
    runner.policy.first_corrected_decision = corrected_action
    # 返回runner.run 的返回值。
    return runner.run(task, resume=True)


# 依据公开日历、检测线索与检查点构建训练任务族。

# 限定公开训练任务支持的构造方式。
CONSTRUCTORS = {
    # 取值：'calendar_monitor'。
    "calendar_monitor",
    # 取值：'detector_candidate_triage'。
    "detector_candidate_triage",
    # 取值：'case_continuation'。
    "case_continuation",
    # 取值：'deferred_wakeup'。
    "deferred_wakeup",
    # 取值：'multi_case_queue'。
    "multi_case_queue",
    # 取值：'protocol_recovery'。
    "protocol_recovery",
}


# ── 任务划分与时间边界 ──
# 由分区、时间边界及初始状态生成稳定任务族身份。
def task_family(
    # 参数 partition：数据分区。
    partition,
    # 参数 start_ns：由调用方传入，供下面逻辑使用。
    start_ns,
    # 参数 end_ns：由调用方传入，供下面逻辑使用。
    end_ns,
    # 参数 visible_until_exclusive：由调用方传入，供下面逻辑使用。
    visible_until_exclusive,
    # 参数 environment_hash：由调用方传入，供下面逻辑使用。
    environment_hash,
    # 参数 memory_hash：由调用方传入，供下面逻辑使用。
    memory_hash,
    # 参数 constructor_version：由调用方传入，供下面逻辑使用。
    constructor_version="1",
):
    # 满足以下条件时处理该分支：数据分区 不属于 TRAIN。
    if partition not in TRAIN:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("teacher tasks restricted to Agent-Train")
    # 返回'TF-' 加上 按字段组织的记录的内容指纹[7:]。
    return (
        # 取值：'TF-'。
        "TF-"
        # 取值：digest。
        + digest(
            {
                # 字段 partition：记录 数据分区。
                "partition": partition,
                # 字段 stream_start：记录 start_ns。
                "stream_start": start_ns,
                # 字段 stream_end：记录 end_ns。
                "stream_end": end_ns,
                # 字段 initial_visible_until_exclusive：记录 visible_until_exclusive。
                "initial_visible_until_exclusive": visible_until_exclusive,
                # 字段 environment_hash：记录 environment_hash。
                "environment_hash": environment_hash,
                # 字段 memory_hash：记录 memory_hash。
                "memory_hash": memory_hash,
                # 字段 constructor_version：记录 constructor_version。
                "constructor_version": constructor_version,
            }
            # 取值：7:。
        )[7:]
    )


# 按对齐的公开日历窗口生成训练任务。
def calendar_tasks(
    # 参数 partition：数据分区。
    partition,
    # 公开调查区间的起点。
    start_ns,
    # 公开调查区间的终点。
    end_ns,
    # 每段训练任务覆盖的事件时长。
    length_ns,
    # 首段任务的公开初始状态。
    initial_snapshot,
    # 后续任务可使用已经实际执行得到的状态前缀。
    warm_starts=None,
):
    # 满足以下条件时处理该分支：数据分区 不属于 TRAIN 或 length_ns 不大于 0 或 start_ns 不小于 end_ns 或 以下条件至少一项成立。
    if (
        # 取值：数据分区 不属于 TRAIN。
        partition not in TRAIN
        # 继续限定当前结果的迭代或筛选条件：or length_ns <= 0。
        or length_ns <= 0
        # 继续限定当前结果的迭代或筛选条件：or start_ns >= end_ns。
        or start_ns >= end_ns
        # 继续限定当前结果的迭代或筛选条件：or any(v % AGENT_WINDOW_NS for v in (start_ns, end_ns, length_ns))。
        or any(v % AGENT_WINDOW_NS for v in (start_ns, end_ns, length_ns))
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("invalid public calendar")
    # 将后续窗口的真实检查点设为后续窗口的真实检查点 或 按字段组织的记录。
    warm_starts = warm_starts or {}
    # 按固定长度切分公开日历，后续片段要求对应热启动状态。
    for start in range(start_ns, end_ns, length_ns):
        # 将本段终止时间设为start 加上 length_ns的最小值。
        stop = min(start + length_ns, end_ns)
        # 满足以下条件时处理该分支：start 不同于 start_ns。
        if start != start_ns:
            # 满足以下条件时处理该分支：start 不属于 后续窗口的真实检查点。
            if start not in warm_starts:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError(
                    # 取值：'later calendar episode requires real replay warm-up checkpoint'。
                    "later calendar episode requires real replay warm-up checkpoint"
                )
            # 产生当前迭代结果，供调用方继续处理。
            yield continuation(warm_starts[start], "calendar_monitor", end_ns=stop)
        # 其余情况使用下面的替代路径。
        else:
            # 产生当前迭代结果，供调用方继续处理。
            yield {
                # 字段 partition：记录 数据分区。
                "partition": partition,
                # 字段 start_ns：记录 start。
                "start_ns": start,
                # 字段 end_ns：记录 本段终止时间。
                "end_ns": stop,
                # 字段 constructor：记录 'calendar_monitor'。
                "constructor": "calendar_monitor",
                # 字段 task_family_id：记录 task_family 的返回值。
                "task_family_id": task_family(
                    # 取值：数据分区。
                    partition,
                    # 取值：start。
                    start,
                    # 取值：本段终止时间。
                    stop,
                    # 取值：start。
                    start,
                    # 取值：initial_snapshot['environment_hash']。
                    initial_snapshot["environment_hash"],
                    # 取值：initial_snapshot['memory_hash']。
                    initial_snapshot["memory_hash"],
                ),
            }


# 从已验证检查点构造保持来源身份的续跑任务。
def continuation(checkpoint_path, constructor, run_id=None, end_ns=None):

    # 满足以下条件时处理该分支：任务构造方式 不属于 CONSTRUCTORS。
    if constructor not in CONSTRUCTORS:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("invalid continuation type")
    # 将来源检查点包设为load_checkpoint 的返回值。
    bundle = load_checkpoint(checkpoint_path)
    # 将state设为来源检查点包['state']。
    state = bundle["state"]
    # 将调查任务设为state['environment']['task']的字典。
    task = dict(state["environment"]["task"])
    # 将调查记忆设为state['memory']。
    memory = state["memory"]
    # 满足以下条件时处理该分支：调查任务['partition'] 不属于 TRAIN。
    if task["partition"] not in TRAIN:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("teacher continuation cannot use Agent-Test")
    # 将当前数据可见上界设为state['visible_until_exclusive']。
    visible = state["visible_until_exclusive"]
    # 满足以下条件时处理该分支：end_ns 不是 空值。
    if end_ns is not None:
        # 将调查任务['end_ns']设为end_ns。
        task["end_ns"] = end_ns
    # 满足以下条件时处理该分支：调查任务['end_ns'] 不大于 当前数据可见上界。
    if task["end_ns"] <= visible:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("continuation needs future public stream")
    # 满足以下条件时处理该分支：运行标识 不是 空值。
    if run_id is not None:
        # 将调查任务['run_id']设为运行标识。
        task["run_id"] = run_id
    # 将环境快照引用设为state['environment']中键'worker_state_ref'的值或默认值 或 state['environment']的内容指纹。
    env_ref = state["environment"].get("worker_state_ref") or digest(
        # 取值：state['environment']。
        state["environment"]
    )
    # 合并当前状态；目标为 调查任务。
    task.update(
        # 参数 source_checkpoint_hash：使用 来源检查点包的内容指纹。
        source_checkpoint_hash=digest(bundle),
        # 参数 initial_environment_ref：使用 环境快照引用。
        initial_environment_ref=env_ref,
        # 参数 initial_memory_hash：使用 调查记忆的内容指纹。
        initial_memory_hash=digest(memory),
        # 参数 initial_visible_until_exclusive：使用 当前数据可见上界。
        initial_visible_until_exclusive=visible,
    )

    # 将调查任务设为EpisodeTask.model_validate 的返回值的结构化字段。
    task = EpisodeTask.model_validate(task).model_dump()
    # 返回按字段组织的记录。
    return {
        # 字段 task：记录 调查任务。
        "task": task,
        # 字段 constructor：记录 任务构造方式。
        "constructor": constructor,
        # 字段 source_checkpoint：记录 Path(checkpoint_path).resolve 的返回值的文本。
        "source_checkpoint": str(Path(checkpoint_path).resolve()),
        # 字段 task_family_id：记录 task_family 的返回值。
        "task_family_id": task_family(
            # 取值：调查任务['partition']。
            task["partition"],
            # 取值：调查任务['start_ns']。
            task["start_ns"],
            # 取值：调查任务['end_ns']。
            task["end_ns"],
            # 取值：当前数据可见上界。
            visible,
            # 取值：来源检查点包['environment_hash']。
            bundle["environment_hash"],
            # 取值：来源检查点包['memory_hash']。
            bundle["memory_hash"],
        ),
    }


# 根据检查点中的高分异常卡构建候选调查任务。
def detector_candidate_tasks(checkpoint_path, rank_limit):

    # 满足以下条件时处理该分支：异常候选数量上限 小于 1。
    if rank_limit < 1:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("rank limit must be positive")
    # 将来源检查点包设为load_checkpoint 的返回值。
    bundle = load_checkpoint(checkpoint_path)
    # 将上下文卡片正文设为来源检查点包['state']['memory']['anomalies']的值集合的有序结果[:rank_limit]。
    cards = sorted(
        # 取值：来源检查点包['state']['memory']['anomalies']的值集合。
        bundle["state"]["memory"]["anomalies"].values(),
        # 参数 key：使用 lambda c: (-c['raw_score'], c['anomaly_id'])。
        key=lambda c: (-c["raw_score"], c["anomaly_id"]),
        # 取值：:rank_limit。
    )[:rank_limit]
    # 依次处理上下文卡片正文中的card。
    for card in cards:
        # 将调查任务设为continuation 的返回值。
        task = continuation(checkpoint_path, "detector_candidate_triage")
        # 产生当前迭代结果，供调用方继续处理。
        yield {
            # 取值：调查任务。
            **task,
            # 字段 initial_anomaly_id：记录 card['anomaly_id']。
            "initial_anomaly_id": card["anomaly_id"],
            # 字段 initial_seed_uuids：记录 card['node_uuids']。
            "initial_seed_uuids": card["node_uuids"],
        }


# 筛选满足指定构造条件的检查点并生成续跑任务。
def checkpoint_tasks(checkpoint_paths, constructor):

    # 筛选符合续跑构造条件的检查点。
    for path in checkpoint_paths:
        # 将来源检查点包设为load_checkpoint 的返回值。
        bundle = load_checkpoint(path)
        # 将调查记忆设为来源检查点包['state']['memory']。
        memory = bundle["state"]["memory"]
        # 满足以下条件时处理该分支：任务构造方式 等于 'deferred_wakeup' 且 不满足（以下条件至少一项成立）。
        if constructor == "deferred_wakeup" and not any(
            # 取值：c['status'] 等于 'deferred'。
            c["status"] == "deferred"
            # 继续限定当前结果的迭代或筛选条件：and (c["wake_triggers"] or c["review_at"] is not None)。
            and (c["wake_triggers"] or c["review_at"] is not None)
            # 继续限定当前结果的迭代或筛选条件：for c in memory["cases"].values()。
            for c in memory["cases"].values()
        ):
            # 跳过当前项，继续处理下一项。
            continue
        # 满足以下条件时处理该分支：任务构造方式 等于 'multi_case_queue' 且 按以下迭代与筛选条件收集的结果的数量 小于 2。
        if (
            # 取值：任务构造方式 等于 'multi_case_queue'。
            constructor == "multi_case_queue"
            # 继续限定当前结果的迭代或筛选条件：and len(。
            and len(
                [
                    # 取值：c。
                    c
                    # 继续限定当前结果的迭代或筛选条件：for c in memory["cases"].values()。
                    for c in memory["cases"].values()
                    # 继续限定当前结果的迭代或筛选条件：if c["status"] not in TERMINAL_CASE_STATUSES。
                    if c["status"] not in TERMINAL_CASE_STATUSES
                ]
            )
            # 取值：2。
            < 2
        ):
            # 跳过当前项，继续处理下一项。
            continue
        # 满足以下条件时处理该分支：任务构造方式 等于 'case_continuation' 且 不满足（调查记忆['cases']）。
        if constructor == "case_continuation" and not memory["cases"]:
            # 跳过当前项，继续处理下一项。
            continue
        # 按下面的完整表达式计算或检查该状态。
        if (
            # 取值：任务构造方式 等于 'protocol_recovery'。
            constructor == "protocol_recovery"
            # 继续限定当前结果的迭代或筛选条件：and bundle["source_spans"][-1]["payload"]["result"]["status"] == "ok"。
            and bundle["source_spans"][-1]["payload"]["result"]["status"] == "ok"
        ):
            # 跳过当前项，继续处理下一项。
            continue
        # 产生当前迭代结果，供调用方继续处理。
        yield continuation(path, constructor)


# 按冻结的双教师协议规划配对尝试、续跑回执和版本记录。


# 校验训练任务并确定其公开任务族身份。
def family_for(config):
    # 将调查任务设为EpisodeTask.model_validate 的返回值。
    task = EpisodeTask.model_validate(config["task"])
    # 满足以下条件时处理该分支：调查任务.数据分区 不属于 TRAIN 或 调查任务.split_role 不同于 'agent_train'。
    if task.partition not in TRAIN or task.split_role != "agent_train":
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("teacher batch cannot access Agent-Test")
    # 将checkpoint设为有效实验配置中键'source_checkpoint'的值或默认值。
    checkpoint = config.get("source_checkpoint")
    # 满足以下条件时处理该分支：调查任务.source_checkpoint_hash。
    if task.source_checkpoint_hash:
        # 满足以下条件时处理该分支：不满足（checkpoint）。
        if not checkpoint:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("continuation checkpoint required")
        # 将row设为continuation 的返回值。
        row = continuation(
            # 取值：checkpoint。
            checkpoint,
            # 取值：有效实验配置中键'constructor'的值或默认值。
            config.get("constructor", "calendar_monitor"),
            # 参数 end_ns：使用 调查任务.end_ns。
            end_ns=task.end_ns,
        )
        # 按下面的完整表达式计算或检查该状态。
        for name in (
            # 取值：'source_checkpoint_hash'。
            "source_checkpoint_hash",
            # 取值：'initial_environment_ref'。
            "initial_environment_ref",
            # 取值：'initial_memory_hash'。
            "initial_memory_hash",
            # 取值：'initial_visible_until_exclusive'。
            "initial_visible_until_exclusive",
        ):
            # 满足以下条件时处理该分支：row['task'][name] 不同于 getattr 的返回值。
            if row["task"][name] != getattr(task, name):
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("task initial state differs from real checkpoint")
        # 满足以下条件时处理该分支：row['task']['partition'] 不同于 调查任务.数据分区 或 row['task']['start_ns'] 不同于 调查任务.start_ns。
        if (
            # 取值：row['task']['partition'] 不同于 调查任务.数据分区。
            row["task"]["partition"] != task.partition
            # 继续限定当前结果的迭代或筛选条件：or row["task"]["start_ns"] != task.start_ns。
            or row["task"]["start_ns"] != task.start_ns
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("continuation changes public stream")
        # 将任务族标识设为row['task_family_id']。
        family = row["task_family_id"]
    # 其余情况使用下面的替代路径。
    else:
        # 满足以下条件时处理该分支：checkpoint。
        if checkpoint:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("checkpoint not pinned by task")
        # 采样种子、预算、运行标识和教师名称不改变任务族身份。

        # 将调查记忆设为MemoryController('family-initial-state', task.partition).snapshot 的返回值。
        memory = MemoryController("family-initial-state", task.partition).snapshot()
        # 将任务族标识设为task_family 的返回值。
        family = task_family(
            # 取值：调查任务.数据分区。
            task.partition,
            # 取值：调查任务.start_ns。
            task.start_ns,
            # 取值：调查任务.end_ns。
            task.end_ns,
            # 取值：调查任务.start_ns。
            task.start_ns,
            # 取值：digest。
            digest(
                {
                    # 字段 partition：记录 调查任务.数据分区。
                    "partition": task.partition,
                    # 字段 host：记录 调查任务.host。
                    "host": task.host,
                    # 字段 resources：记录 调查任务.resource_hashes。
                    "resources": task.resource_hashes,
                }
            ),
            # 取值：调查记忆的内容指纹。
            digest(memory),
        )
    # 满足以下条件时处理该分支：有效实验配置中键'task_family_id'的值或默认值 不同于 任务族标识。
    if config.get("task_family_id", family) != family:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("supplied family identity differs from public initial state")
    # 返回任务族标识。
    return family


# ── 轨迹批次计划 ──
# 为每个任务族生成确定性的双教师配对执行计划。
def plan_batch(protocol, episodes, output):
    # 按下面的完整表达式计算或检查该状态。
    if (
        # 取值：教师配对配置中键'mixture_unit'的值或默认值 不同于 'complete_attempt'。
        protocol.get("mixture_unit") != "complete_attempt"
        # 继续限定当前结果的迭代或筛选条件：or protocol.get("family_assignment") != "paired"。
        or protocol.get("family_assignment") != "paired"
        # 继续限定当前结果的迭代或筛选条件：or protocol.get("teacher_weights") != {key: 0.5 for key in generator_TEACHERS}。
        or protocol.get("teacher_weights") != {key: 0.5 for key in generator_TEACHERS}
        # 继续限定当前结果的迭代或筛选条件：or set(protocol.get("providers", {})) != set(generator_TEACHERS)。
        or set(protocol.get("providers", {})) != set(generator_TEACHERS)
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError(
            # 取值：'this batch runner requires the frozen paired two-teacher protocol'。
            "this batch runner requires the frozen paired two-teacher protocol"
        )
    # 满足以下条件时处理该分支：不满足（公开训练任务清单）。
    if not episodes:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("nonempty public episode list required")
    # 将产物根目录设为Path(output).resolve 的返回值。
    root = Path(output).resolve()
    # 将教师配置指纹设为教师配对配置的内容指纹。
    protocol_hash = digest(protocol)
    # 将教师尝试计划、各工具进程的任务白名单、已计划的任务身份设为空列表、按字段组织的记录、空去重集合。
    jobs, worker_tasks, seen = [], {}, set()
    # 按任务族为两个教师生成独立但可比较的运行尝试。
    for episode in episodes:
        # 按下面的完整表达式计算或检查该状态。
        if set(episode) - {
            # 取值：'task'。
            "task",
            # 取值：'environment'。
            "environment",
            # 取值：'context_budget'。
            "context_budget",
            # 取值：'context'。
            "context",
            # 取值：'source_checkpoint'。
            "source_checkpoint",
            # 取值：'task_family_id'。
            "task_family_id",
            # 取值：'constructor'。
            "constructor",
        }:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("episode contains unsupported fields")
        # 将交互环境设为当前训练任务['environment']。
        env = episode["environment"]
        # 按下面的完整表达式计算或检查该状态。
        if (
            # 取值：交互环境的去重集合 不同于 'worker_socket'、'worker_uid'。
            set(env) != {"worker_socket", "worker_uid"}
            # 继续限定当前结果的迭代或筛选条件：or not Path(env["worker_socket"]).is_absolute()。
            or not Path(env["worker_socket"]).is_absolute()
            # 继续限定当前结果的迭代或筛选条件：or type(env["worker_uid"]) is not int。
            or type(env["worker_uid"]) is not int
            # 继续限定当前结果的迭代或筛选条件：or env["worker_uid"] <= 0。
            or env["worker_uid"] <= 0
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("batch teacher requires an isolated tool worker")
        # 将任务族标识设为family_for 的返回值。
        family = family_for(episode)
        # 将调查任务设为EpisodeTask.model_validate 的返回值。
        task = EpisodeTask.model_validate(episode["task"])
        # 将排除运行名称后的任务身份设为按以下迭代与筛选条件收集的结果。
        source_identity = {k: v for k, v in task.model_dump().items() if k != "run_id"}
        # 将任务身份签名设为排除运行名称后的任务身份的内容指纹。
        signature = digest(source_identity)
        # 满足以下条件时处理该分支：任务身份签名 属于 已计划的任务身份。
        if signature in seen:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("duplicate episode/seed in batch")
        # 纳入当前集合；目标为 已计划的任务身份。
        seen.add(signature)
        # 依次处理generator_TEACHERS的有序结果中的教师标识。
        for teacher in sorted(generator_TEACHERS):
            # 将模型服务配置设为deepcopy 的返回值。
            provider = deepcopy(protocol["providers"][teacher])
            # 将本教师上下文配置设为provider.pop 的返回值。
            context_options = provider.pop("context", episode.get("context", {}))
            # 满足以下条件时处理该分支：本教师上下文配置中键'max_output_tokens'的值或默认值 不是 空值。
            if context_options.get("max_output_tokens") is not None:
                # 将模型服务配置['max_tokens']设为本教师上下文配置['max_output_tokens']。
                provider["max_tokens"] = context_options["max_output_tokens"]
            # 满足以下条件时处理该分支：模型服务配置['model'] 不同于 generator_TEACHERS[教师标识] 或 'seed' 属于 模型服务配置。
            if provider["model"] != generator_TEACHERS[teacher] or "seed" in provider:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("provider identity/seed must follow task protocol")
            # 将策略模型设为APIClient 的返回值。
            policy = APIClient(**provider, seed=task.seed)
            # 将运行标识设为'teacher-' 加上 按字段组织的记录的内容指纹[7:31]。
            run_id = (
                # 取值：'teacher-'。
                "teacher-"
                # 取值：digest。
                + digest(
                    {
                        # 字段 episode：记录 任务身份签名。
                        "episode": signature,
                        # 字段 protocol：记录 教师配置指纹。
                        "protocol": protocol_hash,
                        # 字段 teacher：记录 教师标识。
                        "teacher": teacher,
                    }
                    # 取值：7:31。
                )[7:31]
            )
            # 将有效实验配置设为按字段组织的记录。
            config = {
                # 取值：deepcopy 的返回值。
                **deepcopy(episode),
                # 字段 task：记录 按字段组织的记录。
                "task": {**task.model_dump(), "run_id": run_id},
                # 字段 task_family_id：记录 任务族标识。
                "task_family_id": family,
                # 字段 teacher：记录 教师标识。
                "teacher": teacher,
                # 字段 provider：记录 模型服务配置。
                "provider": provider,
                # 字段 context：记录 deepcopy 的返回值。
                **({"context": deepcopy(context_options)} if context_options else {}),
                # 字段 protocol_hash：记录 教师配置指纹。
                "protocol_hash": protocol_hash,
            }
            # 追加当前记录；目标为 教师尝试计划。
            jobs.append(
                {
                    # 字段 run_id：记录 运行标识。
                    "run_id": run_id,
                    # 字段 root：记录 产物根目录 除以 运行标识的文本。
                    "root": str(root / run_id),
                    # 字段 policy_hash：记录 策略模型.实际策略内容身份。
                    "policy_hash": policy.policy_hash,
                    # 字段 config：记录 有效实验配置。
                    "config": config,
                    # 字段 config_hash：记录 有效实验配置的内容指纹。
                    "config_hash": digest(config),
                }
            )
            # 追加当前记录；目标为 worker_tasks.setdefault 的返回值。
            worker_tasks.setdefault(env["worker_socket"], []).append(config["task"])
    # 依次处理各工具进程的任务白名单的值集合中的允许的任务列表。
    for tasks in worker_tasks.values():
        # 将本工具进程首个任务设为允许的任务列表[0]。
        first = tasks[0]
        # 满足以下条件时处理该分支：以下条件至少一项成立。
        if any(
            # 取值：any。
            any(
                # 取值：调查任务[key] 不同于 本工具进程首个任务[key]。
                task[key] != first[key]
                # 继续限定当前结果的迭代或筛选条件：for key in (。
                for key in (
                    # 取值：'partition'。
                    "partition",
                    # 取值：'split_role'。
                    "split_role",
                    # 取值：'resource_hashes'。
                    "resource_hashes",
                    # 取值：'budgets'。
                    "budgets",
                    # 取值：'tool_limits'。
                    "tool_limits",
                )
            )
            # 继续限定当前结果的迭代或筛选条件：for task in tasks。
            for task in tasks
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError(
                # 取值：'each tool socket must own one frozen partition/resource/budget group'。
                "each tool socket must own one frozen partition/resource/budget group"
            )
    # 将待序列化内容设为按字段组织的记录。
    body = {
        # 字段 schema_version：记录 1。
        "schema_version": 1,
        # 字段 protocol_hash：记录 教师配置指纹。
        "protocol_hash": protocol_hash,
        # 字段 jobs：记录 教师尝试计划。
        "jobs": jobs,
        # 字段 worker_tasks：记录 各工具进程的任务白名单。
        "worker_tasks": worker_tasks,
    }
    # 返回按字段组织的记录。
    return {**body, "plan_hash": digest(body)}


# 从实际模型调用记录汇总提供商版本及来源证据。


# ── 单次生成和质量判断 ──
# 执行或恢复单次教师调查并保存质量与版本结果。
def run_attempt(config, output, resume=False):
    # 引入 create_environment，供本模块下面的接口使用。
    from env.environment import create_environment as build_environment

    # 引入 read_completed_run，供本模块下面的接口使用。
    from evaluation.system_metrics import read_completed_run

    # 将有效实验配置设为deepcopy 的返回值。
    config = deepcopy(config)
    # 将builder、实际输出令牌上限设为resolve_context 的返回值。
    builder, output_limit = resolve_context(config, config["provider"])
    # 将有效实验配置['provider']['max_tokens']设为实际输出令牌上限。
    config["provider"]["max_tokens"] = output_limit
    # 将调查任务设为EpisodeTask.model_validate 的返回值。
    task = EpisodeTask.model_validate(config["task"])
    # 满足以下条件时处理该分支：调查任务.split_role 不同于 'agent_train' 或 调查任务.数据分区 不属于 TRAIN。
    if task.split_role != "agent_train" or task.partition not in TRAIN:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("teacher attempt requires Agent-Train")
    # 按下面的完整表达式计算或检查该状态。
    if (
        # 取值：有效实验配置['teacher'] 不属于 generator_TEACHERS。
        config["teacher"] not in generator_TEACHERS
        # 继续限定当前结果的迭代或筛选条件：or config["provider"]["model"] != generator_TEACHERS[config["teacher"]]。
        or config["provider"]["model"] != generator_TEACHERS[config["teacher"]]
    ):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("teacher identity mismatch")
    family_for(config)  # 同时校验单次尝试的任务族身份。
    # 将产物根目录设为Path 的返回值。
    root = Path(output)
    # 建立所需输出目录；目标为 产物根目录。
    root.mkdir(parents=True, exist_ok=True)
    # 将教师版本记录设为按字段组织的记录。
    teacher_identity = {
        # 字段 family：记录 有效实验配置['teacher']。
        "family": config["teacher"],
        # 字段 model：记录 有效实验配置['provider']['model']。
        "model": config["provider"]["model"],
        # 字段 snapshot：记录 有效实验配置['provider']['snapshot']。
        "snapshot": config["provider"]["snapshot"],
        # 字段 version_kind：记录 有效实验配置['provider']中键'version_kind'的值或默认值。
        "version_kind": config["provider"].get("version_kind", "provider_snapshot"),
    }
    # 将identity设为按字段组织的记录。
    identity = {
        # 字段 teacher：记录 教师版本记录。
        "teacher": teacher_identity,
        # 字段 task_family_id：记录 有效实验配置['task_family_id']。
        "task_family_id": config["task_family_id"],
        # 字段 protocol_hash：记录 有效实验配置中键'protocol_hash'的值或默认值。
        "protocol_hash": config.get("protocol_hash"),
        # 字段 config_hash：记录 有效实验配置的内容指纹。
        "config_hash": digest(config),
        # 字段 task：记录 调查任务的结构化字段。
        "task": task.model_dump(),
        # 字段 policy_hash：记录 APIClient 的返回值.实际策略内容身份。
        "policy_hash": APIClient(**config["provider"], seed=task.seed).policy_hash,
    }
    # 将单次尝试身份文件设为产物根目录 除以 'attempt.json'。
    stamp = root / "attempt.json"
    # 满足以下条件时处理该分支：stamp.exists 的返回值。
    if stamp.exists():
        # 满足以下条件时处理该分支：不满足（resume） 或 json.loads 的返回值 不同于 identity。
        if not resume or json.loads(stamp.read_text()) != identity:
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("existing attempt requires resume with unchanged inputs")
    # 其余情况使用下面的替代路径。
    else:
        # 满足以下条件时处理该分支：以下条件至少一项成立。
        if any(root.iterdir()):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("attempt directory is not empty")
        # 调用 atomic_json。
        atomic_json(stamp, identity)
    # 满足以下条件时处理该分支：(root / 'manifest.json').exists 的返回值。
    if (root / "run.json").exists() or (root / "manifest.json").exists():
        # 将已执行调查设为read_completed_run 的返回值。
        run = read_completed_run(root)
        # 将manifest、完整执行轨迹设为已执行调查['manifest']、已执行调查['spans']。
        manifest, spans = run["manifest"], run["spans"]
        # 满足以下条件时处理该分支：manifest['task'] 不同于 identity['task'] 或 manifest['policy_hash'] 不同于 identity['policy_hash']。
        if (
            # 取值：manifest['task'] 不同于 identity['task']。
            manifest["task"] != identity["task"]
            # 继续限定当前结果的迭代或筛选条件：or manifest["policy_hash"] != identity["policy_hash"]。
            or manifest["policy_hash"] != identity["policy_hash"]
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("completed attempt differs from batch plan")
    # 其余情况使用下面的替代路径。
    else:
        # 满足以下条件时处理该分支：resume 且 (root / 'spans.jsonl').exists 的返回值 且 不满足（(root / 'checkpoint.json').exists 的返回值）。
        if (
            # 取值：resume。
            resume
            # 继续限定当前结果的迭代或筛选条件：and ((root / "events.jsonl").exists() or (root / "trace.json").exists() or (root / "spans.jsonl").exists())。
            and (
                (root / "events.jsonl").exists()
                or (root / "trace.json").exists()
                or (root / "spans.jsonl").exists()
            )
            and not (root / "state/checkpoint.json").exists()
            # 同时兼容旧检查点。
            and not (root / "checkpoint.json").exists()
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError(
                # 取值：'incomplete first decision lacks a durable checkpoint; preserve and inspect'。
                "incomplete first decision lacks a durable checkpoint; preserve and inspect"
            )
        # 将交互环境设为build_environment 的返回值。
        env = build_environment(config["environment"], task)
        # 执行可失败的操作，由下面的异常或收尾分支处理恢复。
        try:
            # 满足以下条件时处理该分支：不满足（交互环境.适配器.production）。
            if not env.adapter.production:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("teacher generation requires real data")
            # 调用 generate。
            generate(
                # 取值：调查任务。
                task,
                # 取值：有效实验配置['teacher']。
                config["teacher"],
                # 取值：有效实验配置['provider']。
                config["provider"],
                # 取值：交互环境。
                env,
                # 取值：产物根目录。
                root,
                # 取值：builder。
                builder,
                # 参数 source_checkpoint：使用 有效实验配置中键'source_checkpoint'的值或默认值。
                source_checkpoint=config.get("source_checkpoint"),
                # 参数 resume：使用 resume。
                resume=resume,
            )
        # 无论成功或失败，都执行资源清理。
        finally:
            # 释放已打开资源；目标为 交互环境.适配器。
            env.adapter.close()
        # 将已执行调查设为read_completed_run 的返回值。
        run = read_completed_run(root)
        # 将manifest、完整执行轨迹设为已执行调查['manifest']、已执行调查['spans']。
        manifest, spans = run["manifest"], run["spans"]
    # 满足以下条件时处理该分支：manifest中键'production_data'的值或默认值 不是 真。
    if manifest.get("production_data") is not True:
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("cannot publish a fixture as a production candidate")
    # 执行可失败的操作，由下面的异常或收尾分支处理恢复。
    try:
        # 将轨迹质量结果设为assess 的返回值。
        quality = assess(spans)
    # 捕获此类失败，按下面规则恢复或拒绝继续。
    except (ValueError, KeyError, TypeError):
        # 将轨迹质量结果设为按字段组织的记录。
        quality = {"accepted": False, "reason": "trace_or_quality_validation_failed"}
    # 将候选轨迹或检查点设为按字段组织的记录。
    candidate = {
        # 字段 run_path：记录 root.resolve 的返回值的文本。
        "run_path": str(root.resolve()),
        # 字段 trajectory_id：记录 调查任务.运行标识。
        "trajectory_id": task.run_id,
        # 字段 task_family_id：记录 有效实验配置['task_family_id']。
        "task_family_id": config["task_family_id"],
        # 字段 partition：记录 调查任务.数据分区。
        "partition": task.partition,
        # 字段 teacher：记录 教师版本记录。
        "teacher": teacher_identity,
        # 字段 spans：记录 完整执行轨迹。
        "spans": spans,
        # 字段 production_data：记录 真。
        "production_data": True,
        # 字段 termination_reason：记录 manifest['termination_reason']。
        "termination_reason": manifest["termination_reason"],
        # 字段 evaluation_verified：记录 假。
        "evaluation_verified": False,
        # 字段 evaluation_receipt：记录 空值。
        "evaluation_receipt": None,
        # 字段 protocol_hash：记录 有效实验配置中键'protocol_hash'的值或默认值。
        "protocol_hash": config.get("protocol_hash"),
        # 字段 config_hash：记录 identity['config_hash']。
        "config_hash": identity["config_hash"],
        # 字段 programmatic_quality：记录 轨迹质量结果。
        "programmatic_quality": quality,
        # 字段 version_inventory：记录 version_inventory 的返回值。
        "version_inventory": version_inventory(spans),
    }
    # 调用 atomic_json。
    atomic_json(root / "candidate.json", candidate)
    # 返回候选轨迹或检查点。
    return candidate


# ── 批次执行与复用 ──
# 校验批计划并在进程锁下执行未完成的教师尝试。
def execute_batch(plan, output, resume=False, max_attempts=None):
    # 将待序列化内容设为按以下迭代与筛选条件收集的结果。
    body = {k: v for k, v in plan.items() if k != "plan_hash"}
    # 满足以下条件时处理该分支：待序列化内容的内容指纹 不同于 执行计划中键'plan_hash'的值或默认值。
    if digest(body) != plan.get("plan_hash"):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("batch plan checksum mismatch")
    # 满足以下条件时处理该分支：本批最多执行次数 不是 空值 且 本批最多执行次数的类型 不是 int 或 本批最多执行次数 小于 1。
    if max_attempts is not None and (type(max_attempts) is not int or max_attempts < 1):
        # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
        raise ValueError("positive maximum attempts required")
    # 将产物根目录设为Path(output).resolve 的返回值。
    root = Path(output).resolve()
    # 建立所需输出目录；目标为 产物根目录。
    root.mkdir(parents=True, exist_ok=True)
    # 依次处理执行计划['jobs']中的job。
    for job in plan["jobs"]:
        # 按下面的完整表达式计算或检查该状态。
        if (
            # 取值：Path 的返回值.当前决策的父轨迹标识 不同于 产物根目录。
            Path(job["root"]).parent != root
            # 继续限定当前结果的迭代或筛选条件：or job["config_hash"] != digest(job["config"])。
            or job["config_hash"] != digest(job["config"])
            # 继续限定当前结果的迭代或筛选条件：or job["run_id"] != job["config"]["task"]["run_id"]。
            or job["run_id"] != job["config"]["task"]["run_id"]
        ):
            # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
            raise ValueError("batch job identity/path changed")
    # 在批次锁内核验并执行任务，保留续跑及失败记录。
    with (root / ".batch.lock").open("a") as lock:
        # 调用 fcntl.flock；目标为 fcntl。
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # 将已保存优化状态设为产物根目录 除以 'batch-plan.json'。
        saved = root / "batch-plan.json"
        # 满足以下条件时处理该分支：saved.exists 的返回值。
        if saved.exists():
            # 满足以下条件时处理该分支：不满足（resume） 或 json.loads 的返回值 不同于 执行计划。
            if not resume or json.loads(saved.read_text()) != plan:
                # 抛出 ValueError，具体失败原因保留在下面的英文消息中。
                raise ValueError("resume requires the same frozen batch plan")
        # 调用 atomic_json。
        atomic_json(saved, plan)
        # 将各尝试执行状态、候选文件路径、本次实际尝试数设为空列表、空列表、0。
        states, paths, attempted = [], [], 0
        # 依次处理执行计划['jobs']中的job。
        for job in plan["jobs"]:
            # 将target设为Path 的返回值。
            target = Path(job["root"])
            # 续跑时重新读取已完成候选，核实其内容与当前批次计划一致。
            already_complete = (target / "candidate.json").exists()
            # 满足以下条件时处理该分支：不满足（候选产物已存在标记） 且 本批最多执行次数 不是 空值 且 本次实际尝试数 不小于 本批最多执行次数。
            if (
                # 取值：不满足（候选产物已存在标记）。
                not already_complete
                # 继续限定当前结果的迭代或筛选条件：and max_attempts is not None。
                and max_attempts is not None
                # 继续限定当前结果的迭代或筛选条件：and attempted >= max_attempts。
                and attempted >= max_attempts
            ):
                # 追加当前记录；目标为 各尝试执行状态。
                states.append({"run_id": job["run_id"], "status": "pending"})
                # 跳过当前项，继续处理下一项。
                continue
            # 满足以下条件时处理该分支：不满足（候选产物已存在标记）。
            if not already_complete:
                # 把 1 累计到 本次实际尝试数。
                attempted += 1
            # 执行可失败的操作，由下面的异常或收尾分支处理恢复。
            try:
                # 将result设为run_attempt 的返回值。
                result = run_attempt(job["config"], target, resume=resume)
                # 追加当前记录；目标为 候选文件路径。
                paths.append(str(target / "candidate.json"))
                # 追加当前记录；目标为 各尝试执行状态。
                states.append(
                    {
                        # 字段 run_id：记录 job['run_id']。
                        "run_id": job["run_id"],
                        # 字段 status：记录 'completed'。
                        "status": "completed",
                        # 字段 candidate_hash：记录 候选文件路径[-1]的文件指纹。
                        "candidate_hash": file_hash(paths[-1]),
                        # 字段 programmatic_accepted：记录 result['programmatic_quality']['accepted']。
                        "programmatic_accepted": result["programmatic_quality"][
                            # 取值：'accepted'。
                            "accepted"
                        ],
                        # 字段 version_inventory：记录 result['version_inventory']。
                        "version_inventory": result["version_inventory"],
                    }
                )
            # 捕获此类失败，按下面规则恢复或拒绝继续。
            except Exception as exc:
                # 追加当前记录；目标为 各尝试执行状态。
                states.append(
                    {
                        # 字段 run_id：记录 job['run_id']。
                        "run_id": job["run_id"],
                        # 字段 status：记录 'failed'。
                        "status": "failed",
                        # 字段 error_type：记录 exc的类型.__name__。
                        "error_type": type(exc).__name__,
                    }
                )
            # 调用 atomic_json。
            atomic_json(
                # 取值：产物根目录 除以 'batch-progress.json'。
                root / "batch-progress.json",
                {
                    # 字段 plan_hash：记录 执行计划['plan_hash']。
                    "plan_hash": plan["plan_hash"],
                    # 字段 jobs：记录 各尝试执行状态。
                    "jobs": states,
                    # 字段 updated_at_utc：记录 datetime.now(timezone.utc).isoformat 的返回值。
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    # 字段 accepted_corpus：记录 假。
                    "accepted_corpus": False,
                },
            )
            # 调用 atomic_json。
            atomic_json(root / "candidates.json", paths)
        # 将批次执行报告设为按字段组织的记录。
        report = {
            # 字段 plan_hash：记录 执行计划['plan_hash']。
            "plan_hash": plan["plan_hash"],
            # 字段 jobs：记录 各尝试执行状态。
            "jobs": states,
            # 字段 complete：记录 以下条件全部成立。
            "complete": all(row["status"] == "completed" for row in states),
            # 字段 accepted_corpus：记录 假。
            "accepted_corpus": False,
            # 字段 updated_at_utc：记录 datetime.now(timezone.utc).isoformat 的返回值。
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        # 调用 atomic_json。
        atomic_json(root / "batch-progress.json", report)
        # 调用 atomic_json。
        atomic_json(root / "candidates.json", paths)
        # 返回批次执行报告。
        return report


# 满足以下条件时处理该分支：__name__ 等于 '__main__'。
# ── 命令入口：解析参数后调用上述公开流程 ──
# 解析轨迹子命令并调度生成、选择、审阅或转换步骤。
def main():
    # 将命令行解析器设为argparse.ArgumentParser 的返回值。
    parser = argparse.ArgumentParser()
    # 将子命令集合设为parser.add_subparsers 的返回值。
    sub = parser.add_subparsers(dest="command", required=True)
    # 将generate设为sub.add_parser 的返回值。
    generate = sub.add_parser("generate")
    # 调用 generate.add_argument；目标为 generate。
    generate.add_argument("--config", required=True)
    # 调用 generate.add_argument；目标为 generate。
    generate.add_argument("--output", required=True)
    # 调用 generate.add_argument；目标为 generate。
    generate.add_argument("--resume", action="store_true")
    # 将batch设为sub.add_parser 的返回值。
    batch = sub.add_parser("batch")
    # 调用 batch.add_argument；目标为 batch。
    batch.add_argument("--protocol", required=True)
    # 调用 batch.add_argument；目标为 batch。
    batch.add_argument("--episodes", required=True)
    # 调用 batch.add_argument；目标为 batch。
    batch.add_argument("--output", required=True)
    # 调用 batch.add_argument；目标为 batch。
    batch.add_argument("--execute", action="store_true")
    # 调用 batch.add_argument；目标为 batch。
    batch.add_argument("--resume", action="store_true")
    # 调用 batch.add_argument；目标为 batch。
    batch.add_argument("--max-attempts", type=int)
    # 将select设为sub.add_parser 的返回值。
    select = sub.add_parser("select")
    # 调用 select.add_argument；目标为 select。
    select.add_argument("--candidates", required=True)
    # 调用 select.add_argument；目标为 select。
    select.add_argument(
        # 参数 choices：使用 'pilot-500'、'scale-1000'、'full-1500'。
        "--stage",
        # 允许选择已实现的语料规模阶段。
        choices=["pilot-500", "scale-1000", "full-1500"],
        # 该命令参数必须显式提供。
        required=True,
    )
    # 调用 select.add_argument；目标为 select。
    select.add_argument("--output", required=True)
    # 调用 select.add_argument；目标为 select。
    select.add_argument(
        # 参数 choices：使用 'human'、'assistant'。
        "--reviewer-type",
        # 允许人工抽查和全量替代审阅两种方式。
        choices=["human", "assistant"],
        # 未覆盖时使用人工审阅。
        default="human",
    )
    # 调用 select.add_argument；目标为 select。
    select.add_argument("--review-count", type=int, default=32)
    # 调用 select.add_argument；目标为 select。
    select.add_argument("--review-seed", type=int, default=11)
    # 调用 select.add_argument；目标为 select。
    select.add_argument("--review-receipt")
    # 调用 select.add_argument；目标为 select。
    select.add_argument("--evaluator-socket", required=True)
    # 调用 select.add_argument；目标为 select。
    select.add_argument("--evaluator-uid", type=int, required=True)
    # 将checkpoint设为sub.add_parser 的返回值。
    checkpoint = sub.add_parser("checkpoint")
    # 调用 checkpoint.add_argument；目标为 checkpoint。
    checkpoint.add_argument("--run", required=True)
    # 调用 checkpoint.add_argument；目标为 checkpoint。
    checkpoint.add_argument("--state-hash", required=True)
    # 调用 checkpoint.add_argument；目标为 checkpoint。
    checkpoint.add_argument("--output", required=True)
    # 将construct设为sub.add_parser 的返回值。
    construct = sub.add_parser("construct")
    # 调用 construct.add_argument；目标为 construct。
    construct.add_argument("--checkpoints", required=True)
    # 调用 construct.add_argument；目标为 construct。
    construct.add_argument(
        # 取值：'--constructor'。
        "--constructor",
        # 按下面的完整表达式计算或检查该状态。
        choices=[
            # 取值：'calendar_monitor'。
            "calendar_monitor",
            # 取值：'detector_candidate_triage'。
            "detector_candidate_triage",
            # 取值：'case_continuation'。
            "case_continuation",
            # 取值：'deferred_wakeup'。
            "deferred_wakeup",
            # 取值：'multi_case_queue'。
            "multi_case_queue",
            # 取值：'protocol_recovery'。
            "protocol_recovery",
        ],
        # 参数 required：类别目标数量。
        required=True,
    )
    # 调用 construct.add_argument；目标为 construct。
    construct.add_argument("--rank-limit", type=int, default=10)
    # 调用 construct.add_argument；目标为 construct。
    construct.add_argument("--output", required=True)
    # 将命令行实参设为parser.parse_args 的返回值。
    args = parser.parse_args()
    # 处理批次计划与配对教师执行命令。
    if args.command == "batch":

        # 将教师配对配置设为yaml.safe_load 的返回值。
        protocol = yaml.safe_load(Path(args.protocol).read_text())
        # 将公开训练任务清单设为json.loads 的返回值。
        episodes = json.loads(Path(args.episodes).read_text())
        # 将执行计划设为plan_batch 的返回值。
        plan = plan_batch(protocol, episodes, args.output)
        # 满足以下条件时处理该分支：不满足（命令行实参.execute）。
        if not args.execute:
            # 调用 print。
            print(json.dumps(plan, indent=2))
        # 其余情况使用下面的替代路径。
        else:
            # 将批次执行报告设为execute_batch 的返回值。
            report = execute_batch(plan, args.output, args.resume, args.max_attempts)
            # 调用 print。
            print(
                # 取值：json.dumps。
                json.dumps(
                    {
                        # 字段 complete：记录 批次执行报告['complete']。
                        "complete": report["complete"],
                        # 字段 jobs：记录 批次执行报告['jobs']的数量。
                        "jobs": len(report["jobs"]),
                        # 字段 accepted_corpus：记录 假。
                        "accepted_corpus": False,
                    }
                )
            )
            # 满足以下条件时处理该分支：不满足（批次执行报告['complete']）。
            if not report["complete"]:
                # 抛出 SystemExit，具体失败原因保留在下面的英文消息中。
                raise SystemExit(2)
        # 返回空值。
        return
    # 根据所选公开构造器生成训练任务。
    if args.command == "construct":

        # 将候选文件路径设为json.loads 的返回值。
        paths = json.loads(Path(args.checkpoints).read_text())
        # 满足以下条件时处理该分支：命令行实参.任务构造方式 等于 'detector_candidate_triage'。
        if args.constructor == "detector_candidate_triage":
            # 将rows设为按以下迭代与筛选条件收集的结果。
            rows = [
                # 取值：row。
                row
                # 继续限定当前结果的迭代或筛选条件：for path in paths。
                for path in paths
                # 继续限定当前结果的迭代或筛选条件：for row in detector_candidate_tasks(path, args.rank_limit)。
                for row in detector_candidate_tasks(path, args.rank_limit)
            ]
        # 满足以下条件时处理该分支：命令行实参.任务构造方式 等于 'calendar_monitor'。
        elif args.constructor == "calendar_monitor":
            # 将rows设为按以下迭代与筛选条件收集的结果。
            rows = [continuation(path, args.constructor) for path in paths]
        # 其余情况使用下面的替代路径。
        else:
            # 将rows设为checkpoint_tasks 的返回值的列表。
            rows = list(checkpoint_tasks(paths, args.constructor))
        # 依次处理rows及对应序号中的index、row。
        for index, row in enumerate(rows):
            # 将row['task']['run_id']设为'attempt-' 加上 row['task_family_id'][3:19] 加上 '-' 加上 index的文本。
            row["task"]["run_id"] = (
                # 取值：'attempt-' 加上 row['task_family_id'][3:19] 加上 '-' 加上 index的文本。
                "attempt-"
                # 以任务族摘要构成稳定的运行名称。
                + row["task_family_id"][3:19]
                + "-"
                # 加入本次枚举序号以区分尝试。
                + str(index)
            )
        # 调用 atomic_json。
        atomic_json(args.output, rows)
        # 返回空值。
        return
    # 满足以下条件时处理该分支：命令行实参.待执行的公开命令 等于 'checkpoint'。
    if args.command == "checkpoint":

        # 调用 print。
        print(export_checkpoint(args.run, args.state_hash, args.output))
        # 返回空值。
        return
    # 将训练输出目录设为Path 的返回值。
    out = Path(args.output)
    # 建立所需输出目录；目标为 训练输出目录。
    out.mkdir(parents=True, exist_ok=True)
    # 分派单次生成、语料选择、审阅与 SFT 导出。
    if args.command == "generate":

        # 将解析后的配置设为yaml.safe_load 的返回值。
        cfg = yaml.safe_load(Path(args.config).read_text())
        # 调用 run_attempt。
        run_attempt(cfg, out, resume=args.resume)
    # 其余情况使用下面的替代路径。
    else:
        # 将候选线索设为按以下迭代与筛选条件收集的结果。
        candidates = [
            # 取值：json.loads 的返回值。
            json.loads(Path(p).read_text())
            # 继续限定当前结果的迭代或筛选条件：for p in json.loads(Path(args.candidates).read_text())。
            for p in json.loads(Path(args.candidates).read_text())
        ]

        # 将选定轨迹、manifest设为select_corpus 的返回值。
        accepted, manifest = select_corpus(
            # 取值：候选线索。
            candidates,
            # 取值：命令行实参.执行阶段。
            args.stage,
            # 取值：digest。
            digest(
                {
                    # 字段 quotas：记录 QUOTAS。
                    "quotas": QUOTAS,
                    # 字段 minimum：记录 MINIMUM。
                    "minimum": MINIMUM,
                    # 字段 trajectory_review：记录 按字段组织的记录。
                    "trajectory_review": {
                        # 字段 count：记录 条件成立时取 命令行实参.review_count，否则取 'all'。
                        "count": (
                            # 取值：命令行实参.review_count。
                            args.review_count
                            # 继续限定当前结果的迭代或筛选条件：if args.reviewer_type == "human"。
                            if args.reviewer_type == "human"
                            # 取值：'all'。
                            else "all"
                        ),
                        # 字段 reviewer_type：记录 命令行实参.审阅方式。
                        "reviewer_type": args.reviewer_type,
                        # 字段 seed：记录 命令行实参.review_seed。
                        "seed": args.review_seed,
                    },
                }
            ),
            # 取值：命令行实参.evaluator_socket。
            args.evaluator_socket,
            # 取值：命令行实参.evaluator_uid。
            args.evaluator_uid,
        )
        # 调用 atomic_json。
        atomic_json(out / "corpus_manifest.json", manifest)
        # 在受控作用域中使用(out / 'decisions.jsonl').open('w')。
        with (out / "decisions.jsonl").open("w") as f:
            # 依次处理选定轨迹中的执行轨迹。
            for trajectory in accepted:
                # 依次处理trace_to_decisions 的返回值中的单条监督样本。
                for sample in trace_to_decisions(trajectory):
                    # 写入当前产物；目标为 f。
                    f.write(canonical(sample) + "\n")

        # 将审阅样本包设为review_packet 的返回值。
        packet = review_packet(
            # 取值：选定轨迹。
            accepted,
            # 传入当前选定语料的说明记录。
            manifest,
            # 采用命令行指定的审阅数量。
            args.review_count,
            # 采用命令行指定的审阅抽样种子。
            args.review_seed,
            # 采用命令行选择的审阅方式。
            args.reviewer_type,
        )
        # 调用 atomic_json。
        atomic_json(out / "review-packet.json", packet)
        # 调用 atomic_json。
        atomic_json(out / "review-receipt.template.json", pending_receipt(packet))
        # 将manifest['trajectory_review']设为按字段组织的记录。
        manifest["trajectory_review"] = {
            # 字段 packet：记录 审阅样本包。
            "packet": packet,
            # 字段 status：记录 'pending'。
            "status": "pending",
            # 字段 human_reviewed：记录 假。
            "human_reviewed": False,
        }
        # 满足以下条件时处理该分支：命令行实参.review_receipt。
        if args.review_receipt:
            # 将manifest['trajectory_review']['receipt']设为json.loads 的返回值。
            manifest["trajectory_review"]["receipt"] = json.loads(
                # 取值：Path(args.review_receipt).read_text 的返回值。
                Path(args.review_receipt).read_text()
            )
            # 将manifest['trajectory_review']['receipt_hash']设为verify_corpus_review 的返回值。
            manifest["trajectory_review"]["receipt_hash"] = verify_corpus_review(
                # 取值：manifest。
                manifest
            )
            # 将manifest['trajectory_review']['status']设为'approved'。
            manifest["trajectory_review"]["status"] = "approved"
            # 将manifest['trajectory_review']['human_reviewed']设为命令行实参.审阅方式 等于 'human'。
            manifest["trajectory_review"]["human_reviewed"] = (
                # 取值：命令行实参.审阅方式 等于 'human'。
                args.reviewer_type
                # 仅人工审阅才设置人工完成标记。
                == "human"
            )
            # 将manifest['complete']设为manifest['programmatic_complete']。
            manifest["complete"] = manifest["programmatic_complete"]
        # 将manifest['decisions_hash']设为训练输出目录 除以 'decisions.jsonl'的文件指纹。
        manifest["decisions_hash"] = file_hash(out / "decisions.jsonl")
        # 调用 atomic_json。
        atomic_json(out / "corpus_manifest.json", manifest)
        # 满足以下条件时处理该分支：不满足（manifest['complete']）。
        if not manifest["complete"]:
            # 抛出 SystemExit，具体失败原因保留在下面的英文消息中。
            raise SystemExit(
                # 取值：'Corpus quotas or trajectory review remain incomplete; no formal training release'。
                "Corpus quotas or trajectory review remain incomplete; no formal training release"
            )


if __name__ == "__main__":
    # 调用 main。
    main()
