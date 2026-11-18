"""教师轨迹生成、批次计划与失败恢复。"""

# 模块关系：训练链路：任务／轨迹输入 → 本模块的生成、筛选、分词或优化 → 可恢复训练产物；复用同一调查接口，标签评价与模型输入分开。

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import argparse
import fcntl
import json

import yaml

from apt_agent.factory import api_policy_identity, get_agent, get_environment, get_model
from apt_agent.interfaces import ModelResponse
from apt_agent.loop import AgentRunner
from apt_agent.memory import MemoryController
from env.event_store import seed_events
from env.schemas import AGENT_WINDOW_NS, EpisodeTask, TERMINAL_CASE_STATUSES
from env.trace import export_checkpoint, load_checkpoint, validate_trace
from evaluation.report import read_completed_run
from learning.sft_dataset import trace_to_decisions
from learning.trajectory_generation.filter import (
    MINIMUM,
    QUOTAS,
    assess,
    pending_receipt,
    review_packet,
    select_corpus,
    verify_corpus_review,
    version_inventory,
)
from preprocessing.datasets import source_TRAIN as TRAIN
from storage import atomic_json, canonical, digest, file_hash

# 提供教师轨迹生成、批处理、语料筛选和 SFT 导出命令。


# 使用统一调查循环生成教师轨迹并支持校验后的分支重执行。

generator_TEACHERS = {
    "qwen35": "Qwen3.5-397B-A17B",
    "deepseek4pro": "DeepSeek-V4-Pro",
}


# ── 教师生成与共享 Agent 循环 ──
# 输入：task：一次调查任务，包含数据边界、身份、工具限制与总预算。
#       teacher：生成示范轨迹的教师策略配置。
#       provider：模型供应商配置，包含接口与版本身份。
#       agent：待运行的 Agent 实例或其配置。
#       source_checkpoint：独立续跑所引用的已验证来源检查点；默认 None。
#       resume：是否在同一输出目录从已提交检查点恢复；默认 False。
# 返回：result。
def generate(task, teacher, provider, agent, *, source_checkpoint=None, resume=False):
    """驱动工厂装配的教师 Agent，调查循环与正式运行相同。"""
    if task.partition not in TRAIN or task.split_role != "agent_train":
        agent.close()
        raise ValueError("teacher generation cannot run Agent-Test")
    if (
        teacher not in generator_TEACHERS
        or provider["model"] != generator_TEACHERS[teacher]
    ):
        agent.close()
        raise ValueError("teacher model mismatch")
    result = AgentRunner(agent=agent).run(
        task, resume=resume, source_checkpoint=source_checkpoint
    )
    result["teacher"] = {
        "family": teacher,
        "snapshot": provider["snapshot"],
        "version_kind": provider.get("version_kind", "provider_snapshot"),
        "model": provider["model"],
    }
    if not result["environment"]["counters"]["done"]:
        raise ValueError("incomplete teacher rollout")
    return result


# 类型职责：只替换首次决策的教师修订包装器，后续调用委托原策略并保留身份。
class FirstDecisionPolicy:
    """教师修订只替换首次动作；其余模型行为和身份委托原策略。"""

    # 用途：初始化 FirstDecisionPolicy 的依赖、配置和内部状态；构造后由其公开方法执行后续操作。
    # 输入：policy：实现 Model 合同的生成策略。
    #       decision：已解析的动作信封或当前待校验的模型决策。
    # 返回：None；依赖引用与初始状态保存在实例上。
    def __init__(self, policy, decision):
        self.policy = policy
        self.decision = deepcopy(decision)
        self.pending = True

    # 用途：转发底层策略身份，使修订重放与原策略身份核验一致。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self.policy.policy_hash。
    @property
    def policy_hash(self):
        return self.policy.policy_hash

    # 用途：读取底层策略保留的原始响应，供失败审计使用。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：self.policy.last_raw_response。
    @property
    def last_raw_response(self):
        return self.policy.last_raw_response

    # 用途：根据传入上下文产生一次模型响应；不直接执行其中的工具提议。
    # 输入：context：本轮上下文对象，含模型消息、schema 与执行层校验元数据。
    # 返回：ModelResponse(decision=deepcopy(self.decision),
    # raw_response={'reviewed_decision': deepcopy(self.decision)},
    # provider_metadata={'source': 'teacher_…；或 self.policy.act(context)。
    # 状态：更新实例字段 pending。
    def act(self, context):
        if self.pending:
            self.pending = False
            return ModelResponse(
                decision=deepcopy(self.decision),
                raw_response={"reviewed_decision": deepcopy(self.decision)},
                provider_metadata={"source": "teacher_revision"},
            )
        return self.policy.act(context)

    # 用途：清空本对象的运行状态，按新任务或初始资源重新建立起点。
    # 输入：task：一次调查任务，包含数据边界、身份、工具限制与总预算。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def reset(self, task):
        self.policy.reset(task)

    # 用途：捕获恢复所需的当前状态，交给调用方持久化，不推进数据窗口。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：字典（teacher_revision, delegate）。
    def snapshot(self):
        return {
            "teacher_revision": {
                "decision_hash": digest(self.decision),
                "pending": self.pending,
            },
            "delegate": self.policy.snapshot(),
        }

    # 用途：从调用方提供的快照还原状态，并执行本实现的身份或一致性检查。
    # 输入：state：已捕获的运行状态或待恢复快照。
    #       events：当前操作的记录序列；是否为图事件或轨迹事件由所属模块决定。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    # 状态：更新实例字段 pending。
    def restore(self, state, events):
        # 首次重执行读取原策略状态；后续恢复读取包装器已提交的消费标记。
        if state is not None and "teacher_revision" in state:
            revision = state["teacher_revision"]
            if revision["decision_hash"] != digest(self.decision):
                raise ValueError("reviewed decision changed on resume")
            self.pending = revision["pending"]
            state = state["delegate"]
        self.policy.restore(state, events)

    # 用途：释放当前对象持有的连接、文件或模型资源，供正常结束和异常清理复用。
    # 输入：无显式参数；读取当前实例状态或外层闭包依赖。
    # 返回：None；具体状态／文件更新见下方执行步骤。
    def close(self):
        self.policy.close()


# ── 审阅修订后的真实重执行 ──
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       task：一次调查任务，包含数据边界、身份、工具限制与总预算。
#       checkpoint：待读取或发布的检查点。
#       corrected_action：经过审阅修改、需要重新执行验证的单个动作。
#       output：本阶段的输出位置。
# 返回：AgentRunner(agent=agent).run(task, resume=True)。
# 调用关系：供显式审阅重执行的 Python 入口；普通生成流程不会自行改写教师动作。
def revise_and_reexecute(config, task, checkpoint, corrected_action, output):
    """从已提交窗口边界分支，重新执行未完成窗口及后续动作。"""

    bundle = json.loads(Path(checkpoint).read_text())
    state = bundle["state"]
    prefix = bundle["source_spans"]
    if digest(state) != bundle["state_hash"]:
        raise ValueError("review checkpoint changed")
    if state["environment"]["task"] != task.model_dump():
        raise ValueError("review task mismatch")

    validate_trace(prefix)
    if len(prefix) != state["trace_sequence"]:
        raise ValueError("review must start at the committed window boundary")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("review reexecution needs a fresh output directory")
    output.mkdir(parents=True, exist_ok=True)
    # 审阅续跑采用同一份可读轨迹格式。

    seed_events(output, prefix)
    # 最新检查点放入状态目录。
    atomic_json(output / "state/checkpoint.json", state)
    policy, builder = get_model(config)
    env = get_environment(config["environment"], task)
    agent = get_agent(
        config,
        env=env,
        policy=FirstDecisionPolicy(policy, corrected_action),
        output=output,
        builder=builder,
    )
    return AgentRunner(agent=agent).run(task, resume=True)


# 依据公开日历、检测线索与检查点构建训练任务族。

# 限定公开训练任务支持的构造方式。
CONSTRUCTORS = {
    "calendar_monitor",
    "case_continuation",
    "deferred_wakeup",
    "multi_case_queue",
    "protocol_recovery",
}


# ── 任务划分与时间边界 ──
# 用途：由分区、时间边界及初始状态生成稳定任务族身份。
# 输入：partition：数据分区标识；不能与其他分区的资源混用。
#       start_ns：窗口或任务左端，UTC 整数纳秒。
#       end_ns：窗口或任务右端，UTC 整数纳秒且不包含该时刻。
#       visible_until_exclusive：当前允许公开数据的 UTC 纳秒上界，右端不含。
#       environment_hash：来源环境／记忆状态的预期身份。
#       memory_hash：来源环境／记忆状态的预期身份。
# 返回：'TF-' + digest({'partition': partition, 'stream_start': start_ns, 'stream_end':
# end_ns, 'initial_visible_until_exclusive': visible_until_exclusive,…。
def task_family(
    partition,
    start_ns,
    end_ns,
    visible_until_exclusive,
    environment_hash,
    memory_hash,
):
    if partition not in TRAIN:
        raise ValueError("teacher tasks restricted to Agent-Train")
    return (
        "TF-"
        + digest(
            {
                "partition": partition,
                "stream_start": start_ns,
                "stream_end": end_ns,
                "initial_visible_until_exclusive": visible_until_exclusive,
                "environment_hash": environment_hash,
                "memory_hash": memory_hash,
            }
        )[7:]
    )


# 用途：按对齐的公开日历窗口生成训练任务。
# 输入：partition：数据分区标识；不能与其他分区的资源混用。
#       start_ns：窗口或任务左端，UTC 整数纳秒。
#       end_ns：窗口或任务右端，UTC 整数纳秒且不包含该时刻。
#       length_ns：任务时间跨度，单位纳秒。
#       initial_snapshot：续跑起点的完整状态。
#       warm_starts：可用的已验证续跑起点集合；默认 None。
# 返回：迭代产出：continuation(warm_starts[start], 'calendar_monitor', end_ns=stop)；或
# 字典（partition, start_ns, end_ns, constructor, task_family_id）。
# 调用关系：供显式构造训练日历的 Python 辅助入口；当前批处理 CLI 读取已给定 episode 清单，不自动调用。
def calendar_tasks(
    partition,
    start_ns,
    end_ns,
    length_ns,
    initial_snapshot,
    warm_starts=None,
):
    if (
        partition not in TRAIN
        or length_ns <= 0
        or start_ns >= end_ns
        or any(v % AGENT_WINDOW_NS for v in (start_ns, end_ns, length_ns))
    ):
        raise ValueError("invalid public calendar")
    warm_starts = warm_starts or {}
    # 按固定长度切分公开日历，后续片段要求对应热启动状态。
    for start in range(start_ns, end_ns, length_ns):
        stop = min(start + length_ns, end_ns)
        if start != start_ns:
            if start not in warm_starts:
                raise ValueError(
                    "later calendar episode requires real replay warm-up checkpoint"
                )
            # 产生当前迭代结果，供调用方继续处理。
            yield continuation(warm_starts[start], "calendar_monitor", end_ns=stop)
        else:
            # 产生当前迭代结果，供调用方继续处理。
            yield {
                "partition": partition,
                "start_ns": start,
                "end_ns": stop,
                "constructor": "calendar_monitor",
                "task_family_id": task_family(
                    partition,
                    start,
                    stop,
                    start,
                    initial_snapshot["environment_hash"],
                    initial_snapshot["memory_hash"],
                ),
            }


# 用途：从已验证检查点构造保持来源身份的续跑任务。
# 输入：checkpoint_path：来源检查点路径或路径集合。
#       constructor：构造环境／策略对象的注入回调。
#       run_id：一次运行的唯一标识；默认 None。
#       end_ns：窗口或任务右端，UTC 整数纳秒且不包含该时刻；默认 None。
# 返回：字典（task, constructor, source_checkpoint, task_family_id）。
def continuation(checkpoint_path, constructor, run_id=None, end_ns=None):

    if constructor not in CONSTRUCTORS:
        raise ValueError("invalid continuation type")
    bundle = load_checkpoint(checkpoint_path)
    state = bundle["state"]
    task = dict(state["environment"]["task"])
    memory = state["memory"]
    if task["partition"] not in TRAIN:
        raise ValueError("teacher continuation cannot use Agent-Test")
    visible = state["visible_until_exclusive"]
    if end_ns is not None:
        task["end_ns"] = end_ns
    if task["end_ns"] <= visible:
        raise ValueError("continuation needs future public stream")
    if run_id is not None:
        task["run_id"] = run_id
    env_ref = state["environment"].get("worker_state_ref") or digest(
        state["environment"]
    )
    task.update(
        source_checkpoint_hash=digest(bundle),
        initial_environment_ref=env_ref,
        initial_memory_hash=digest(memory),
        initial_visible_until_exclusive=visible,
    )

    task = EpisodeTask.model_validate(task).model_dump()
    return {
        "task": task,
        "constructor": constructor,
        "source_checkpoint": str(Path(checkpoint_path).resolve()),
        "task_family_id": task_family(
            task["partition"],
            task["start_ns"],
            task["end_ns"],
            visible,
            bundle["environment_hash"],
            bundle["memory_hash"],
        ),
    }


# 用途：筛选满足指定构造条件的检查点并生成续跑任务。
# 输入：checkpoint_paths：来源检查点路径或路径集合。
#       constructor：构造环境／策略对象的注入回调。
# 返回：迭代产出：continuation(path, constructor)。
def checkpoint_tasks(checkpoint_paths, constructor):

    for path in checkpoint_paths:
        bundle = load_checkpoint(path)
        memory = bundle["state"]["memory"]
        if constructor == "deferred_wakeup" and not any(
            task["state"] == "waiting" for task in memory["tasks"].values()
        ):
            continue
        if (
            constructor == "multi_case_queue"
            and len(
                [
                    c
                    for c in memory["cases"].values()
                    if c["status"] not in TERMINAL_CASE_STATUSES
                ]
            )
            < 2
        ):
            continue
        if constructor == "case_continuation" and not memory["cases"]:
            continue
        if (
            constructor == "protocol_recovery"
            and bundle["source_spans"][-1]["payload"]["result"]["status"] == "ok"
        ):
            continue
        # 产生当前迭代结果，供调用方继续处理。
        yield continuation(path, constructor)


# 按冻结的双教师协议规划配对尝试、续跑回执和版本记录。


# 用途：校验训练任务并确定其公开任务族身份。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
# 返回：family。
def family_for(config):
    task = EpisodeTask.model_validate(config["task"])
    if task.partition not in TRAIN or task.split_role != "agent_train":
        raise ValueError("teacher batch cannot access Agent-Test")
    checkpoint = config.get("source_checkpoint")
    if task.source_checkpoint_hash:
        if not checkpoint:
            raise ValueError("continuation checkpoint required")
        row = continuation(
            checkpoint,
            config.get("constructor", "calendar_monitor"),
            end_ns=task.end_ns,
        )
        for name in (
            "source_checkpoint_hash",
            "initial_environment_ref",
            "initial_memory_hash",
            "initial_visible_until_exclusive",
        ):
            if row["task"][name] != getattr(task, name):
                raise ValueError("task initial state differs from real checkpoint")
        if (
            row["task"]["partition"] != task.partition
            or row["task"]["start_ns"] != task.start_ns
        ):
            raise ValueError("continuation changes public stream")
        family = row["task_family_id"]
    else:
        if checkpoint:
            raise ValueError("checkpoint not pinned by task")
        # 采样种子、预算、运行标识和教师名称不改变任务族身份。

        memory = MemoryController("family-initial-state", task.partition).snapshot()
        family = task_family(
            task.partition,
            task.start_ns,
            task.end_ns,
            task.start_ns,
            digest(
                {
                    "partition": task.partition,
                    "host": task.host,
                    "resources": task.resource_hashes,
                }
            ),
            digest(memory),
        )
    if config.get("task_family_id", family) != family:
        raise ValueError("supplied family identity differs from public initial state")
    return family


# ── 轨迹批次计划 ──
# 用途：为每个任务族生成确定性的双教师配对执行计划。
# 输入：protocol：教师生成与选择协议。
#       episodes：训练或生成使用的任务配置序列。
#       output：本阶段的输出位置。
# 返回：字典（plan_hash）。
def plan_batch(protocol, episodes, output):
    if (
        protocol.get("mixture_unit") != "complete_attempt"
        or protocol.get("family_assignment") != "paired"
        or protocol.get("teacher_weights") != {key: 0.5 for key in generator_TEACHERS}
        or set(protocol.get("providers", {})) != set(generator_TEACHERS)
    ):
        raise ValueError(
            "this batch runner requires the frozen paired two-teacher protocol"
        )
    if not episodes:
        raise ValueError("nonempty public episode list required")
    root = Path(output).resolve()
    protocol_hash = digest(protocol)
    jobs, worker_tasks, seen = [], {}, set()
    # 按任务族为两个教师生成独立但可比较的运行尝试。
    for episode in episodes:
        if set(episode) - {
            "task",
            "environment",
            "context_budget",
            "context",
            "source_checkpoint",
            "task_family_id",
            "constructor",
            "memory",
            "ablations",
        }:
            raise ValueError("episode contains unsupported fields")
        env = episode["environment"]
        if (
            set(env) != {"worker_socket", "worker_uid"}
            or not Path(env["worker_socket"]).is_absolute()
            or type(env["worker_uid"]) is not int
            or env["worker_uid"] <= 0
        ):
            raise ValueError("batch teacher requires an isolated tool worker")
        family = family_for(episode)
        task = EpisodeTask.model_validate(episode["task"])
        source_identity = {k: v for k, v in task.model_dump().items() if k != "run_id"}
        signature = digest(source_identity)
        if signature in seen:
            raise ValueError("duplicate episode/seed in batch")
        seen.add(signature)
        for teacher in sorted(generator_TEACHERS):
            provider = deepcopy(protocol["providers"][teacher])
            context_options = provider.pop("context", episode.get("context", {}))
            if context_options.get("max_output_tokens") is not None:
                provider["max_tokens"] = context_options["max_output_tokens"]
            if provider["model"] != generator_TEACHERS[teacher] or "seed" in provider:
                raise ValueError("provider identity/seed must follow task protocol")
            policy_hash = api_policy_identity({**provider, "seed": task.seed})
            run_id = (
                "teacher-"
                + digest(
                    {
                        "episode": signature,
                        "protocol": protocol_hash,
                        "teacher": teacher,
                    }
                )[7:31]
            )
            config = {
                **deepcopy(episode),
                "task": {**task.model_dump(), "run_id": run_id},
                "task_family_id": family,
                "teacher": teacher,
                "provider": provider,
                **({"context": deepcopy(context_options)} if context_options else {}),
                "protocol_hash": protocol_hash,
            }
            jobs.append(
                {
                    "run_id": run_id,
                    "root": str(root / run_id),
                    "policy_hash": policy_hash,
                    "config": config,
                    "config_hash": digest(config),
                }
            )
            worker_tasks.setdefault(env["worker_socket"], []).append(config["task"])
    for tasks in worker_tasks.values():
        first = tasks[0]
        if any(
            any(
                task[key] != first[key]
                for key in (
                    "partition",
                    "split_role",
                    "resource_hashes",
                    "budgets",
                    "tool_limits",
                    "tool_execution",
                )
            )
            for task in tasks
        ):
            raise ValueError(
                "each tool socket must own one frozen partition/resource/budget group"
            )
    body = {
        "protocol_hash": protocol_hash,
        "jobs": jobs,
        "worker_tasks": worker_tasks,
    }
    return {**body, "plan_hash": digest(body)}


# 从实际模型调用记录汇总提供商版本及来源证据。


# ── 单次生成和质量判断 ──
# 用途：执行或恢复单次教师调查并保存质量与版本结果。
# 输入：config：本模块使用的已解析配置；字段约束由对应配置模型校验。
#       output：本阶段的输出位置。
#       resume：是否在同一输出目录从已提交检查点恢复；默认 False。
# 返回：candidate。
def run_attempt(config, output, resume=False):

    config = deepcopy(config)
    task = EpisodeTask.model_validate(config["task"])
    if task.split_role != "agent_train" or task.partition not in TRAIN:
        raise ValueError("teacher attempt requires Agent-Train")
    if (
        config["teacher"] not in generator_TEACHERS
        or config["provider"]["model"] != generator_TEACHERS[config["teacher"]]
    ):
        raise ValueError("teacher identity mismatch")
    family_for(config)  # 同时校验单次尝试的任务族身份。
    runtime = {
        **config,
        "policy": {**config["provider"], "kind": "api", "seed": task.seed},
        "artifacts": {"retain_checkpoints": True},
    }
    policy, builder = get_model(runtime)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    teacher_identity = {
        "family": config["teacher"],
        "model": config["provider"]["model"],
        "snapshot": config["provider"]["snapshot"],
        "version_kind": config["provider"].get("version_kind", "provider_snapshot"),
    }
    identity = {
        "teacher": teacher_identity,
        "task_family_id": config["task_family_id"],
        "protocol_hash": config.get("protocol_hash"),
        "config_hash": digest(config),
        "task": task.model_dump(),
        "policy_hash": policy.policy_hash,
    }
    stamp = root / "attempt.json"
    if stamp.exists():
        if not resume or json.loads(stamp.read_text()) != identity:
            raise ValueError("existing attempt requires resume with unchanged inputs")
    else:
        if any(root.iterdir()):
            raise ValueError("attempt directory is not empty")
        atomic_json(stamp, identity)
    if (root / "run.json").exists() or (root / "manifest.json").exists():
        run = read_completed_run(root)
        manifest, spans = run["manifest"], run["spans"]
        if (
            manifest["task"] != identity["task"]
            or manifest["policy_hash"] != identity["policy_hash"]
        ):
            raise ValueError("completed attempt differs from batch plan")
    else:
        if (
            resume
            and (
                (root / "events.jsonl").exists()
                or (root / "trace.json").exists()
                or (root / "spans.jsonl").exists()
            )
            and not (root / "state/checkpoint.json").exists()
        ):
            raise ValueError(
                "incomplete first decision lacks a durable checkpoint; preserve and inspect"
            )
        env = get_environment(config["environment"], task)
        if not env.production_data:
            env.close()
            policy.close()
            raise ValueError("teacher generation requires real data")
        agent = get_agent(runtime, env=env, policy=policy, output=root, builder=builder)
        generate(
            task,
            config["teacher"],
            config["provider"],
            agent,
            source_checkpoint=config.get("source_checkpoint"),
            resume=resume,
        )
        run = read_completed_run(root)
        manifest, spans = run["manifest"], run["spans"]
    if manifest.get("production_data") is not True:
        raise ValueError("cannot publish a fixture as a production candidate")
    try:
        quality = assess(spans)
    except (ValueError, KeyError, TypeError):
        quality = {"accepted": False, "reason": "trace_or_quality_validation_failed"}
    candidate = {
        "run_path": str(root.resolve()),
        "trajectory_id": task.run_id,
        "task_family_id": config["task_family_id"],
        "partition": task.partition,
        "teacher": teacher_identity,
        "spans": spans,
        "production_data": True,
        "termination_reason": manifest["termination_reason"],
        "evaluation_verified": False,
        "evaluation_receipt": None,
        "protocol_hash": config.get("protocol_hash"),
        "config_hash": identity["config_hash"],
        "programmatic_quality": quality,
        "version_inventory": version_inventory(spans),
    }
    atomic_json(root / "candidate.json", candidate)
    return candidate


# ── 批次执行与复用 ──
# 用途：校验批计划并在进程锁下执行未完成的教师尝试。
# 输入：plan：已展开的实验或教师任务计划。
#       output：本阶段的输出位置。
#       resume：是否在同一输出目录从已提交检查点恢复；默认 False。
#       max_attempts：当前批次最多执行的尝试次数；默认 None。
# 返回：report。
def execute_batch(plan, output, resume=False, max_attempts=None):
    body = {k: v for k, v in plan.items() if k != "plan_hash"}
    if digest(body) != plan.get("plan_hash"):
        raise ValueError("batch plan checksum mismatch")
    if max_attempts is not None and (type(max_attempts) is not int or max_attempts < 1):
        raise ValueError("positive maximum attempts required")
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for job in plan["jobs"]:
        if (
            Path(job["root"]).parent != root
            or job["config_hash"] != digest(job["config"])
            or job["run_id"] != job["config"]["task"]["run_id"]
        ):
            raise ValueError("batch job identity/path changed")
    # 在批次锁内核验并执行任务，保留续跑及失败记录。
    with (root / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = root / "batch-plan.json"
        if saved.exists():
            if not resume or json.loads(saved.read_text()) != plan:
                raise ValueError("resume requires the same frozen batch plan")
        atomic_json(saved, plan)
        states, paths, attempted = [], [], 0
        for job in plan["jobs"]:
            target = Path(job["root"])
            # 续跑时重新读取已完成候选，核实其内容与当前批次计划一致。
            already_complete = (target / "candidate.json").exists()
            if (
                not already_complete
                and max_attempts is not None
                and attempted >= max_attempts
            ):
                states.append({"run_id": job["run_id"], "status": "pending"})
                continue
            if not already_complete:
                attempted += 1
            try:
                result = run_attempt(job["config"], target, resume=resume)
                paths.append(str(target / "candidate.json"))
                states.append(
                    {
                        "run_id": job["run_id"],
                        "status": "completed",
                        "candidate_hash": file_hash(paths[-1]),
                        "programmatic_accepted": result["programmatic_quality"][
                            "accepted"
                        ],
                        "version_inventory": result["version_inventory"],
                    }
                )
            except Exception as exc:
                states.append(
                    {
                        "run_id": job["run_id"],
                        "status": "failed",
                        "error_type": type(exc).__name__,
                    }
                )
            atomic_json(
                root / "batch-progress.json",
                {
                    "plan_hash": plan["plan_hash"],
                    "jobs": states,
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "accepted_corpus": False,
                },
            )
            atomic_json(root / "candidates.json", paths)
        report = {
            "plan_hash": plan["plan_hash"],
            "jobs": states,
            "complete": all(row["status"] == "completed" for row in states),
            "accepted_corpus": False,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        atomic_json(root / "batch-progress.json", report)
        atomic_json(root / "candidates.json", paths)
        return report


# ── 命令入口：解析参数后调用上述公开流程 ──
# 用途：解析轨迹子命令并调度生成、选择、审阅或转换步骤。
# 输入：无显式参数；使用本模块声明的配置或进程参数。
# 返回：None。
def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate")
    generate.add_argument("--config", required=True)
    generate.add_argument("--output", required=True)
    generate.add_argument("--resume", action="store_true")
    batch = sub.add_parser("batch")
    batch.add_argument("--protocol", required=True)
    batch.add_argument("--episodes", required=True)
    batch.add_argument("--output", required=True)
    batch.add_argument("--execute", action="store_true")
    batch.add_argument("--resume", action="store_true")
    batch.add_argument("--max-attempts", type=int)
    select = sub.add_parser("select")
    select.add_argument("--candidates", required=True)
    select.add_argument(
        "--stage",
        choices=["pilot-500", "scale-1000", "full-1500"],
        required=True,
    )
    select.add_argument("--output", required=True)
    select.add_argument(
        "--reviewer-type",
        choices=["human", "assistant"],
        default="human",
    )
    select.add_argument("--review-count", type=int, default=32)
    select.add_argument("--review-seed", type=int, default=11)
    select.add_argument("--review-receipt")
    select.add_argument("--evaluator-socket", required=True)
    select.add_argument("--evaluator-uid", type=int, required=True)
    checkpoint = sub.add_parser("checkpoint")
    checkpoint.add_argument("--run", required=True)
    checkpoint.add_argument("--state-hash", required=True)
    checkpoint.add_argument("--output", required=True)
    construct = sub.add_parser("construct")
    construct.add_argument("--checkpoints", required=True)
    construct.add_argument(
        "--constructor",
        choices=[
            "calendar_monitor",
            "case_continuation",
            "deferred_wakeup",
            "multi_case_queue",
            "protocol_recovery",
        ],
        required=True,
    )
    construct.add_argument("--output", required=True)
    args = parser.parse_args()
    # 处理批次计划与配对教师执行命令。
    if args.command == "batch":

        protocol = yaml.safe_load(Path(args.protocol).read_text())
        episodes = json.loads(Path(args.episodes).read_text())
        plan = plan_batch(protocol, episodes, args.output)
        if not args.execute:
            print(json.dumps(plan, indent=2))
        else:
            report = execute_batch(plan, args.output, args.resume, args.max_attempts)
            print(
                json.dumps(
                    {
                        "complete": report["complete"],
                        "jobs": len(report["jobs"]),
                        "accepted_corpus": False,
                    }
                )
            )
            if not report["complete"]:
                raise SystemExit(2)
        return
    # 根据所选公开构造器生成训练任务。
    if args.command == "construct":

        paths = json.loads(Path(args.checkpoints).read_text())
        if args.constructor == "calendar_monitor":
            rows = [continuation(path, args.constructor) for path in paths]
        else:
            rows = list(checkpoint_tasks(paths, args.constructor))
        for index, row in enumerate(rows):
            row["task"]["run_id"] = (
                "attempt-"
                # 以任务族摘要构成稳定的运行名称。
                + row["task_family_id"][3:19]
                + "-"
                # 加入本次枚举序号以区分尝试。
                + str(index)
            )
        atomic_json(args.output, rows)
        return
    if args.command == "checkpoint":

        print(export_checkpoint(args.run, args.state_hash, args.output))
        return
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    # 分派单次生成、语料选择、审阅与 SFT 导出。
    if args.command == "generate":

        cfg = yaml.safe_load(Path(args.config).read_text())
        run_attempt(cfg, out, resume=args.resume)
    else:
        candidates = [
            json.loads(Path(p).read_text())
            for p in json.loads(Path(args.candidates).read_text())
        ]

        accepted, manifest = select_corpus(
            candidates,
            args.stage,
            digest(
                {
                    "quotas": QUOTAS,
                    "minimum": MINIMUM,
                    "trajectory_review": {
                        "count": (
                            args.review_count
                            if args.reviewer_type == "human"
                            else "all"
                        ),
                        "reviewer_type": args.reviewer_type,
                        "seed": args.review_seed,
                    },
                }
            ),
            args.evaluator_socket,
            args.evaluator_uid,
        )
        atomic_json(out / "corpus_manifest.json", manifest)
        with (out / "decisions.jsonl").open("w") as f:
            for trajectory in accepted:
                for sample in trace_to_decisions(trajectory):
                    f.write(canonical(sample) + "\n")

        packet = review_packet(
            accepted,
            manifest,
            args.review_count,
            args.review_seed,
            args.reviewer_type,
        )
        atomic_json(out / "review-packet.json", packet)
        atomic_json(out / "review-receipt.template.json", pending_receipt(packet))
        manifest["trajectory_review"] = {
            "packet": packet,
            "status": "pending",
            "human_reviewed": False,
        }
        if args.review_receipt:
            manifest["trajectory_review"]["receipt"] = json.loads(
                Path(args.review_receipt).read_text()
            )
            manifest["trajectory_review"]["receipt_hash"] = verify_corpus_review(
                manifest
            )
            manifest["trajectory_review"]["status"] = "approved"
            manifest["trajectory_review"]["human_reviewed"] = (
                args.reviewer_type
                # 仅人工审阅才设置人工完成标记。
                == "human"
            )
            manifest["complete"] = manifest["programmatic_complete"]
        manifest["decisions_hash"] = file_hash(out / "decisions.jsonl")
        atomic_json(out / "corpus_manifest.json", manifest)
        if not manifest["complete"]:
            raise SystemExit(
                "Corpus quotas or trajectory review remain incomplete; no formal training release"
            )


if __name__ == "__main__":
    main()
