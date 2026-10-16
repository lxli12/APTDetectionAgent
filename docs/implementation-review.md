# Agent 运行框架实现检查

2026-10-16。范围：按 v3(3) 第5–9节检查 Agent 调查框架，保留用户确认的 `apt_agent/` 与 `env/` 分工。下一次真实调查选用 **CADETS_E3、四检测器 seed42** 的既有权重和评分，不重训。当前没有接入 DeepSeek、调用付费 API 或运行真实 Agent 实验。

## 模块与调用顺序

```text
main.py 读取运行配置
  → env/environment.py 装配环境（或连接独立 tool_server）
  → apt_agent/loop.py 调用 reset，释放首个完整15分钟窗口
  → context.py 根据当前观察和 memory.py 构造上下文
  → policy.py 返回一个 DecisionEnvelope
  → loop.ActionValidator 校验上一轮引用、阶段、参数与时间边界
  → memory.transaction 原子应用案件/假设/告警更新
  → environment.step 执行一个工具；新证据仅供下一轮解释
  → env.trace 保存观察、决策、证据与检查点
  → 只有 advance_time 释放下一窗口；调查结束后独立评价
```

`env/tools.py` 定义工具合同；`environment.py` 执行并限制可见性；`tool_server.py` 提供同一接口的进程通信。没有第二套工具算法，也没有新建 harness/protocol 文件。私有标签只由 `evaluation` 读取。

## 设计逐项对应

| 设计要求 | 实现 | 工程验证 |
|---|---|---|
| 同一事件集合、15分钟半开窗口、空窗口也推进 | preprocessing.datasets、TimeGatedReplayEngine | test_window_protocol、test_runtime_windows |
| 检测器随时钟推进，Agent 查询不触发训练或重复推理 | detectors.service、environment._advance_window | query 不改变检测器状态；边界/等待缓冲回归 |
| 一次决策一个动作，非法记忆事务不执行工具 | ActionValidator、MemoryController.transaction | test_runtime、test_knowledge_runtime |
| 告警必须有原始证据，知识/异常卡不能直接证明恶意 | memory._alert_ready、事务引用校验 | test_memory_context、test_knowledge_runtime |
| 跨窗口保留案件，真实事件/时间触发唤醒 | memory.wake、context.Scheduler | 延后案件唤醒、旧事实保留回归 |
| 上下文可压缩但原始证据不删除 | context.ContextBuilder、卡片存储 | 上下文预算、引用闭包与身份检查 |
| 策略/工具/评价进程分离 | tool_server、ops/autodl/launch.py | Unix套接字集成、对端身份与私有状态测试；服务器权限尚未核实 |
| 轨迹、告警版本、TTD、资源与实时性分开记录 | env.trace、runtime_metrics、evaluation.system_metrics | trace、窗口计时与独立评价回归；尚未证明真实数据实时性 |

## 本次实际修正

- 服务故障、程序故障与非法决策分开：仅非法决策返回策略纠正；服务或工具执行失败停止，保留阶段和错误类型，不循环调用 API。
- 失败决策不重复使用上一轮工具结果。失败运行不能进入“已完成轨迹”的训练评价入口。
- 显式续跑在读取数据/推理前检查检查点、任务、策略和上下文设置。服务故障可通过 `--resume` 重试；保留已花费预算和轨迹，不解除预算终止或流终止。独立工具进程使用同一恢复语义。
- 查询检测器、取证等只读工具不再复制全量检测器历史状态；只有推进窗口保留回滚快照。
- 环境可以直接引用既有 `run.json`；不复制评分、权重或建立映射链接。实际装配仍校验被引用产物，未完成产物会明确拒绝。
- 上下文索引条数、假设条数、最近动作条数和记忆驻留时长可从运行 YAML 配置；改变设置不能悄悄接续旧轨迹。API 支持 seed 时，seed 纳入策略身份。
- CLI 在结束或异常时关闭环境；执行故障返回非零退出码，策略 finalize 在异常退出时也执行。

运行配置可加入以下字段（这段只说明接口，不代表已批准实验参数）：

```yaml
context_budget: 65536
context_limits:
  cases: 20
  cards: 30
  entities: 40
  alerts: 20
  candidates: 20
  hypotheses: 4
  recent_actions: 3
memory_lifecycle:
  cold_after_ns: null
  archive_after_ns: null
```

两个 null 表示不按时间自动降温，不删除事实、不禁用案件唤醒。此前没有确定 MemoryTTL，不能自行把某个时长当成实验决定。省略该字段时旧调用保持兼容；这次新运行应显式配置。策略版本、预算、工具上限和数据边界仍来自运行配置，不由 LLM 修改。

## seed42 产物与尚未解决的接入条件

目标输入均为现有结果路径：

```text
/root/autodl-tmp/result/detectors/CADETS_E3/
  velox/seed-42/cadets-e3-42/run.json
  orthrus/seed-42/cadets-e3-42/run.json
  ocr_apt/seed-42/cadets-e3-42/run.json
  nodlink/seed-42/cadets-e3-42/run.json
```

这些是已知目标路径，本轮 SSH 13413 返回 Connection refused，**没有完成当前服务器文件核实、同步或工程联调**。还需核实知识索引、数据库连接、工具进程权限和实际运行配置；不能以本地合成测试代替这些条件。

另一个已发现的接入限制：现有生产环境入口要求覆盖完整流的实时性验收报告。已向用户提出仅 Agent-Train 调试时直接执行真实推理并现场记录时间的方案；该语义变更尚未确认，**未绕过原检查、未生成虚假验收结果、未开始重复回放**。正式 Agent-Test 的隔离与冻结要求不变。

因此当前交付是本地代码修正和设计检查，不能宣称服务器端整体接入已经完成。用户检查并确认后才配置 DeepSeek V4 Pro 并启动 CADETS 流式 Agent；这与检测器训练已完成是不同阶段。

## 验证

本轮本地全仓：**273 passed、35 skipped，18.32秒**；修改模块 Black、Pyflakes 与 git diff --check 通过。覆盖本地循环、真实 Unix 套接字通信和故障恢复。模型/GPU/数据库依赖缺失的跳过项不算通过；真实检测效果、实时性与 DeepSeek 行为均未在本轮测量。

## 2026-10-16 CADETS 接入补充

用户已批准 CADETS Agent-Train 直接复用四方法 seed42 权重并随时间真实推理，无需先取得完整实时性报告。新增显式 training_diagnostic，仅适用于 Agent-Train 真实后端；Agent-Test 的冻结与验收不变。原生后端检查实际使用的权重、标定和特征，不扫描此次未使用的历史评分。

按设计全文检查：1–4 数据/标签与输出；5–9 时间门控、工具/证据、状态与记忆；10–13 训练与隔离边界；14–15 评价/输出；16–17 实施与来源。当前仅运行单个 Agent-Train 调查，不启动 SFT、RL 或教师语料生成；目录以用户后来批准的简化结构为准。

统一评价器保留共同 U 的 TP/FP/TN/FN、P/R/F1/MCC、campaign 检出、节点覆盖、告警一一匹配和版本化 TTD。没有逐边恶意标签及完整链标注，故不报告边级攻击准确率或完整链时延。TTD 是窗口事件时钟，实际 LLM/上下文/工具/源事件读取/各检测器阶段耗时独立记录；阶段嵌套或并行不能相加冒充墙钟。已有数据库不计为新测的原始日志建图时间，缺测为 null。

入口 configs/agent-cadets.yaml 与 scripts/agent_train.py：prepare 只读公开日期和模型资源；evaluate 在调查后独立加载 GT。API 使用滚动 deepseek-v4-pro，记录响应身份，不声称 API 支持可复现 seed。

## 2026-10-17 暂停期间的调查接口修复

依据本次 trajectory/context 日志修复三处链路：fetch 返回的既有卡片从 payload.cards 纳入上下文选择，不改新卡 ID/原始生产者语义；background_due 按即将开始的决策计数提示，与 invocation 后的校验一致；后台采样到期及重复决策 ID 使用固定纠正提示，跨 Unix RPC 和 reject 保留，未知异常仍不暴露 SQL、凭据等内容。提示词明确到期动作和 ID 唯一性，不提高连续失败上限。

本地完整284 passed、35 skipped（19.88秒），包含批量取回后压缩、后台采样拒绝后纠正、重复 ID 提示、真实 Unix socket 透传，以及既有卡片来源不变回归。用户暂停继续有效；未调用 API、未重启实验。恢复前须重新生成与新工具代码匹配的任务/知识配置，不能直接沿用旧冻结配置启动。
