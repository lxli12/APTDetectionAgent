# Agent 总体设计

更新日期：2026-11-29。本文与 [Memory 与 Context](memory.md)、[工具设计](tools.md) 构成统一设计，供用户确认后实施。本轮只修改这三份文档，不表示对应代码已经迁移完成。命令与产物操作另见 development.md 和 repository-layout.md。

## 阶段与职责

配置与数据 → 共享图准备 → 四个 detector 各自特征化、训练与正常校准 → 冻结装载 → 按窗推理与发布 → Agent 调查与提交 → 独立评价。

共享数据准备由 `scripts/data_process.sh` 独立运行，`scripts/run_detectors.sh` 对指定方法做特征化、训练和冻结发布。训练只使用正常 train/validation；测试不反向选择模型或阈值。研究分区保留在实验配置，具体运行由数据集参数选择，数据集名称不传给 Agent。

四个 detector 通过统一训练入口和冻结接口接入。Agent 运行时按 detector_inference.workers 并发各方法，单方法跨窗口顺序执行并继承规定的时间状态。四路第一窗发布后，Agent 调查第一窗，同时可预取第二窗；预取结果在窗口推进前不可见。十五分钟是事件时间区间，不是推理必须持续的时长。独立 detector 测试复用同一窗口推理，不需要 LLM，也不重新训练。

`preprocessing/` 负责数据与共享图、特征准备；`detectors/` 负责方法模型、训练、冻结与推理；`environment/apt_env.py` 负责窗口、工具及可见性；`agent/` 是唯一调查框架；`learning/` 与 `evaluation/` 分别适配学习和独立评价。

## Agent 核心与执行顺序

教师生成、策略测试和同策略强化学习共用 Agent 与环境的同一 loop，不另外复制调查过程。外层循环处理窗口，窗口内反复执行以下 step：

1. 读取已发布窗口与上一动作反馈，按已有条件唤醒任务；保留未关闭案件的显式焦点。
2. 选择工作集并分配输入预算；必要时执行独立语义摘要或缩小对应结果页。
3. 按固定分区顺序构造正常决策上下文，调用策略模型。
4. 解析唯一 JSON 动作、执行工具或记忆更新，提交实际展示与记忆变化。
5. 保存动作、反馈、用量和状态，继续当前窗口或执行 advance_time 提交。

案件焦点不等于 ready 任务。任务 waiting 不清除案件焦点，不阻止补充笔记与告警；切换案件由 Agent 显式选择。只有实际窗口推进才释放下一窗口数据。

## 上下文与语义摘要

正常决策消息为 system 与 user，user 固定顺序为 tools → environment → scope → investigation → history → observation。静态合同在前、当前边界和工作集居中、最新反馈在后。按需读取内容填入相应分区，不任意追加新区域；每个字段的结构和使用环节唯一规定在 memory.md。

摘要是独立的历史整理调用，输入固定顺序为 scope → retained_memory → relevant_summaries → actions，不携带正常调查工具目录。输出只包含 summary；程序添加准确范围元数据后保存。展示摘要时范围在前，正文按 Evidence、Gaps、Execution 组织，保留事实与假设、反证、缺口、覆盖与续页信息。提示词示例不得取自数据集或实验日志。

历史保留由 `defaults.context.compaction.keep_recent_decisions` 唯一配置，默认 0；表示压缩时不保护完整历史决策，不删除最新工具反馈或正式记忆，也不强制每轮摘要。触发按输入压力和实际历史贡献判断；若压力来自任务、笔记或工具页，处理相应工作集。具体输入输出限额、触发和失败规则统一见 memory.md，不在本文件维护第二份默认值。

摘要调用不占正常 decision_index、窗口动作数或主决策 token 总额度，拥有独立标识和用量，实验总成本仍包含摘要与失败重试。学习模块不把摘要当作调查动作目标。摘要复用同一已装载模型，独立管理前缀缓存，不增加常驻权重；缓存命中不减少上下文 token 占用。

## 配置与资源

路径只由 `configs/paths.yaml` 定义；种子、窗口和研究分区在 experiment.yaml；数据、方法选择和原方法参数分别位于 preprocessing.yaml、detectors.yaml、detectors/。训练设备与 Agent 推理并发分别配置，不跨阶段混用。公共 CPU 和词向量线程由 execution.yaml 管理。

所有策略模型使用 configs/agent.yaml 的主 context 预算，摘要子配置也只在此维护。模型实际容量仍约束请求；教师与学生不因角色另设隐式预算。部署以两块 80 GB A800 为资源条件，同时考虑 detector、模型权重、KV 和输出预留，不以理论容量代替实测吞吐。

## 记录、恢复与身份隔离

准备与 detector 实验根目录为 `outputs/<datasets_name>/<exp_name>/`；Agent 调查根目录为 `outputs/<datasets_name>/agent/<exp_name>/`，并用必填 `prepare_path` 引用 `outputs/<datasets_name>/<prepare_path>/` 下的准备资源。exp_name 必须显式指定。数据与冻结中间资源、日志、运行状态及预测分门别类；配置、指标与资源统计集中在 results 下的对应方法目录。

正常决策与摘要 Trace 分别标明调用类型和各自标识，不能以文件目录位置把摘要误计为一次调查决策。窗口检查点位于 runtime/agent/checkpoints，保存窗口开始调查前的状态；恢复复用已提交摘要、记忆与允许的 detector 历史状态，不公开未来缓存，不无条件重新摘要。

Memory 的持久状态与 Context 的候选投影分离，交付后才提交展示回执。标签只进入独立评价与授权学习奖励，模型可见内容统一剔除数据集和实验身份，保留 OS 与合法可见证据。

## 实施顺序与验收

用户确认文档后，先落实唯一配置和两类输入布局，再落实摘要批次选择、预算与独立记账，然后调整案件焦点、工具合同展示与 Trace/学习消费方。复用已有模块，不新增平行接口、协议兼容层或没有实际调用方的定义。

验证重点是：默认保留数为 0 时最新反馈仍可用；摘要保留反证、未决分支与真实覆盖；waiting 不丢失案件归属；正常与摘要请求顺序稳定；重试不消耗调查配额；所有实际调用成本可汇总；恢复不重复生成已提交摘要。小样本流程验证不作为真实数据效果或全天运行吞吐结论。
