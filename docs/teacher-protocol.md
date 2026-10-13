# 官方双教师接口与实验协议

2026-09-21 用户批准将本轮 DeepSeek-V3.2 改为 **DeepSeek-V4-Pro**。历史语料保留原模型身份，新语料使用 `deepseek4pro`，不得混写为 V3.2。配置草案见 `configs/teachers/official-mixture.yaml`；两家官方生成接口的合成 JSON 预检已通过；2026-09-23 用户已接受官方滚动版本及复现限制。配置以 version_kind=rolling_api、snapshot=null 诚实记录，不伪造固定快照；批量生成仍需数据环境预检通过。

## 官方依据与调用边界

- [Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) 介绍其 Agent 能力、长上下文和思考/非思考模式。当前任务是结构化文本 provenance 调查，不因模型支持图像而增加新的观测来源。
- [百炼思考模式说明](https://help.aliyun.com/zh/model-studio/deep-thinking) 使用 `enable_thinking`；[兼容 Chat API](https://help.aliyun.com/zh/model-studio/qwen-api-via-openai-chat-completions) 的扩展字段发送在请求 JSON 顶层。SDK 的 `extra_body` 是 SDK 包装方式，不是在 HTTP body 中嵌套同名字段。
- [DeepSeek V4 官方发布说明](https://api-docs.deepseek.com/news/news260424/) 和 [思考模式说明](https://api-docs.deepseek.com/guides/thinking_mode/) 支持 `thinking.type` 与 `reasoning_effort`。思考模式下 temperature 不生效，本客户端不发送它；使用 top_p 时采用官方有效范围。JSON 输出的真实合同合法性必须经实测和 Harness 验证。
- 项目采用 DecisionEnvelope JSON，工具 schema 位于 Context，由 Harness 执行，每轮一个动作。它不是原生 API tools 多轮协议。DeepSeek 官方说明：没有传 tools 时不必回传 reasoning_content；未来若新增原生 tools adapter，必须另实现官方要求的完整 reasoning_content 回传，不得直接复用当前 JSON adapter。

## 互补策略与公平对照

初始研究假设：Qwen 非思考模式提供较直接的工具决策，DeepSeek high 思考模式提供更充分的竞争假设与反证调查。**这是待验证的配置假设，不是已证明哪一个模型更擅长 APT。** 两教师均覆盖全部八类能力，同一公开 TaskFamily 配对执行、独立 reset、相同 prompt/tools/预算；不按 GT 给教师分配攻击任务，也不在 attempt 中换教师。

先记录每个教师的合同合法率、有效决策率、重复调用、恢复、跨窗案件、告警质量、token 与耗时。仅用训练侧证据检验互补性。配额和最终选择仍由统一程序筛选，不用自然语言风格或教师自评替代证据。

配置拟定 50:50 完整 attempt 混合；对照分别使用 Qwen-only、DeepSeek-only、混合。思考模式对照独立登记，不能在测试结果出来后修改。所有 variant 保持训练数据来源、预算和 evaluator 一致；样本数、task family 与 teacher 分布单独报告。若修改配比或生成参数，生成新 protocol hash 并重新验证相关语料。

## 接口规范

`APIClient` 保留通用 model/wire_model/reported_model/snapshot 字段。`generation_options` 仅接受明确列出的思考与采样字段，禁止覆盖 messages/model/鉴权/响应合同。endpoint 与生成配置进入 policy hash；记录响应 model、request hash、finish_reason 和 usage。输出截断即判非法，不把恰好能解析的截断 JSON 当成完整决策。DeepSeek cache-hit usage 与标准 cached_tokens 统一归一化，不重复计算 input token。

固定版本模式要求实际 snapshot；已获用户确认的滚动模式要求 version_kind=rolling_api、显式 wire_model/reported_model 和 snapshot=null，每次请求记录 observed_at_utc、响应模型、指纹（若提供）及请求/响应哈希。官方 /models 列表仅证明可见模型 ID，不证明固定权重版本，也不证明能够成功生成。若官方只提供滚动别名，需明确记录版本不可完全固定的复现限制，不能伪造 dated snapshot。

后续批量调度读取统一配置；detector、teacher、SFT、RL、ablation 的入口继续与环境/工具服务隔离。调参仅生成新配置和新 artifact 身份，不在运行模块里写数据集或实验专用分支。

2026-09-23 复核：[DeepSeek 当前 Chat API](https://api-docs.deepseek.com/api/create-chat-completion/) 与 [V4-Pro 正式版说明](https://api-docs.deepseek.com/zh-cn/news/news260813/)；[百炼思考模式](https://help.aliyun.com/zh/model-studio/deep-thinking)。不使用旧 V3.2 family 发起新生成，历史语料身份不改写。

## 配对生成、恢复与版本清单

`apt-trajectories batch --protocol configs/teachers/official-mixture.yaml --episodes <公开任务列表.json> --output <数据盘批次目录>` 只输出确定性计划，不调用模型。每项任务包含 `task`、`environment: {worker_socket, worker_uid}`，可选 `context_budget`、`source_checkpoint` 和 `constructor`。任务族从公开初始状态计算；seed、run_id、预算变化不能增加独立 family 数量。同一工具 socket 只能承载同一 partition/resource/budget 组。

计划的 `worker_tasks` 按 socket 提供完整允许任务列表；部署者把对应列表写入各工具进程配置的 `allowed_tasks`，其首项设为 `task`，再通过五角色启动器启动服务。教师角色运行相同命令并增加 `--execute`。数据库连接和冻结分数留在工具进程；API 密钥由启动器读取受保护的 `credentials_file` 注入，不写入任务或计划。

每个任务由两家教师各独立执行一次，具有不同 run_id 和目录。`--max-attempts N` 限制本次执行数量；达到上限时剩余任务保持 pending。中断后使用相同输入加 `--resume`，验证计划、配置、策略和完成产物；没有持久 checkpoint 的首轮中断保留现场并报错，不擅自编造恢复状态。批次使用文件锁，避免两个进程同时覆盖同一任务。

`batch-progress.json` 记录 pending/failed/completed；完成只表示一次完整 attempt。`candidates.json` 列出的轨迹还须通过独立 evaluator、质量/去重/配额和明确记录审阅者类型的轨迹审查。失败或配额不足不会标成 accepted corpus。筛选时再次验证实际执行的 teacher/family/protocol 身份和版本记录，不能手改 candidate 元数据来改变分布。

每条 candidate 保存 `version_inventory`：实际响应时间区间、所有 model/fingerprint/官方版本依据组合、各组合调用数、缺失留痕数量和 token 用量。最终 corpus manifest 保留逐轨迹 `teacher_version_records`；同一个别名返回不同指纹会分别列出。历史合成预检回执不会被作为正式轨迹的版本范围。

## 轨迹审查与语料发布

`select` 默认按固定 seed=11 抽查最多 32 条，可通过 `--review-count`、`--review-seed` 显式冻结其他抽查规模；样本必须覆盖所有实际出现的 primary_type/teacher 组合。先生成 `review-packet.json` 和 `review-receipt.template.json`，模板没有批准状态。审阅者填写身份、带时区时间及逐条 verdict；如需修改 action，必须按 §10.1 从检查点真实重执行，重新评估与筛选，不修改 observation。

使用 `--review-receipt <填写后的回执>` 重新筛选；只有程序配额与已选择的审查协议同时通过才设置 `complete=true`。回执绑定整个被选语料的 span hashes 与质量规则，输入变化不能复用旧批准。Stage E/G 和 SFT 入口执行相同校验；`pending`、`reject` 或 `reexecute` 均不能发布为训练语料。这里的人工抽查是设计方案要求的实际审阅，不由脚本代填。

2026-09-23 用户补充授权：本轮可由助手代为筛查全部候选入选轨迹。使用 `select --reviewer-type assistant` 时覆盖全部被选轨迹，`--review-count` 不会缩减助手审查范围。回执须包含实际 reviewer、reviewer_model、逐条审查说明及带时区时间；模板不会自动批准。语料使用 `trajectory_review` 字段保存 packet/receipt，明确 `reviewer_type=assistant`、`human_reviewed=false`。之后若进行人工审查，单独生成 human 协议回执，不改写已有助手审查记录。审查类型进入质量协议哈希；修改动作仍需从合法快照重执行，不得填写虚构 observation。
