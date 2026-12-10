# 轨迹、SFT 与 RL

2026-12-10 更新：当前源码已删除告警级模型复核及对应的义务豁免。下文早期实施记录中的告警复核与配置对应历史版本。新实验和训练通过 `reviewer_agent` 配置良性结案及切窗交接复核。

更新日期：2026-12-02。本文件描述当前实现，不宣称已完成真实数据训练或取得实验效果。SFT/RL 使用 ms-swift 4.6.1；项目不再维护独立优化器、训练循环或权重哈希恢复协议。

## 2026-12-06：窗口工作区与告警复核

默认 window 内追加工具消息与状态增量；跨窗交接后不默认重放旧窗全文。训练继续消费当时真实请求，包含 handoff、完整入口状态和 snapshot/delta 反馈，不在训练时从后台重新拼接卡片。

首次告警/新增节点及理由或来源变化的 alert_review 请求与响应保存在父决策的独立事件中。Swift 使用是否携带调查工具区分调查生成与辅助生成：复核和摘要不追加主调查 RolloutOutput，不计入 DEC 决策数量；当前主动作及被拒绝后的反馈仍进入统一轨迹。资源报告单列 models.alert_review，审核失败不自动执行提案。未执行真实优化器或 GPU 训练，不能把合成检查等同于 SFT/RL 验证。

## 2026-12-06：连续消息历史

调查输入现为初始 user 与连续 assistant/tool 消息；训练直接使用当时实际请求，不用最终记忆回填。`models.templates.training_messages` 将历史 assistant 标为 `loss=false`，当前目标为 `loss=true`；Swift 的 preserve_thinking 开启，由统一适配层按真实 user 边界处理思考，避免工具续接时二次清理。RL 推理复用同一转换，当前目标仍采用框架原始采样 token。

3.0 轨迹通过共享 message_refs 保存消息，`read_call_document` / `read_events` 在既有数据集构造前恢复完整 messages 与 tools。未执行真实 SFT/RL 训练；适配与 mask 的本地合成检查不能替代实际训练验证。详细来源及变更见[实施记录](context-memory-plan.md)。

## filter-agent接入约束

[tool_route方案](tool-route-plan.md)要求轨迹保留主Agent当时真实工具schema、information_need和已展示原文；不能用最终记忆或事后筛选回填输入。filter-agent独立请求记录在同一实验的traces/filter-agent，不拼成主Agent的assistant生成目标。RL、从中间状态重跑和恢复必须携带同一候选来源、选择进度、交付范围及冻结配置，不能只在普通run入口接入。filter-agent不独立训练，额外模型用量计入实验开销。

## 统一配置与命名

以下命令从 `src/` 执行；检测器、API/本地调查、SFT 和 RL 均使用外层 `.venv`，数据、语料和 outputs 也在外层。更新 src 不重建环境，路径由 configs/paths.yaml 统一解析。

基础依赖及其版本在 `requirements.txt` 唯一维护；`requirements-learning.txt` 引用它，再追加 ms-swift 4.6.1、vLLM 0.19.1、FLA、FlashAttention 和 causal-conv1d。统一使用 Python 3.11、Torch 2.10.0/CUDA 12.8、对应 PyG 扩展和 NumPy 2.2.6。Gensim 改为支持 NumPy 2 的 4.4.0；旧检测器产物仍须经过实际加载和窗口推理验证，不能由包安装成功推断实验等价。

2026-12-02 只读取项目 `.venv` 的安装元数据，已存在 ms-swift 4.6.1、vLLM 0.19.1、Torch 2.10.0+cu128 与 Transformers 5.20.2。本轮未修改服务器环境，也未据安装元数据宣称 CUDA 生成或训练通过；下段保留迁移前的历史记录，当前实验不需要重新执行安装流程。

2026-11-30 对学校服务器的只读检查：容器 Ubuntu 20.04.5、glibc 2.31、Python 3.11.18，A800 80GB，宿主驱动 550.90.12，系统 nvcc 12.1；现有 `.venv` 为 Torch 2.8.0+cu126、NumPy 1.26.4，尚未安装 ms-swift/vLLM。glibc 满足 vLLM 0.19.1 默认 manylinux_2_31 wheel；不要选择需要更高 glibc 的 CUDA 13 变体。CUDA 12.x 小版本兼容的最低驱动要求与本机相符，但 PTX/JIT 和新驱动功能存在限制，不等于完整 RL 已验证。系统 nvcc 12.1 也不能作为本方案 CUDA 12.8 扩展构建环境。迁移只从预先上传的本地归档在项目目录解包所需 CUDA 编译组件，不改系统 CUDA、驱动或全局库。

学校服务器可访问国内镜像，GitHub 等境外站点不可依赖：普通依赖从实测国内镜像安装，仅 nostril 固定提交包和国内镜像缺失的专用 CUDA wheel 在本地准备后上传；CUDA 扩展使用已有项目工具链在服务器编译。保留原 `.venv` 备份和已匹配的依赖，不制作全量离线镜像。原生扩展的公开版本号虽没变化，其二进制必须从 pt28 切换到 pt210；仅执行一次普通 pip install 不足以保证替换。详细上传、备份、安装、CUDA 与模型预检及双 tmux 命令见 [development.md](development.md#统一环境迁移与双实验)。

训练和调查脚本默认使用同一个 `../.venv/bin/python`，`PYTHON` 可显式指定解释器。学习只引用已生成的窗口缓存；缓存不能覆盖所选片段时，应先补齐源运行。缓存读取不会在学习进程中补算原生检测器。

验证分三层：pip 依赖解析与 import、CUDA/扩展实际计算、真实模型和窗口执行。前两层通过也不等于 SFT/RL 训练或完整实验通过。若出现 PTX 版本或 driver mismatch 错误，保留备份并停止运行，交由管理员处理驱动；不得修改共享服务器的驱动来绕过失败。

依据：[vLLM 固定 Torch 依赖](https://github.com/vllm-project/vllm/blob/v0.19.1/requirements/cuda.txt)、[vLLM 0.19.1 发布文件](https://github.com/vllm-project/vllm/releases/expanded_assets/v0.19.1)、[PyTorch 安装版本](https://pytorch.org/get-started/previous-versions/)、[CUDA 小版本兼容边界](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)。

thinking 的唯一默认值在 `configs/agent.yaml` → `defaults.context.tokenizer.chat_template_kwargs.enable_thinking: true`。训练、API/本地推理、轨迹采集和 RL rollout 都从这里派生。供应商选项由适配器映射；输出预算包含思考。Qwen3.8-27B 的 `reasoning_effort` 和 `preserve_thinking` 只在 `configs/models.yaml` 的模型 `context.tokenizer.chat_template_kwargs` 维护，`policy.reasoning_effort_levels` 声明可选档位，不改变统一的思考开关默认值。学生权重路径只在 `configs/paths.yaml` → `models.student` 维护，其他配置使用 `@models.student`。

模型注册表独立位于 `configs/models.yaml`，generate、batch 与 Agent prepare 共用 `--models-config`。模型容量、tokenizer 和接入参数在注册表维护；主Agent 256K、filter-agent 64K 默认预算仍由 Agent 配置维护。`models/` 集中处理固定聊天消息、供应商参数映射、官方模板调用与训练响应转换，SFT 导出和 ms-swift rollout 共用 `training_messages`，不在各自流程拼接第二套思考格式。

| 名称 | 含义与范围 |
| --- | --- |
| run_id | 一次实际运行/采样；相同任务的不同模型、重采样拥有不同运行目录 |
| episode_id | 一份具体调查片段，包含来源检查点与窗口范围；组内候选共享任务，也是同题轨迹配额单位 |
| task_family_id | 同一源调查运行及其派生片段和模型分支；用于训练/验证整体隔离 |
| window_index / start_window | 从 1 开始的实际回放窗口位置，包含空闲窗口 |
| window_count | 从起始窗口起处理的窗口数；不表示动作数或模型调用数 |
| call_index | 当前窗口内从 1 开始的模型调用编号，包含调查与历史压缩 |
| step_index | 本次调查片段内从 1 开始的决策尝试编号，格式拒绝与调用失败也计入；压缩和网络重试不占新编号 |
| attempt_id / sequence_id | 记录器本次启动的标识与轨迹事件顺序号；attempt_id 不表示 API 网络重试次数 |
| span_id / parent_span_id | 调用 JSON 路径及事件片段定位；用于事件关联，不是内容哈希 |
| policy_ref | 模型/适配器路径或 API 配置；训练采样关联原生 checkpoint 目录 |

工具反馈的 `call_id` 是工具调用标识，模型调用通过 `call_index` 和文件路径定位。内容语义去重所需的摘要与独立实验资源身份不充当正文查找地址。历史实验使用对应归档源码，不提供旧字段兼容转发。

## 长程 APT 的采集与训练边界

截图中的工程建议按本项目实际机制采用，不能照搬其示例比例或把不同方法混为已实现功能：

| 思路 | 当前实现与边界 |
| --- | --- |
| 一条长调查定位难段后重复采集 | 先完成源运行，再用第 n 窗开始前的检查点及 window_count 分支；教师或其他选定模型在新实验目录重新执行，恢复案件、记忆、待办、历史摘要及可见数据边界。不是把不同运行的文本任意拼接，也不支持跳到未保存的任意决策时刻。 |
| SFT 与 RL 的角色分开 | SFT 采集使用命令选择的模型，筛选后监督其真实有效决策；RL 使用当前学生策略，从相同片段起点生成多个候选。旧候选可以派生 SFT，不能替代当前策略的 GRPO 同策略采样。 |
| 不用一条 24h 文本塞进上下文 | 采集单位为连续窗口片段，监督单位为当步状态视图与真实 assistant 调用；每步输入已包含当时可见的历史、案件、任务、检索和工具反馈。此前上下文是条件，不要求模型重新生成 observation 或旧工具结果。 |
| 按质量和能力覆盖筛选 | selection.yaml 的调查类型配额、有效步门槛、去重、每 episode 上限和人工／完整替代审阅实际参与 select_corpus；重复采集一个难段不会自然变成多个独立 episode。没有套用截图中的阶段、长短轨迹百分比或固定成功率区间。 |
| 失败后修复 | 失败调用保留在真实轨迹和后续状态中；SFT 不把失败动作直接当正确目标，成功修复可以进入有效目标。终局成功也仍要经过有效步筛选与审阅。 |
| Pivot 难度筛选 | 当前没有自动用学生 K 次试跑识别 Pivot、按成功率触发教师重跑或自动调整难段配额的入口。现有窗口分支可以人工构造难段任务，不能声称已实现截图中的 PivotRL 或 Rollback Curriculum。 |

训练／验证以 task_family_id 整体隔离，来自同一源调查的重叠窗口和教师／学生分支不能因切片而跨集合。当前没有启用一个“先生成多步追加消息再截断”的训练分支；若要改变任务采样或权重，应另行明确实验方案，不能借工具协议迁移悄悄改算法。

## 优先使用窗口片段

一个数据集的完整调查可能很长，采集和训练不要求每次从头跑完。第 n 窗检查点表示该窗开始调查前的状态，n=10、x=3 调查第 10、11、12 窗。源运行的检查点、配置与 detector 缓存通过路径引用，不复制整份历史。

```bash
bash scripts/run_agent.sh prepare \
  --datasets_name theia_e3 --prepare_path 26112802 --exp_name glm_win10 \
  --model glm-5.3 \
  --source-run ../outputs/theia_e3/agent/source_run --from-window 10 --window-count 3
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 --exp_name glm_win10
```

相同运行中断后用 `--resume` 从最近提交的窗口状态重启未完成窗口；换模型或换范围使用新的运行。不能跳到尚未保存起始状态的任意窗口。`--reuse-detectors-from` 仅复用线索缓存，不继承调查记忆。

批量采集和 RL 共用同一任务清单：

```bash
python -m apt_detection_agent.learning.trajectories checkpoint \
  --run ../outputs/theia_e3/agent/source_run --window 10 --output /tmp/win10.json
# /tmp/checkpoints.json 是所选检查点路径的 JSON 数组。
python -m apt_detection_agent.learning.trajectories construct \
  --checkpoints /tmp/checkpoints.json --window-count 3 --output /tmp/episodes.json
python -m apt_detection_agent.learning.trajectories batch \
  --episodes /tmp/episodes.json --model glm-5.3 \
  --datasets_name theia_e3 --exp_name collection --execute
```

`configs/learning/rl.yaml` 的 `episode_manifest` 可直接指向同一份 episodes.json。每项的 `start_window`、`window_count` 和 `source_checkpoint` 进入 rollout；框架对同一项采样多个候选，再进行组内训练。相邻、重叠窗口和同源状态的模型分支共享源运行路径表示的 task_family_id；训练/验证必须按这个字段整体划分。原生随机切分关闭；没有提供验证集时不生成隐式验证集。筛选阶段的独立片段数与每片段轨迹上限按 episode_id 计数，不把整条长调查误当成一道训练题。

## 三类基础产物

新 Agent trace 和检查点格式为 `schema_version: "2.0"`。版本化的是具体产物合同，不要求每个内部记录重复声明版本。

| 位置（相对单次运行目录） | 内容 |
| --- | --- |
| results/agent/config.yaml；traces/agent/run.json | 实际配置、模型和 tokenizer 元数据；静态信息保存一次 |
| traces/agent/calls/win-000010/call-000001.json | 当次真实 messages、原始响应和 thinking、工具反馈、状态、用量与耗时 |
| traces/agent/calls/win-000010/window.json | 窗口生命周期事件与可读 UTC 边界 |
| runtime/agent/checkpoint.json | 最近提交的恢复位置 |
| runtime/agent/checkpoints/win-000010.json | 第 10 窗开始调查前的环境、记忆和采样状态 |
| runtime/environment/windows/ | 不可变 detector 窗口、索引及最近续算状态 |

原始 messages 与独立 tools 共同构成实际输入，每次完整保存，不把完整 body、决策 schema 和执行校验工作集另存一份。供应商原始响应与解析对象均保留：API 的 reasoning_content 是思考正文，content 是正式正文，工具调用保存在独立 tool_calls 字段，不再生成独立动作摘要。本地和 rollout 响应保留原始文本与实际输出 token；解析后的决策不冒充原始响应。

工具结果在 tool_result 保存一次，读取事件时复用其关联 outcome；produced_records 保存原始卡片，与含实体展示和分页信息的工具视图职责不同，不为去重增加热路径重读。没有记忆操作时不产生 memory_transaction；轨迹读取从 outcome 的已解析执行决策识别有效纯读取动作。固定工具限额从运行配置读取，不再随空事务复制。失败状态与调用完成区分，模型无关词串也按原文保留供筛选。

网络失败尝试由策略客户端在同一逻辑调用内记录。调查调用最终成功时随 model_response.provider_metadata.request_attempts 保存；重试耗尽时随 model_response_error.raw_response.request_attempts 保存。摘要调用对应保存在 compaction.provider_metadata 或 compaction.raw_response 中。API 网络重试不创建新的训练决策；缺少供应商用量时不能估填 token。finish_reason=stop 只表示该次生成正常结束，是否能用于训练还取决于动作校验、执行反馈和筛选规则。

调用和窗口顶层的时间使用 UTC 字符串；执行状态继续使用精确整数纳秒。统一格式化不经过浮点秒。短标量列表和字典在整行不超过 240 字符时折叠；长 ID/UUID/引用数组逐项显示。JSONL 用于训练样本交换，一行一样本与阅读 JSON 的排版互不冲突。

分页令牌采用运行内短查询编号和偏移（如 `Q000001:10`、`M000001:10`），参数、冻结边界和事件游标保存在运行状态中，检查点恢复时复用。令牌只能配合同一运行状态使用，不是独立可移植的查询描述。

`agent-jobs inspect CALL.json` 查看单次调用，添加 `--view messages` 按角色展开实际输入，并在阅读时派生 JSON 正文缩进，避免保存重复 body；`python -m apt_detection_agent export-trace RUN` 可按需导出完整事件阅读文件。原始轨迹、检查点和缓存是基础产物，SFT 样本与阅读导出是派生产物。复用时保留路径指向的源资源；跨机器发布时需同时提供资源和路径映射，不声称滚动 API 可逐 token 再现。

## 两张 A800 80GB 的默认起点

这些是依据官方示例和本项目长上下文选择的起始配置，尚未取得该机器上 9B 模型的吞吐或最大 batch 实测结果。

| 设置 | SFT | RL |
| --- | --- | --- |
| 卡分配 | 0、1 两进程 DDP | 6 训练，1 rollout |
| LoRA | all-linear，rank 16、alpha 32 | 继承选定 SFT adapter，rollout rank 上限对应其训练配置 |
| 学习率 / epoch | 1e-4 / 1 | 1e-6 / 1 |
| 每卡微批 / 累积 | 1 / 8，默认全局 batch 16 | 1 / 4，默认每组 4 个候选 |
| warmup / scheduler | 0.05 / cosine | 0.05 / cosine |
| GPU 内存与计算 | BF16、FlashAttention、非 reentrant checkpoint、fused AdamW、Liger | BF16、FlashAttention、非 reentrant checkpoint、fused AdamW、逐微批反向 |
| 数据并行 | 8 个预处理进程、4 个加载 worker、长度分组 | 8 个预处理进程、4 个加载 worker |
| rollout | — | 异步引擎、prefix cache、显存比例 0.85、最多 8 条序列、RPC timeout 7200 秒 |

`all-linear` 覆盖 Qwen3.5 GatedDeltaNet 的 in_proj_qkv/z/a/b 等投影；冻结视觉塔和对齐层使用框架默认值。新实验主模型默认256K容量上限，微批仍从1起步；完整256K训练显存尚未验证，不把容量声明当作可运行证明。先保留微批1，避免在未测显存时承诺更大 batch。packing/padding_free 保持关闭；它们依赖 Qwen 混合注意力内核，不能直接照搬纯 Transformer 配置。CPU 和主存充足可支持所选数据加载并行度；GPU batch 的上调须以后续峰值显存和有效 token/s 实测为依据。

## SFT：按决策步监督真实输出

`learning/dataset.py` 沿用已有轨迹质量、去重、配额和审阅流程，导出 `samples.jsonl`。每条包含当步实际 messages 与最终一条 assistant，保留真实 thinking 与决策正文。`models.templates.training_messages` 将 GLM 的 reasoning_content 与 content 组合为 `<think>思考正文</think>` 加正式回答，再交学生 Qwen 模板编码，不复用教师 token ID。来源通过调用文件路径、episode/run/window/call/step 字段定位，统一使用 run_id，不再重复保存同值的 trajectory_id，也不在每条样本累积复制全部历史事件地址。审阅样本数的默认值来自 `configs/learning/selection.yaml` 的 review_count。

框架负责完整序列编码与 loss：`last_round+ignore_think_prefix` 屏蔽输入与模板提供的 opening thinking 前缀，本步模型生成的 reasoning、闭合标记和决策参与训练。固定 thinking 下，模型主动立即结束思考的闭合决策仍属于输出，因此关闭框架对整个空 thinking 块的自动屏蔽。SFT 使用常用的逐步 token 监督，取消旧片段逆步数权重，不设置 assistant.loss_scale，避免绕过原生 opening-think mask。框架负责正常采样，不再运行旧自研分层重采样循环。历史压缩响应不作为调查动作目标，实际输入中的摘要仍保留。

```bash
# dataset 与 corpus_manifest 在 configs/learning/sft.yaml 指定。
bash scripts/train_sft.sh --datasets_name theia_e3 --exp_name sft_v1 --train-gpus 6 --mode prepare
bash scripts/train_sft.sh --datasets_name theia_e3 --exp_name sft_v1 --train-gpus 6
# 恢复使用原生目录，框架恢复模型、优化器、调度器及训练状态。
bash scripts/train_sft.sh --datasets_name theia_e3 --exp_name sft_v1 --train-gpus 6 \
  --resume-from ../outputs/theia_e3/sft_v1/artifacts/sft/checkpoints/checkpoint-100
```

`--mode prepare` 只生成实际原生参数和训练输入，便于检查；默认模式正式调用 ms-swift 官方 CLI。训练结果和 checkpoint 为框架原生格式，实际最终路径见框架 output_dir 下的 logging.jsonl，不另维护自研 final 检查点。

## RL：同一 Agent、同一片段、框架原生优化

`learning/swift_plugin.py` 注册窗口调查 scheduler、终局奖励和 GRPO trainer 扩展。scheduler 使用现有 Agent/环境，生成请求交给 ms-swift 原生 rollout 引擎；每步实际输入独立返回，采样 token 与框架生成前缀的 mask 使用官方接口。压缩请求可改变后续输入，但不进入动作概率或调查步骤优势。模型输出使用原生 tool_calls；适配层还原内部 action 后交现有校验与执行，不再接收正文 JSON 决策包。

默认 `algorithm: dec_grpo` 保留现有信用公式：按独立候选等权计算组内终局奖励均值和总体标准差，再加入 `lambda_dec × 本步归一化证据信用`。同一片段拆成多条训练记录，不因较长候选拥有更多步骤而改变组奖励统计。`algorithm: grpo` 调用框架原生优势估计。DEC 的策略损失按整个采样组的调查步骤等权归一化，避免动态拆样本后最后一个较小微批被过度加权；原生 GRPO 选项保留框架自身归一化。梯度按微批立即反向、在原定更新点累积提交，不在调查中途更新策略。调用官方 Transformers Trainer.training_step，保留框架的混合精度、裁剪、优化器和恢复；Qwen 的微批 collator 复用已编码输入。RL 用原生 disable_dropout 关闭继承 adapter 的随机失活，使 rollout 和优化比较同一确定性网络。未完成片段使用显式配置的 failure_reward，并保留失败原始产物。

奖励只评价片段中首次出现的节点：复用已保存窗口的 `new_node_ids`，投影标签、预测和势能快照。源运行继承节点、其他历史节点和未来节点都不参与该片段计分。标签只由训练奖励端读取，不进入模型消息、工具和记忆；Agent-Test 不可作为训练任务。最终独立评估仍使用其自身评价协议。

先在独立终端启动 rollout，再启动训练；两者读取同一 RL 配置。训练必须显式传 --train-gpus，rollout 必须显式传 --rollout-gpus；两者互不回退，不从 YAML 或其他角色补设备。多卡用空格分隔，例如 --train-gpus 4 6。设备限制在导入 CUDA 依赖之前生效，原生框架子进程启动前即收到对应设备列表。

```bash
bash scripts/train_rl.sh --rollout-gpus 5 \
  --datasets_name theia_e3 --exp_name rl_v1 --mode rollout
bash scripts/train_rl.sh --train-gpus 6 \
  --datasets_name theia_e3 --exp_name rl_v1
```

正式实验网格的策略变体包括 base、sft、dec_grpo、grpo；冻结输入以 policy_sft_checkpoint / policy_rl_checkpoint 指向实际原生目录，不再要求自研 final 目录。

原生参数分别在 `results/rl/swift.yaml` 与 `results/rl/rollout.yaml`，来源清单在 `results/rl/training.json`。`runtime/rl/episodes/` 保存实际任务配置，`runtime/rl/rollouts/<run_id>/` 保存独立采样及奖励。原生 YAML 的 ENV 由本次角色命令行参数派生并覆盖环境中残留的设备列表，不提供隐式默认卡。多个训练作业并行时分别设置 MASTER_PORT。训练恢复后框架使用当前 checkpoint 重新采样，不把未提交采样当成新的同策略数据。

每次采样的 policy_ref 记录训练配置路径与 optimizer_step，和 run_id 分开。训练配置指向基础模型、SFT adapter 及恢复来源；中间更新步不等同于已保存 checkpoint。需要独立重放某个策略时须保存其原生 checkpoint，不能用采样 UUID 或一个并不存在的检查点路径代替策略版本。

## 离线复用与发布

| 目的 | 复用方式 |
| --- | --- |
| 人工复盘 | 直接读取调用 JSON；需要单文件时使用 export-trace 派生阅读文件 |
| 换 SFT 参数重训 | 复用 samples.jsonl 与语料清单，在新实验目录生成原生配置 |
| 重算片段奖励或信用 | 复用 trace、窗口缓存和独立标签；调用 learning.reward.score_run 与 trace_credit |
| 切换 DEC-GRPO/GRPO | 使用同一 episode_manifest 和 SFT checkpoint，新策略通过原生引擎重新采样 |
| 延续训练 | 指向原生 checkpoint，恢复优化器和训练步数 |
| 对外复现 | 发布源码版本、实际配置、依赖环境导出、模型/适配器来源、任务清单，以及可合法共享的数据和缓存路径映射 |

旧 rollout 可以派生 SFT 样本或重算奖励；改变策略后，不能直接把它当成当前策略的 GRPO 同策略采样。发布前可用学习环境的 `python -m pip freeze` 导出实际安装版本；基础依赖文件的固定版本不代表已锁定全部传递依赖。路径映射须覆盖任务配置、检查点引用、detector 缓存和原始调用定位；保留这些来源才能跨机复用。

## 接入依据与验证边界

已核对 ms-swift 4.6.1 的官方源码：RolloutScheduler.get_response_token_data、RolloutOutput、逐步动态样本分支、GRPOTrainer._compute_advantages 与 TrainerFactory。该版本允许每次任务返回多条独立训练记录；上游已提示将来可能移除此分支，因此升级必须同时迁移本适配，不能无条件升级。

本地已用真实 Qwen tokenizer 和 ms-swift 4.6.1 完成合成回归，包括精确 token/mask 对齐、框架读取、片段恢复、任务族与配额、短令牌和 scheduler→Agent→奖励链路。另以随机初始化的微型 Qwen3.5（包含线性注意力与完整注意力层）执行原生 SFT 优化及 checkpoint 恢复，覆盖单进程和双 CPU/Gloo 进程；RL 执行真实模型采样、参考策略 KL、优化及 checkpoint 恢复，奖励与不同轨迹长度由测试信号提供。DEC-GRPO 和原生 GRPO 均完成双进程整组目标与逐微批累积的梯度对照，各 30 个 LoRA 参数张量的最大绝对差为 1.862645149230957e-09。上述历史验证曾覆盖当时的独立Transformers推理后端；该实现现已删除，不能作为当前vLLM生成链路的运行证明。

上述执行环境是本地 CPU/Torch 2.11，不是目标 Linux/Torch 2.10/A800 环境；随机微型模型与固定奖励不能证明调查效果。尚未执行 Qwen3.5-9B 的双卡 GPU 训练、CUDA 扩展构建或真实 vLLM 分布式 rollout。服务器仅做只读核对，未安装依赖或修改环境。学习环境的基础依赖完成过 Linux/Python 3.12 解析；这不替代 CUDA 内核与目标驱动的实测。

笔记强调的训练 token、生成边界和 loss mask 对齐适用于本项目，但它的 Qwen 原生并行 tool response 示例不是当前 Agent 合同。历史 thinking 保留与否的效果尚无本项目实验结论。接入检查在离线准备阶段进行，不新增逐节点、逐事件或逐训练迭代的校验路径。

- [ms-swift 4.6.1 源码](https://github.com/modelscope/ms-swift/tree/v4.6.1)
- [多轮 scheduler、独立步记录与精确 token](https://swift.readthedocs.io/en/v4.6/Instruction/GRPO/DeveloperGuide/multi_turn.html)
- [数据格式与 assistant loss_scale](https://swift.readthedocs.io/en/v4.6/Customization/Custom-dataset.html)
- [thinking 与 loss 参数](https://swift.readthedocs.io/en/v4.6/Instruction/Command-line-parameters.html)
- [已合并的 ignore_think_prefix PR](https://github.com/modelscope/ms-swift/pull/9875)

- [Qwen 官方环境建议](https://swift.readthedocs.io/en/v4.6/BestPractices/Qwen3_8-Best-Practice.html)
- [vLLM 0.19.1 依赖声明](https://pypi.org/pypi/vllm/0.19.1/json)

## 原生工具调用与训练对齐

逐步样本同时保存messages与该步实际tools。SFT目标来自真实assistant工具调用，工具schema交给框架原生模板；程序补齐的时间、分页参数和内部路由字段不加入目标。旧正文JSON决策不作为新调查协议的回退或默认转换来源，历史产物保持独立。

RL通过RolloutInferRequest.tools传入相同工具定义，业务解析复用官方vLLM解析器；原始采样token、logprob和框架loss mask不因业务解析而改写。用于训练的响应采用框架支持的token-backed消息，避免重渲染工具调用造成采样与训练不一致。摘要调用仍采用summary JSON且不进入调查训练目标。

输入计数必须包含工具模板。验收覆盖状态视图、请求、模板、实际生成、内部action、工具执行和训练样本；模板/token/mask对齐在离线验证阶段完成，不新增逐事件或逐节点运行检查。

固定版本兼容：ms-swift 4.6.1的Qwen XML参数解析保留字符串，因此RL业务解析统一调用与HTTP服务相同的vLLM官方工具解析器。工具声明仅做逻辑等价的schema展开：保留oneOf，暴露分支properties；字段oneOf补充其已蕴含的anyOf，供解析器恢复对象、数组及字符串联合类型。内部原始schema仍为校验依据。该转换不改变工具名称、字段、必填规则或允许值。每步tools和chat_template_kwargs经现有训练器扩展实际写入框架样本，随后由原生编码消费，不只停留在rollout_infos。

vLLM 0.19.1选用官方qwen3_coder解析器处理Qwen3.5的相同XML调用格式：该版本qwen3_xml无法根据联合字段schema恢复time对象，而qwen3_coder支持anyOf对象参数。解析器名称只在models.yaml本地模型配置维护，HTTP服务与RL装配共同读取。此选择及schema等价转换需用真实工具合同、对象/数组参数和官方模板验证。

SFT消息转换将供应商实际reasoning_content放入框架识别的思考正文后再保留原生tool_calls，避免OpenAI调用归一化丢失独立思考字段；不生成额外动作摘要。RL使用原始token-backed响应，不经过这次正文重建。

RL的官方思考解析在项目适配层执行，不给Rollout传入框架明确禁止的vllm_reasoning_parser选项。开启thinking时先分离思考再解析工具，思考中的工具示例不能执行；关闭thinking时沿用纯调用正文。原始响应和采样token保持原样，解析结果仅用于业务决策。

本轮另用真实 Swift 4.6.1 编码器及 Qwen tokenizer 核对全部 11 个工具，共 33 组空、非空及带首尾换行的思考样本：工具模板正文与官方模板一致，输入和 opening `<think>` 不监督，closing `</think>` 与工具调用监督；SFT 与使用原始 token 的 RL 编码及 mask 一致。这是本地编码验证，不是 GPU 训练效果。

空思考有一个 token 细节：把完整渲染文本重新分词，可能把生成边界两侧的两个换行合成一个 token；实际推理是先编码 prompt，再采样续写。因此训练需要对齐真实 generation prefix 与续写边界，而不能为了让重分词结果相同，把模板前缀也纳入 loss。RL 始终保留实际采样 ID 和框架前缀 mask；本地模板核对分别验证正文、prompt token、续写 token 和 mask。

RL 轨迹派生 SFT 时，response_prefix_ids 与原始 sampled token 一起组成 Swift 原生 token-backed content；loss_scale 明确把注入前缀置 0、真实 sampled token 置 1。不能只导出纯 token 列表后指望字符串规则识别 `<think>`；在线 RL 继续使用框架的 response_loss_mask，不改写采样或 logprob。

## 1206 增量协议与复核配置

主调查统一使用 window_tool_history_v2，包含记录级状态补丁、manage_alert 的 upsert_nodes/remove_nodes 以及笔记部分修订。样本仍取当时实际 messages、tools 和原始模型调用；历史 assistant 不计当前目标损失，不用完整合并后的告警替代模型实际生成的增量。完整告警版本继续供评价与奖励消费；七阶段值仅作节点可选语义字段。

轨迹 plan_batch/run_attempt 显式传递 alert_review。训练 CLI 在 --set 前从唯一默认配置派生该字段，RL 将规范化后的训练设置写入每个 episode，覆盖源 episode 的旧复核开关；Swift 的 get_agent 实际消费同一冻结值。关闭与输出比例可以正常传到运行时。辅助复核/摘要仍不新增主动作 RolloutOutput 或 DEC 步数，其耗时、响应与拒绝保存在各自事件中。

这是新源码与新协议的本地修改，需要独立新实验名重新 prepare，不用新版恢复历史混合版本调查；没有执行真实模型、CUDA 或优化器训练。

此前本地 HTTP 调查采用 required；当前本地实现改用原生 XML + auto，见 development.md 的模型适配说明。SFT/RL 本轮暂缓核对，以下为既有训练机制说明。轨迹训练沿用解析后的原生工具消息及统一模板，不把服务端生成的 JSON 包装文本或思考片段拼成训练动作；新增生成 token ID 仅用于复盘。Swift/RL 自身生成仍使用其原有官方解析与业务校验，不因 HTTP 推理采用 required 就声称训练生成也已受相同语法约束。上下文工具声明按所用模型后端派生并参与实际模板计数。

### 调查义务状态

`obligations` 沿用 window_tool_history_v2，按 obligation_id 使用 snapshot/upsert/remove；训练消息与在线调用共享格式化和重建逻辑，无新增模型厂商模板。case_disposition 是独立结构化复核，不带主调查工具调用，不作为主调查 llm/decision_end 监督目标；其后续拒绝反馈和义务状态仍进入真实调查输入。SFT/RL 继续通过同一个 APTDetectionAgent 循环执行处置门控；no_reviewer_agent 关闭独立处置审查，其他消融组件保持独立。
