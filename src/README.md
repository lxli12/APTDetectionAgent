# APTDetectionAgent

面向流式溯源数据的证据驱动APT调查Agent，包含可复用检测器、调查记忆、SFT轨迹采集和DEC-GRPO决策信用训练。

论文链接待公开。源码检查、依赖安装或小样本运行，不等于完整实验复现或检测效果已验证。

## 目录与运行环境

所有可发布源码、配置、脚本、文档与许可证位于`src/`。外层运行根目录保存`.venv`、凭据、缓存、数据与实验产物。日常同步使用当前工作区内容，只覆盖`src/`，不得把删除范围扩大到整个项目。路径在`configs/paths.yaml`唯一维护。

检测器、API／本地Agent、SFT和RL统一使用外层`.venv`。学校服务器可访问国内源，不假设GitHub或Hugging Face可达；普通依赖使用已验证镜像，国内源缺失的固定源码、模型或专用wheel在可联网机器准备后上传。保留已配置的驱动、Torch与项目CUDA工具链，不默认重建完整环境。

具体安装、CUDA扩展编译和服务器同步步骤见[开发与部署说明](docs/development.md)。`requirements-learning.txt`引用基础依赖，版本不重复维护；不得用macOS专用wheel替代Linux/CUDA扩展。许可证与原作者信息见[LICENSE](LICENSE)、[NOTICE](NOTICE)、[第三方声明](THIRD_PARTY_NOTICES.md)及`licenses/`。

## 数据、标签与划分

项目读取PIDSMaker发布的Parquet数据，按实际公开元数据选择训练、验证与测试日期。数据在原位置读取，不需要数据库服务或额外导入。

- [上游数据集](https://huggingface.co/datasets/pidsmaker/datasets)
- [上游数据说明](https://ubc-provenance.github.io/PIDSMaker/guide/datasets/)

在可联网准备机器下载，再上传到`configs/paths.yaml`声明的位置；这些下载不是学校服务器必需联网执行的步骤。使用现有`dataset_public.json`、`labels-manifest.json`及标签CSV，不自行重建标签或把测试标签输入Agent。检测器只用正常训练／校准数据；测试推理结束后，独立评估才读取标签。

## 共享准备、训练与检测测试

脚本从源码目录启动，使用外层环境。以theia_e3为例：

```bash
cd /workspace/APTDetectionAgent/src
bash scripts/data_process.sh --datasets_name theia_e3 --exp_name 26112802
bash scripts/run_detectors.sh \
  --datasets_name theia_e3 --exp_name 26112802 \
  --detector_name nodlink --gpu 5
bash scripts/eval_det_base.sh \
  --datasets_name theia_e3 --exp_name 26112802 \
  --detector_name nodlink --gpu 5
```

`--gpu`表示服务器物理卡号，运行进程内部映射为逻辑卡号。一次入口只装载指定方法；其他方法使用其实际注册名称分别运行。共享数据与图复用；训练与测试推理分开，训练入口不计算测试标签指标。

ProvFusion 使用同一入口的 `--detector_name provfusion`，参数见 `configs/detectors/provfusion.yaml`。它沿用现有 PyTorch/PyG/Gensim 环境，不需安装 DGL 或 Faiss；十五分钟图、完整正常验证校准与作者代码差异见[适配协议](docs/detector-experiment-protocol.md#provfusion-统一协议适配)。注册该方法不会自动改变 Agent 默认四路检测器。

系统 baseline 统一使用 `bash scripts/eval_base_llm.sh --baseline provseek|ocr_apt|provagent --datasets_name ... --prepare_path ... --exp_name ... --llm-model ... --protocol streaming|offline`，默认无标签运行结束后独立评价。ProvSeek 支持 CTI 开/关；OCR-APT 复用已有 detector 并提供完整 LLM 后处理；ProvAgent 根据论文重实现，非作者源码复现。训练、环境、目录和完整命令见[比较协议](docs/comparisons.md)。以后每次新增 detector 或 baseline 均须更新该文档。

流水线可直接执行：

```bash
bash scripts/pre_pipeline.sh \
  --datasets_name optc_051 --exp_name 26112802 --gpu 5
```

已确认完成的检测器训练复用已有部署。独立评估能确认完整结果及执行设备时复用；否则覆盖该方法的不完整评分与报告，从第一个测试窗口重做，不因评分目录已存在而报错。保留模型、配置与真实训练用量，不补造缺失统计。独立检测测试没有逐窗口推理检查点，不能跳过旧评分目录冒称续跑。

检测器协议与评估口径见[检测器实验协议](docs/detector-experiment-protocol.md)。

## Agent准备与执行

共享检测器产物保存在`outputs/<数据集>/<prepare_path>/`；调查独立保存在`outputs/<数据集>/agent/<exp_name>/`。`prepare_path`是必填目录名。

```bash
bash scripts/run_agent.sh prepare \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm_full --model glm-5.3
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm_full --detector-gpu 5
```

可在 prepare 后先运行 `bash scripts/run_agent.sh check-model --datasets_name theia_e3 --prepare_path 26112802 --exp_name glm_full`；本地模型另传 `--llm-gpu N`。预检使用真实工具调用与摘要协议，不执行工具或启动 detector。当前五个独立 tmux 的上传、预检与启动命令见[部署流程](docs/development.md#2026-12-02-五个独立-tmux)。

GLM API密钥通过`ZHIPU_API_KEY`提供，tokenizer读取已上传的官方资源；不在YAML中保存密钥。正常调查默认使用该模型支持的最高强度，GLM-5.3为`max`；摘要使用`low`。本地Qwen3.5默认开启thinking，摘要关闭thinking。上一轮thinking原文不进入下一轮调查context，但保留于响应产物和训练导出。

本地模型示例：

```bash
bash scripts/run_agent.sh prepare \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen_full --model local
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen_full --llm-gpu 4 --detector-gpu 5
```

模型默认路径只在路径配置维护。首次prepare／run可用`--thinking on|off`和真实支持的`--reasoning-effort`设置模型行为；不为只有开关的本地Qwen3.5伪造强度档位。

本地模型统一使用vLLM，默认由项目自动启动单卡服务；`policy.vllm.tensor_parallel_size`可配置TP，`--llm-gpu 5 6`明确指定分片物理卡。跨实验共享mini-agent时配置`service_url`，使用独立`serve-model`命令启动一次；调查只连接服务。三卡双实验完整流程见[开发说明](docs/development.md#三卡双实验与共享mini-agent)。默认自管单卡示例：

```bash
bash scripts/run_agent.sh prepare \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen_vllm --model local
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen_vllm \
  --llm-gpu 4 --detector-gpu 5
```

独立Transformers推理实现及后端选择参数已删除。旧实验使用归档的精确历史源码读取／恢复，新实验重新prepare。服务从本地模型路径加载，使用同一外层`.venv`中的vLLM；固定依赖见`requirements-learning.txt`，服务器已有正确依赖时无需重装。

Agent协调进程不暴露GPU，vLLM及工作进程仅可见LLM卡。每个实验管理自己的服务，正常退出、Ctrl-C、SIGTERM及装配失败会清理本次服务进程组；SIGKILL无法执行清理。详细服务输出写入实验目录的`logs/vllm.log`，终端定期显示启动等待进度。服务容量、chunked prefill、混合前缀缓存与显存比例见[部署细节](docs/context-memory-plan.md#14-普通agent的vllm后端)。本地接口验证通过不代表A800上256K或CUDA扩展已经验证。

新调查从第1窗开始，不保存 Agent 或 mini-agent 调查检查点，不支持 `--resume`、`--source-run` 和 `--from-window`。进程中断后从头运行；若需保留失败现场，使用新实验名，避免同名重跑重置不完整产物。已经完成且配置与设备匹配的结果仍可复用。

可用 `prepare --window-count N` 只调查前 N 窗；`--reuse-detectors-from <实验目录>` 仅复用检测器线索缓存，从空调查开始，不继承案件或记忆。跨窗口调查状态、分页与历史摘要在同一进程内持续保留。窗口计时在窗口边界和收尾保存；正常收尾保存案件最终状态及资源汇总。每次成功提交即保存完整告警版本；强制中断只保留已经落盘的 trace、告警和窗口统计；未结束的调用不保证保存。

新结论参数与新消融字段是工具合同变更：旧格式／混合版本实验使用独立归档的精确历史源码读取和恢复，不把新源码直接覆盖旧实验后承诺原地恢复。服务器同步不热改正在运行的任务。

## 独立GPU角色

| 入口／角色 | 必填参数 |
|---|---|
| 本地Agent模型 | `--llm-gpu N [M ...]`，卡数等于TP |
| 原生检测器 | `--detector-gpu M` |
| 独立检测器训练／评估 | `--gpu N` |
| SFT／RL训练 | `--train-gpus N [M ...]` |
| 独立rollout服务 | `--rollout-gpus N [M ...]` |

各角色互不回退。API模型不接受本地模型卡参数；只读检测器缓存的分支不启动检测器角色。用户无需设置`CUDA_VISIBLE_DEVICES`；轻量入口在导入CUDA依赖前限制范围，子进程只获得自身角色的设备。随机状态恢复与缓存释放不遍历其他卡。

## 独立消融与统一结论

可在prepare或首次run重复指定组件，多个值表示同一实验中的AND组合：

```bash
bash scripts/run_agent.sh prepare \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm_no_notes_tasks --model glm-5.3 \
  --ablation no_note_memory --ablation no_task_memory
```

支持的组件包括：笔记、任务、主动记忆检索、自动事件唤醒、案件context视图、告警context视图、正文去重、操作历史、LLM历史压缩和检测器线索。没有`no_investigation_memory`总开关，也不做`no_case_links`消融。准确命令及边界见[Memory说明](docs/memory.md)。

结案统一提交`outcome`、`conclusion`、`sources`；任务完成统一提交`conclusion`、`sources`，不再先创建结论笔记。原始证据和预测输出账本保留；关闭笔记／任务时，工具schema、嵌套更新及执行层同时关闭相应能力。实验网格用`--variant`选择组合，每个variant通过`ablations`列表声明组成，避免把组合误当作筛选多个实验。

## Context预算与历史摘要

新实验默认总容量262144 token，安全余量1024。调查输出占剩余容量20%，即52224；调查输入208896。摘要输出占5%，即13056；摘要输入248064。实际模型／服务容量仍限制上限；这些是容量设置，不代表A800单卡满长度、训练或吞吐已验证。

工作区每轮按当前案件、发现、反证、待办与新观察整理，正文去重不等待摘要阈值。输入达到调查预算80%才按需调用历史摘要，目标降到50%。历史摘要与尚未覆盖的操作历史按决策区间互补，原始记录不删除。

摘要使用专用prompt及所选历史、必要memory、实际工具观察；正文过长时将上一份摘要交回模型缩短。默认总共3次调用（首次＋重试2次），不可用则停止。没有自动省略历史或静默删除旧摘要的降级；必要输入仍超限时保存轨迹和终止结果并停止。详细流程见[Context与Memory说明](docs/context-memory-plan.md)。

## SFT、RL与vLLM

```bash
bash scripts/train_sft.sh \
  --datasets_name theia_e3 --exp_name sft_v1 --train-gpus 4
bash scripts/train_rl.sh \
  --datasets_name theia_e3 --exp_name rl_v1 --rollout-gpus 5 --mode rollout
bash scripts/train_rl.sh \
  --datasets_name theia_e3 --exp_name rl_v1 --train-gpus 6
```

学习依赖、轨迹审阅、划分、训练恢复与奖励公式见[SFT／RL说明](docs/sft-rl.md)。SFT与RL复用统一消息转换和容量规则，模型训练检查点与训练恢复继续保留；RL rollout的摘要使用独立额度和off模板，摘要响应不混入调查决策训练目标。检测器缓存、训练进程和rollout服务职责分开。

ms-swift支持vLLM推理／部署与RL；项目已有独立rollout链，但普通Agent不会自动切换后端。Qwen混合注意力前缀复用需要KV与循环状态在同一位置可恢复，不能任意拼接缓存。先核对固定版本、驱动、CUDA及实际扩展，不擅自升级服务器环境或照搬其他GPU配置。

## 产物、评估与阅读

| 位置 | 内容 |
|---|---|
| `results/<方法>/config.yaml` | 冻结配置 |
| `artifacts/<方法>/` | 模型、部署、校准等资源 |
| `predictions/<方法>/` | 检测评分或系统 baseline 调查产物 |
| `predictions/agent/investigation/alert_history/<alert_id>/version-000001.json` | 按告警和版本保存完整内容；最大版本即当前状态，提交后即可查看 |
| `predictions/agent/investigation/cases.json` | 案件最终工作状态，与告警分开 |
| `traces/agent/calls/win-*/call-*.json` | 每次已结束调用的真实输入、原始响应、反馈及耗时；单次写出，摘要也独立记录 |
| `runtime/agent/run.json` | 最终调查状态及检测器缓存来源 |
| `results/agent/window_timings.json` | 窗口调查及累计时钟、告警实际输出 UTC、前置工作与等待，窗口边界及收尾保存 |
| `results/agent/node_comparison.json` | 首次发布与最终有效节点并集、TP/FP/FN 清单及指标，逐告警首次/最终版本时间；首次正确检出引用 per_attack.json |
| `results/agent/per_attack.json` | 首次有效告警的事件时间 TTD、Agent 调查工作 TTD 及最终静态节点覆盖，见[评估比较协议](docs/comparisons.md#评估结果的含义与位置) |
| `results/<方法>/resources.json` | 实际资源统计，按方法保存 |

通过`run_agent.sh inspect <文件> --view messages`可展开输入消息；原始产物仍保留准确字段与引用。终端按配置时区显示简洁进度，数据事件边界始终UTC。Agent 不再生成最终 report.md 或单体 investigation.json；告警文件直接保存 Agent 提交的判断与理由，不自动合并不同告警。

工具与分页合同见[tools.md](docs/tools.md)，架构与职责见[architecture.md](docs/architecture.md)，目录说明见[repository-layout.md](docs/repository-layout.md)。标签独立用于评估；分析必须区分进度尚未到攻击时间、未报警、误报及未完成实验，不能编造检测结论。

调查prompt参考了[SWE-agent的任务配置](https://github.com/SWE-agent/SWE-agent/blob/main/config/default.yaml)和[Agentless的提示组织](https://github.com/OpenAutoCoder/Agentless/blob/main/agentless/repair/repair.py)；本项目的APT证据规则和工具合同独立维护，这些来源不证明本项目检测效果。
