# 实验记录与结果目录

共用 `src/apt_agent/telemetry.py`（2026-10-11 从 `training/telemetry.py` 移入公共层），不引入外部日志服务或新的实验超参数。

参考：
- [Transformers TrainerState](https://github.com/huggingface/transformers/blob/main/src/transformers/trainer_callback.py)：保存 step、epoch、训练历史；梯度累积的 step 指 optimizer update。
- [LLaMA-Factory ploting.py](https://github.com/hiyouga/LLaMA-Factory/blob/main/src/llamafactory/extras/ploting.py)：从保存的训练日志生成 loss 图，使用无界面绘图后端。
- [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer)：配置、输出目录、日志、训练状态分别持久化。

这里只借鉴组织方式，未复制源码，也未把本项目的自定义 SFT/DEC-GRPO 换成这些项目的训练算法。不额外平滑原始曲线，不伪造未执行的 validation loss。

## 数据盘目录

```text
apt/runs/
  detectors/<partition>/<template>/seed-<seed>/<job-hash>/
  sft/seed-<seed>/<unique-run>/
  rl/seed-<seed>/<unique-run>/
    metadata/<UTC-invocation>.json
    metrics/history.jsonl
    metrics/discarded-<timestamp>.json  # 仅断点恢复丢弃的未提交更新
    figures/loss.png + loss.pdf        # SFT 名称为 weighted_loss
    figures/reward_mean.png + .pdf     # RL 同时看 reward
    checkpoints/                      # SFT/RL 已有原子 checkpoint 协议
    rollouts/                         # RL 已有轨迹
```

每次调用保存完整传入参数、seed、实际 optimizer 默认参数、输入身份/hash、源码逐文件hash、Git commit（可用时）、Python和依赖版本。私密连接与凭据不写入报告。SFT 的有效样本数/序列长度/训练步数另外保存在已有 training_manifest.json；RL已有 frozen_training_config.json 和 policy_versions.jsonl 继续保留。每个 resumed invocation 单独保存元数据，不覆盖原始参数。

Detector 每 epoch 写日志和 PNG/PDF；SFT/RL每optimizer update落盘，checkpoint及训练结束刷新曲线，异常中止仍保留原始日志，可调用 `plot_metrics(output)` 重画。恢复时，超出已验证 checkpoint step 的日志归档，不与重做的 step 重复连线。跨输出目录恢复只画该目录实际执行的更新，不伪造缺失历史。

Detector loss 为当前训练实现的批次loss均值（核心检测器包含已有梯度累积除数）；SFT为实际加权loss；RL为优化目标，同时保留reward等指标，不能把RL loss下降当成检测效果提升。

模型/特征 CAS (`apt/cache/detectors`) 和发布部署 (`apt/deployments/detectors`) 保留内容寻址布局；核心模型CAS同时保存fit.json及metadata/metrics/figures，缓存复用不丢失训练曲线。已有实验不迁移或覆盖；历史fit补图置于原run的reports/detectors/<template>/seed-<seed>/，明确记录来自原fit/config的回溯报告，不能声称训练时已收集环境元数据。

后续实验必须使用已审查的新release；当前活跃实验保持启动时源码不变。SFT/RL接入记录功能不表示已获准启动训练，也不表示完成真实模型实验验收。

冷暖执行核验保存各类首次差异：`first-identity-mismatch.json`、`first-alarm-mismatch.json`、`first-percentile-mismatch.json`、`first-numeric-mismatch.json`。同窗多类共享一份完整payload，其余文件通过`diagnostic_file`指向同目录文件，避免重复输入列表。历史版本的`first-mismatch.json`保持原样；文件存在不代表准入或效果通过。此修改截至2026-09-27 23:40仅本地，服务器identity版本仍使用旧首例格式。

2026-10-02：分类诊断已在独立diagnostic-20261002发布通过服务器237项/20subtests测试，现用于phase1-native-classified-report-20261002完整重放；原identity运行中断于66/192，无完整结果。已有训练曲线/模型/标定复用，未重训。


### 2026-10-11 15:09 CST: new server migration
User authorized new server port13413; existing SSH key works. Data volume1.6TiB,95GiB free before cleanup. PostgreSQL occupies about1.3TiB. Deleted only re-downloadable pip HTTP cache after checking no open references:4076064545 bytes; about98GiB now free. Receipt apt/logs/storage-cleanup-new-server-20261011.json. Raw data/dumps/models (including Llama), valid results and unknown tmp retained. Existing PG17/main started. Cloned classified run is170/192,complete=false,no final result; not completion or proof of OOM.
Uploaded263 local files to isolated /root/APTDetectionAgent-releases/local-20261011, all SHA256 verified. Compared with diagnostic-20261002:117 Python files have identical AST (comments/format only); only registry.py has a logic change, previously tested empty-output historical hashing skip. Server regression241passed,1skipped(PG DSN),20subtests,3 upstream pandas warnings,43.46s. Separate real PostgreSQL temporary-table regression using local peer authentication:1passed,0.14s. Both exit0. Logs local-regression-20261011 and postgres-regression-20261011.
First migrated attempt failed hardware validation before measurement: new GPU memory_bytes101976440832 vs old101975851008. Failure run/log retained. New v2 config records actual hardware_inventory and hardware-migration.json; validation unchanged and cross-host timings not treated as one profile.
15:07:43 tmux apt-native-migrated-report-v2-20261011 started,PID7505. Run apt/runs/phase1-native-migrated-report-v2-20261011; log apt/logs/native-migrated-report-v2-20261011.log and same prefix.exit. Watch apt-resource-watch-migrated-v2-20261011 samples run-root resources.jsonl every10s with PID identity guard. Receipt apt/logs/migrated-launch-v2-20261011.json. Reuses original CLEARSCOPE_E3/seed12 weights/calibration and replays192 windows from stream start,diagnostic_only=true,admitted=false. Algorithm/tolerance/identity unchanged. Startup check: active initialization, no completed-window claim; cgroup8.9GB,high/max/oom/oomkill0. Automation updated to new port/run and remainsACTIVE every30min.
Phase1 incomplete: full cold/identity/performance evidence,candidate cold backends,fullTrain/five-seed matrix,effect/realtime and complete semantics review remain; Registry freeze not approved.


<a id="2026-10-11-user-stop"></a>

### 2026-10-11 16:50 CST：用户取消重复回放

按用户要求向新服务器测量 PID7505 和资源采样 PID7614 发送 SIGTERM，随后确认两进程退出、对应 tmux 会话结束、GPU 无遗留计算任务。退出码1属于主动终止，不是程序崩溃。回执：`apt/logs/migrated-v2-user-stop-20261011.json`。部分结果保留于 `apt/runs/phase1-native-migrated-report-v2-20261011`，不重启、不声称完成。

后续先按原 v3(3) 设计整理仓库。任何新实验须先向用户说明核心问题、必要性、已有证据不足之处、指标与结束条件并取得确认。检测效果、其他模型、完整 Train 五 seed 矩阵、实时性和 Agent 接入仍未完成；不以严格字段一致替代这些目标。


### 2026-10-11：论文参照与中间 dump 清理
用户补充：效果必须对照原始论文及 PIDSMaker，不能将方法局限直接认定为复现错误。CLEARSCOPE_E3 seed12 当前 Velox TP=1/FP=2164/FN=40，P=0.046189%、R=2.439%；单次结果不代表五 seed 矩阵。原 Velox 论文 USENIX Security 2025 表4（最高 precision 的运行）TP=1/FP=913；PIDSMaker KDD 2026 表1（五次最佳）TP=1/FP=531/FN=40。原 ORTHRUS 表4异常检测部分 TP=1/FP=1/FN=40，full TP=2/FP=6/FN=39；PIDSMaker统一协议 ORTHRUS TP=1/FP约2k/FN=40。阈值、正常文本训练范围、seed、最佳运行选择及图全集不同，不能直接宣布成功复现或代码错误。当前 ORTHRUS 效果汇总仍在后台执行，不把论文数字写成实测。
来源：https://www.usenix.org/system/files/usenixsecurity25-bilot.pdf；https://www.usenix.org/system/files/usenixsecurity25-jiang-baoxiang.pdf；https://tfjmp.org/publications/2026-kdd.pdf。
新服务器数据盘审计：12份原始dump约106GiB，数据库约1.3TiB。五份恢复中间dump通过已有RESTORED_VERIFIED记录、当前数据库四表存在、文件SHA256和无进程打开检查；原始dump保留。已删除9631696303字节（约8.97GiB），回执 /root/autodl-tmp/apt/logs/storage-cleanup-intermediate-dumps-20261011.json；原source-snapshots元数据保留用于来源追溯，其中dump_path为历史路径，文件已按回执清理。未删除数据库、原始dump、模型。
独立架构发布 /root/APTDetectionAgent-releases/architecture-20261011 回归最终248passed/1skipped(PG)/20subtests，38.78秒；前两次测试因测试辅助文件和环境变量缺失失败，已补齐后通过。效果评估使用旧不可变发布，不改活跃源码。160项训练配置已生成，其中2项复用已有核心结果，其余158项尚未启动；候选实际源码固定提交已取得，正在后台依赖预检。

2026-10-11 19:03 CST：候选真实依赖预检：OCR/NODLINK模型构造通过；NODLINK缺nostril已按固定上游src/README.md的casics/nostril来源补齐，提交fbc0c91249283a9fbc9036206391ce1138826fd3。独立target apt/envs/candidate-extra-20261011，nostril1.2.0、plac1.4.7、tabulate0.10.0、humanize4.16.0；原runtime环境未改。日志apt/logs/install-nostril-20261011.log/.exit=0，真实sanitizer加载通过。NODLINK源码apt/candidate-sources/nodlink-pinned-20261011固定434dbe2，OCR源码apt/candidate-sources/ocrapt_local_subgraph固定d927daf；都非测试fixture。训练矩阵apt/private/training-matrix-20261011/plan.json共160项含2项reuse_existing，未启动训练。效果评估PID22167运行约24分钟时RSS32GiB，memory.events全0，磁盘105GiB可用；ORTHRUS和联合未完成，不冒称完成。

2026-10-11：用户明确授权先本地修改再上传。结果路径修改已应用src/apt_agent/detectors/offline.py；本地完整234passed/15skipped/5subtests20.21s，独立发布/root/APTDetectionAgent-releases/result-layout-20261011离线管理11passed0.97s exit0，文件hash27ce400c90912218043ec5f09a47b819dcf375a62b497c313eef150b6862ed4e本地服务器一致。仅新记录路径与索引修改，活跃旧发布不动；阈值与早停未改。早停与阈值的语义选择仍需基于用户后续答复，不将询问当作批准统一早停。

2026-10-11：效果汇总性能修复：qualification对相邻评分行共享的required_edge_ids只编码一次，逐字段流式SHA-256仍等于原完整canonical(row)哈希，未改变排序、阈值或指标。6项针对测试和完整235passed/15skipped/5subtests通过（23.67s），Black通过。构造验证30行×10万共享边，原0.7567秒/新0.1159秒，全部hash相同；不当作真实推理或实际报告加速证据。独立发布report-hashing-20261011已上传，服务器tmux apt-report-hashing-tests-20261011验证中；活跃PID22167源码未动、未重启，ORT汇总仍未完成。交接中的tomllib报错已移除，automation恢复完整说明；读取TOML须使用.venv-dev/bin/python。

### 2026-10-11 20:23 CST：五轮早停代码检查、服务器验证与启动
用户确认patience=5，要求先本地检查再服务器执行。本地完成四方法早停接线、候选正常验证数据接入、最佳权重恢复（OCR同时中心/半径）、验证随机状态隔离、val_loss原记录和PNG/PDF、早停/时间/PyTorch显存峰值记录、缓存协议身份及候选original阈值选择；AST/Black/pyflakes检查通过，本地未跑正式模型实验。
服务器最终独立early-stop-final-20261011工程回归257passed/1skipped(PG)/20subtests，42.93秒，exit0；包含四方法真实小样本训练接线，三pandas警告及一PyG采样性能警告。前次环境缺NLTK/知识库路径已修正；候选源码不干净实为44个未跟踪pyc，核实后清理并禁写字节码，回执logs/candidate-bytecode-cleanup-20261011.json；OCR原源码确定性模式要求CUBLAS_WORKSPACE_CONFIG=:4096:8，仅为其正式任务设置，不改变核心算法。源码9文件hash验证日志early-stop-sourcehashes-20261011.json。只读PG连接单独验证成功，不冒充完整PG集成回归。
首个队列初始化遇旧reuse_existing两项无config，在任何模型执行前退出，现场保留。修复本地ops/autodl/train_matrix.py：从同方法同分区配置补齐seed12，fit缺省按空字典处理；服务器160项配置逐项验证通过。独立发布/root/APTDetectionAgent-releases/early-stop-queue-v2-20261011（训练代码与已测final相同，仅队列转换修复）。20:23:05启动tmux apt-early-stop-matrix-v2-20261011；当前首项CLEARSCOPE_E3/OCR-APT/seed12数据准备中，不声称已完成训练。计划apt/private/early-stop-matrix-v2-20261011/plan.json、实时queue-status.json；总日志apt/logs/early-stop-matrix-v2-20261011.log/.exit。新协议160项全部待训练，旧两权重保留历史而非复用为早停结果。每项失败或启动前磁盘低于30GiB结束队列，不启动并行训练。
首项记录root apt/result/decition/CLEARSCOPE_E3/ocrapt_local_subgraph/seed-12/protocol-early-stop-20261011，含configuration/effective.json、logs/preparation.log/.exit、resources/samples.jsonl、artifacts/preparation-result.json；后者完成才存在。实际可复用产物仍在内容寻址cache，由准备结果和work artifacts/index引用。evaluation/status为not_measured，准备耗时不当推理/实时性结果。既有评分效果评估仍在独立旧发布运行，ORT及联合尚无完成结果。Phase1未完成。

### 2026-10-11 21:30 CST：新早停OCR效果报告
旧effects已按用户要求停止并清除旧协议产物，不再使用。新训练OCR/CLEARSCOPE_E3已有seed12/42/3407/2026四项prepared，seed2027运行；磁盘115GiB，memory.events全0。prepared只表示模型/标定/评分准备完成，不表示效果或实时性合格。
新增ops/autodl/evaluate_prepared.py复用load_deployment与summarize_ranked_scores，只读新评分和既定共同U/私有GT，逐seed生成effectiveness.json、完整覆盖曲线PNG/PDF及输入hash，报告汇总耗时不充当推理耗时。Black/pyflakes通过；最初测试路径不存在未执行，修正为development/tests/audit/test_qualification.py后6passed0.15秒。本地检查后上传/root/APTDetectionAgent；tmux apt-ocr-effects-20261011对已完成4seed运行，logs/ocr-effects-20261011.log及.exit；21:30检查尚无结果或exit，不声称完成。输出在result/detectors/CLEARSCOPE_E3/ocrapt_local_subgraph/seed-N/protocol-early-stop-20261011/evaluation。先检查此任务状态，勿重复启动或覆盖；第五seed完成后再补。

### 2026-10-11 21:58 CST：结果扁平化和可读报告
用户指出单攻击覆盖图无意义；实际查看确认只有0→1阶跃，已停止生成并删除既有4组PNG/PDF。4份原报告无损拆成小型缩进effectiveness.json、metrics.csv、完整coverage.csv及false-positive-nodes.csv；第五seed评估tmux apt-ocr-effects-seed2027补齐中。新telemetry仅PNG。protocol/runs已合并到seed根目录，training提供原始记录和PNG引用；旧decition链接与最后旧release已删除，唯一代码/root/APTDetectionAgent。详见storage-layout。
训练此前因CADETS数据库无匹配pgpass在训练前失败；不是模型失败。已补7个精确匹配范围并验证全部8库只读连接。新队列支持--resume验证并跳过prepared项，本地及服务器19工程回归通过。tmux apt-training使用唯一代码入口，已进入CADETS_E3/OCR/seed12，现有CLEARSCOPE五seed不重复训练。自动审批最初担心改活跃代码，证明任务全退出后获准部署；旧备份删除最初被拒，逐文件清单/哈希保留并缩小范围后获准清理。

### 2026-10-11 22:03 CST：OCR/CLEARSCOPE五seed完整效果汇总
第五seed效果评估exit0，五份effectiveness均完成；方法目录summary.json保存全量逐seed指标/训练时间/显存/早停轮次，另同步development/reports/ocr-clearscope-five-seeds.json。五次TP41 FN0，但FP分别57215/42204/57385/56689/57265，平均precision0.0007677505、recall1、F1 0.0015343025（比例而非百分数）；不能仅凭召回宣称效果合格。训练含验证平均112.072秒，原始输入准备耗时另列；推理和实时性仍未测。
核查原论文https://arxiv.org/html/2510.15188v2 表1/2：TC3报告CADETS/TRACE/THEIA，没有CLEARSCOPE对应实验，不能把其他分区F1当作同条件基线。原方法包含按节点类型模型、子图过滤及后续调查，当前ocrapt_local_subgraph为任务适配候选；后续原实现范围审查与同分区对照继续，不能据本结果断言原方法差或复现代码错误。当前tmux apt-training在CADETS_E3/OCR/seed12，盘112GiB，memory.events全0；无修改活跃源码或重训五seed。

### 2026-10-11：用户要求当前项后停止，清理完成待检查
最新用户要求覆盖旧矩阵持续运行授权：当前CADETS_E3/OCR/seed3407完成后停队列，清理apt历史/不可复用文件，检查生成路径与产物架构，提交用户检查；没有用户后续确认不得再开实验。队列父PID50066已SIGSTOP，现有detectorctl子PID56940继续。独立tmux apt-finish-current观察并采样，退出后保存结果、结束父调度器并写logs/stop-after-current-complete.json；请求回执logs/stop-after-current-request.json含PIDstarttime。private/early-stop-matrix-v2-20261011/pause-request.json持久保存检查关口。不要SIGCONT恢复调度，不要把用户要求当作允许自动开始下一seed。
本地路径审查发现后续新结果training目录未自动建立记录链接；已补offline.link_training_records，只链接模型CAS中的原记录和PNG，不复制大产物。train_matrix本地增加pause-request优先于--resume。Black/pyflakes和11项控制器回归通过1.14秒；仅本地，未改当前活跃服务器源码，待当前退出后部署/验证。磁盘清理尚待当前任务实际结束，不把本条当作清理完成。

## 当前项完成后的清理结果

CADETS_E3/OCR/seed3407已exit0，未启动下一项。result/index.json列8组实际训练产物，current-training.json显示暂停状态。删除36项无引用历史文件8,773,162字节、150个未运行占位目录和两组旧模型失效索引；修复两处配置链接，结果树无断链，8组产物完整性验证通过。回执在apt/logs/storage-review-cleanup.json、result-placeholder-cleanup.json、stale-result-index-cleanup.json。

队列计划、配置和状态统一在apt/jobs/training。result/detectors/<数据集>/<方法>/seed-N按configuration、training、artifacts、evaluation、resources、logs分类。training自动链接原记录和PNG，模型不重复复制。未运行结果不再预建。prepared不表示效果或实时性合格。

本地Black/pyflakes及11项控制器检查通过，服务器11passed1.07s。当前整体准备耗时未知记null。用户检查并明确确认前不继续实验。历史记录中的旧路径只供溯源。

### 用户确认后的非必要目录清理
已核实实际队列配置和进程引用后，删除空work、空cache/pip、仅剩.git的candidate-sources/nodlink_process_reconstruction、安装源码candidate-sources/nostril-fbc0c912及envs/diagnostics-20261011，共207,785,708字节。实际NODLINK使用nodlink-pinned-20261011，nostril运行包保留在candidate-extra环境；work若后续确需角色隔离须重新准备，不把旧roles.json当作当前目录已就绪证明。逐文件哈希回执apt/logs/unnecessary-directories-cleanup.json。未知tmp5_tlffv6和有效模型/数据库/输入特征未删除。实验保持暂停，继续仍须用户明确确认。

2026-10-11：用户要求合并目录并同步路径代码。合并346项到jobs/training/configurations、jobs/training/logs、logs/audits、logs/history、private/audits、envs/metadata，顶层configs/manifests移除。配置内容不变，计划和结果链接已更新；修正result/layout.json残留decition。初始化按需建目录，结果根result，临时角色tmp/roles。先本地Black/pyflakes/bash语法和路径CLI检查、11控制器测试，再上传6个脚本/配置；服务器校验迁移哈希和160配置。实验仍暂停，未经用户确认不得继续。

2026-10-12：双任务矩阵已完成Velox/CLEARSCOPE seed12训练和效果：TP1 FP2164 FN40，12轮到epoch_limit（best12），训练含验证27.783s，不称收敛。NODLINK文本预处理失败，真实数据库短地址128.55.12.166:32993->0:0触发上游sanitize_string固定pop下标越界。已本地补short_network_tokens仅去端口保留原地址，正常输入继续原函数；本地4passed1skip，服务器/tmp隔离真实上游2失败复现/修复、3正常输入一致。补丁未部署，等待在途ORTHRUS与父队列结束；不改活跃源码。队列有failure已停派发。盘53GiB，cgroup high91、oom0，主要file缓存；不误称OOM。


### 2026-10-16 Agent 框架本地审查（未启动实验）

用户选择 CADETS_E3 四方法 seed42 既有产物作为后续调查输入；接入 DeepSeek 和真实流式 Agent 测试须用户检查确认。本轮修正服务/工具故障分类、失败轮次旧结果复用、显式恢复接口与预算保留、只读工具全量状态复制、上下文配置及直接 run.json 引用。本地273 passed、35 skipped（18.32秒），Black/Pyflakes通过。SSH13413 Connection refused，未同步服务器或验证实际资源；原实时性前置验收与 Agent-Train 调试入口的选择尚待用户答复。设计对应与接入限制见 implementation-review.md。未重训检测器、未调用LLM、未冻结Registry。

### 2026-10-16 CADETS Agent-Train 接入准备

用户批准现有 seed42 四检测器真实流式推理与 DeepSeek v4 pro 调查。沿用统一节点/campaign/告警/TTD评价，补充分阶段耗时。完整链及日志导入建图缺测不填零。本地276 passed、35 skipped；服务器 GPU/110GiB 内存已恢复，PG17/main 已启动；知识索引尚在准备，不声称 Agent 已完成。

### 2026-10-16 CADETS DeepSeek 流式诊断启动

服务器恢复 RTX PRO 6000 96GB、110GiB 容器内存，PG17/main 已启动。固定 ATT&CK 检索模型与索引准备完成。使用四个 seed42 权重真实逐窗推理，不重训；DeepSeek 使用官方 deepseek-v4-pro，实际版本元数据随响应保存。工具与策略分用户，均无 GT 目录读取权限。

启动联调修正 API 模型版本字段与 snapshot 方法命名冲突、query_detector 分区参数说明缺失、批量异常卡未应用上下文数量限制。完整本地回归279 passed、35 skipped（27.04秒）；服务器最终针对34 passed（11.79秒），先前接入回归59 passed、1 skipped。跳过项不冒充真实依赖验证。

后台会话 apt-agent-cadets，状态 jobs/agent-cadets/status.txt；结果 result/test_env/CADETS_E3/deepseek-v4-pro/seed-42。先前启动联调记录保留在任务目录 policy 下，不计正式效果。需以本轮 manifest 的停止原因判断完成程度；context_budget、API/工具故障或其他预算停止均不能称完整流完成。当前仅确认启动，尚无最终效果结论。
