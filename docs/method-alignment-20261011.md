# 方法协议核对（2026-10-11）

固定参照：PIDSMaker 32602734bc9f896be5fc0f03f0a185c967cd6624。本次逐项读取原始 config/default.yml、orthrus.yml、orthrus_non_snooped.yml、velox.yml、nodlink.yml、node_evaluation.py 和 evaluation_utils.py。原文件下载保留在本地 /private/tmp/apt-pidsmaker-audit-20261011。

| 项目 | 当前实现 | 固定 PIDSMaker | 判定 |
|---|---|---|---|
| Velox / ORTHRUS模型配置 | velox / orthrus_non_snooped | 同名配置 | 展开继承后各70个保留字段相同；不意味着所有运行协议相同 |
| 核心模型阈值 | 正常验证集最大分数，严格大于 | max_val_loss，严格大于 | 公式一致 |
| 核心节点判定 | 超阈值边端点并集，ORT保留关联最大边 | 源与目标节点关联分数取max | max阈值下最终节点二元判定可比；时间卡片排序不是原ADP |
| ORTHRUS文本范围/聚类 | 仅train文本，无KMeans | non_snooped配置同样设置 | 与non_snooped对齐，与原论文full不同 |
| 核心模型checkpoint | 固定最后一轮 | best_model_selection: best_adp | 明确差异，不能宣称原实验协议完全复现；不自动改为按攻击标签挑模型 |
| seed | 12/42/3407/2026/2027 | 默认配置seed0，论文多次运行 | 独立训练五次，保留每次，不用同一权重换seed冒充 |
| NODLINK来源 | 原作者Sysdig VAE，50epochs、Adam lr0.001、weight_decay1e-5、batch128 | PIDSMaker重实现：12epochs、sum aggregation、MSE节点重构、FastText256维等 | 是不同适配实现，不能仅改阈值就称与PIDSMaker一致 |
| NODLINK阈值 | 原适配器80%线性分位数，但统一配置实际覆盖为max_val_loss | nodlink分支取验证90%分位数 | 三种口径存在差异，已向用户说明，待确定报告口径 |
| OCR-APT阈值/选模 | 原contamination分位数被统一max_val_loss覆盖；固定最后轮 | 此固定PIDSMaker配置不提供OCR-APT参照 | 另对照固定OCR原源码；不能声称PIDSMaker原实现 |
| 数据与标签 | 固定官方日期、严格日界、共同U、原GT/campaign分母保留 | 同源官方元数据，但原评估汇总出现在评分中的节点 | 来源一致，全集/漏报分母需逐分区列出差异，不直接比较TN/accuracy |
| 汇总 | 五seed逐项值和分布，不按测试挑最好 | 论文展示五次最佳等口径 | 最佳值只可另列用于对照，不替代全部结果 |

当前真实结果只有CLEARSCOPE_E3 seed12核心两模型，Velox效果已完成，ORT及联合汇总仍未完成。不得把论文表数值写成实测。

## 数据盘记录布局

用户指定拼写保留为 decition。路径根 /root/autodl-tmp/apt/result。

- decition/<dataset>/<method>/seed-N/ 下区分 configuration、training、artifacts、evaluation、resources、logs。
- 已有模型、特征、标定、原始分数使用相对链接及哈希清单引用不可变缓存，避免重复复制或训练。旧目录保持不动。
- 同seed配置改变或真正重跑时在runs/<jobhash>/记录，禁止覆盖旧记录。
- test_env/<dataset>/<system>/ 下可用seed-N/<run-id>/区分Agent及对比运行。
- 当前已建立160个组合的状态/配置索引，2个复用已训练结果，158个pending；目录存在不代表实验完成。
- 必须区分特征准备、训练、验证标定、离线推理、缓存读取、在线每窗处理、端到端Agent时间。缓存复用不记作新训练时间。
- GPU峰值须明确PyTorch allocated/reserved或NVML设备采样的口径；历史未测为null/未测，禁止反推或填零。
- 实时性记录每窗输入结束/分数可用时间、等待与失败、p50/p95/p99/max处理时间及吞吐、资源原始采样、软硬件版本；不以离线排序耗时代替推理。
- loss保留原history.jsonl和PNG/PDF，另存有效超参数、模型/文本参考、阈值及正常验证分数、数据/sourcehash、代码/依赖/seed。

本地结果路径修改已获用户明确授权、应用并部署到独立 result-layout-20261011 发布。本地完整234 passed/15 skipped/5 subtests；服务器离线管理11 passed。活跃效果评估仍使用旧不可变发布。阈值和早停规则未改。

## 最新用户决定：原论文优先与统一早停

用户已明确：原论文与PIDSMaker冲突以原论文为准；统一采用正常验证集早停。该共同训练协议是用户要求的适配，论文对照须明确披露。各方法使用自身验证目标，每轮验证并恢复最佳权重，不使用测试攻击标签。统一patience尚待答复（已提供5/3/10选项），早停接线尚未实现，不能将配置项存在当作实现完成。
原有两个固定最后轮的权重保留为历史基线，不能算作统一早停后的五seed训练；不受协议改变影响的来源与特征可复用。缓存身份须包含验证输入及早停配置，OCR最佳checkpoint必须一并保存中心/半径，防止最佳权重搭配最后轮状态。

### 用户确认的五轮早停实施（2026-10-11）

统一 patience=5，每轮验证、严格下降才算改善（min_delta=0），恢复最佳验证轮次。保留各方法现有训练轮数上限；达到上限记录epoch_limit，不称为收敛。正常验证目标：核心模型逐边原生目标均值；OCR原生球体目标（train=False，不更新中心/半径）；NODLINK重构误差+KL按样本归一。验证固定随机状态，结束恢复训练随机状态。新增协议不使用测试攻击标签，属于共同评估适配，不能声称逐字复现论文所有选择过程。

本地修改后进行AST/Black/pyflakes检查；未在本地跑模型实验。服务器真实四模型小样本工程回归检查最佳权重恢复，OCR附带同轮中心/半径。候选权重缓存加入验证特征哈希及早停配置，旧最后轮权重仅历史结果。正常验证loss与训练loss分别保存原记录、PNG/PDF；early-stopping.json记录最佳轮次/停止原因/包含验证的训练阶段时间/验证时间/PyTorch GPU峰值。设备采样与PyTorch峰值口径分别保留，整条准备流程时间不冒充训练时间。

候选calibration.method=original保留适配器线性分位规则：NODLINK 0.8、OCR 1-contamination（默认0.9）；不会被统一max_val_loss覆盖。标定数据仍为约定正常验证划分，OCR原论文带标签调contamination不在该无测试标签协议内。核心仍采用max_val_loss。
