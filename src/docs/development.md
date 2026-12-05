# 开发与实验流程

更新日期：2026-12-04。当前 GPU 入口必须分别指定本地模型 `--llm-gpu`、检测器 `--detector-gpu`、训练 `--train-gpus` 或 rollout `--rollout-gpus`；独立检测器仍使用 `--gpu`。本页较早的模型预检和命令记录保留当时写法，当前启动以 README 和 docs/sft-rl.md 的角色参数为准；无设备声明的库导入默认隐藏全部 GPU。历史日志保留在本地 `archive/`，不作为当前实验结论。

## mini-agent新增配置与验证

参数、GPU约束及实际消费要求见[tool_route方案](tool-route-plan.md#121-名称模型与命令行入口)。prepare支持--mini-agent-model、--mini-agent-context-window-tokens，check-model/run支持--mini-agent-gpu；未指定mini-agent模型则关闭新路由。mini-agent模型、GPU与context须独立可控，输出比例独立配置，绝对额度按各自模型派生。模型检查必须覆盖两者；启动器只允许明确指定的设备，不自动扩展CUDA白名单。本地回归已覆盖API/本地装配、真实环境工具入口、原文分页与同进程续读、服务复用、RL独立服务的进程参数和设备范围，以及原生训练模板与loss mask；模型输出使用模拟响应，不代表服务器真实GPU、完整RL训练或筛选质量验证。不能用导入或schema存在替代实际调用验证。

## 准备输入与共享产物

在发布源码目录 `src/` 执行。先在外层激活现有环境，再进入源码目录；脚本也会自行定位 `src/`。配置实际数据路径和来源，使用现有 `dataset_public.json`、`labels-manifest.json` 与标签 CSV；不重新生成元数据。正常训练和验证日期由公开元数据提供。

```bash
bash scripts/data_process.sh --datasets_name theia_e3 --exp_name 26112802
```

此阶段只使用 CPU，发布 `artifacts/shared/events/` 和 `artifacts/shared/graphs/graph.sqlite`。重复执行复用已发布产物。`results/shared/resources.json` 保存该入口首次调用的实际用量；若调用时产物已存在，记录的是复用开销，后续调用不覆盖它。

## 实验与论文可视化

`apt_detection_agent/utils/pics.py` 集中维护实验分析和论文所需的离线绘图逻辑，通过子命令区分图种类。`attack-timeline` 绘制一个攻击的分窗时间线，`window-graph` 绘制真实溯源连接，`window-nodes` 仅展示节点存在及状态，`window-tsne` 为可选降维图。均复用处理好的 Parquet 图、独立评价标签及 NODLINK 原生异常结果，不重新运行 detector，不接入训练、推理或 Agent 调查热路径。使用项目已有 NetworkX、scikit-learn 和 Matplotlib，未新增或升级服务器依赖。

### 单次攻击的分窗溯源图

```bash
python -m apt_detection_agent.utils.pics attack-timeline \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --attack E3-THEIA/node_Firefox_Backdoor_Drakon_In_Memory.csv \
  --start-window 9 --window-count 2 --include-neighbors --max-nodes 24
```

`--attack` 使用既有标签清单的完整 `campaign_id`。先在共享事件筛选和原始 UUID 映射上提取涉及该攻击标注节点的实际事件；默认只展示在所选窗口活动的攻击标注节点及它们之间的连接，`--include-neighbors` 扩展为实际一跳上下文，不扩展到邻居与邻居之间的其他事件。未显式指定时间范围时仍使用第 8–12 窗，示例取该攻击的第 9、10 窗。

各窗口按真实时间从左到右排列，竖虚线分隔；窗口内部位置仅为排版，不表达精确时间。同一 UUID 每窗最多画一次，编号跨窗一致；蓝色虚线表示同一实体再次出现，绝不是补造的事件。实线箭头保留事件端点方向，相同窗口和有向端点的多种活动共用箭头，标签列出操作类型，`xN` 为这些活动次数之和。红色大三角表示评价标签中的恶意节点；绿色为未标为恶意的上下文，不能据此断言其每次活动均正常；黄色光晕为 NODLINK 对节点的异常预测，不是活动级判断。进程显示可执行文件短名，网络节点显示真实目的地址和端口；完整路径、双端地址及 UUID 保存于 JSON。

用户允许精简概览后，入口默认最多展示 24 个节点，按子图不同邻居数、涉及事件次数、UUID 顺序排序；`--max-nodes 0` 保留全部。该规则只用于展示，不能解释为攻击重要性、检测评分或完整攻击恢复。`--node-uuids node:... node:...` 可明确选择已观察到的节点，覆盖数量上限；不推断缺失边，也不为连通性补边。图注与 JSON 保留选择规则、选择前规模及各窗省略前的规模。

排版使用 14 点节点名称、13 点活动标签；边上使用图例定义的短码（O/R/W/X/C/N/S/V，以及 SM/VM），减少长单词遮挡。节点编号对应完整 UUID，同名进程或相同目的 IP 不会被自动合并。双向活动用分离曲线，节点文字和边文字使用独立位置。

`--layout-json <path>` 可加载图形排版参数，并将实际使用的参数写入产物 JSON。`positions` 按窗口编号字符串映射 UUID 到全局 `[x,y]` 坐标，横轴每个窗口占一单位；`figsize` 控制英寸宽高，`ylim` 控制纵向范围，`label_offsets` 为 UUID 对应的文字点数偏移，`curves` 按窗口及 `src_uuid|dst_uuid` 指定弧度。`shared_nodes` 明确列出需要共用位置的真实 UUID，可将同一实体放在分隔线上，只画一个节点；两窗原有活动分别连接到该实体，不额外增加跨窗活动。共享节点的黄色光晕表示至少一个展示窗口被判异常；完整逐窗状态仍在 JSON。此参数只改变图形排版，不影响事件筛选、标签、评分或关系计数。

多窗可用同一排版入口组成 2×2 图：`xlim` 指定横向范围，`header_positions` 按窗口编号设置标题坐标，`separators` 保存各条虚线的折线坐标，`section_origins` 设置各窗横向起点以约束边标签位置。`identity_links: false` 隐藏容易交叉的跨窗实体对应线，保留相同 UUID 的一致编号；不隐藏或改造窗内已选关系。`style` 可覆盖 `node_font`、`edge_font`、`node_size`、`malicious_size`，用于保持多窗大图可读；四窗示例采用 16 点节点文字、14 点边文字。

连续紧凑排版可设置 `compact: true`，压缩标题和页脚占用；`style.halo_size` 随节点尺寸调整光晕。`identity_nodes` 可明确选择需要蓝色描边及虚线对应的 UUID，避免所有背景节点跨窗连线；`identity_routes` 按 `前窗编号|后窗编号|UUID` 设置身份对应线的中间折点，起终点始终来自该 UUID 的实际图形位置。`continuity_note` 保存经过数据核对的图注说明。边界合并的两个端点之间若在多窗发生活动，边标签附窗口编号，保留各窗原始次数；合并节点光晕表示至少一个相邻窗判异常，逐窗状态不变。

输出为 `outputs/theia_e3/pics/26112802/nodlink/attack-timeline/<start>-<count>/Firefox_Backdoor_Drakon_In_Memory/attack-timeline.pdf`，另存 `attack-timeline.json`，包含选中节点的真实属性、窗口边界、状态、关系类型、次数及首末事件时间，供复核和重绘。只有 PDF 图形产物，不额外保存 PNG。

2026-12-05 经用户允许，仅将攻击当天（2018-04-10）的 Parquet、节点表及窗口清单复制到本机临时目录，未修改服务器数据或环境。本地真实数据提取显示：第 8–12 窗覆盖该攻击全部 58 个标注节点；打开一跳上下文后为 1,982 个节点。第 9、10 窗实际一跳范围合计 1,675 个不同节点，共享 374 个 UUID；其中 2 个属于当前攻击标注，按全部攻击标签的并集为 3 个恶意、371 个未标恶意。共有实体不等同于跨窗攻击因果链，不能将不同 UUID 的 Firefox 或相同目的 IP 的不同连接直接合并。

当前清晰版概览选取 15 个 UUID，其中 12 个标为恶意、3 个未标恶意，按真实活动展开 Firefox、clean、profile 和网络端点；共同访问的 `libpthread-2.15.so`、`libc-2.15.so`、`/dev/urandom` 在分隔线上各画一次。`/etc/ld.so.cache` 属于另一攻击的恶意标签，未用于绿色示例。NODLINK 标记复用此前该实验导出的真实窗口节点 CSV。使用 `DatasetAdapter` 原有读取接口独立核对选中端点之间全部事件的方向、关系、次数、首末时间和节点属性，第 9、10 窗分别为 18、23 次活动；真实数据 CLI 与选取图一致，并完成 PDF 渲染检查。精简图不代表完整攻击、所有上下文或检测效果结论。

### THEIA E3 的四窗 Browser Extension 攻击示例

攻击标识为 `E3-THEIA/node_Browser_Extension_Drakon_Dropper.csv`，标签时段为 2018-04-12 12:40–13:30 EDT。实验 `26112802` 对应第 97–100 窗，完整窗口为 12:30–13:30。经用户另行允许，只读复制了当天 Parquet 和这四窗的现有 NODLINK 评分；沿用已有节点表，不修改服务器数据或环境，也不重跑 detector。

真实事件提取覆盖全部 61 个攻击标注 UUID。四窗攻击标注节点数分别为 13、25、26、6；在本攻击的一跳上下文内，原生 `is_anomalous` 为真且不属于全部攻击标签并集的节点分别为 33、15、182、3，不能把这些数当成全数据集误报总数或误报率。

保留的 2×2 初版选取 38 个不同 UUID，包含 21 个不同的真实误报节点；四窗误报图形分别为 6、6、7、3，同一 fluxbox UUID 跨两窗重复出现。按第 97、98、99、100 窗阅读。重复的 pass_mgr 文件、passwordfile.dat、dash、gtcache 和网络连接使用一致编号；不能根据相同程序名或目的 IP 推断为同一实体，也不将普通共享库访问解释为跨窗攻击因果证据。`/etc/ld.so.cache` 在现有评价标签中为恶意，红色只表达该节点标签，不表示每次读取都恶意。

产物位于 `outputs/theia_e3/pics/26112802/nodlink/attack-timeline/000097-004/Browser_Extension_Drakon_Dropper/`，包含 `attack-timeline.pdf`、带完整状态的 `attack-timeline.json` 和可供 `--layout-json` 复用的 `timeline-layout.json`。本地通过原有 `DatasetAdapter` 独立核对一跳范围内选中端点间的全部关系方向、次数、首末时间与节点属性，四窗分别对应 267、79、120、102 次活动。误报逐项使用复制的原生评分和现有评价标签核对，未重算阈值。命令行验证使用真实事件与原生节点评分字段，仅省略绘图不消费的共享输入边索引装载；已验证旧两窗排版继续工作，完成 PDF 渲染检查。这些是绘图与读取验证，不是新 detector 实验结果。

连续紧凑版位于上述目录的 `continuous/`，仍保留 21 个不同误报节点，将一个重复的 Firefox 示例省略后显示 37 个不同 UUID。四窗从左到右排列，共同文件和进程在边界附近合并显示；节点面积放大，画布由 20×20.5 英寸调整为 22×10 英寸，文字保持 16/14 点。相邻窗的一跳子图分别共享 9、6、1 个 UUID；攻击标注节点分别为 4、4、1 个。第 97→98 窗共享 pass_mgr、passwordfile.dat 等；第 98→99 窗共享 dash、gtcache 进程及同一网络连接；第 99→100 窗只共享 ld.so.cache。蓝色对应线和节点描边表达实体身份，不能将最后这个公共库文件解释为直接攻击因果链。紧凑版经原有读取接口和真实数据 CLI 核对，四窗显示的活动次数分别为 260、79、120、102，旧两窗排版仍可绘制。

### 窗口溯源图（真实节点与有向事件连接）

```bash
python -m apt_detection_agent.utils.pics window-graph \
  --datasets_name theia_e3 --prepare_path 26112802 --start-window 8
```

本入口默认只画一个窗口；可用 `--window-count` 选择多个连续窗口。其余图种类默认窗口数量不变。每个实际端点 UUID 一个节点，绿色圆点／红色大三角表示真实标签，黄色光晕表示 NODLINK 节点异常预测。节点位置使用 NetworkX `spring_layout`，只接收真实连接拓扑，不读取标签或异常标记；不再将红绿点人为分带。布局使用无向、无权拓扑计算力导向位置，图中的箭头保持原图事件的有向端点关系，自环用灰色圆圈表示。灰色边只表示观察到的连接，不因端点标签而被当作活动级异常。

读取复用共享 `graph_input` 的批量查询、原始索引映射和回放筛选。在内存 DuckDB 中一次物化所选事件，后续关系聚合和事件 CSV 导出复用该表，不重复扫描 Parquet。在项目既定有效事件范围内保留全部窗口节点、事件、关系类型和自环，不按美观度抽样。数据图按 `(src_uuid, dst_uuid, relation)` 聚合重复事件并保存 `event_count`；绘图时同一个有向端点对共用连接线，不同关系和重复事件不会被误作独立空间位置。所选有效事件逐行完整导出，节点数、事件总数、带类型关系数和可视连接数分别保存，不能将连接线条数当作事件数。

输出目录为 `outputs/theia_e3/pics/26112802/nodlink/window-graph/000008-001/`：

- `win-000008.pdf`：完整窗口溯源图，低饱和度节点与淡灰连接，文字为矢量，密集图形层栅格化。
- `win-000008-nodes.csv`：节点显示编号、完整 UUID、类型、图布局坐标及两个状态标记。
- `win-000008-relations.csv`：各有向节点对的关系类型及事件次数。
- `win-000008-events.csv`：全部原始事件 UUID、源行索引、事件纳秒、两端 UUID 和操作类型，保留重复事件。
- `counts.csv`：逐窗节点状态计数、范围外预测数量及各粒度边数量。

`--layout-iterations` 控制布局迭代数，更多迭代会增加计算量；大型窗口的完整图可能较密，不代表可以逐条辨认所有路径。默认不绘制文字标签，避免数千节点被文字遮挡；`--node-labels` 显示 `n编号:类型`，通过节点 CSV 回查 UUID；`--edge-labels` 显示关系类型与事件次数，适合较小图。该入口不调用 GPU、检测器或模型训练，也不需要重新 eval；不修改源图、标签或预测。

### 窗口节点存在图（每窗每节点一个点，无时间轴）

默认绘制第 8–12 个检测器发布窗口，每窗保存一张节点存在图。一个点表示该 UUID 在当前窗口的有效图事件中出现过；同一节点无论参与多少次事件、跨多少分钟或出现在自环两端，都只画一次。不同窗口各自去重，不跨窗口合并。图中没有时间轴或分钟分组，也不再按活动次数重复绘点。

绿色圆点、明显放大的红色三角形分别表示独立标签中的 benign 与 malicious，黄色光晕表示 NODLINK 将该节点判为异常。绿色采用评价口径，即活动节点中未标为 malicious 的节点，不能声称逐一确认了真实 benign。当前 NODLINK 的结果是节点级异常预测；光晕不表示该节点参与的每条活动都异常，也不表达异常发生的精确时刻。未在当前窗口图中出现的预测节点不画，其数量单列在 `counts.csv` 的 `predicted_outside_window`。

位置仅用于排版：按“普通绿色 → 异常绿色 → 异常红色 → 普通红色”从下往上分带，异常成员位于红绿交界处，每个异常节点加淡黄色光晕，相邻光晕自然重叠。坐标由项目种子和窗口编号驱动的独立随机生成器固定生成，各类内部按排序后的 UUID 分配；不修改模型或全局随机状态。为使稀少的红点可见，各带分配可读空间，带宽不表示数量比例。图中明确注明这些位置和分带不编码时间、相似度或数量，不是 t-SNE、聚类结果或检测器学出的表示；不能用上下分离证明模型的类别可分性。图例显示真实节点计数，红三角不会随总节点数增加而缩小。

节点集合来自 `data/datasets/<dataset>/` 已处理的 Parquet 测试图，批量查询复用 `DatasetAdapter` 的原始索引映射、关系白名单、源日期开区间和回放窗口左闭右开边界；使用带窗口编号的 `UNION` 对两端 UUID 去重。共享 `artifacts/shared/graphs/graph.sqlite` 只包含正常 train/validation，不能作为测试窗口节点总体。标签复用 `load_ground_truth`，异常成员复用 `predictions/nodlink/scores.json` 的对应窗口分片及 `is_anomalous` 原生选择，不重新计算阈值，不需要重跑 detector eval。

在现有容器内激活外层 `.venv` 后，从 `src/` 执行：

```bash
python -m apt_detection_agent.utils.pics window-nodes \
  --datasets_name theia_e3 --prepare_path 26112802
```

可用 `--start-window` 和 `--window-count` 指定连续窗口；本图已移除 `--time-bin-seconds`，命令不再传分钟参数。输出位于 `outputs/theia_e3/pics/26112802/nodlink/window-nodes/000008-005/`，包含 `win-000008.pdf` 至 `win-000012.pdf`、同名节点 CSV 及一份 `counts.csv`。节点 CSV 保存 `node_uuid`、`display_x`、`display_y`、`malicious`、`anomalous`，坐标只是排版坐标；`counts.csv` 每窗一行，保存节点总数、标签与异常成员的节点数，所有计数均为窗口内去重 UUID 数，不是活动次数。只保存 PDF 图像；文字保留矢量，密集点与光晕以 300 dpi 栅格化控制文件体积。重跑覆盖这组图片与节点清单，来源图、标签和评分保持只读。产物目录从 `configs/paths.yaml` 的输出根派生，结构见 [仓库结构](repository-layout.md#实验目录)。

### 可选：逐窗 t-SNE

```bash
python -m apt_detection_agent.utils.pics window-tsne \
  --datasets_name theia_e3 --prepare_path 26112802
```

默认第 8–12 窗分别独立拟合 t-SNE、各输出一张 PDF，不需要重跑 `test eval`。每窗每个活动 UUID 一个点，覆盖进程、文件和网络节点；绿色小圆点表示评价口径下的 benign，较大的红色三角形表示 malicious，被 NODLINK 判为异常的节点加淡黄色光晕，相邻光晕自然重叠，不使用包络或密度轮廓。图中不展示分类矩阵。外边距、标题和图例采用紧凑布局，坐标范围按实际点集收紧，保留降维本身的簇间空隙。

已有同名 CSV 时，只修改样式可用 `--redraw-only`，直接复用保存的坐标及标签、异常成员重绘，不读取原图、不重跑 t-SNE，也不改写 CSV：

```bash
python -m apt_detection_agent.utils.pics window-tsne \
  --datasets_name theia_e3 --prepare_path 26112802 --redraw-only
```

标记大小采用固定视觉尺寸，不随节点总数缩小；恶意点使用明显更大的红三角、白色细边并最后绘制，图例同时给出 benign、malicious 和异常节点数量。字体使用普通字重，避免请求 DejaVu Sans 不具备的 medium 字重。完全重合的坐标仍会叠在一起，不能凭可见点数反推节点数量；不通过人为移动坐标填充簇间空白。

降维输入是从原图提取的通用节点统计特征，不是 NODLINK 的 VAE 进程行为 embedding：节点类型采用共享 `NODE_TYPES` 的 one-hot，每种共享关系分别统计入、出事件数，另统计不同入、出邻居数量。关系列表复用 `source_relations`；事件和邻居数先 `log1p`，再在当前窗口标准化，类型 one-hot 保持原值。特征不含真实标签、异常分数或异常标记；标签和 NODLINK `is_anomalous` 只用于最终点形、颜色及光晕，不参与降维。不能将这些图描述为 NODLINK 内部表示的可分性实验。

每窗使用项目种子独立拟合，`--perplexity` 和 `--max-iter` 控制 t-SNE 参数，具体约束沿用 scikit-learn。横纵轴均为降维位置，不表示时间、节点数量或异常分数；不同窗口之间的簇位置没有坐标对齐关系。输出位于 `outputs/theia_e3/pics/26112802/nodlink/window-tsne/000008-005/`，包含 `win-000008.pdf` 至 `win-000012.pdf`，各自附同名 CSV，保存 `node_uuid`、二维坐标、`malicious` 和 `anomalous` 成员关系。只导出 PDF 图像；密集点与光晕层栅格化控制文件体积，文字保留矢量。

本地使用人工 Parquet 小图验证节点集合与 `DatasetAdapter.iter_scan` 一致，覆盖标签、异常标记和窗口内 UUID 去重；节点存在图的排版还复用了此前取得的真实 8–12 窗节点清单。溯源图在项目固定的 NetworkX 3.4.2 下核对全部事件行、方向、关系类型、重复次数、自环、反向边、同端点多关系及 CSV 输出，并运行了标签开启的 PDF 排版检查。默认单窗和原有图种类默认五窗的 CLI 行为分别验证。尚未在服务器运行真实窗口的溯源图；人工测试图不作为实验结果。

## 按方法训练

```bash
bash scripts/run_detectors.sh \
  --datasets_name theia_e3 --detector_name velox --gpu 6 --exp_name 26112802
```

数据集、方法、GPU 和实验名必填；方法为 `velox`、`orthrus`、`nodlink` 或 `ocr_apt`。同一次调用内部顺序处理指定数据集，不创建训练进程池。`--gpu 6` 指定服务器物理卡 6；进程只暴露该卡，内部使用逻辑 cuda:0。CPU 和词向量线程分别由 `configs/execution.yaml` 配置。

先完成共享准备，再在不同 tmux 中选择不同方法和可用 GPU。方法产物、日志和锁分开，共享输入复用。缺少共享输入时，训练提示先运行数据准备脚本。已完成方法直接复用；中断的方法可以重新指定后运行，但不提供训练 epoch 级恢复，不能把重启未完成方法说成续接其优化器。

```bash
tmux new -s apt-velox
bash scripts/run_detectors.sh --datasets_name theia_e3 --detector_name velox --gpu 6 --exp_name 26112802
# 按 Ctrl+b，松开后按 d；返回用 tmux attach -t apt-velox。
```

查看状态无需 GPU 参数：

```bash
bash scripts/run_detectors.sh status --datasets_name theia_e3 --detector_name velox --exp_name 26112802
```

训练方法及阈值来源见 [Detector 协议](detector-experiment-protocol.md)。训练不执行测试推理，也不计算标签指标。

## 独立检测测试与 Agent

```bash
bash scripts/eval_det_base.sh --datasets_name theia_e3 --exp_name 26112802 --detector_name velox --gpu 6
bash scripts/run_agent.sh prepare --datasets_name theia_e3 --prepare_path 26112802 --exp_name 26112802 --model glm-5.3
bash scripts/run_agent.sh run --datasets_name theia_e3 --prepare_path 26112802 --exp_name 26112802 --detector-gpu 6
bash scripts/eval_agent.sh --datasets_name theia_e3 --prepare_path 26112802 --exp_name 26112802
```

共享图和 detector 继续保存在 `outputs/<datasets_name>/<prepare_path>/`；调查结果独立写入 `outputs/<datasets_name>/agent/<exp_name>/`。`prepare_path` 是必填准备目录名，不是绝对路径。

运行必须按角色显式指定物理卡号：本地模型使用 --llm-gpu，原生检测器使用 --detector-gpu；API 模型不接受 --llm-gpu。启动脚本保留已有可见设备限制，轻量入口在导入 CUDA 依赖前设置进程范围。每个检测器子进程只看见自己指定的卡，父进程不会因快照或清缓存访问检测器卡。prepare 中的设备只作为冻结来源身份，run 参数只覆盖本次执行设备，不改任务、模型、产物身份。GLM 分词器仍从已上传的 @model_root/llm-models/glm-5.3-tokenizer 读取，API 密钥仍通过 ZHIPU_API_KEY 提供。

先完成本次配置启用的 detector。`prepare` 只准备 Agent 任务，`run` 才启动调查；模型凭据由对应环境变量提供。Agent 的 detector 并发仍读取 detector_inference.workers，实际运行设备由本次 --detector-gpu 指定，不从 LLM 或训练角色回退。

## 历史实验恢复

旧 JSON 协议实验使用独立归档的精确历史源码恢复，不能直接用当前原生工具调用源码续跑。当前新实验启动和设备选择命令见文末“2026-12-02 五个独立 tmux”。历史模型路径 Qwen3.8-27B 不代表本次 Qwen3.5-27B。

## 从头调查与线索缓存复用

当前版本不保存 Agent 或 mini-agent 调查检查点，已删除 --resume、--source-run 和 --from-window。进程中断后从第1窗重跑；保留失败现场时使用新实验名。完整结果仍按配置和实际设备复用。

```bash
bash scripts/run_agent.sh prepare \
  --datasets_name theia_e3 --prepare_path 26112802 --exp_name cached_first3 --model glm-5.3 \
  --reuse-detectors-from ../outputs/theia_e3/agent/source_run --window-count 3
bash scripts/run_agent.sh run --datasets_name theia_e3 --prepare_path 26112802 --exp_name cached_first3
```

该方式从空调查开始，只复用检测器缓存；源缓存仍被引用，不能删除。轨迹及 SFT/RL 关系见 [学习流程](sft-rl.md)。

## 产物与发布

配置正文只在 `results/<method>/config.yaml` 保存；部署清单引用该文件。四种方法的 `fit.json` 保存训练划分、选模规则和选定轮次，`resources.json` 保存实际统计。检测器任务记录开始时间，不使用 SHA 任务编号，也不保存 Git commit、源码清单或特征摘要审计。

交互终端原位刷新进度，后台按配置间隔记录。共享导出区分数据集、划分和日期；训练区分方法、类型和 epoch。启动或小样本链路验证不等于真实全流效果已验证。

本地代码、说明和脚本统一提交 `main`；当前 `docs/` 随代码发布，历史 `docs/archive/` 忽略。服务器业务源码应在启动前同步，不对正在运行的任务热改。

训练原位显示当前 epoch 的 batch 进度和最近 batch loss，不逐轮保留结束摘要。正常校准单独显示进度，完成后报告实际阈值、来源和规则。没有已知总数的迭代器只报已处理数量与耗时，不显示 `0%`、`?` 或虚假的剩余时间。

独立测试可在四个 tmux 中分别执行同一脚本，将 `--detector_name` 依次设为 `velox`、`orthrus`、`nodlink`、`ocr_apt`；每条命令均显式提供 `--gpu 6`。无需四份配置文件。每个进程只装载指定方法，测试协调开销写入该方法的 `resources.json`，不覆盖其他方法；Agent 的四路并发配置不变。

## 模型配置、重试与统一消息

`configs/agent.yaml` 只管理模型无关的调查配置，`configs/models.yaml` 管理模型接入和容量元数据。prepare 可用 `--models-config` 选择模型注册表；轨迹 generate、batch 使用同一注册表。新实验预算统一为Agent配置中的262144总容量，先预留1024，再按调查20%／摘要5%分配输出，输入为对应剩余部分，不被模型宣称容量放大。

API 每次请求等待 60 秒，首次失败后最多额外重试 10 次，退避从 5 秒按倍率 2 增长、最多 30 秒；参数只在 `defaults.api` 维护。重试属于同一次模型调用，不执行工具、不增加调查 step；成功响应保留原始结果和解析对象，失败尝试记录在响应元数据中。认证、权限、参数和额度耗尽不重试。终端打印错误正文、业务码、请求标识及重试进度；详情仍保存到轨迹。

调查消息固定为 system 协议加 user 上下文，字段按 role、content 排列。`agent/model_adapter.py` 统一官方聊天模板调用、API 请求参数、响应解析及训练 assistant 消息转换：Context 复用 chat_messages，API 与本地策略复用请求转换、模板调用及解析，SFT 导出与 ms-swift rollout 共用 training_messages。供应商的 reasoning_content 保持原名，训练转换保留思考和正式回答边界。每次实际输入完整保存；原始卡片和展示视图保持现有内存复用方式，不为文件去重引入热路径重读。没有记忆操作时不调用或记录空事务，工具限额从冻结运行配置读取。模块重命名后，所有调用方和文档使用同一个文件名，不保留旧名转发文件。

## 服务器代码替换与运行资源保留

本地和学校服务器共用同一份源码、配置和默认值，`configs/` 与其他发布文件一同覆盖，不再保留服务器独立修改的配置副本。可发布内容统一在 `src/`；Git 元数据、根忽略规则和本地协作要求留在仓库根目录。环境、缓存、数据集及实验产物留在外层，不放进可替换源码树。

```text
APTDetectionAgent/
├── src/                     完整发布单元：源码、配置、脚本、文档、许可证、公开元数据
├── .venv/                   检测器/Agent 已配置环境
├── .env                     凭据，继续由现有激活配置加载
├── .cache/                  下载和工具缓存
├── data/                    数据集、SFT 语料和 RL 片段
├── outputs/                 准备资源和实验产物
└── punkt_tab.zip 等         服务器已有资源，保持原位
```

`src/configs/paths.yaml` 的 `root: ..` 指向外层运行根目录；metadata 的位置由同一文件的 `data.metadata` 指定，解释器、数据集和 outputs 也按该 root 解析。model_root 仍按运行根目录解析，保留原模型目录关系。只在这里维护路径，本地与服务器均按相对布局工作，无需各自保存一份默认配置。脚本的默认环境是 `src/` 上一级的 `.venv`，`PYTHON` 仍可显式指定解释器。

日常更新使用下文[“每次从本地上传完整 src”](#1-每次从本地上传完整-src)的唯一上传命令：打包当前已保存的工作区内容，包含已暂存、未暂存及未忽略的新增文件，无需先提交。当前 `.gitignore` 生效；已删除或已改名的旧文件不再进入归档，并在服务器 src 内同步删除。临时索引不会改变真实 Git 暂存区、HEAD 或分支。

`-I` 强制传输全部发布文件，避免大小和修改时间相同时跳过实际内容不同的文件。不要把目标改为整个 APTDetectionAgent，也不要向归档里加入 `.venv`、`.env` 或产物。源码更新前结束相关任务；旧实验原始产物和精确历史源码继续保留，不用新版代码原地恢复旧协议实验。原先外层遗留的旧源码和配置不会被此同步删除；从 `src/` 启动，检测器工作进程也从当前源码目录导入，不再使用旧入口。外层旧文件若仍被历史产物引用，不在此次迁移中清理。

容器内继续使用原挂载对应的项目路径。若外层仍是 `/workspace/APTDetectionAgent`：

```bash
cd /workspace/APTDetectionAgent
source .venv/bin/activate
cd src
bash scripts/run_agent.sh prepare \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm-5-3_test_26113002 --model glm-5.3
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm-5-3_test_26113002
```

这只是部署和启动说明，不会自动修改服务器或更新其 Python 环境。

## 统一环境迁移与双实验

以下流程统一使用 `.venv`。学校服务器可访问国内网络，但不能依赖 GitHub 等境外站点：普通依赖走已实测的国内镜像，境外专用包才在本地准备并上传；模型 API 单独做端点连通性测试。2026-11-30 只读核对的服务器信息及兼容边界见 [sft-rl.md](sft-rl.md#统一配置与命名)。本节是待执行命令，不表示服务器已经迁移或通过 GPU/模型测试。依赖采用已固定的组合，不执行不受约束的 latest 升级；Torch 2.10.0 来自当前 vLLM 0.19.1 的依赖要求。现有 550 驱动满足 CUDA 12.x 小版本兼容最低要求，但实际 PTX/JIT 路径必须通过下述测试；若失败，停止并让管理员处理驱动，不修改共享驱动或全局 CUDA。

### 1. 每次从本地上传完整 src

在 Mac 的本地终端完整粘贴执行，从 `bash <<'UPLOAD'` 到最后的 `UPLOAD`。显式使用 Bash，不依赖 zsh 交互注释设置。编辑器先保存文件；命令会把**当前工作区 src**中未被当前 Git 忽略规则排除的内容上传，包含已暂存、未暂存修改和新增文件，**无需 git commit 或 git push**。`git archive HEAD:src` 只包含最后一次提交，不能用于这类日常同步。更新前结束自己正在使用此源码或 `.venv` 的实验。

```bash
bash <<'UPLOAD'
set -euo pipefail
cd /Users/llliiix/APTDetectionAgent
ARCHIVE=$(mktemp /tmp/APTDetectionAgent-src.XXXXXX)
UPLOAD_INDEX=$(mktemp /tmp/APTDetectionAgent-index.XXXXXX)
trap 'rm -f -- "$ARCHIVE" "$UPLOAD_INDEX" "$UPLOAD_INDEX.lock"' EXIT
rm -- "$UPLOAD_INDEX"

GIT_INDEX_FILE="$UPLOAD_INDEX" git add -A -- src
SNAPSHOT=$(GIT_INDEX_FILE="$UPLOAD_INDEX" git write-tree)
git archive --format=tar "$SNAPSHOT:src" > "$ARCHIVE"

scp "$ARCHIVE" yuxin-lexin@182.44.36.83:/data1/lexinLi/APTDetectionAgent/APTDetectionAgent-src.tar
ssh yuxin-lexin@182.44.36.83 'bash -se' <<'REMOTE'
DEPLOY_ROOT=/data1/lexinLi/APTDetectionAgent
STAGED_CODE=$(mktemp -d)
trap 'rm -rf -- "$STAGED_CODE"' EXIT
tar -xf "$DEPLOY_ROOT/APTDetectionAgent-src.tar" -C "$STAGED_CODE"
mkdir -p "$DEPLOY_ROOT/src"
rsync -aiI --delete "$STAGED_CODE/" "$DEPLOY_ROOT/src/"
rm -f -- "$DEPLOY_ROOT/APTDetectionAgent-src.tar"
REMOTE
UPLOAD
```

容器内当前配置位于 `/workspace/APTDetectionAgent/src/configs/paths.yaml`；外层遗留的 `configs/paths.yaml` 不是当前源码入口。已经 prepare 的实验在 outputs 中保存了独立配置快照，上传不改写它；要采用新路径，用新实验名重新 prepare，再 run。

只在 `src/` 删除旧文件和替换配置。外层 `.venv`、`.env`、`.cache`、数据和 outputs 都不被同步删除；本地临时归档、索引和服务器上传归档会清理。命令不提交或推送 Git；使用临时索引写入可复用的 Git 对象与树，原暂存内容保留。若宿主机返回 src 权限不足，先处理本项目目录的写权限，不扩大删除范围或更改别人的目录。

### 2. 进入指定容器并备份环境（迁移仅执行一次）

在服务器终端执行：

```bash
ssh yuxin-lexin@182.44.36.83
sudo /usr/bin/docker exec -it --user 0 --workdir /workspace lexin_docker /bin/bash
```

以下都在容器内执行。先停止自己旧版本的 Agent/训练作业；不要停止其他人的任务。备份保留原环境和激活时自动读取 `.env` 的配置。

```bash
cd /workspace/APTDetectionAgent
ENV_BACKUP="$PWD/.venv.backup-$(date +%Y%m%d-%H%M%S)"
cp -a .venv "$ENV_BACKUP"
printf '环境备份：%s\n' "$ENV_BACKUP"
source .venv/bin/activate
unset CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.free --format=csv
```

不要把备份当作另一个可直接运行的虚拟环境；其入口仍绑定原路径。恢复时先结束自己的项目进程，再把失败的 `.venv` 移到新的备份名，将上述完整备份放回 `.venv`，使用新终端重新激活。

### 3. 从 Mac 上传三个境外依赖包

学校服务器可以访问国内网络，但不能依赖 GitHub 等境外站点。2026-11-30 已在指定容器实测：清华、阿里、中科大 PyPI 镜像均返回 200；清华镜像中 ms-swift 4.6.1、FlashAttention 2.8.3.post2、causal-conv1d 1.7.0 的对应文件地址也返回 200。

因此正常流程使用国内镜像，不构建本地 Docker 镜像、不制作全量离线包。保留已安装的项目 CUDA 12.8、Torch 2.10.0+cu128 及 pt210cu128 PyG。此前安装失败是 nostril 的 GitHub 克隆失败；原环境里的 nostril 虽仍为 1.2.0，仍需从 requirements 中消除克隆地址，避免再次触发 Git。

本地 `.cache/server-install/` 已准备好以下三个包，共约 15 MB：固定提交构建的 `nostril-1.2.0-py3-none-any.whl`、Linux/Python 3.11 的 torchaudio 2.10.0+cu128、torchvision 0.25.0+cu128。后两项的 `+cu128` 专用版本不依赖国内镜像提供。nostril 的 wheel 是纯 Python 通用包，其余两个明确使用 Linux x86_64 wheel，不能替换为 Mac wheel。

**当前这次恢复，只在 Mac 本地执行下面的上传块即可。** 不需要再安装或启动 Docker，不用重做环境备份与 CUDA 安装。

```bash
(
set -euo pipefail
cd /Users/llliiix/APTDetectionAgent
tar -C .cache/server-install -cf .cache/APTDetectionAgent-install-fix.tar .
scp .cache/APTDetectionAgent-install-fix.tar \
  yuxin-lexin@182.44.36.83:/data1/lexinLi/APTDetectionAgent/APTDetectionAgent-install-fix.tar
)
```

<details>
<summary>只有本地这三个包不存在时，才执行以下准备命令</summary>

以下下载和 nostril 纯 Python 构建均在可访问境外网站的 Mac 执行。临时准备环境留在 `.cache`，不会更改服务器 `.venv`；CUDA 扩展不在 Mac 编译。

```bash
(
set -euo pipefail
cd /Users/llliiix/APTDetectionAgent
mkdir -p .cache/server-install .cache/nostril-source
python3 -m venv .cache/package-preparer
PREP="$PWD/.cache/package-preparer/bin/python"
"$PREP" -m pip install wheel 'setuptools>=77.0.3,<81'
"$PREP" - <<'PY'
from pathlib import Path
import subprocess
import sys

requirements = Path('src/requirements.txt').read_text().splitlines()
line = next(line for line in requirements if line.startswith('nostril @ git+'))
commit = line.rsplit('@', 1)[1]
archive = Path('.cache/nostril-source') / f'nostril-{commit}.zip'
if not archive.exists():
    subprocess.run(['curl', '-fL', '--retry', '3', '--connect-timeout', '30', '-o', str(archive), f'https://codeload.github.com/casics/nostril/zip/{commit}'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--no-index', '--no-deps', '--no-build-isolation', '--wheel-dir', '.cache/server-install', str(archive)], check=True)
rows = [line for line in Path('src/requirements-learning.txt').read_text().splitlines() if line.startswith(('torchaudio==', 'torchvision=='))]
subprocess.run([sys.executable, '-m', 'pip', 'download', '--no-deps', '--only-binary=:all:', '--python-version', '3.11', '--implementation', 'cp', '--abi', 'cp311', '--platform', 'manylinux_2_28_x86_64', '--index-url', 'https://download.pytorch.org/whl/cu128', '--dest', '.cache/server-install', *rows], check=True)
PY
)
```

准备成功后执行上面的上传块。

</details>

### 4. 服务器使用国内镜像恢复安装

在指定学校容器内一次粘贴执行。命令只改本项目 `.venv` 和 `.cache`；保留原备份，不重复卸载已正确安装的 Torch/PyG。已有激活配置会加载项目 CUDA 12.8。

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
mkdir -p .cache/server-install
tar -xf APTDetectionAgent-install-fix.tar -C .cache/server-install

# 展开三层依赖文件，替换 Git 依赖，并去掉境外索引和 find-links。
python - <<'PY'
from pathlib import Path

packages = Path('.cache/server-install').absolute()
nostril = packages / 'nostril-1.2.0-py3-none-any.whl'
if not nostril.is_file():
    raise FileNotFoundError(nostril)
pending = [Path('src/requirements-learning.txt')]
seen, rows = set(), []
while pending:
    path = pending.pop()
    if path in seen:
        continue
    seen.add(path)
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('-r '):
            pending.append(path.parent / line[3:].strip())
        elif line.startswith(('--index-url', '--extra-index-url', '--find-links')):
            continue
        elif line.startswith('nostril @ git+'):
            rows.append(str(nostril))
        else:
            rows.append(line)
Path('.cache/requirements-school.txt').write_text('\n'.join(rows) + '\n')
PY

INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
PACKAGES="$PWD/.cache/server-install"
python -m pip install -i "$INDEX" wheel packaging ninja 'setuptools>=77.0.3,<81' 'cmake>=3.26.1'
python -m pip install --no-index --no-deps --force-reinstall "$PACKAGES/nostril-1.2.0-py3-none-any.whl"

# 源码编译使用服务器已有项目 CUDA，跳过扩展构建器对 GitHub wheel 的探测。
export TORCH_CUDA_ARCH_LIST=8.0
export FLASH_ATTN_CUDA_ARCHS=80
export FLASH_ATTENTION_FORCE_BUILD=TRUE
export CAUSAL_CONV1D_FORCE_BUILD=TRUE
export MAX_JOBS=8
export NVCC_THREADS=2
python -m pip install -i "$INDEX" --find-links="$PACKAGES" --prefer-binary --no-build-isolation \
  -r .cache/requirements-school.txt
python -m pip check
python -c 'import nostril; print("nostril 导入通过")'
)
```

`requirements-school.txt` 是临时安装输入，不是第二份版本配置；包版本仍从原 requirements 派生。国内镜像提供普通包和扩展源码，本地目录提供 nostril 和两个专用 CUDA wheel；服务器不会再执行 nostril 的 GitHub 克隆。FlashAttention、causal-conv1d 在服务器本地编译，可能耗时，命令未退出前等待，不因暂时没有新日志重复启动。

若清华镜像临时异常，可将同一命令块中的 INDEX 换成已实测可访问的 `https://mirrors.aliyun.com/pypi/simple/`。不改版本，不全局修改 pip 配置，不建议在服务器重试 GitHub。其他境外专用包缺失时，只为该包本地准备并上传，不把整个环境改成全离线构建。

安装和 pip check 成功后继续第 5 节。若报 CUDA 构建错误，保留具体错误再定位；国内网络可用不等于 CUDA 编译或完整训练已验证。

依据：[FlashAttention 关闭 GitHub wheel 探测的构建开关](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post2/setup.py)、[causal-conv1d 对应构建开关](https://github.com/Dao-AILab/causal-conv1d/blob/v1.7.0/setup.py)。

#### 4.1 pip check 只剩 decord 平台标签错误

若唯一剩余输出为 `decord 0.6.0 is not supported on this platform`，对应官方 Linux wheel 的文件名为 `py3-none-manylinux2010_x86_64`，但内部 WHEEL 标成 `cp36-cp36m-manylinux2010_x86_64`。2026-11-30 已核对国内镜像文件与 PyPI 官方 SHA256 一致，服务器 Python 3.11 的 `import decord` 正常；modelscope、qwen-vl-utils 依赖它，不应直接删除。以下对同一版本重打包修正元数据，代码与 libdecord.so 保持不变；wheel pack 重新生成 RECORD 哈希，不直接修改已安装包的标签来掩盖错误。

在服务器容器已激活的项目环境执行一次：

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
mkdir -p .cache/decord-tag-fix/{original,unpacked,fixed}
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple wheel
python -m pip download -i https://pypi.tuna.tsinghua.edu.cn/simple \
  --no-deps --only-binary=:all: -d .cache/decord-tag-fix/original decord==0.6.0
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile

root = Path('.cache/decord-tag-fix')
work = root / 'unpacked/decord-0.6.0'
with ZipFile(root / 'original/decord-0.6.0-py3-none-manylinux2010_x86_64.whl') as archive:
    archive.extractall(work)
metadata = work / 'decord-0.6.0.dist-info/WHEEL'
metadata.write_text(metadata.read_text().replace('Tag: cp36-cp36m-', 'Tag: py3-none-'))
PY
python -m wheel pack --build-number 1 -d .cache/decord-tag-fix/fixed \
  .cache/decord-tag-fix/unpacked/decord-0.6.0
python -m pip install --no-index --no-deps --force-reinstall \
  .cache/decord-tag-fix/fixed/decord-0.6.0-1-py3-none-manylinux2010_x86_64.whl
python -m pip check
)
```

修复成功应输出 `No broken requirements found.`，然后继续第 5 节。此修复只针对上述已核对的同一 wheel，不适用于任意二进制 ABI 不兼容，也不替代 CUDA 或模型测试。依据：[decord 的 ctypes 加载方式](https://github.com/dmlc/decord/blob/v0.6.0/python/decord/_ffi/base.py)、[wheel pack 会重建 RECORD](https://wheel.readthedocs.io/en/stable/reference/wheel_pack.html)。

#### 4.2 PyG 提示 GLIBC_2.32 not found

容器 glibc 为 2.31，而实际下载的 pt210cu128 预编译扩展需要 GLIBC_2.32；其 `linux_x86_64` 文件名并不承诺兼容 glibc 2.31。仅匹配 Torch/CUDA 版本不足以保证此 wheel 可用。保留系统 glibc 和已安装 Torch，在同一服务器用项目 CUDA 12.8 编译两个扩展。

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
unset CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_HOME="$PWD/.cuda-12.8"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.0
export FORCE_CUDA=1
export MAX_JOBS=8
nvcc --version

# 必须使用源码，不复用已知不兼容的预编译包或 wheel 缓存；不更换 Torch 和其他依赖。
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  --no-cache-dir --no-binary=torch-scatter --no-build-isolation --no-deps --force-reinstall \
  torch-scatter==2.1.2
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  --no-cache-dir --no-binary=torch-sparse --no-build-isolation --no-deps --force-reinstall \
  torch-sparse==0.6.18
python -m pip check
)
```

编译可能耗时；两项安装完成后执行第 5 节实际 CUDA 运算。不升级系统 glibc，不复制其他系统的 libc.so.6，也不再覆盖安装原来的 pt210 预编译 wheel。源码编译版不一定带 `+pt210cu128` 版本后缀，实际 CUDA 计算通过才是验证依据。`FORCE_CUDA=1` 来自 [scatter](https://github.com/rusty1s/pytorch_scatter/blob/2.1.2/setup.py) 与 [sparse](https://github.com/rusty1s/pytorch_sparse/blob/0.6.18/setup.py) 官方构建入口。

### 5. CUDA、PyG 和训练扩展预检

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
unset CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cd src
python - <<'PY'
from importlib.metadata import version
import torch
from torch_scatter import scatter
from torch_sparse import SparseTensor
import gensim
import swift
import flash_attn
import fla
import causal_conv1d
import trl
from flash_attn import flash_attn_func
from causal_conv1d import causal_conv1d_fn

for name in ('torch', 'torch-geometric', 'torch-scatter', 'torch-sparse', 'numpy', 'gensim', 'transformers', 'ms-swift', 'vllm'):
    print(name, version(name))
for gpu in (4, 5, 6):
    torch.cuda.set_device(gpu)
    device = f'cuda:{gpu}'
    x = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
    assert torch.isfinite(x @ x).all()
    index = torch.tensor([0, 1, 0], device=device)
    result = scatter(torch.ones(3, device=device), index, dim=0)
    assert result.tolist() == [2.0, 1.0]
    matrix = SparseTensor(row=index, col=torch.tensor([0, 1, 1], device=device), value=torch.ones(3, device=device), sparse_sizes=(2, 2))
    assert matrix.matmul(torch.ones(2, 1, device=device)).flatten().tolist() == [2.0, 1.0]
    torch.cuda.synchronize(gpu)
    print('CUDA/PyG 实际计算通过：', gpu, torch.cuda.get_device_name(gpu))
torch.cuda.set_device(4)
q = torch.randn(1, 32, 2, 64, device='cuda:4', dtype=torch.bfloat16)
assert torch.isfinite(flash_attn_func(q, q, q, causal=True)).all()
x = torch.randn(1, 16, 32, device='cuda:4', dtype=torch.bfloat16)
w = torch.randn(16, 4, device='cuda:4', dtype=torch.bfloat16)
assert torch.isfinite(causal_conv1d_fn(x, w)).all()
torch.cuda.synchronize(4)
print('FlashAttention 与 causal-conv1d 实际计算通过：GPU 4')
print('包导入和基础 CUDA 扩展检查通过；尚不代表完整训练已验证。')
PY
)
```

### 6. RL 后端短生成检查

下方`max_model_len=32768`仅为短生成预检限定服务容量，不能证明完整context可运行。当前Agent新实验默认总容量为256K，预算以`configs/agent.yaml`为准；旧预检参数不作为Agent默认值。

只在此测试进程及其子进程中把物理 GPU 4 映射为可见设备 0。vLLM 使用 spawn 时必须从可重新导入的真实文件启动，并将模型初始化放在 main 入口保护内；不能用 `python - <<'PY'` 直接运行，否则子进程会尝试读取不存在的 `<stdin>`。下面只在外层 `.cache` 生成临时预检文件，不增加公开源码。

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
mkdir -p .cache
cat > .cache/check_vllm_qwen.py <<'PY'
"""通过真实文件入口验证本地 Qwen 的 vLLM 短生成。"""

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from apt_detection_agent.agent.model_adapter import render_chat, template_options


def main():
    """加载本地权重并执行一次短生成；子进程导入时不再次创建引擎。"""
    model = '/workspace/llm-models/Qwen3.5-9B'
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    messages = [{'role': 'user', 'content': '请直接回答：连接正常。'}]
    prompt = render_chat(tokenizer, messages, template_options({}, False), tokenize=False)
    llm = LLM(model=model, dtype='bfloat16', max_model_len=32768, gpu_memory_utilization=0.5,
              max_num_seqs=1, limit_mm_per_prompt={'image': 0, 'video': 0})
    result = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=64))
    text = result[0].outputs[0].text.strip()
    assert text, 'vLLM 返回空结果'
    print('vLLM 实际生成通过：', text)


if __name__ == '__main__':
    main()
PY
cd src
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 \
VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 \
python ../.cache/check_vllm_qwen.py
)
```

出现“vLLM 实际生成通过”才算完成本项预检；短生成不等于 SFT/RL 优化步骤或完整实验已通过。`spawn` 文件入口要求见 [Python 官方说明](https://docs.python.org/3.11/library/multiprocessing.html#the-spawn-and-forkserver-start-methods)。若随后出现 PTX、驱动或其他 CUDA 内核错误，保留新的根因继续定位，不把它们归因于已修复的 stdin 问题，也不自行替换系统驱动、libcuda 或 glibc。

### 7. 当前模型预检与调查启动

旧的正文 JSON 模型预检已被原生工具调用替换。当前五组实验请使用文末“2026-12-02 五个独立 tmux”，不再执行旧的双 tmux 命令。环境迁移只做一次，不重复安装已配置依赖。

### 9. 新环境安装期间临时使用旧备份跑 GLM

2026-11-30 在指定容器只读确认备份 `.venv.backup-20261130-095848` 存在；其 Python 前缀与 torch 路径均属于备份目录，Torch 2.8.0+cu126、NumPy 1.26.4、Gensim 4.3.3 的导入和 GPU 5 的 scatter/sparse 实际运算已通过，当前命令入口和四个 detector deployment 路径可用。完整 Agent 实验未代为运行。备份没有 ms-swift/vLLM，本节只用于 GLM API 调查。

打开另一个连接到同一容器的终端，创建独立会话；不停止正在进行的安装：

```bash
tmux new-session -s apt_glm_oldenv
```

备份由 cp -a 创建，activate 中仍保存原 `.venv` 路径，不能通过 source 备份 activate 选择旧包。下面显式指定旧 Python 和四个检测器的旧解释器，使用 GPU 5 与独立实验名；当前 `.venv` 可继续安装。Python 和动态库目录来自备份，数据与源码仍使用当前项目，实验期间不要再覆盖正在使用的源码或删除备份。

```bash
bash <<'OLD_RUN'
set -euo pipefail
cd /workspace/APTDetectionAgent
OLD_ENV="$PWD/.venv.backup-20261130-095848"
export VIRTUAL_ENV="$OLD_ENV"
export PATH="$OLD_ENV/bin:$PATH"
export PYTHON="$OLD_ENV/bin/python"
set -a
source .env
set +a
unset CUDA_VISIBLE_DEVICES
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cd src
EXP_NAME="glm-5-3_oldenv_$(TZ=Asia/Shanghai date +%y%m%d_%H%M%S)"
printf '旧环境实验名：%s\n' "$EXP_NAME"

"$PYTHON" - <<'PY'
from apt_detection_agent.agent.experiments import model_settings
from apt_detection_agent.agent.factory import get_model
from apt_detection_agent.agent.model_adapter import chat_messages
from apt_detection_agent.utils.configuration import load_yaml

config = model_settings(load_yaml('configs/agent.yaml'), 'glm-5.3')
policy, builder = get_model(config)
response = policy.act({'messages': chat_messages('只返回一个 JSON 对象。', {'request': '请返回 {"ok": true}'}), 'max_output_tokens': 1024})
assert response.decision == {'ok': True}, response.decision
print('旧环境 GLM API 与 tokenizer 预检通过')
PY

bash scripts/run_agent.sh prepare \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name "$EXP_NAME" --model glm-5.3 \
  --detector-gpu 5 --detector-python "$OLD_ENV/bin/python"
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 --exp_name "$EXP_NAME"
OLD_RUN
```

按 Ctrl-b、d 脱离后任务继续运行。此实验使用旧依赖组合，以独立名称保存；与新环境实验比较时须保留该环境差异。安装与调查仍共享 CPU、内存和磁盘，可能互相减速。GLM 网络预检失败会停止，不创建后续调查。

第 5 节的多 GPU 计算测试需要先设置当前设备，再创建或使用该设备上的扩展张量；实际 DetectorWorker 在启动时也设置当前设备。仅传入 cuda:N 而不切换当前 CUDA 设备，旧扩展可能给出错误的 CSR 结果，不能据此判定备份损坏。

### 调查日志与模型请求失败

思考开关统一使用 `agent.yaml` 的 `defaults.context.tokenizer.chat_template_kwargs.enable_thinking`（默认 true）；调查、历史摘要、本地模板、SFT 和 RL 复用该设置，摘要不再单独关闭思考。模型专用参数转换集中在 `agent/model_adapter.py`。GLM-5.3 不接受关闭思考。

API 请求沿用统一等待和重试额度；包括历史摘要在内的模型请求最终失败后，以 `policy_error` 停止实验并保存失败响应，不继续调查。摘要内容格式不合格仍使用独立的摘要格式重试配置。每个调查决策在结束时输出一行工具、状态、耗时和实际输入/输出 token 数；凭据仍脱敏。告警操作只输出案件和操作，完整告警继续保存于轨迹和预测产物。

### 恶意节点口径与模型输出适配

`manage_alert.nodes` 只提交有证据支持恶意行为的节点；每个 reason 解释该节点的具体恶意行为及引用依据，与合理的良性解释区分。证据图中的全部实体、受害对象和普通工具不能仅因发生交互就加入 `predicted_malicious_nodes`；完整关系仍保存在原始证据和调查记忆中。system prompt、告警工具合同和历史压缩提示词使用同一口径。现有来源检查只核对证据归属，不宣称自动验证语义上的恶意性。

此处记录的是原 JSON 决策协议：接受完整 JSON 对象或单个完整 JSON 代码块。2026-12-02 起，当前调查使用原生工具调用，该决策解析入口已删除；代码块兼容只保留在原历史摘要 JSON 流程。

## 当前工具合同与组合消融

普通实验和消融统一直接提交结论与证据引用；结案／任务完成不再依赖笔记ID。新实验可在prepare或首次run重复传入--ablation，例如：

```bash
bash scripts/run_agent.sh prepare \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm_no_notes_tasks --model glm-5.3 \
  --ablation no_note_memory --ablation no_task_memory
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm_no_notes_tasks --detector-gpu 5
```

同一命令中的关闭项按AND组合，不是多个实验；实验网格用--variant选择预注册组合，其YAML每个variant包含ablations列表。每次调查的实际组件与思考设置写入冻结配置。普通Agent、轨迹generate/batch和RL rollout消费同一套组件语义。

本次结论参数与消融配置是新合同，不能把新源码直接覆盖旧实验历史源码后承诺原地恢复。旧实验按独立归档的精确历史源码读取／恢复；不新增旧commit白名单或兼容转发。服务器目前未部署这些改动，运行中的实验不受本地修改影响。

## 2026-12-02 原生工具调用

调查继续按当前状态视图运行，工具声明通过独立 tools 参数传入；每步只接收一个原生工具调用，不再接收正文 JSON 决策包或独立行动摘要。工具合同、参数业务校验、执行反馈和预算扣减规则保持不变。历史压缩继续返回原摘要 JSON。

API、本地 vLLM、tokenizer 计数、SFT 导出和 Swift RL 复用 model_adapter 中的工具与消息适配。轨迹记录当步工具声明，SFT 使用实际模型消息；RL 将当步工具声明传到训练编码，并保留实际生成 token 和 loss mask。新协议标识参与策略身份和语料检查，旧协议产物仍按精确历史源码使用。

## 2026-12-02 五个独立 tmux

本节用于工具输出合同修复后的全新重跑，实验名统一改为 26120202，tmux 名增加 _v2；保留旧 26120201 的失败轨迹、检查点和日志，不迁移旧哈希，不对旧实验执行当前源码的 prepare 或 run；恢复只使用归档的精确历史源码。先执行本页“每次从本地上传完整 src”，只同步 src，保持外层环境、凭据、数据、detector 准备产物和历史实验不变；上传前停止自己仍使用当前 src 的旧作业，历史实验继续使用归档源码。

服务器项目内只读核对确认：theia_e3 和 clearscope_e3 的 outputs/<数据集>/26112802/artifacts 均含现有 detector 产物。本次不重做 detector 训练或共享数据准备，Agent prepare 只是为新实验引用这些部署。用户确认新增 27B 宿主路径为 /data1/lexinLi/llm-models/Qwen3.5-27B，与旧 Qwen3.8-27B 不同；现有容器模型目录为 /workspace/llm-models。paths.yaml 的 model_root 相对于运行根目录解析，在容器中为 /workspace；9B 使用 models.student，27B 使用 models.qwen35_27b，GLM tokenizer 沿用该根目录的已上传资源。

| tmux | 数据集 | 模型 | LLM GPU | detector GPU |
| --- | --- | --- | --- | --- |
| apt_theia_glm53_v2 | theia_e3 | GLM-5.3 API | 无 | 6 |
| apt_theia_qwen9_v2 | theia_e3 | Qwen3.5-9B | 6 | 6 |
| apt_theia_qwen27_v2 | theia_e3 | Qwen3.5-27B | 5 | 5 |
| apt_clear_glm53_v2 | clearscope_e3 | GLM-5.3 API | 无 | 4 |
| apt_clear_qwen9_v2 | clearscope_e3 | Qwen3.5-9B | 4 | 4 |

五个会话分开监控。GLM 本身不使用 GPU；同卡 GLM 和 Qwen 调查各自的 detector 仍分别占用该卡。这里不承诺未实测的并发峰值显存或吞吐。

上传后从服务器进入现有容器，不安装或重建环境：

```bash
ssh yuxin-lexin@182.44.36.83
sudo /usr/bin/docker exec -it --user 0 --workdir /workspace lexin_docker /bin/bash
```

依次创建下面的会话并粘贴会话内命令。启动后用 Ctrl+b，再按 d 脱离，然后创建下一个；不要在旧 tmux 内嵌套创建。会话内用子 shell 的 set -e 保证 prepare 或模型预检失败就停止，检查失败不会启动 Agent。

check-model 从本实验保存的配置加载真实 tokenizer、模型、预算和全部工具声明，要求一次包含数组参数的原生 read_audit_events 调用，并验证原 summary JSON。它不执行工具、不启动 detector、不写入调查历史；本地服务在 finally 中关闭。预检阶段结果保存于 results/agent/model-check.json，vLLM 日志位于 runtime/agent/model-check/logs/vllm.log；正式 run 初始化会重置这部分 Agent 临时产物，因此失败时在启动 run 前查看，成功以控制台 model_check_passed 为准。正式服务日志为实验根目录的 logs/vllm.log。短生成成功只证明该预检链路，不等于完整调查或训练成功。

各会话先设置仅包含指定物理卡的外层白名单，CLI 再按角色缩小范围；Agent 协调进程无可见 CUDA 卡，vLLM 与每个 detector 子进程只见该角色的一张卡，内部编号为 cuda:0。prepare 的 nvidia-smi 硬件记录是一次只读查询，不创建 GPU 计算上下文；它列出卡信息不等于占用全部卡。

### apt_theia_glm53_v2

```bash
tmux new-session -s apt_theia_glm53_v2
```

在新会话内执行：

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6 APT_CUDA_ALLOWED_DEVICES=6
unset APT_CUDA_BOUND APT_CUDA_RNG_DEVICES
cd src
if [[ -z "${ZHIPU_API_KEY:-}" ]]; then
  read -rsp "ZHIPU_API_KEY: " ZHIPU_API_KEY
  echo
fi
export ZHIPU_API_KEY
if [[ ! -f ../outputs/theia_e3/agent/glm53_tc_26120202/results/agent/config.yaml ]]; then
  bash scripts/run_agent.sh prepare \
    --datasets_name theia_e3 --prepare_path 26112802 \
    --exp_name glm53_tc_26120202 --model glm-5.3 \
    --detector-gpu 6 --detector-python /workspace/APTDetectionAgent/.venv/bin/python
fi
bash scripts/run_agent.sh check-model \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm53_tc_26120202
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name glm53_tc_26120202 --detector-gpu 6
)
```

### apt_theia_qwen9_v2

```bash
tmux new-session -s apt_theia_qwen9_v2
```

在新会话内执行：

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=6 APT_CUDA_ALLOWED_DEVICES=6
unset APT_CUDA_BOUND APT_CUDA_RNG_DEVICES
cd src
if [[ ! -f ../outputs/theia_e3/agent/qwen35_9b_tc_26120202/results/agent/config.yaml ]]; then
  bash scripts/run_agent.sh prepare \
    --datasets_name theia_e3 --prepare_path 26112802 \
    --exp_name qwen35_9b_tc_26120202 --model local \
    --detector-gpu 6 --detector-python /workspace/APTDetectionAgent/.venv/bin/python
fi
bash scripts/run_agent.sh check-model \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_9b_tc_26120202 --llm-gpu 6
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_9b_tc_26120202 --llm-gpu 6 --detector-gpu 6
)
```

### apt_theia_qwen27_v2

```bash
tmux new-session -s apt_theia_qwen27_v2
```

先执行初始化与短生成预检；此块不启动 Agent 或 detector：

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=5 APT_CUDA_ALLOWED_DEVICES=5
unset APT_CUDA_BOUND APT_CUDA_RNG_DEVICES
cd src
if [[ ! -f ../outputs/theia_e3/agent/qwen35_27b_tc_26120202/results/agent/config.yaml ]]; then
  bash scripts/run_agent.sh prepare \
    --datasets_name theia_e3 --prepare_path 26112802 \
    --exp_name qwen35_27b_tc_26120202 --model local \
    --detector-gpu 5 --detector-python /workspace/APTDetectionAgent/.venv/bin/python \
    --set 'policy.base_model_path="@models.qwen35_27b"'
fi
bash scripts/run_agent.sh check-model \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_27b_tc_26120202 --llm-gpu 5
)
```

预检通过后，27B 的正式调查命令单独执行。短生成不能证明满长输入或与 detector 同卡的显存峰值；若仍在逐步验证阶段，先保留上一步结果。

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=5 APT_CUDA_ALLOWED_DEVICES=5
unset APT_CUDA_BOUND APT_CUDA_RNG_DEVICES
cd src
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_27b_tc_26120202 --llm-gpu 5 --detector-gpu 5
)
```

### apt_clear_glm53_v2

```bash
tmux new-session -s apt_clear_glm53_v2
```

在新会话内执行：

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 APT_CUDA_ALLOWED_DEVICES=4
unset APT_CUDA_BOUND APT_CUDA_RNG_DEVICES
cd src
if [[ -z "${ZHIPU_API_KEY:-}" ]]; then
  read -rsp "ZHIPU_API_KEY: " ZHIPU_API_KEY
  echo
fi
export ZHIPU_API_KEY
if [[ ! -f ../outputs/clearscope_e3/agent/glm53_tc_26120202/results/agent/config.yaml ]]; then
  bash scripts/run_agent.sh prepare \
    --datasets_name clearscope_e3 --prepare_path 26112802 \
    --exp_name glm53_tc_26120202 --model glm-5.3 \
    --detector-gpu 4 --detector-python /workspace/APTDetectionAgent/.venv/bin/python
fi
bash scripts/run_agent.sh check-model \
  --datasets_name clearscope_e3 --prepare_path 26112802 \
  --exp_name glm53_tc_26120202
bash scripts/run_agent.sh run \
  --datasets_name clearscope_e3 --prepare_path 26112802 \
  --exp_name glm53_tc_26120202 --detector-gpu 4
)
```

### apt_clear_qwen9_v2

```bash
tmux new-session -s apt_clear_qwen9_v2
```

在新会话内执行：

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent
source .venv/bin/activate
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4 APT_CUDA_ALLOWED_DEVICES=4
unset APT_CUDA_BOUND APT_CUDA_RNG_DEVICES
cd src
if [[ ! -f ../outputs/clearscope_e3/agent/qwen35_9b_tc_26120202/results/agent/config.yaml ]]; then
  bash scripts/run_agent.sh prepare \
    --datasets_name clearscope_e3 --prepare_path 26112802 \
    --exp_name qwen35_9b_tc_26120202 --model local \
    --detector-gpu 4 --detector-python /workspace/APTDetectionAgent/.venv/bin/python
fi
bash scripts/run_agent.sh check-model \
  --datasets_name clearscope_e3 --prepare_path 26112802 \
  --exp_name qwen35_9b_tc_26120202 --llm-gpu 4
bash scripts/run_agent.sh run \
  --datasets_name clearscope_e3 --prepare_path 26112802 \
  --exp_name qwen35_9b_tc_26120202 --llm-gpu 4 --detector-gpu 4
)
```

查看与回到某个实验：

```bash
tmux ls
tmux attach-session -t apt_theia_qwen27_v2
```

正式调查日志在 outputs/<数据集>/agent/<实验名>/logs/agent/debug.log，原生本地服务日志在同一实验根目录的 logs/vllm.log；原始调用保存在 traces/agent/calls/。中断后从第1窗重跑；需要保留旧产物时先以新实验名prepare，旧实验只使用精确历史源码。预检失败时先检查 model-check.json 或预检 vLLM.log，修复后重跑 check-model，再执行 run。

GLM-5.3 本轮单次逻辑请求最多尝试 30 次，models.yaml 的 retry_limit=29 表示首次请求加最多 29 次重试。调查和摘要共用该策略；其他 API 保留默认 10 次重试，本地 vLLM 不增加重试。鉴权、参数等不可重试错误仍立即停止；失败尝试保留实际错误与 request_attempts，不伪装成多个调查决策。

此次离线检查从现有实验的 147 条工具调用提取 18 种成功返回／分页变体，并执行工具分支回归，覆盖正常画像有／无参考、空结果、定向 detector 分数、实体搜索、成员分页、案件结案／重开和记忆续页。修复仅补齐 read_memory 已实际返回的 conclusion 与 conclusion_sources，不放宽其他字段，也不向运行热路径新增校验。该检查不等于真实全天调查效果验证。

## 主/mini-agent默认容量与进程状态边界

新实验主Agent默认256K、mini-agent独立默认128K；统一比例仍在configs/agent.yaml维护，容量可独立覆盖。历史命令中显式指定的128K属于对应实验冻结值，不随默认值变化。

当前版本在完整主调用结束后只保存决策轨迹、必要的告警变更并累计窗口计时；窗口边界和收尾保存window_timings.json，不保存主/mini-agent调查检查点。任务、分页、筛选进度和摘要在内存中继续执行。中断后重新开始，历史检查点使用精确历史源码。

告警版本的实际输出时点在本批告警版本文件同步写出成功后采集，保存在window_timings.json的alert_publications。独立evaluate读取该文件，按全部历史版本计算首次正确检出的Agent调查TTD；最终节点指标仍取最终有效告警。首次攻击窗口开放前的准备和跨窗等待不计入调查TTD，前置工作与阻塞等待在resources.json单独汇总。各时间字段、并行边界及不可用状态见[架构说明](architecture.md)。

本地实际调用及同进程续读回归已通过；模型响应和外部检测器数据源为本地替身，未修改服务器或运行真实GPU/完整RL实验。

## 三卡双实验与共享mini-agent

2026-12-02。以下为新实验操作说明；保留26112802的冻结检测器，不重跑数据准备或训练。模型分片数、显存比例、并发容量及共享端点在prepare时冻结；物理GPU由check-model/run/serve-model的命令行明确指定。这里只接入现有vLLM，不新增Agent循环或训练框架。

| 设备 | 模型与职责 | 服务设置 |
|---|---|---|
| GPU 4 | 27B主Agent，256K | TP=1，显存比例0.95，最多1条序列 |
| GPU 5、6 | 35B-A3B主Agent，256K | TP=2，每卡显存比例0.60，最多1条序列 |
| GPU 5 | 共享4B mini-agent，128K | TP=1，显存比例0.30，最多2条序列 |
| GPU 6 | 两个实验各自的四路detector | 复用26112802的权重，各自维护运行状态 |

### 配置合同与边界

- `policy.vllm.tensor_parallel_size`通过现有`--set`配置，真正传给vLLM；`--llm-gpu 5 6`指定有序物理卡。自管mini-agent同理使用`--mini-agent-gpu`。卡数必须等于TP，且不能超出外层白名单。
- 模型名为`qwen3.5-27b`、`qwen3.5-35b-a3b`和`qwen3.5-4b`，复用`local`公共默认值。路径只在`configs/paths.yaml`维护。
- `mini_agent.policy.vllm.service_url=http://127.0.0.1:8043/v1`表示连接独立服务；客户端不传`--mini-agent-gpu`，不加载第二份4B权重，也不关闭服务。两个客户端在各自进程内独立计数并保存轨迹。
- `serve-model`读取某个已prepare实验的冻结角色配置，独立持有服务。其日志位于`runtime/services/mini-agent/logs/vllm.log`，不在普通run重置的`runtime/mini-agent`内。
- 端点当前限定本机HTTP服务；启动连接时一次核对服务模型名与容量，不增加逐事件或逐窗口检查。模型权重与服务运行配置由服务启动命令保证，`/models`不是权重内容证明。
- 共享服务允许两个实验并发，不保证每时每刻都有两条请求；每个主Agent仍顺序执行自己的工具链。共享调度和TP可能改变浮点计算与采样结果，不承诺跨并发顺序逐token复现。
- 本地验证不加载Torch/vLLM内核。先前手工服务的显存截图和并发指标只证明那个阶段；没有把它当作修改后完整THEIA调查或detector峰值已通过。

本轮本地执行了10项针对性回归（配置副本、TP命令、设备数量/顺序、外层白名单、共享客户端独立计数、关闭边界、服务身份/容量、独立服务所有权、普通入口与服务入口的CUDA隔离）；另外执行真实prepare预算/覆盖、客户端请求与SSE解析及请求序号管理、CLI参数消费检查，传输与进程使用受控响应。全仓库86个Python文件语法、YAML配置及本节12个Bash代码块语法通过。这些不代表真实vLLM引擎、完整CUDA调查或训练验证。

### 1. 上传当前工作区

先结束自己正在使用这套源码的实验及之前的三个手工测试服务；在对应终端按Ctrl+C，不使用全局pkill。执行本文[每次从本地上传完整src](#1-每次从本地上传完整-src)中的完整上传块，源为当前Mac工作区，目标为宿主机`/data1/lexinLi/APTDetectionAgent/src/`。只同步src，不删除外层环境、模型、缓存、数据或outputs；无需在学校服务器访问GitHub。

### 2. 容器环境与数据盘缓存

在宿主机执行：

```bash
sudo /usr/bin/docker exec -it --user 0 --workdir /workspace lexin_docker /bin/bash
```

进入容器后执行。后面每个新终端及新tmux会话也执行此环境块，不依赖既有tmux服务器继承环境。

```bash
source /workspace/APTDetectionAgent/.venv/bin/activate
cd /workspace/APTDetectionAgent/src
export CUDA_VISIBLE_DEVICES=4,5,6
export XDG_CACHE_HOME=/workspace/APTDetectionAgent/.cache
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TMPDIR="$XDG_CACHE_HOME/tmp"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" \
  "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"
```

保留现有`.venv`，本次不安装或升级依赖。容器`/workspace`已通过宿主标记确认对应`/data1/lexinLi`，所以缓存与产物均写入宿主数据盘。

### 3. 准备两个全新实验

以下块在Bash中整体执行。两个模型的主预算均为256K，mini-agent均为128K。只引用26112802的detector产物，从第1窗重新调查全部THEIA公开回放窗口，不恢复旧Agent历史。

```bash
(
set -e
COMMON=(
  --datasets_name theia_e3 --prepare_path 26112802
  --mini-agent-model qwen3.5-4b
  --mini-agent-context-window-tokens 131072
  --set context.context_window_tokens=262144
  --set mini_agent.policy.vllm.service_url=http://127.0.0.1:8043/v1
  --set mini_agent.policy.vllm.served_model_name=mini4
  --set mini_agent.policy.vllm.tensor_parallel_size=1
  --set mini_agent.policy.vllm.max_num_seqs=2
  --set mini_agent.policy.vllm.gpu_memory_utilization=0.30
)
bash scripts/run_agent.sh prepare "${COMMON[@]}" \
  --exp_name qwen35_27b_mini4_256k_26120203 --model qwen3.5-27b \
  --set policy.vllm.tensor_parallel_size=1 \
  --set policy.vllm.gpu_memory_utilization=0.95
bash scripts/run_agent.sh prepare "${COMMON[@]}" \
  --exp_name qwen35_35b_mini4_256k_26120203 --model qwen3.5-35b-a3b \
  --set policy.vllm.tensor_parallel_size=2 \
  --set policy.vllm.gpu_memory_utilization=0.60
)
```

准备失败就停在报错处。不要用相同名字覆盖已有不同配置；如果这些新名字已经使用过，两个名字同时换成新的后缀，后续命令同步替换。

### 4. 独立启动共享4B服务

先新建服务会话：

```bash
tmux new -s mini4_shared
```

在该会话执行：

```bash
cd /workspace/APTDetectionAgent/src
bash scripts/run_agent.sh serve-model \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_27b_mini4_256k_26120203 \
  --role mini-agent --mini-agent-gpu 5
```

`serve-model`、`check-model` 和 `run` 启动的 vLLM 子进程会把标准输出与错误实时打印到启动它的终端，同时追加到对应的 `logs/vllm.log`。共享 4B 的引擎输出显示在其服务会话。

等到`service_ready`后，按Ctrl+b再按d脱离，保持该会话运行。独立日志可在另一个容器终端查看：

```bash
tail -f ../outputs/theia_e3/agent/qwen35_27b_mini4_256k_26120203/runtime/services/mini-agent/logs/vllm.log
```

Ctrl+C只退出tail。共享服务的两个客户端都连接8043端口。

### 5. 启动35B实验

在脱离后的容器终端新建会话，不在旧tmux里嵌套：

```bash
tmux new -s theia35_mini4
```

会话中执行。check-model检查实际工具调用、摘要与mini-agent选择；失败则不启动正式调查。预检会临时加载35B，完成后释放，再由run重新加载；共享4B始终保留。

```bash
(
set -e
cd /workspace/APTDetectionAgent/src
bash scripts/run_agent.sh check-model \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_35b_mini4_256k_26120203 --llm-gpu 5 6
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_35b_mini4_256k_26120203 \
  --llm-gpu 5 6 --detector-gpu 6
)
```

看到正式run服务就绪、检测器初始化完成后，Ctrl+b再按d脱离。

### 6. 启动27B实验

```bash
tmux new -s theia27_mini4
```

会话中执行：

```bash
(
set -e
cd /workspace/APTDetectionAgent/src
bash scripts/run_agent.sh check-model \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_27b_mini4_256k_26120203 --llm-gpu 4
bash scripts/run_agent.sh run \
  --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_27b_mini4_256k_26120203 \
  --llm-gpu 4 --detector-gpu 6
)
```

### 7. 监控、重跑和评价

在另一个容器终端执行：

```bash
nvidia-smi -i 4,5,6 --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
curl -fsS http://127.0.0.1:8043/metrics \
  | grep -E '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|num_preemptions_total)'
```

detector的运行显存仍需通过这次真实数据实验观察，不能只凭启动预分配确认无OOM。两个Agent的筛选请求可能错峰，mini-agent不一直运行两条请求是正常的。

中断后先确保共享服务在线；若服务已停止，重新执行第4步。当前版本不接受--resume；重新从第1窗运行，需要保留失败现场时使用新实验名prepare。共享服务与调查进程生命周期独立，选卡数量仍须匹配TP。

两个实验分别结束后执行：

```bash
bash scripts/eval_agent.sh --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_27b_mini4_256k_26120203
bash scripts/eval_agent.sh --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_35b_mini4_256k_26120203
```

仅在两个实验都不再使用4B时，进入`mini4_shared`会话按Ctrl+C关闭共享服务。

Agent 调查产物按 `predictions/agent/investigation/` 分离：每次告警提交写入 `alert_history/<alert_id>/version-000001.json` 等完整版本，以最大版本表示当前状态，不额外写 `alerts.json`；收尾另存 `cases.json`。不再生成最终 Markdown 报告或单体 investigation.json。旧实验不自动迁移，仍使用其精确历史源码。

Case、Alert、Note、Task 已分别改为从 1 开始的六位连续编号，保留类型前缀，不再嵌入决策轮次；失败事务回滚不占号。编号合同见 memory.md。

Trace 事件先在内存中累积；每个决策在 decision_end、每个摘要在 context_compaction、显式中断在 decision_interrupted 时各写一次调用 JSON，不逐事件重写。窗口事件在切窗或收尾时一次写入 window.json；mini-agent 重复进入同窗不重置调用编号。已结束调用的路径及事件引用保持原格式，后续查询、训练和评估直接读取。进程被强制终止时，未结束调用及尚未写出的窗口事件可能缺失，不为调查续跑保存半轮检查点。

独立 Agent 评估新增唯一对比产物 results/agent/node_comparison.json，汇总各告警首次正式发布节点并集与最终 active 节点并集，分别展示 TP/FP/FN、Precision/Recall/F1 和节点清单，复用最终主指标。逐告警首次/最终版本计时取自 window_timings.json；官方攻击时间、首次正确检出和 TTD 继续唯一保存在 per_attack.json，通过文件引用关联。缺失计时为 null，归档内容回退单独标注，不用数据边界或运行结束时间补造。完整口径见 architecture.md。

本地隔离模拟验证（2026-12-04）：直接导入真实 AgentRunner、APTDetectionAgent、ContextBuilder、ActionValidator、MemoryController、EventRecorder 和独立 evaluate_agent_output；只替换模型响应、来源环境/detector 与隐藏标签加载。使用现有 .venv-core 检查解释器，未修改正式 .venv、服务器环境或源码。跨三窗口执行 12 个主调用，覆盖开案、笔记、任务、首次误报、跨窗修订命中、独立告警、撤回、另行发布及正常收尾；Trace 还原 70 条事件，read_completed_run 能读取全部 12 个训练决策。另一组全程无告警，完成三次窗口推进并还原 17 条事件。两组均生成 node_comparison.json、per_attack.json 和 metrics.json，未复制对比正文进 metrics.json，也没有生成 report.md 或 alerts.json。

以上为人工数据和脚本模型的流程验证，不是 35B/27B 或真实 detector 的效果与速度实验。另通过 26 项针对性回归，覆盖首次/最终并集、重复 UUID、总体外标签、撤回、同批中间版本、缺失时间、TTD、连续编号及 Trace 单次写盘。模拟脚本和产物留在 /tmp，不新增公开测试脚本。真实 GPU 模型与生产数据实验仍待授权运行，不以模拟指标代替论文实验结论。


## 2026-12-05：恢复 26120302 调查行为

当前调查行为恢复为 35B `26120302` 对应的 `382748d`。保留的例外仅为当前四个 detector（velox、orthrus、nodlink、magic）、各类型从 1 开始的连续编号、增量 Alert 修改、mini-agent 英文澄清模板，以及取消最终 report 的一句输出说明。实验目录、Alert 版本写盘、计时与独立评估使用最新版；取消调查续跑检查点。 此后经确认增加上下文装配复用和估算选页；固定页消息语义及摘要触发公式保留，具体边界见 memory.md。

调查输出为 `predictions/agent/investigation/alert_history/<alert_id>/version-000001.json` 等完整版本，最高版本表示该 Alert 当前状态；收尾保存 `cases.json`。不生成 `report.md`、`alerts.json` 或单体 `investigation.json`。每次发布、修订或撤回均保存版本，原 Alert ID 与版本不由程序合并。

主、mini-agent 不保存调查恢复检查点；中断后从头调查。事务预演和失败回滚的内存 snapshot/restore、同进程分页、筛选进度和摘要继续保留。Trace 每个完成调用写一次，不随每条事件重写。

`results/agent/node_comparison.json` 比较各 Alert 首次正式发布版本节点并集与最终 active 节点并集，分别给出节点清单及 TP、FP、FN、Precision、Recall、F1。`per_attack.json` 保存官方攻击时间、首次正确检出及 Agent 工作 TTD；`window_timings.json` 分离 Agent 调查、前置准备与跨窗等待。缺失时间标记不可用，不使用数据窗口差替代。计时与标签只进入实验记录和独立评价，不注入模型上下文。

恢复基线证据：本地保存的旧服务器源码中 agent、prompts、environment、configs 与提交 382748d 一致；26120302 首轮实际 Trace 的 system prompt 与该提交一致。只在本地调整，不修改历史实验产物或服务器。

新增实验改动与调查行为分开验证：以确定策略和合成数据比较历史版与恢复版的真实 messages/tools、反馈和领域状态；另外完整执行发布、修订、撤回、跨窗、无告警与独立评估。此验证不能证明真实模型将重现 1215 轮完成或恢复检测质量；须经重新运行确认。

用户另行确认：保留当前四 detector 与连续编号，mini-agent 静态澄清模板全英文；同时修复非法 relation_types 的参数反馈。输入校验以当前 adapter.relations 为唯一数据源，不维护第二份词表，不自动改写值。

本次恢复验证（本地合成，不代表真实 35B/27B 性能）：

- 历史 382748d 与恢复版同一固定策略：三个窗口均 13 次决策完成；mini-agent 部分失败后续读均 9 次决策完成；另执行实际摘要调用并继续调查，两版均 13 次决策完成。
- 归一化获批编号及派生触发 ID、实验目录、实测工具耗时、工具合同指纹、已批准的产物说明及关系参数说明后，以上三组真实 messages/tools 均无差异。未归一化或隐藏调查内容、证据、反馈或状态字段。
- AST 对照确认 Context、Memory、检索、异常展示及旧反馈实现恢复原版；编号之外的案件/告警状态规则恢复原版；主调查与摘要运行逻辑恢复原版。实验记录、取消续跑及关系参数修复单独列为差异。
- 最新产物闭环覆盖三窗口 12 次决策的发布/完整节点集更新/撤回，及三窗口无告警；独立生成 node_comparison、per_attack、metrics，确认 Agent 工作 TTD 和缺失时间口径。
- 真实 APTStreamEnv 四种关系过滤入口：错误值均返回字段明确的 INVALID_ARGUMENT，下一轮收到反馈后改用允许值成功查询，并完成三个窗口。没有把非法参数当成运行故障。
- 23 项产物、节点并集和计时回归通过；英文 mini-agent 格式纠正及原文回读通过；111 个模块的本地静态导入与全仓库 Python 文档字符串扫描通过。

辅助脚本和合成产物仅在 /tmp，不加入公开源码。未修改服务器、未上传或重新启动真实模型；当前保留 MAGIC 替代旧组合中的 OCR-APT，连续编号也为明确例外，因此不能承诺新实验逐轮复制旧模型输出或 1215 轮完成。

### 恢复增量 Alert 修改

在恢复 26120302 调查逻辑的基础上，用户另行要求恢复 add_nodes/edit_nodes/remove_nodes 和 summary 局部修改；update/retract 仍显式指定 alert_id。程序合成完整版本保存，未修改节点不丢失；原案件状态/焦点、结案规则、上下文与摘要逻辑不变。此前“完整节点集更新”的验证记录属于恢复时的阶段状态，现由本节增量合同取代。

增量恢复验证：真实 Agent/Context/Validator/Memory/Trace 执行三个窗口，模型 schema 仅提供增量 update 字段；混合 add/edit/remove、仅改 summary、advance_time 内嵌更新及撤回生成连续五个完整版本，六种无效修改均拒绝并回滚。另通过三窗口十二步版本/评估闭环与无告警闭环，23 项计时和节点并集回归通过。本次未修改上下文装配。

## 2026-12-05：按官方实现优化上下文装配

| 官方来源与固定版本 | 阅读的前后逻辑 | 本项目复用与限制 |
|---|---|---|
| [OpenAI Codex history.rs，443bf281](https://github.com/openai/codex/blob/443bf281ecd6191f515a00c9a6f4a9943b463c6a/codex-rs/core/src/context_manager/history.rs#L1290-L1388)；[context_window.rs](https://github.com/openai/codex/blob/443bf281ecd6191f515a00c9a6f4a9943b463c6a/codex-rs/core/src/session/context_window.rs) | update_token_info 保存用量覆盖位置，items_since_last_usage/estimated_tokens_since_last_usage 处理未覆盖尾部，get_total_token_usage 被窗口预算状态消费；重置边界与全量估算另有路径。 | 借鉴覆盖边界和新增尾部处理。项目每轮替换最新结果、重写案件视图，因此不直接套用上次服务端 token 数加新增消息的公式。 |
| [LangChain Deep Agents summarization.py，7053b25f](https://github.com/langchain-ai/deepagents/blob/7053b25f9e6caa3665de8b0b1b8d5f75b5da59ef/libs/deepagents/deepagents/middleware/summarization.py#L1642-L1748) | wrap_model_call 先恢复有效消息，计数一次供截断和摘要判断共用；内容修改后重计；随后调用模型，真实上下文溢出进入预算处理、摘要与重试。_apply_event_to_messages 用摘要边界加尾部恢复有效视图。 | 借鉴普通路径共享计数及有效视图复用；保留项目现有摘要、EV/ANOM 原文定位和失败处理，不复制其卸载文件、工具或新消息格式。 |
| [OpenCode compaction.ts，d2992c56](https://github.com/anomalyco/opencode/blob/d2992c5617a1420d0100799348198fba94bb9eb0/packages/core/src/session/compaction.ts#L1173-L1251) | estimatePrompt 找有效用量锚点并估算未计入尾部；hasMeasuredPrompt/measuredPrompt 限定供应商、模型与运行设置；估算用于压缩触发，真实溢出另走失败处理。 | 借鉴估算与真实容量确认分工；不直接搬入后台压缩或服务端原生压缩。 |
| [Hugging Face smolagents agents.py，628ee5c0](https://github.com/huggingface/smolagents/blob/628ee5c0cba8f778d2032a16a050d72d174b88ac/src/smolagents/agents.py#L760-L772) | write_memory_to_messages 从正式 memory.steps 逐条生成消息，调查与 planning 调用消费这些消息。 | 该实现仍遍历历史，不将其描述为零遍历方案；本次不接入或替换框架。 |

具体实现与用户确认的软/硬目标取舍见 memory.md。使用当前工作区保留的增量 Alert 与参数纠错功能，未修改远程源码或环境。固定页 1、2、10、100 的真实模型消息、工具声明、精确计数和展示回执与改前一致；自适应选页方式属于已批准变化，不声称整个自适应轨迹逐轮相同。

本轮验证记录：

- 历史投影与改前逐字段一致，覆盖追加、末条展示更新、摘要覆盖、同边界重压、Memory/queries 替换、回滚缩短、禁用历史与空历史。1000 条历史初次投影 1000 条，未变化的再次调用只刷新末条，追加后只处理新变动尾部。
- 固定页大小 1/2/10/100，改前与改后的真实 messages/tools、展示回执、字段集合和正式计数结果一致；估算预览不调用完整 formatter 或正式计数器，Memory 与环境快照不变。
- 相同离线合成状态含 1000 条历史：最大页能装下时改前/后均完整格式化和计数各 1 次；增加长材料使最大页超目标时，改前各 11 次、改后各 1 次。此处替换了 tokenizer 计数接口，只验证正式调用次数，不能作为真实 tokenizer/GPU 耗时或 35B 性能结论。旧循环从最大页开始，不能把所有长历史轮次描述为 11 次。
- 软目标以上、硬上限以下的页（包括自动单成员页）直接接受，before_fragment_tokens 保持精确值，原摘要触发公式未改。真实硬超限才能缩页；大历史冻结后通过实际 read_records 回读分片，返回 next_read，未错误登记证据已读覆盖。
- 配置从 agent.yaml 经 context_settings/factory/resolved model_context 到 Builder 和估算选页存在实际消费者；工具集合变化后重新派生，未变化的已编译合同和工具声明复用。
- 跨三窗口的增量 Alert、独立评价、无告警、mini-agent 英文纠正/原文回读、非法 relation_types 纠正和 23 项产物/TTD 回归通过。领域 Memory、调查循环、prompt、工具执行、Trace 和计时模块与本轮修改前一致。

只使用已有本地环境和 /tmp 隔离辅助文件；未增加公开检查脚本或修改服务器。正常路径消除重复完整装配，显式分片与真实溢出处理仍可能重计；最终活跃消息的全局去重和序列化仍有一次线性成本。

最终候选复用进一步核对：最大估算候选被选中时直接进入最终格式化，不再次装配同一材料。严重低估场景实际触发多次候选硬超限并成功缩页，丢弃候选不提交页覆盖；固定页输入对照和完整调查回归在拆分装配/计数职责后重新通过。
