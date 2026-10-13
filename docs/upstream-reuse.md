# 官方源码复用与开源说明

核心 PIDSMaker 数据处理与模型代码按本项目模块职责内置复用。所有运行模块统一使用根项目 `apt-detection-agent` / `apt_agent`，不依赖外部 PIDSMaker checkout。

## 官方来源核对

复用来源是从 [官方仓库固定提交](https://github.com/ubc-provenance/PIDSMaker/tree/32602734bc9f896be5fc0f03f0a185c967cd6624) 重新下载的独立源码 archive，没有以现有本地子模块作为复制来源。官方 main 为 `ae1e9fd42604c769c01b2eaed6fb7f65e27f3cac`；已核对两者之间 21 个提交的文件差异。`DATASET_DEFAULT_CONFIG` 没有变化，新增主要为 OCR-APT、GT 变体及可视化分支，未引入本项目 v3 核心流水线。固定旧提交用于保持可复现的数据与算法协议，不将不断变化的 main 当作实验版本。

- 原官方配置文件 SHA-256：`ac110ed9157ea094d6fd1e17a1375a0bee503b80198555953f69158d89033df8`。
- 公开数据声明单独提取为 `datasets/metadata/dataset_public.json`，仅包含 v3 十二个 partition 的日期、数据库和类型计数；删除 GT 路径、攻击窗口。读取时验证固定 hash。
- 有效 GT 文件的整体内容指纹独立固定；即使本地文件能成功解析，内容有变化仍拒绝构建 manifest。
- 仓库不分发旧 PIDSMaker 子模块；只保留已注明来源的必要模块，运行与同步不依赖外部 checkout。

## 复用范围与职责

`src/apt_agent/detectors/components/` 内按配置、图构建、特征准备和模型组件组织。相关 Word2Vec 训练/推断共用 `word2vec.py`，准备阶段集中 `features.py`，MLP 层集中 `mlp.py`，边类型目标与 loss 集中 `objective.py`；不再为单一调度步骤保留 tasks/featurization/decoders/objectives 目录。保留 VELOX 与 ORTHRUS 的所需闭包：原图构建、正常 Word2Vec 训练/推断、图批处理、edge MLP、TGN/attention/GRU 和 edge-type objective。逐文件原 path、原 hash 和改动写入 `SOURCE_MANIFEST.json`，文件头保留来源/commit/license/修改声明。

项目改动集中于本地 namespace、显式配置与数据盘工作目录、打包资源读取、公开数据配置、选定算法范围和可信缓存加载。配置和实际内置源码 hash 纳入产物 DAG。核心运行不修改 cwd、不增添外部源码 sys.path、不执行 `import pidsmaker`，也不要求外部源码 checkout。没有迁入上游 GT 评估、best-ADP 模型挑选、攻击路径重建或 triage。

`datasets/adapter.py` 面向原 PostgreSQL 表做 SELECT，保留 UUID/index、原方向、relation、纳秒和 Eastern 日期规则，增加时间前缀门控、只读权限检查和分页。原始官方 dump 已是权威输入，故不重复实现原始日志解析器，也不重建另一套权威数据库。

## 评估元数据不属于公开运行代码

准备/evaluator 账户可运行：

```sh
python -m apt_agent.datasets.prepare_source_metadata \
  --output-private-root /CONFIRMED_DATA_DISK/evaluator-private/source-metadata
```

这个命令仅下载固定官方 `config.py` 文本和有效 GT 文件，校验指纹后发布到新的 0700 私有目录。配置只用 AST 提取字面量，不执行、不 import，也不安装外部 Python 包。`split`/evaluator 的 `--upstream` 参数兼容此目录；它表示私有数据来源，不表示运行依赖。Agent、teacher、tool 和 trainer 均不得读取此目录。公开 core config 仅使用安装包内的无标签 metadata。

## 验证边界

本地核查包括目录/命令改名、官方版本差异、文件声明、无外部 PIDSMaker import、公开/隐藏数据边界及单元回归。原始模型在真实 PostgreSQL/GPU 上的特征→拟合→标定→时间门控分数，还必须在 AutoDL 生成对应产物后验收。内置源码并不等同于已经复现论文指标。
