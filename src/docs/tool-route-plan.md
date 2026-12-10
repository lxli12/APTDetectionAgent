# 工具执行与筛选职责

当前公开合同见 tools.md，实际 schema 由 environment/tools/registry.py 导出。

## 执行顺序

1. ActionValidator 校验模型合同并保留原始动作，将结构化 ref 投影为内部执行参数；续页恢复原工具、范围与冻结边界。
2. 环境校验实体、事件、证据定位和可见范围。失败不执行工具或提交记忆。
3. ToolRegistry 选择执行器。检测器发现、狩猎和属性搜索经 Filter Agent 筛选，单批实体去重。已存证据查询仅在显式提供 `information_need` 时进入筛选。选出成员数受 `record_members_per_page` 约束。实体组合查询、timeline 与精确回读直接执行。
4. 数据适配器执行参数化查询。组合操作批量聚合，分组冻结；精确引用由 read.py 分派。
5. EvidenceCard 保存原始观察与范围。展示回执确认实际已读成员；原始候选和目录不自动成为已读证据。
6. 查询、成员分页、filter agent 进度、分片及读取入口进入现有检查点，恢复延续原位置。

## 文件职责

- registry.py 维护合同、消融及执行器注册。
- interface.py 维护工具类型、分页及结构化引用投影。
- graph.py 维护实体查询、组合调查、成员目录和证据生成。
- read.py 维护精确读取与已存证据搜索。
- detector.py 查询冻结线索及定向分数。
- preprocessing/dataset.py 负责 Parquet 查询与批量聚合。
- agent/tool_route.py 维护 filter agent 候选合页、相关性筛选、阅读进度与原文定位。
- agent/context.py 组装模型输入、超限分片和复核材料，不重新执行数据查询。

## 筛选和回归

首次检测器发现、狩猎和属性搜索等语义选择请求需提供 `information_need`。已存证据查询默认按冻结集合精确分页。续页沿用首次查询条件。候选合页及分批按 Filter Agent 的输入预算处理。无源候选、未选中、未处理和未展示分别解释；原文回读保留已存成员。

使用冻结事件与真实请求核对成员、统计、顺序、双向关系和跨窗边界。模型筛选质量、误报漏报及输出合法率需要独立实验，不能由离线合同测试代替。
