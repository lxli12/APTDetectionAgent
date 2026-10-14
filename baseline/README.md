# 系统级 baseline

OCR-APT 使用项目已经生成的公开溯源图及统一评价标签，执行原作者的关系/时间特征、分节点类型 OCRGCN、异常子图构建和 LLM 调查。参考源码固定于 `CoDS-GCS/OCR-APT@d927daf6057c80a46bdc5e44d7aa373d4a3ad5d3`，Apache-2.0 许可证保留在 `ocr_apt/LICENSE`。

## 配置与运行

超参数和服务设置：`configs/baselines.yaml`。API 密钥从指定环境变量或服务器权限600的凭据文件读取，不放入版本库。聊天和嵌入分别使用 `gpt-4o-mini`、`text-embedding-3-large`，CloseAI 地址为 `https://api.openai-proxy.org/v1`。

```bash
PYTHONPATH=src:. python -m baseline --system ocr_apt --dataset CADETS_E3 \
  --seed 2026 --protocol official --source-run /path/to/ocr/run.json
```

将 `--protocol` 换为 `normal_validation`，使用独立正常验证集；`--stage detect` 只完成训练、子图检测与检测效果评价，`--stage investigate` 读取已有子图继续调查，默认 `all` 完成整个流程。

## 两种验证协议

- `official`：按节点类型从评价节点中分出15%验证节点，恶意比例决定 contamination；完整图转导训练。评价报告排除这些验证节点，明确给出原始总体与排除数量。
- `normal_validation`：使用项目正常验证日期，不读取测试标签进行训练或参数选择；训练/验证图不包含测试边，测试图单独推理。此项是项目验证协议，不能标成与官方完全相同的结果。

两项共享图输入、模型和调查实现，不复制两套流程。用户选择的 seed 用于划分、训练和子图抽样，替换作者脚本中不同的固定随机种子。特征词表沿用项目关系白名单。SQLite 替代 GraphDB 作为同一公开图的查询存储。LLM API 经过中转站，不承诺其内部服务权重不可变。

## 输出

`result/baseline/CADETS_E3/ocr_apt/input/` 保存共享公开图；每次结果放在 `seed-2026/<protocol>/`，包含 `configuration.yaml`、`model/`、`training/`、`scores/`、`subgraphs/`、`reports/`、`evaluation/`、`resources.json` 与当前 `status.json`。权重每个节点类型一份，loss只生成PNG。评分是模型输出，evaluation才是与标签比较的指标；未测实时性不会填0。
