# 教师模型版本与复现记录

核查日期：2026-09-23（Asia/Shanghai）。两家模型使用官方 API；用户已同意滚动接口的复现限制。表中“官方文档版本”不等于 API 返回的不可变权重快照。

| 教师 | 实际请求模型 ID | 官方文档版本 | 日期与证据 | 固定程度 |
|---|---|---|---|---|
| DeepSeek 官方 | `deepseek-v4-pro` | `DeepSeek-V4-Pro-0813` | 2026-08-13 正式版；2026-09-23 核查 [模型版本表](https://api-docs.deepseek.com/quick_start/pricing/) 与 [发布说明](https://api-docs.deepseek.com/zh-cn/news/news260813/) | 文档明确对应版本，API 名称保持不变；没有服务端权重哈希 |
| 阿里百炼 | `qwen3.5-397b-a17b` | `Qwen3.5-397B-A17B` | 2026-09-23 核查 [百炼官方支持列表](https://help.aliyun.com/zh/model-studio/deep-thinking) 与 [Qwen 模型卡](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) | 当前接口未提供可核验的带日期部署修订号，记为未知 |

不能把 Qwen3.5-Plus 的日期版本写成 397B-A17B 的版本，也不能把公开权重仓库的 commit 当成百炼实际部署的权重 hash。DeepSeek 的 `0813` 来自官方版本表，调用日期单独记录。

每个真实调用由 APIClient 自动记录：客户端请求开始与响应观测 UTC 时间、服务端 created（如返回）、请求 model ID、响应 model、provider response ID、system_fingerprint（如返回）、version_kind、snapshot、官方版本依据、请求/响应 JSON 的规范化 SHA-256、结束原因、生成参数与 token 用量。完整轨迹保留服务器数据盘；不将密钥写入版本清单或开源文件。协议配置变化会改变 policy/protocol hash。

独立预检入口为 `ops/autodl/verify_teacher_protocol.py --protocol ... --credentials ... --output ...`，用合成 JSON 检查记录真实响应；它不生成数据集轨迹。每次需新输出文件。后续语料应记录实际首次/末次调用时间，并引用该批 protocol hash 和回执，不能用预检日期代替语料生成区间。

论文附录建议表述：采用阿里百炼 Qwen3.5-397B-A17B 与 DeepSeek 官方 V4-Pro API 生成教师轨迹；2026-09-23 查阅官方文档时，DeepSeek API 对应 DeepSeek-V4-Pro-0813。百炼未披露可核验的日期部署修订号。我们保存实际调用区间、返回模型 ID、生成参数和请求/响应摘要，但官方滚动服务无法保证权重级重复。语料尚未生成时，不填写最终生成日期和样本量。

## 2026-09-23 实际调用记录

本次记录来自服务器上的合成 JSON 连通性预检，两家均成功；不是正式轨迹生成批次。时间为客户端收到响应后的 UTC 时间，括号内为北京时间。

| 提供方 | 响应观测时间 | 实际返回模型 ID | 服务端 system_fingerprint |
|---|---|---|---|
| DeepSeek | 2026-09-23 06:14:46.687904 UTC（14:14:46.687904 UTC+8） | `deepseek-v4-pro` | `a307abda487cd1b463329ccb945ce396` |
| 百炼 Qwen | 2026-09-23 06:14:45.247737 UTC（14:14:45.247737 UTC+8） | `qwen3.5-397b-a17b` | 未返回（null） |

DeepSeek 的指纹是服务端提供的标识，不应称为权重哈希或保证不可变的模型版本。Qwen 的实际部署日期版本仍未知，不以调用日期代替版本号。

可公开核验的原始回执：[teacher-version-receipt-20260923.json](../resources/protocols/teacher-version-receipt-20260923.json)。包含各请求/响应的摘要、响应 ID、协议摘要、生成选项与用量，不包含 API 密钥或数据集内容。

回执文件 SHA-256：`bbbab9222b2bcd5bed7871db0969f289114bc7c35ca1d6c91edc0e6ff2c8a5ec`。

后续每次调用继续记录上述信息。正式生成时，需独立汇总该批首次/末次调用时间、所有返回模型名与指纹；如出现变化，应分段记录，不能直接沿用本次预检的版本结论。

摘要算法说明：代码中的 `raw_response_hash` 字段沿用既有名称，实际计算对象是解析后的完整响应 JSON，经项目 canonical JSON 序列化后求 SHA-256，并非 HTTP 原始字节。回执文件 SHA-256 则针对文件原始字节。旧预检回执保持原样；新增的请求开始时间、服务端 created 与完整 generation_config 字段从后续调用起记录，不补造历史值。
