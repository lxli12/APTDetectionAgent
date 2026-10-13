# Third-party provenance

本项目新增代码使用 Apache-2.0；全文见 [LICENSE](LICENSE)。复用文件保留原声明，并明确注明修改。这里未声明拥有上游作者的版权。

| 来源 | 使用方式 | 声明与范围 |
|---|---|---|
| [MITRE ATT&CK](https://github.com/mitre-attack/attack-stix-data) | 官方 Enterprise/Mobile STIX 2.1 v19.2 原始文件 | [MITRE 许可原文](resources/attack/v19.2/LICENSE.txt)、[来源与文件哈希](resources/attack/v19.2/SOURCE_MANIFEST.json)；规范化映射与检索代码由本项目编写 |
| [PIDSMaker](https://github.com/ubc-provenance/PIDSMaker) | 选定源码和公开配置内置复用 | Apache-2.0；[许可原文](licenses/PIDSMaker-Apache-2.0.txt)、[NOTICE](NOTICE)、[逐文件来源](src/apt_agent/detectors/components/SOURCE_MANIFEST.json)、[改动说明](docs/upstream-reuse.md) |
| [OCR-APT](https://github.com/CoDS-GCS/OCR-APT) | 候选资格环境读取固定官方 checkout 的特征函数和原始模型；本仓库不分发其源码/权重 | 使用前保留并核对该固定版本许可证；[适配范围与版本](docs/candidate-adapters.md) |
| [NODLINK](https://github.com/httpsperanza/NODLINK) | 候选资格环境读取固定官方 checkout 的特征函数和原始 VAE；本仓库不分发其源码/权重 | 使用前保留并核对该固定版本许可证；[适配范围与版本](docs/candidate-adapters.md) |

Agent-R1、Agent Lightning、Cyber-Zero 和 Cyber Defense Benchmark 仅作为工程结构参考，没有复制其代码。数据库 dump、原始日志、GT、教师输出、模型权重和实验结果均不随代码分发；它们各自的获取与再分发条件仍由原发布方决定。
