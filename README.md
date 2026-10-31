# APTDetectionAgent

An evidence-grounded LLM Agent for streaming provenance investigation, with reusable detectors and DEC-GRPO decision-level credit assignment.

**Paper: link pending publication.** This is research software; implementation checks do not establish complete experimental reproduction.

```mermaid
flowchart LR
    D[Provenance events] --> P[Preprocessing]
    P --> M[Velox / ORTHRUS / OCR-APT / NODLINK]
    P --> E[Environment and tools]
    M --> E
    K[Knowledge retrieval] --> E
    A[Agent: policy, context, memory] <--> E
    E --> T[Traces and evidence]
    T --> G[Teacher filtering and SFT data]
    G --> S[SFT]
    S --> R[RL and DEC-GRPO]
    R --> A
    T --> V[Detection, investigation and timing evaluation]
    GT[Isolated ground truth] --> V
```

文档以中文为主：[核心方案](docs/流式_APT_Detection_Agent_完整实现方案_Memory修订版.md)、[项目架构](docs/architecture.md)、[Memory](docs/memory.md)、[工具合同](docs/tools.md)、[SFT/RL](docs/sft-rl.md)和[开发实验流程](docs/development.md)。

当前模型接口使用 schema 5：9 个调查入口、阶段目录、`operation` 与 arguments 内引用；harness 负责确定性字段补全。升级必须新建实验，旧产物使用归档源码读取，不能跨合同续接检查点。详情见[工具合同](docs/tools.md)。

## Installation

Python >=3.10 is required. Detector dependencies target PyTorch 2.8.0 and PyG >=2.6,<3. SFT/RL use Transformers >=5.2,<5.3 and PEFT >=0.18,<0.19. Real experiments require Linux, prepared PostgreSQL snapshots and compatible NVIDIA/CUDA libraries. Exact dependency declarations are in `pyproject.toml`.

Install the public command-line interfaces:

```bash
python -m pip install -e .
```

For real detector/Agent training, install the required extras in the selected runtime:

```bash
python -m pip install -e '.[core,knowledge,runtime]'
```

PyTorch extension wheels must match the installed PyTorch/CUDA build. Full-system OCR-APT has additional requirements in `baseline/requirements.txt`.

## Quick Start

Verify installation by reading the bundled source inventory through the public CLI. This command makes no model API or database calls:

```bash
bash scripts/run_agent.sh inspect docs/detector-source-manifest.json
```

A real investigation requires prepared graphs, detector weights and model credentials; the commands below use those inputs. Debugging fixtures are not an experiment dependency.

Inspect reusable experiment commands:

```bash
bash scripts/run_agent.sh prepare --help
bash scripts/run_detectors.sh --help
bash scripts/run_baseline.sh --help
```

Configure `configs/agent.yaml`, `configs/detectors/registry.yaml` and the relevant method profiles. `configs/paths.example.yaml` documents deployment paths; it is not an automatic global override. Replace path/snapshot placeholders with actual prepared inputs. Credentials belong in environment variables or protected server files, never committed YAML.

## Reproducing Results

Commands below are interfaces, not claims that a complete paper matrix has been reproduced. Run from the repository root after preparing data and dependencies.

### Detectors

Prepare one configured task:

```bash
apt-detector prepare --config /path/to/task.yaml --split agent_train
```

Run the same public command through the shell entry point:

```bash
bash scripts/run_detectors.sh prepare --config /path/to/detector-config.yaml
```

Select methods, datasets, seeds and `workers` in the detector YAML. The CLI runs independent preparations in a process pool when `workers > 1`; choose the count for your available hardware. Completed, verified artifacts are reused. The repository does not contain a personal-server scheduler, fixed memory thresholds or embedded database credentials.

Evaluate existing detector scores without training:

```bash
apt-agent evaluate-detectors --base /root/autodl-tmp --runs /path/to/detector/run
```

### Agent

Prepare one run using a reusable model profile and existing detector artifacts:

```bash
bash scripts/run_agent.sh prepare --partition CADETS_E3 --model deepseek-v4-pro \
  --seed 42 --detector-run RUN_NAME --detector-config /path/to/detectors.yaml \
  --job /path/to/job --knowledge /path/to/knowledge --tool-uid TOOL_UID \
  --output /path/to/result
```

Use `--set dotted.key=value` for existing settings. The generated tool configuration and Agent configuration are separate. Start them with the isolated launcher described in [deployment](docs/development.md); the prepare command does not launch an investigation. A directly configured Agent entry is `apt-agent agent --config /path/to/agent.yaml --output /path/to/result`, with `--resume` only for a compatible saved run. After repairing a policy or tool execution failure, explicit `--resume` retries from the saved state while retaining prior errors, consumed budgets, and the rolled-back window. It does not reopen exhausted budgets, completed streams, or runtime failures with uncertain rollback. If initialization itself failed before an execution error could be saved, an operator can explicitly authorize repaired code with `--resume --resume-repair-from sha256:<saved implementation hash>`. The exact previous code identity must match; model, task, context, memory, ablations and budgets remain validated. A successful recovery records both code identities in an `execution_resume` audit event.

Evaluate a completed run using its saved configuration:

```bash
bash scripts/run_agent.sh evaluate --output /path/to/result
```

### Full-system baseline

```bash
bash scripts/run_baseline.sh --system ocr_apt --dataset CADETS_E3 --seed 2026 \
  --protocol normal_validation --source-run /path/to/ocr/run.json
```

`official` and `normal_validation` are different validation protocols. See [baseline documentation](baseline/README.md).

### Teacher generation, SFT and RL

```bash
apt-trajectories --help
bash scripts/train_sft.sh --config configs/learning/sft.yaml
bash scripts/train_rl.sh --config configs/learning/rl.yaml
```

Teacher generation uses the shared Agent loop; filtering precedes SFT conversion. SFT data lives under `/root/autodl-tmp/data/sft/`, RL task data under `/root/autodl-tmp/data/rl/`. Ground truth is evaluated by an independent process and is not supplied to policy or tool inputs.

## Source conventions

Public commands are implemented in `src/` and invoked through the Bash scripts in `scripts/`. Experiment reproduction does not require `tests/`. Temporary debugging and monitoring checks live in the local, Git-ignored `tests/` directory and are excluded from public releases.

The docs directory uses Chinese as its primary language; implementation comments are Chinese. Source attribution is retained in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [the source manifest](docs/detector-source-manifest.json). See [artifact layout](docs/development.md) for the single execution trace, result summaries and recovery state.
