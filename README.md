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

Design documentation is primarily in Chinese: [core design](docs/流式_APT_Detection_Agent_完整实现方案_Memory修订版.md), [architecture](docs/architecture.md), [memory](docs/memory.md), [tool contracts](docs/tools.md), [SFT/RL](docs/sft-rl.md), and [development workflow](docs/development.md).

The model interface exposes nine investigation entry points, a phase catalog, `operation`, and references within arguments. The harness fills deterministic execution fields. Historical runs use their archived source; current code supports only the current contract. See [tool contracts](docs/tools.md).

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

After restoring and verifying the raw database snapshot, export the shared evaluation population. The source receipt must contain its verified dump hash and the pinned dataset/date identity; credentials are a protected JSON file containing `user` and `password`. This command reads public provenance events, not attack labels.

```bash
PYTHONPATH=src python -m preprocessing.source_cli \
  --source /path/to/verified-source-receipt.json \
  --credentials /path/to/protected-readonly-credentials.json \
  --data-root /root/autodl-tmp --artifact-store /root/autodl-tmp/data/processed \
  --output /root/autodl-tmp/data/evaluation/universes/CADETS_E3.json
```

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

Use `--set dotted.key=value` for existing settings. The generated tool configuration and Agent configuration are separate. Start them with the isolated launcher described in [deployment](docs/development.md); the prepare command does not launch an investigation. A directly configured Agent entry is `apt-agent agent --config /path/to/agent.yaml --output /path/to/result`, with `--resume` only for a compatible saved run. Recovery restarts the unfinished Agent window from the last completed-window checkpoint and reuses already committed detector windows. Agent and detector progress are stored separately; `execution.detector_prefetch` enables one-window lookahead and `execution.detector_workers` controls concurrency within a window. Old window-protocol artifacts require rebuilding and retraining; implementation-identity bypasses are not supported.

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
