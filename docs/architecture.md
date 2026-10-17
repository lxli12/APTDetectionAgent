# Repository architecture

This is the approved architecture. Source code lives on the system disk; datasets and experiment products live on the data disk. Architecture changes do not authorize experiments.

## Source modules

Package `__init__.py` files only declare packages or explicit exports.

| File under `src/` | Responsibility |
| --- | --- |
| `main.py` | Command parsing and dispatch; no model algorithms. |
| `config.py` | Configuration loading, validation, overrides and run planning. |
| `storage.py` | Readable paths, effective configuration snapshots, indexes and atomic publication. |
| `runtime_metrics.py` | Raw loss, duration and resource measurements. |
| `apt_agent/loop.py` | Investigation loop, termination and checkpoint recovery. |
| `apt_agent/policy.py` | Model clients, generation and action parsing. |
| `apt_agent/context.py` | Context assembly, token budgets and evidence presentation. |
| `apt_agent/memory.py` | Investigation memory, hypotheses and evidence references. |
| `env/environment.py` | Time advancement, visible data and detector integration. |
| `env/schemas.py` | Actions, cards, references and interaction structures. |
| `env/tools.py` | Tool business logic. |
| `env/tool_server.py` | Tool transport and process isolation. |
| `env/knowledge.py` | Knowledge indexing and retrieval. |
| `env/trace.py` | Interaction trace recording. |
| `preprocessing/datasets.py` | Dataset access, splits, dates and relation mappings. |
| `preprocessing/graphs.py` | Provenance graphs, event batches and neighbors. |
| `preprocessing/features.py` | Method-specific feature transformations. |
| `preprocessing/metadata/dataset_public.json` | Public dataset mappings; no private attack labels. |
| `detectors/models.py` | Four detector models and their required mathematical layers. |
| `detectors/training.py` | Preparation, training, validation, early stopping and reusable training products. |
| `detectors/inference.py` | Scoring, thresholds and streaming inference state. |
| `detectors/service.py` | Environment-facing detector interface. |
| `learning/trajectory_generation/generate.py` | Teacher trajectories using the shared investigation loop. |
| `learning/trajectory_generation/filter.py` | Trajectory validation and quality filtering. |
| `learning/sft_dataset.py` | Trajectory-to-SFT conversion using the inference message format. |
| `learning/sft.py` | SFT training, validation and checkpoints. |
| `learning/rl.py` | RL rollout, optimization and checkpoints. |
| `learning/dec_grpo.py` | Evidence credit and decision advantage computation. |
| `evaluation/ground_truth.py` | Private labels for independent evaluation only. |
| `evaluation/detection_metrics.py` | Detection statistics and reports from prepared scores. |
| `evaluation/system_metrics.py` | System duration, resources, Agent outcomes and GT-based detection delays. |

## Repository directories

| Path | Responsibility |
| --- | --- |
| `README.md` | Introduction, installation, minimal example and reproduction commands. |
| `pyproject.toml` | Python requirements, dependencies, packaging and CLI entry points. |
| `configs/agent.yaml` | Reusable Agent/model/context/memory settings and comparison grid. |
| `configs/baselines.yaml` | Full-system baseline settings. |
| `configs/paths.example.yaml` | Deployment path examples, without credentials. |
| `configs/detectors/` | Detector registry, method profiles. |
| `configs/knowledge/` | Knowledge sources and observable mappings. |
| `configs/learning/` | Teacher, SFT and RL configuration. |
| `prompts/` | Concise English TXT prompts shared by inference and trajectory generation. |
| `scripts/` | Reusable SH entry points only: detectors, Agent, baselines, SFT and RL. |
| `baseline/` | Full comparison systems; OCR-APT includes graph features, typed models, subgraphs and LLM investigation. |
| `ops/` | Environment installation, deployment, database maintenance and process isolation. |
| `resources/` | Public static knowledge resources and their licenses. |
| `docs/` | Current architecture, configuration, storage and method documentation. |
| `tests/` | The sole automated test suite, including synthetic fixtures. |
| `licenses/` | Required third-party license texts. |
| `.github/workflows/` | Continuous source and test checks. |

## Dependency boundaries

`main` parses commands and calls existing modules. Configuration selection and pure planning belong to `config`; snapshot persistence belongs to `storage`. `detectors.training` owns single-run model preparation, not machine scheduling. `scripts/run_detectors.sh` invokes the public detector command. Machine-specific resource gates, credentials and monitoring do not belong to the research training library; the public CLI can run independent preparations using the configured worker count. The caller selects a count suitable for the machine. Operational process launching remains in `ops`.

The investigation loop calls the tool transport, which delegates to tool implementations and the environment. The environment controls visibility and invokes the detector service. Knowledge access and trace recording have distinct responsibilities. Neither policy nor tools may receive private ground truth. Independent evaluation runs after investigation in a separate authorized process.

`runtime_metrics` records raw observations; evaluation computes derived metrics. Teacher generation, SFT message construction and policy inference share the same message contract. DEC-GRPO contains the research-specific credit calculation, not a second RL trainer.

## Configuration and outputs

Defaults are overridden by YAML and then explicit CLI arguments. Every run saves its effective configuration in its output directory. There are no per-run source configuration files and no `configs/experiments/` directory. Model context capacity may come from model metadata or an explicit override; output limits and tokenizer settings are separately configurable. Context trimming removes the oldest eligible history first and preserves current retrieved evidence. Evidence pages and source query cursors are distinct.

SFT inputs use `/root/autodl-tmp/data/sft/`; RL inputs use `/root/autodl-tmp/data/rl/`. Detector results use `result/detectors/<dataset>/<method>/seed-N/<run>/`; Agent results use `result/test_env/<dataset>/<system>/`; full baselines use `result/baseline/<dataset>/<system>/`. Existing database, raw-dataset and LLM-weight locations are configured rather than moved by this architecture.

## Review policy

Code comments and implementation docstrings are Chinese. Public documentation, identifiers, prompts, CLI messages and configuration values are English. Ordinary imports are grouped at module scope; optional heavyweight dependencies and imports required to avoid genuine dependency cycles are explicitly documented.

Tests and local synthetic checks establish implementation behavior, not scientific effectiveness. GPU, database, API and end-to-end experiments must be reported separately. No model is retrained solely because files were reorganized.

Core files under `src/apt_agent/` and `src/learning/` require Chinese line-level implementation comments, maintained alongside every code change. Comments explain state transitions, data provenance and numerical operations; public strings remain English.
