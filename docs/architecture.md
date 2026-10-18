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
| `tests/` | Private, Git-ignored stage checks and fixtures; public reproduction does not import this directory. |
| `licenses/` | Required third-party license texts. |
| `.github/workflows/` | Published-source formatting, syntax and command checks; private stage tests are run locally. |

## Dependency boundaries

`main` parses commands and calls existing modules. Configuration selection and pure planning belong to `config`; snapshot persistence belongs to `storage`. `detectors.training` owns single-run model preparation, not machine scheduling. `scripts/run_detectors.sh` invokes the public detector command. Machine-specific resource gates, credentials and monitoring do not belong to the research training library; the public CLI can run independent preparations using the configured worker count. The caller selects a count suitable for the machine. Operational process launching remains in `ops`: `main.dispatch_plan` forwards the expanded plan to `ops/autodl/launch.py --plan-stdin`; only the deployment launcher handles administrator identities, directory permissions and completion receipts.

The investigation loop calls the tool transport, which delegates to tool implementations and the environment. The environment controls visibility and invokes the detector service. Knowledge access and trace recording have distinct responsibilities. Neither policy nor tools may receive private ground truth. Independent evaluation runs after investigation in a separate authorized process.

`runtime_metrics` records raw observations; evaluation computes derived metrics. Teacher generation, SFT message construction and policy inference share the same message contract. DEC-GRPO contains the research-specific credit calculation, not a second RL trainer.

## Configuration and outputs

Defaults are overridden by YAML and then explicit CLI arguments. Every run saves its effective configuration in its output directory. There are no per-run source configuration files and no `configs/experiments/` directory. Model context capacity may come from model metadata or an explicit override; output limits and tokenizer settings are separately configurable. Context trimming removes the oldest eligible history first and preserves current retrieved evidence. Evidence pages and source query cursors are distinct.

SFT inputs use `/root/autodl-tmp/data/sft/`; RL inputs use `/root/autodl-tmp/data/rl/`. Detector results use `result/detectors/<dataset>/<method>/seed-N/<run>/`; Agent results use `result/test_env/<dataset>/<system>/`; full baselines use `result/baseline/<dataset>/<system>/`. Existing database, raw-dataset and LLM-weight locations are configured rather than moved by this architecture.

## Review policy

Code comments and implementation docstrings are Chinese. Public documentation, identifiers, prompts, CLI messages and configuration values are English. Ordinary imports are grouped at module scope; optional heavyweight dependencies and imports required to avoid genuine dependency cycles are explicitly documented.

Tests and local synthetic checks establish implementation behavior, not scientific effectiveness. GPU, database, API and end-to-end experiments must be reported separately. No model is retrained solely because files were reorganized.

Core files under `src/apt_agent/` and `src/learning/` require Chinese line-level implementation comments, maintained alongside every code change. Comments explain state transitions, data provenance and numerical operations; public strings remain English.

## Agent implementation map

Keep data contracts in `env/schemas.py` and behavior in the owning module. Python
classes define their methods in the same file; a separate interface or abstract
base class is useful only for interchangeable implementations. A class-per-file
hierarchy is not required here.

- `loop.ActionValidator`: `resolve` fills omitted execution metadata;
  `validate` checks references and a projected memory transaction;
  `_validate_scope`, `_validate_knowledge`, and `_validate_transition` check
  independent domain boundaries. `RunState` holds runtime dependencies, while
  `AgentRunner._run` orchestrates `_initialize_run`, `_step` and `_finish_run`.
  Initialization/recovery, one decision and final reporting are separate methods.
  `_ingest_result` and `_save_checkpoint` separate observation acceptance and
  durable state from the single-step coordinator; `memory.record_query` owns
  query-history updates.
- `memory.MemoryController`: `snapshot`/`restore` persist state, `record_query` stores completed
  attempts, `query_summary`
  reads prior attempts, `ingest` receives immutable observations, and
  `transaction` commits or rolls back updates. `_apply` dispatches to hypothesis,
  gap, evidence assessment, case assessment, alert and case lifecycle methods.
- `context.ContextBuilder`: selects case records and evidence pages, includes
  query progress, renders messages and applies the configured input budget.
  `build` follows `_memory_view` → `_select_cards` → `_assemble_body` →
  `_fit_budget` → `_package_context`; selection and trimming operate on a view.
- `policy.APIClient` and `policy.LocalPolicy`: interchangeable `act` clients;
  transport/generation stays separate from investigation-state transitions.
  API calls use `_build_request` and `_parse_response`; both clients use
  `parse_decision` for JSON decoding. Semantic action validation stays in the loop.
- `trace.TraceRecorder`: writes one decision step per array entry. Legacy event
  traces are adapted for existing evaluation and learning readers in memory.
  No second trace artifact is written.

The relationship is **stored memory → selected context → model proposal →
validated execution → memory update and trace**. A context is a view of stored
state, not a second memory database. Workflow phase describes the tool action;
each memory operation has its own typed arguments and evidence/state
preconditions, rather than requiring a model to match two permission matrices.

Implementation references: [SWE-agent history and trajectory](https://github.com/SWE-agent/SWE-agent/blob/v0.7.0/sweagent/agent/agents.py)
and [smolagents ActionStep and AgentMemory](https://github.com/huggingface/smolagents/blob/main/src/smolagents/memory.py).
These inform responsibility boundaries; APT evidence and lifecycle semantics
remain project-specific.

## Shared implementations and development boundaries

- `env.schemas` owns closed/terminal case statuses. Scheduling, recovery and
  memory lifecycle use these definitions.
- `detectors.inference.core_score_rows` serves both training-time scoring and
  live inference; training does not import the streaming service for conversion.
- `storage.read_json` owns basic JSON reading. `runtime_metrics.gpu_memory_usage`
  owns backend GPU sampling; detector services retain inference ordering.
- `env.trace.investigation_completed` distinguishes an exhausted stream from
  an interrupted run. Deployment reuse and shutdown use the same rule; shutdown
  additionally requires successful independent evaluation.
- SFT and RL load and validate training inputs before model setup through
  `_load_training_samples` and `_load_training_episodes`, respectively.

Large modules have Chinese section headings in execution or dependency order.
Model-derived components retain their source attribution and required typed
TorchScript overload declarations. Shared-looking mathematical methods are not
merged merely because their current bodies match.

Private connectivity probes, retrospective plot repair and review receipts are
kept under Git-ignored `tests/`. Graph construction has no test-only truncation
branch. Public CI checks the published sources and commands, with no dependency
on the private test directory. Model training, GPU execution, database integration
and API experiment outcomes require separate runtime validation.
