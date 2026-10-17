# Repository implementation review

## Scope and evidence

This review covers each maintained Python file, configuration, shell entry point, documentation page and packaging/CI file. Per-file structural checks include syntax, duplicate top-level definitions, imports, stale module references and module ownership. Behavioral evidence comes from the local regression suite; this is not a claim that every possible branch or scientific result has been verified.

The immutable author-source attribution and required TorchScript overload declarations are retained. Optional dependency imports remain lazy where necessary. No server process, experiment or result was modified by this local review.

## Corrected findings

- Removed the extra Agent jobs and detector queue modules. Configuration/planning is in `config`, snapshots in `storage`, environment preparation in `env.environment`, and single-run detector preparation in `detectors.training`.
- Moved actual tool execution from the environment into `env.tools`; visibility, budgets and rollback remain with the environment.
- Moved prepared-score evaluation out of deployment utilities and into `evaluation.detection_metrics`.
- Moved detector timing/comparison functions into `evaluation.system_metrics` and process sampling into `runtime_metrics`.
- Removed stale CI commands for deleted Python scripts; all experiment shell entries remain under `scripts/`.
- Removed the duplicate configuration-merge helper; Agent and detector configuration use the existing recursive merge.
- Fixed same-process JSON publication races by using a unique temporary file for every write.
- Fixed RL policy-seed spacing to use configured `num_generations` instead of a literal four.
- Included full-system baseline sources in the optional deployment staging whitelist.
- Replaced obsolete public architecture/configuration instructions with English documentation and retained Chinese implementation comments. Runtime CLI descriptions are English.

## Validation

The preceding architecture regression run passed **298 tests**, with **35 skips**. See the validation summary below. Skips include unavailable optional model dependencies and external resources. Unix socket isolation was tested outside the restrictive execution sandbox. This does not replace GPU, PostgreSQL or API integration experiments.

Pyflakes reports only the two expected redefinition diagnostics for the author's `torch.jit._overload` declarations of `masked_edge_index`. These are typed declarations followed by their implementation, not duplicate runtime implementations. No other undefined-name or unused-import diagnostics are accepted.

Previous architecture validation (before the training-boundary correction):

- Full local regression: 298 passed, 35 skipped.
- Black: all 125 maintained Python files pass formatting checks.
- All 15 YAML configurations and retained JSON assets parse successfully.
- Shell syntax checks and current public Markdown links pass.
- A wheel was built without dependency downloads; 12 installed-wheel command entry points passed outside the checkout. The subsequent unique-temporary-file and shared-merge changes were covered by local regressions.
- The README synthetic example returns an `ok` tool result with four observed nodes and one evidence card.
- `git diff --check` passes.

The source-layout regression fixes the approved Python module set and enforces shell-only experiment scripts. A synchronized two-writer regression verifies that atomic JSON publication uses separate temporary files and leaves a complete result.

No remote deployment, API request, detector training, Agent experiment or scientific performance claim is included. The previous direct bulk migration rejection was resolved by an isolated working copy, complete pre-change backups, regression checks and individually verified application. Backups are outside the repository; existing unrelated user changes were retained.

Obsolete `development/tests`, `development/checks` and `development/fixtures.py` copies were removed after checking that maintained code does not import them. They referenced removed package paths; current regressions reside only in `tests/`. Private user-authored design documents and historical records were preserved and are not presented as current public documentation.

## Training boundary and core annotation review

Current correction validation: **295 passed, 35 skipped** in the complete local suite. All skips retain the external-resource/optional-dependency limitations above. The obsolete queue tests were removed with the controller; public-command forwarding, CLI concurrency ownership and core Chinese-comment coverage are tested instead.

The detector library no longer contains the personal-server queue, cgroup/GPU capacity gates, pause files, database account construction or the obsolete queue YAML. `scripts/run_detectors.sh` calls `main detector`; generic process/thread concurrency is selected by the public CLI from the detector configuration. `training.execute` remains sequential and its preparation functions retain training, validation and artifact persistence only. No replacement queue module was added.

All 13 Python files in `apt_agent` and `learning`, including package markers, have Chinese implementation comments. Core statement coverage is enforced by a regression. Multiline string values and delimiter-only continuation lines are not modified to insert comments. Lightweight shared imports were moved to module scope; optional GPU/tokenizer packages and evaluator imports that would create dependency cycles remain local. Stale descriptions of `from_config`, fixed two-epoch SFT and final checkpoint symlinks were corrected.

The RL summary now records `config["epochs"]` instead of the literal `2`. An AST comparison excluding imports and documentation found behavioral changes only in `main.py`, `detectors/training.py` and this RL summary field. This comparison verifies preservation of executable structure for the comment-only edits; it does not establish model quality or exhaustively prove program correctness.

The source inventory was rechecked for headers, callable ownership and imports. The core review followed context selection/eviction, policy serialization, transactional memory, rollout restoration, SFT masking/checkpoints and DEC credit/optimization. The optional baseline mathematical layers retain attribution and overload declarations. No experiment was started and no server was contacted.

## Per-file Python inventory

Every file below was parsed and checked for duplicate definitions and import/reference consistency. Files with optional dependencies also require their corresponding runtime integration checks; a syntax pass is not a model-math verification.

| File | Top-level functions/classes |
| --- | ---: |
| `src/apt_agent/__init__.py` | 0 |
| `src/apt_agent/context.py` | 6 |
| `src/apt_agent/loop.py` | 3 |
| `src/apt_agent/memory.py` | 2 |
| `src/apt_agent/policy.py` | 3 |
| `src/config.py` | 23 |
| `src/detectors/__init__.py` | 0 |
| `src/detectors/inference.py` | 9 |
| `src/detectors/models.py` | 54 |
| `src/detectors/service.py` | 9 |
| `src/detectors/training.py` | 33 |
| `src/env/__init__.py` | 0 |
| `src/env/environment.py` | 8 |
| `src/env/knowledge.py` | 24 |
| `src/env/schemas.py` | 32 |
| `src/env/tool_server.py` | 7 |
| `src/env/tools.py` | 5 |
| `src/env/trace.py` | 5 |
| `src/evaluation/__init__.py` | 0 |
| `src/evaluation/detection_metrics.py` | 7 |
| `src/evaluation/ground_truth.py` | 5 |
| `src/evaluation/system_metrics.py` | 36 |
| `src/learning/__init__.py` | 0 |
| `src/learning/dec_grpo.py` | 3 |
| `src/learning/rl.py` | 5 |
| `src/learning/sft.py` | 11 |
| `src/learning/sft_dataset.py` | 2 |
| `src/learning/trajectory_generation/__init__.py` | 0 |
| `src/learning/trajectory_generation/filter.py` | 8 |
| `src/learning/trajectory_generation/generate.py` | 12 |
| `src/main.py` | 12 |
| `src/preprocessing/__init__.py` | 0 |
| `src/preprocessing/datasets.py` | 33 |
| `src/preprocessing/features.py` | 36 |
| `src/preprocessing/graphs.py` | 27 |
| `src/runtime_metrics.py` | 13 |
| `src/storage.py` | 25 |
| `baseline/__init__.py` | 0 |
| `baseline/__main__.py` | 1 |
| `baseline/ocr_apt/__init__.py` | 0 |
| `baseline/ocr_apt/data.py` | 4 |
| `baseline/ocr_apt/features.py` | 1 |
| `baseline/ocr_apt/investigation.py` | 1 |
| `baseline/ocr_apt/pipeline.py` | 5 |
| `baseline/ocr_apt/subgraphs.py` | 1 |
| `baseline/ocr_apt/training.py` | 3 |
| `baseline/services.py` | 1 |
| `ops/autodl/asset_plan.py` | 2 |
| `ops/autodl/common.py` | 4 |
| `ops/autodl/deduplicate_cache.py` | 3 |
| `ops/autodl/download_dumps.py` | 4 |
| `ops/autodl/environment.py` | 0 |
| `ops/autodl/import_training_dump.py` | 2 |
| `ops/autodl/launch.py` | 13 |
| `ops/autodl/layout.py` | 0 |
| `ops/autodl/postgres.py` | 2 |
| `ops/autodl/preflight.py` | 2 |
| `ops/autodl/prepare_roles.py` | 1 |
| `ops/autodl/prepare_statistics.py` | 1 |
| `ops/autodl/prepare_training_databases.py` | 1 |
| `ops/autodl/probe_teacher_models.py` | 1 |
| `ops/autodl/shutdown_after_agent.py` | 2 |
| `ops/autodl/sync.py` | 2 |
| `ops/autodl/verify_isolation.py` | 0 |
| `ops/autodl/verify_teacher_protocol.py` | 1 |
| `tests/__init__.py` | 0 |
| `tests/audit/test_baselines.py` | 1 |
| `tests/audit/test_coverage.py` | 1 |
| `tests/audit/test_dec_credit.py` | 1 |
| `tests/audit/test_evaluator.py` | 4 |
| `tests/audit/test_feature_views.py` | 4 |
| `tests/audit/test_qualification.py` | 9 |
| `tests/audit/test_quality_boundaries.py` | 2 |
| `tests/audit/test_replay_runtime.py` | 3 |
| `tests/audit/test_reporting.py` | 1 |
| `tests/audit/test_reward_service.py` | 5 |
| `tests/audit/test_source_artifacts.py` | 4 |
| `tests/audit/test_tool_identity.py` | 2 |
| `tests/demo.py` | 1 |
| `tests/fixtures.py` | 3 |
| `tests/helpers/__init__.py` | 0 |
| `tests/helpers/identity_differences.py` | 4 |
| `tests/helpers/protocol.py` | 1 |
| `tests/ops/test_launch.py` | 1 |
| `tests/ops/test_sync.py` | 3 |
| `tests/test_agent_config.py` | 5 |
| `tests/test_agent_execution.py` | 24 |
| `tests/test_baseline_services.py` | 3 |
| `tests/test_batch_and_measure.py` | 23 |
| `tests/test_bundled_core.py` | 4 |
| `tests/test_cache_class_migration.py` | 1 |
| `tests/test_configured_learning.py` | 2 |
| `tests/test_context_config.py` | 6 |
| `tests/test_core_math.py` | 1 |
| `tests/test_design_audit_regressions.py` | 2 |
| `tests/test_detector_early_stopping.py` | 9 |
| `tests/test_detectorctl.py` | 14 |
| `tests/test_download_dumps.py` | 7 |
| `tests/test_feature_source.py` | 4 |
| `tests/test_graph_universe.py` | 5 |
| `tests/test_identity_differences.py` | 10 |
| `tests/test_input_manifest.py` | 5 |
| `tests/test_knowledge.py` | 11 |
| `tests/test_knowledge_runtime.py` | 16 |
| `tests/test_learning.py` | 7 |
| `tests/test_memory_context.py` | 6 |
| `tests/test_ocr_baseline.py` | 6 |
| `tests/test_offline_experiments.py` | 2 |
| `tests/test_phase1_integrity.py` | 17 |
| `tests/test_preparation_paths.py` | 1 |
| `tests/test_reconstruction_stream.py` | 2 |
| `tests/test_result_index.py` | 5 |
| `tests/test_revision_cpu.py` | 3 |
| `tests/test_runtime.py` | 16 |
| `tests/test_runtime_windows.py` | 4 |
| `tests/test_score_store.py` | 1 |
| `tests/test_sft_resume_torch.py` | 1 |
| `tests/test_shutdown_after_agent.py` | 2 |
| `tests/test_snapshot_config.py` | 1 |
| `tests/test_source_dependencies.py` | 3 |
| `tests/test_statistical_pipeline.py` | 10 |
| `tests/test_training_checkpoints.py` | 2 |
| `tests/test_training_telemetry.py` | 2 |
| `tests/test_window_protocol.py` | 9 |

## Other maintained files

Configuration and JSON entries were syntax-checked; public documentation links, source references and shell entry targets were checked. License and source-resource contents were preserved. Configuration comments may be Chinese; public documentation and runtime text are English. Unicode test input strings intentionally exercise non-ASCII data.

| File | Review category |
| --- | --- |
| `.github/workflows/source.yml` | Configuration syntax and path references |
| `.gitignore` | Prompt/resource/license or repository metadata |
| `LICENSE` | Prompt/resource/license or repository metadata |
| `NOTICE` | Prompt/resource/license or repository metadata |
| `README.md` | Public instructions and references |
| `THIRD_PARTY_NOTICES.md` | Public instructions and references |
| `baseline/README.md` | Public instructions and references |
| `baseline/ocr_apt/LICENSE` | Prompt/resource/license or repository metadata |
| `baseline/ocr_apt/prompts/augment_comp_report.txt` | Prompt/resource/license or repository metadata |
| `baseline/ocr_apt/prompts/following_key_ioc.txt` | Prompt/resource/license or repository metadata |
| `baseline/ocr_apt/prompts/instructions.txt` | Prompt/resource/license or repository metadata |
| `baseline/ocr_apt/prompts/judge_instructions.txt` | Prompt/resource/license or repository metadata |
| `baseline/ocr_apt/prompts/key_ioc.txt` | Prompt/resource/license or repository metadata |
| `baseline/ocr_apt/prompts/retrieve_ioc.txt` | Prompt/resource/license or repository metadata |
| `baseline/ocr_apt/prompts/retrieve_ioc_comp.txt` | Prompt/resource/license or repository metadata |
| `baseline/ocr_apt/prompts/retrieve_ioc_multiStage.txt` | Prompt/resource/license or repository metadata |
| `baseline/ocr_apt/prompts/retrieve_ioc_multiStage_comp.txt` | Prompt/resource/license or repository metadata |
| `baseline/ocr_apt/prompts/standard_summarize_comp_report.txt` | Prompt/resource/license or repository metadata |
| `baseline/ocr_apt/prompts/standard_summarize_report.txt` | Prompt/resource/license or repository metadata |
| `baseline/ocr_apt/prompts/summarize_comp_report_iocs.txt` | Prompt/resource/license or repository metadata |
| `baseline/ocr_apt/prompts/summarize_report.txt` | Prompt/resource/license or repository metadata |
| `baseline/requirements.txt` | Prompt/resource/license or repository metadata |
| `configs/agent.yaml` | Configuration syntax and path references |
| `configs/baselines.yaml` | Configuration syntax and path references |
| `configs/detectors/profiles/default.yml` | Configuration syntax and path references |
| `configs/detectors/profiles/orthrus.yml` | Configuration syntax and path references |
| `configs/detectors/profiles/orthrus_non_snooped.yml` | Configuration syntax and path references |
| `configs/detectors/profiles/velox.yml` | Configuration syntax and path references |
| `configs/detectors/registry.yaml` | Configuration syntax and path references |
| `configs/knowledge/attack.yaml` | Configuration syntax and path references |
| `configs/knowledge/provenance_observable_map.yaml` | Configuration syntax and path references |
| `configs/learning/rl.yaml` | Configuration syntax and path references |
| `configs/learning/sft.yaml` | Configuration syntax and path references |
| `configs/learning/teacher.yaml` | Configuration syntax and path references |
| `configs/local/statistics-cadets.yaml` | Configuration syntax and path references |
| `configs/local/teacher-credentials.json` | Configuration syntax and path references |
| `configs/paths.example.yaml` | Configuration syntax and path references |
| `docs/.DS_Store` | Prompt/resource/license or repository metadata |
| `docs/architecture.md` | Public instructions and references |
| `docs/autodl.md` | Public instructions and references |
| `docs/configuration.md` | Public instructions and references |
| `docs/detector-implementations.md` | Public instructions and references |
| `docs/detector-source-manifest.json` | Configuration syntax and path references |
| `docs/implementation-review.md` | Public instructions and references |
| `docs/knowledge.md` | Public instructions and references |
| `docs/model-versions.md` | Public instructions and references |
| `docs/statistical-profiles.md` | Public instructions and references |
| `docs/storage-layout.md` | Public instructions and references |
| `docs/teacher-protocol.md` | Public instructions and references |
| `licenses/PIDSMaker-Apache-2.0.txt` | Prompt/resource/license or repository metadata |
| `ops/autodl/README.md` | Public instructions and references |
| `ops/autodl/bootstrap_runtime.sh` | Shell syntax and entry target |
| `ops/autodl/config.example.json` | Configuration syntax and path references |
| `ops/autodl/launch.example.json` | Configuration syntax and path references |
| `ops/autodl/launch.train.example.json` | Configuration syntax and path references |
| `ops/autodl/reward-service.example.json` | Configuration syntax and path references |
| `ops/autodl/trainer-reward.example.json` | Configuration syntax and path references |
| `ops/build_knowledge.sh` | Shell syntax and entry target |
| `prompts/agent.txt` | Prompt/resource/license or repository metadata |
| `pyproject.toml` | Configuration syntax and path references |
| `resources/attack/README.md` | Public instructions and references |
| `resources/attack/v19.2/LICENSE.txt` | Prompt/resource/license or repository metadata |
| `resources/attack/v19.2/SOURCE_MANIFEST.json` | Configuration syntax and path references |
| `resources/attack/v19.2/USAGE.md` | Public instructions and references |
| `resources/attack/v19.2/enterprise-attack-19.2.json` | Configuration syntax and path references |
| `resources/attack/v19.2/mobile-attack-19.2.json` | Configuration syntax and path references |
| `resources/protocols/teacher-version-receipt-20260923.json` | Configuration syntax and path references |
| `scripts/run_agent.sh` | Shell syntax and entry target |
| `scripts/run_baseline.sh` | Shell syntax and entry target |
| `scripts/run_detectors.sh` | Shell syntax and entry target |
| `scripts/train_rl.sh` | Shell syntax and entry target |
| `scripts/train_sft.sh` | Shell syntax and entry target |
