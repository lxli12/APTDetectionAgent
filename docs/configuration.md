# Configuration

Configuration ownership follows [architecture.md](architecture.md). There is no `configs/experiments/` directory or dataset-specific Agent configuration in source.

| File | Contents |
| --- | --- |
| `configs/agent.yaml` | Shared defaults, model profiles, context limits, investigation budgets and held-out comparison templates. |
| `configs/baselines.yaml` | Full-system baseline settings and chat/embedding endpoints. |
| `configs/detectors/registry.yaml` | Detector specifications, fit/calibration/scoring options, partitions and snapshot references. |
| `configs/detectors/profiles/*.yml` | Method architecture and feature parameters. |
| `configs/knowledge/*.yaml` | Knowledge sources, indexes and observable mappings. |
| `configs/learning/{teacher,sft,rl}.yaml` | Generation, filtering and training parameters. |
| `configs/paths.example.yaml` | Path examples; not implicitly loaded by all commands. |

## Overrides and snapshots

Agent settings combine defaults and the selected model profile, followed by CLI selectors and `--set dotted.key=value`. Unknown override keys are rejected. Dataset, seed, detector run and output directory are selected at the command line. A run saves its resolved `config.yaml`; evaluation reads this snapshot. A conflicting output configuration is rejected instead of overwritten.

Detector YAML supports ordinary YAML anchors and shallow mapping merges. `DetectorConfig` validates adapter IDs, partition metadata, seeds and fit/calibration/scoring settings. Model-specific parameters are forwarded to their respective implementations. Database passwords and API secrets are resolved outside public configurations.

## Context

`context.max_input_tokens` and `context.max_output_tokens` use tokens, not UTF-8 bytes. Capacity is obtained from local model configuration or API metadata, or supplied through `context.model_info`. Output reservation and the safety margin reduce available input capacity. An explicit input override cannot exceed that remainder.

API token counting uses a configured Hugging Face tokenizer or tiktoken encoding. Local inference reuses its actual tokenizer and chat template. Model metadata and tokenizer configuration are independent options; a provider's response usage remains the authoritative measurement. The selected counting method is recorded with the run. Unsupported metadata must be configured explicitly rather than guessed.

## Isolation and learning

Tool configurations contain public graph/detector resources and a database environment-variable reference. Policy configurations contain the tool socket and expected UID, not database credentials or GT. Evaluation metadata is read only by the independent evaluation command.

Normal-validation early stopping, method thresholds and epoch limits are explicit detector settings. Teacher generation, SFT and RL share the policy message format. RL sampling group size and DEC-GRPO parameters come from the learning configuration. Changing them requires a distinct effective run configuration.

Detector `workers` and `executor` control the public CLI only. The training library executes preparations sequentially when called directly. Resource availability and database connection environment variables are supplied by the caller; no personal-server thresholds or account names are bundled.
