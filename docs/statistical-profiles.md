# Normal reference statistics

Statistical profiles are auxiliary normal-behavior references, not a fifth learned baseline. Preparation is implemented by `detectors.training.prepare_statistical_detector`; frozen inference and comparison are in `detectors.inference`.

Reference fitting uses the configured normal training/validation scope and records snapshot identity, relation vocabulary and sampling interval. Runtime comparison is partition-local and limited to visible events. Truncation and incomplete-window information remain explicit in returned evidence.

Preparation is available through a configured statistical detector task and `ops/autodl/prepare_statistics.py`. The latter is a deployment wrapper, not a separate scoring algorithm. Adding this method to an experiment requires an explicit experimental configuration.

Actual detector timing is available through `apt-agent measure --help`, implemented in `evaluation.system_metrics`. That command is an explicit measurement task; score-report generation does not run it automatically. Existing diagnostic equivalence checks are not a reason to restart cancelled experiments.

The public comparison features are `event_count`, `fanout`, `rarity` and
`destination_novelty`. The tool schema and implementation share this list.
Command names and paths are entity attributes, not statistical comparison
features. Each comparison reports its current value, sample size, reference
quantiles, completeness and coverage. Evidence pagination preserves these fields.
