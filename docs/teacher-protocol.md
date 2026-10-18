# Teacher trajectories

`learning.trajectory_generation.generate` uses the shared Agent loop and environment. `filter` checks completed trajectories before `learning.sft_dataset` produces training examples. A successful process exit or a partial trajectory is not an accepted training corpus.

```bash
apt-trajectories generate --config /path/to/task.yaml --output /path/to/run
apt-trajectories batch --protocol configs/learning/teacher.yaml --episodes /path/to/tasks.json --output /path/to/batch
apt-trajectories select --help
```

Batch planning is read-only unless `--execute` is supplied. `--resume` validates the saved plan and available checkpoints. The tool process has a coordinator-provided task allowlist; model credentials are supplied to the authorized policy process only.

Record the actual teacher, task family, seed, protocol, model responses, usage and trajectory identity. Provider aliases and fingerprints do not prove immutable weights. Candidates retain response-version inventories, and selection verifies their executed identities instead of trusting edited labels.

Filtering includes validity, deduplication and configured quality/coverage requirements. Review packets bind the selected trajectories and reviewer type; templates do not grant approval. Human and assistant reviews are distinguished. An edited action must be genuinely re-executed from a valid checkpoint rather than paired with an invented observation.

SFT samples use each decision's executed messages and matching assistant output. They do not accumulate a second conversation format. Context configuration and prompt format must match inference. Dataset products belong under `data/sft/`, not in the source tree.

## Decision and evidence contract

New decisions use schema version 3. The model supplies a summary, memory updates
and one tool request. It may omit decision ID, an unambiguous case focus and tool
routing metadata. The executor fills these from the request and visible state;
explicit values continue to be checked. A memory transaction uses previously
observed evidence and executes before the tool request; its result is available
in the following model context. Validation failures commit no memory changes.

A baseline comparison is usable for a conclusion only when all its requested
features report `comparison_complete=true`. Incomplete comparisons can be
recorded as unresolved. This is a deterministic availability check, not a proof
of the model's interpretation. Hypotheses and assessments are marked as model
interpretations and retain references to immutable observations.

`close_case` explicitly selects `outcome=benign` or `outcome=inconclusive`.
Benign closure requires an evidence-backed supported benign hypothesis and no
conflicting supported attack hypothesis or active alert. Inconclusive closure
requires a concrete evidence boundary and stores `closed_inconclusive`; it does
not classify the case as benign. Both terminal states support explicit reopening.
A future-dependent question instead uses `defer_case` and wake conditions.

SFT targets retain the actual model response rather than teaching the model to
repeat execution metadata filled by the runtime. Source messages are recovered
exactly from the same step trace used by inference and evaluation.
