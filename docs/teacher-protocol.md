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
