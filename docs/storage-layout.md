# Experiment products and reuse

Code lives in the source checkout on the system disk. Inputs, runtime environments and experiment products live on the data disk. Existing raw-dataset, database and LLM-weight locations remain configurable and are not relocated by source refactoring.

```text
/root/autodl-tmp/
  data/processed/
    index.json
    <dataset>/<processing-type>/<processing-version>/
  data/sft/<version>/
  data/rl/<version>/
  jobs/detectors/
    plan.json
    status.json
    configurations/
    workers/
    logs/
  result/
    index.json
    detectors/<dataset>/<method>/seed-N/<run>/
      config.yaml
      run.json
      model/weights/
      model/text/                 # Only when needed, e.g. FastText
      model/calibration/
      model/inference/            # Only when inference requires extra resources
      training/
      scores/
      evaluation/metrics.json
      evaluation/false-positive-nodes.csv
      performance/                # Created only by explicit measurement
      logs/
    learning/{sft,rl}/<run>/seed-N/
      config.yaml
      checkpoints/step-N/
      recovery.json
      training/
      rollouts/                   # RL only
    test_env/<dataset>/<system>/...
    baseline/<dataset>/<system>/...
```

Detector method names are `velox`, `orthrus`, `ocr_apt` and `nodlink`. `run.json` records status, source identities, artifact paths and evaluation status; `scores/` contains model outputs, while `evaluation/` compares outputs with private labels.

## Reuse

- Graph and feature reuse requires matching dataset snapshot, processing settings, method dependencies and seed where applicable.
- A model is stored once in its owning run. Other runs reference its real path; readable paths do not require weight duplication or navigation symlinks.
- `data/processed/index.json` locates existing artifacts. It is an index, not another copy of the data.
- JSON summaries are indented. Detailed resource/loss records use JSONL and false positives use CSV. Single-run metrics are not duplicated as both JSON and CSV. Coverage plots/files and PDF loss plots are not generated.
- Preparation time, training time and report-generation time are distinct. Unmeasured inference/realtime results are explicitly unavailable, never zero.
- Published immutable files may share storage through verified hard links. They must never be modified in place.

## Agent outputs

Each prepared investigation has one result directory:

```text
result/test_env/<dataset>/<model>/seed-N/<run>/
  config.yaml               # Resolved experiment configuration from prepare
  run.json                  # Task, policy/resource identities, status and stop reason
  trace.json                # Complete chronological execution, formatted JSON
  investigation.json        # Cases, current alerts and alert version history
  metrics.json              # Runtime counters/timing plus independent GT evaluation
  state/
    checkpoint.json         # Latest durable Agent state for resume
    checkpoints/            # Optional historical states for training branches
```

`trace.json` has an `events` array. Each decision records the complete input in
`decision_start`, followed by the LLM response and usage, memory transaction,
tool result, produced cards, validation/execution errors where applicable, and
`decision_end` with timing and state references. Later events reference that
same decision input instead of copying it. No separate `spans.jsonl`,
`trajectory.jsonl`, `context_packages.jsonl` or card dump is generated.

The file uses two-space indentation. New events append at the array tail rather
than rewriting the full history. During resume, events after the durable
checkpoint and any interrupted write are retained under `interrupted_attempts`
in the same file. The committed event chain resumes from the checkpoint.
Existing JSONL runs remain readable by the evaluation and recovery interfaces.

`investigation.json` is the final/current investigation summary. `metrics.json`
first records `runtime`, `tools` and the available cost information, with
`evaluation_status: pending`. The separate evaluation command adds detection
and system metrics and sets `evaluation_status: complete`; a stopped run still
retains its actual termination reason in `run.json` and is not a completed stream.

Normal investigations retain only the latest Agent checkpoint. Set
`--set artifacts.retain_checkpoints=true` when historical checkpoint export is
needed. Teacher trajectory generation retains historical states for training
branches. Checkpoint payloads are recovery state, not additional execution logs.

Private tool snapshots, shared compressed graph/detector components, process
logs, launch settings and IPC sockets remain in the selected `--job` directory.
These are operational files for the isolated worker; the policy does not receive
permission to read them. Result consolidation does not weaken process or GT
isolation. Server-specific launch and shutdown actions are separate from result
recording and independent evaluation.

## Reading an investigation

Open `trace.json` directly in an editor, or select an event using the public CLI:

```bash
bash scripts/run_agent.sh inspect /path/to/run/trace.json --record 142
bash scripts/run_agent.sh inspect /path/to/run/investigation.json
bash scripts/run_agent.sh inspect /path/to/run/state/checkpoint.json
```

`--record` is a one-based event number, not a decision number. Event fields
`kind`, `sequence_id`, `span_id` and `parent_span_id` identify its role and decision.
The command creates no extra files. It also displays historical JSONL records.

## Baseline outputs

Full OCR-APT baselines store shared graph inputs under
`result/baseline/<dataset>/ocr_apt/input/` and protocol-specific products under
`seed-N/<protocol>/`; see [baseline outputs](../baseline/README.md).

Server data migration is a separate operation. Local source changes do not move,
rewrite or remove previously collected server results.
