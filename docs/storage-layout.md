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

## Agent and baseline outputs

The Agent prepare command saves `config.yaml` at the chosen output directory. The Agent runner writes traces, alerts, manifests and checkpoints there; the independent evaluation command writes `metrics.json` to the same selected run root. Formal comparison plans may choose a nested `traces/` directory. Paths are recorded explicitly rather than inferred from directory names.

Full OCR-APT baselines store shared graph inputs under `result/baseline/<dataset>/ocr_apt/input/` and protocol-specific products under `seed-N/<protocol>/`; see [baseline outputs](../baseline/README.md).

No directory reorganization grants policy/tool processes access to labels. Server data migration is a separate operation; this local code review does not move server files.
