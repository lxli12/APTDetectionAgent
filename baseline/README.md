# Full-system baselines

OCR-APT uses the project's public provenance graph and evaluation labels, with the author's relation/time features, typed OCRGCN models, abnormal subgraphs and LLM investigation. The reference is `CoDS-GCS/OCR-APT@d927daf6057c80a46bdc5e44d7aa373d4a3ad5d3`; its license is retained in `ocr_apt/LICENSE`.

## Run

```bash
bash scripts/run_baseline.sh --system ocr_apt --dataset CADETS_E3 \
  --seed 2026 --protocol official --source-run /path/to/ocr/run.json
```

Configuration is in `configs/baselines.yaml`. Chat and embedding models are separately configurable; credentials are read from the configured environment or protected file. `--stage detect` performs detection, `--stage investigate` continues from saved subgraphs, and `all` runs both.

Before running OCR-APT investigation, install its NLTK stopword corpus in the runtime environment:

```bash
export NLTK_DATA=/path/to/nltk_data
/path/to/runtime/python -m nltk.downloader -d "$NLTK_DATA" stopwords
```


Set `ocr_apt.model.gpu` to a visible CUDA device index (default `0`), or `-1` for CPU. For example, `CUDA_VISIBLE_DEVICES=1` with `gpu: 0` assigns the first device visible to that process. Training and forward passes use that device; only detached validation labels and scores cross to CPU for sklearn. The original F1/AUC/TNR stopping rules and contamination threshold remain unchanged. Per-type timing records contain the actual model device; the resource summary distinguishes the requested device.

`--dataset` accepts the project's public dataset partitions. `--source-run` must contain fixed-window public graphs for that same partition. Set `--output-root /path/to/data-disk/baseline` (or `ocr_apt.output_root` in the YAML) to choose the products root; the default remains `<data-root>/result/baseline`. Dataset, system, seed and protocol subdirectories are retained under that root.

## Validation protocols

- `official`: sample 15% of evaluation nodes per type for validation and use their malicious fraction for contamination. Graph training is transductive. Validation nodes are excluded from reported evaluation, with population counts retained.
- `normal_validation`: train on the complete normal training graph and validate on a separate complete normal validation graph. UUIDs remain eligible in each time split even if they appear again later. No test UUID membership or labels filter normal training/validation nodes. The original per-type model, loss, native train-score threshold and TNR stopping routine remain in use; independent validation graphs are the project split adaptation. This is not an identical official transductive reproduction.

Both protocols share the same implementation. The selected seed controls split, training and subgraph sampling. Public UUIDs, the relation allowlist and SQLite graph querying are integration choices and must be disclosed. A proxy API cannot guarantee immutable provider weights.

## Products

`result/baseline/<dataset>/input/` holds shared public graph inputs. Method results live under `<dataset>/<system>/seed-N/<protocol>/`. OCR-APT results contain `configuration.yaml`, `model/`, `training/`, `scores/`, `subgraphs/`, `reports/`, `evaluation/`, `resources.json` and `status.json`. Training plots are PNG. Scores are model outputs; evaluation compares them to labels. Unmeasured realtime performance is not reported as zero.

## Native source adapters

ORTHRUS and NODLINK use their original native systems; VELOX uses the authors' `1.0.0` release (`91ba9a1ce20be8099dc9afea270b2031ce59607c`). These experimental adapters run in separate processes, use the shared fixed UTC 900-second public source graphs, and retain the selected source profile's feature construction and decision rules. They are not yet qualified by a full CADETS GPU run.

Install the project's `native` extra alongside the supported PyTorch/PyG environment for these adapters. It includes `wget`, imported by PIDSMaker's feature dispatcher even for Word2Vec, and `igraph`, imported by its evaluation module. `baseline/requirements-native.txt` also lists dependencies for the bundled standalone system scripts. Do not replace an active detector environment's numerical packages blindly. Download NLTK `punkt` and `punkt_tab` into a persistent `NLTK_DATA` directory before starting offline workers.

```bash
PYTHON=/path/to/runtime/python-isolated bash scripts/run_baseline.sh \
  --system velox --dataset CADETS_E3 --seed 42 \
  --protocol normal_validation --source-run /path/to/prepared/run.json \
  --data-root /path/to/data-disk --device cuda --cpu-threads 8
```

Replace `velox` with `orthrus` or `nodlink`. ORTHRUS selects the pinned source under `baseline/orthrus/`; VELOX selects `profile: velox` in the author source under `baseline/velox/`. The same configured core serves detector preparation and full-system execution. NODLINK requires CUDA because its original VAE constructor allocates CUDA tensors. These adapters currently require `--stage all` and `normal_validation`. They use upstream default YAML parameters, with seed 42 supplied explicitly in this example; they do not claim to reproduce separately tuned paper hyperparameters. `native_args` in `configs/baselines.yaml` are recorded in the frozen configuration.

Native baselines may set `blas_coretype` in their YAML configuration to select an OpenBLAS CPU kernel before the worker imports numerical libraries; `null` leaves the library default. For example, `nodlink.blas_coretype: Haswell` avoids a reproduced large-cosine-matrix heap failure in the installed OpenBLAS Sapphire Rapids path on the experiment host. Detectors expose the same setting as `parameters.method.blas_coretype` and retain it for native window workers. This changes the numerical backend, not NODLINK's similarity threshold, training objective or alarm rules. The requested setting and actual thread-pool architecture are recorded with the run.

The primary comparison forbids selecting an epoch from test metrics. ORTHRUS and VELOX preregister the final native epoch, freeze and hash its weights, then publish predictions. An independent evaluation process reads project labels only after the model process exits. Both methods fit text embeddings on normal training data. ORTHRUS retains its original 6 epochs, learning rate 1e-5, output dimension 64 and attention dropout 0.5. Its full system retains KMeans and DEPIMPACT, while the detector exposes window-local node scores and normal-validation threshold candidates. VELOX uses the configured author profile and normal-validation maximum-loss threshold. Thread counts are explicit resource settings. Prior adapted runs remain separate historical products. The original GT-dependent best-test-epoch reporting entry points are not invoked.

The SQLite bridge supplies read-only native table shapes. Its integer node IDs are a bijection over public UUIDs; its `hash_id` field is the public UUID without the `node:` namespace, rather than the upstream database hash. Labels still come from actual public attributes. Graph manifests preserve source windows, event IDs, hashes and fused edge counts. Missing measurements remain absent, and nodes recovered only by tracing have no invented anomaly score.

Native outputs include `native-config.yaml`, `native-runtime.json`, `training/model-selection.json`, `scores/nodes.csv`, `scores/calibration.json`, and independently generated `evaluation/metrics.json`. A successful native process alone does not mark the public run complete; independent evaluation must also succeed and verify the exact test population.

## Imported original source snapshots

- `orthrus`: original ORTHRUS source used by both current pipelines.
- `velox`: authors' PIDSMaker package containing VELOX.
- `nodlink`: original NODLINK source.

Each has a pinned commit, license, and SHA-256 inventory in `SOURCE.json`. Bundled source files are checked against that inventory. VELOX has one recorded import fix: file and netflow feature descriptions belong to `Arg`, not the `AND` list constructor. `SOURCE.json` records the original file hash and patch reason, while the inventory verifies the patched file; allowed values and algorithm settings are unchanged. The adapters select the requested dataset's upstream configuration and replace its split lists with dates from the shared public inputs. THEIA_E3 uses the same typed table bridge as CADETS_E3; use `--dataset THEIA_E3` with a THEIA_E3 source run. Accepting a dataset or passing an input check does not establish a completed GPU experiment.

## NODLINK integration boundary

The adapter runs the original Sysdig preprocessing, both FastText scripts, IDF/stability calculation, VAE training and online graph algorithms. It retains native minimum-training-loss model selection and train-Q80 calibration. The GT-dependent test-analysis suffix of `train.py` is excluded at a checked AST boundary; model training and calibration are unchanged. FastText and NearPy receive the requested seed explicitly. Thread counts are resource settings.

CADETS process labels use observed command text, falling back to observed executable path. File labels use observed paths, and network labels use observed addresses and available ports. Unsupported operations, missing parents/attributes and multiline labels are counted in `scores/input-coverage.json`; attributes are not invented. Original MD5(text) identity merging is retained and native alarms are expanded to all observed matching UUID aliases. Original 10-second wall-clock updates are replayed every 10 seconds of event time; empty intervals are omitted. This clock adaptation and text-identity mapping must be disclosed with results.

Predictions include only original graph alerts after propagation, Taylor merging, cache filtering and the original Grubbs rule. VAE candidates alone are not final alerts. An observer records the original alert hook without providing GT. Objects recovered by graph alerts receive no invented VAE score. All fitted FastText sidecars, IDF/stability files and VAE weights are hashed before replay.

## Shared core and output stages

NODLINK detector preparation uses the original VAE and 10-second graph updates, with benign-validation Q90; its complete baseline retains train Q80. OCR-APT detector preparation uses independent type optimizers on visible 900-second graphs, while its baseline retains whole-graph organization. Both use relation-degree and idle-time features, typed forward/reverse relations, and the same neural loss and subgraph implementation. The detector freezes time scaling on normal training windows; the baseline retains native per-graph scaling. The public type/operation vocabulary is fixed before scoring. These input/organization differences are disclosed adaptations, not claims of identical complete pipelines.

Raw score exports are retained separately from native candidate and final-system predictions. No test label is used for fitting, model selection, threshold selection or tracing. A full-system score is not interchangeable with a detector score.

OCR-APT retains its per-type train thresholds in every stage. Its aggregate subgraph score has no author-defined scalar threshold or benign ECDF: those card fields are `null`, and native subgraph selection remains explicit. Per-method reports include node candidates and selected subgraphs separately; a mixed-method cost ranking is unavailable without a comparable calibration policy.
