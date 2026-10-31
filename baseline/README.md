# Full-system baselines

OCR-APT uses the project's public provenance graph and evaluation labels, with the author's relation/time features, typed OCRGCN models, abnormal subgraphs and LLM investigation. The reference is `CoDS-GCS/OCR-APT@d927daf6057c80a46bdc5e44d7aa373d4a3ad5d3`; its license is retained in `ocr_apt/LICENSE`.

## Run

```bash
bash scripts/run_baseline.sh --system ocr_apt --dataset CADETS_E3 \
  --seed 2026 --protocol official --source-run /path/to/ocr/run.json
```

Configuration is in `configs/baselines.yaml`. Chat and embedding models are separately configurable; credentials are read from the configured environment or protected file. `--stage detect` performs detection, `--stage investigate` continues from saved subgraphs, and `all` runs both.

`--dataset` accepts the project's public dataset partitions. `--source-run` must contain fixed-window public graphs for that same partition. Set `--output-root /path/to/data-disk/baseline` (or `ocr_apt.output_root` in the YAML) to choose the products root; the default remains `<data-root>/result/baseline`. Dataset, system, seed and protocol subdirectories are retained under that root.

## Validation protocols

- `official`: sample 15% of evaluation nodes per type for validation and use their malicious fraction for contamination. Graph training is transductive. Validation nodes are excluded from reported evaluation, with population counts retained.
- `normal_validation`: use independent normal validation dates without test labels for fitting or parameter selection. Test edges are not part of the training/validation graph. This is a project protocol, not an identical official reproduction.

Both protocols share the same implementation. The selected seed controls split, training and subgraph sampling. Public UUIDs, the relation allowlist and SQLite graph querying are integration choices and must be disclosed. A proxy API cannot guarantee immutable provider weights.

## Products

`result/baseline/<dataset>/ocr_apt/input/` holds shared public graph inputs. Results under `seed-N/<protocol>/` contain `configuration.yaml`, `model/`, `training/`, `scores/`, `subgraphs/`, `reports/`, `evaluation/`, `resources.json` and `status.json`. Training plots are PNG. Scores are model outputs; evaluation compares them to labels. Unmeasured realtime performance is not reported as zero.

## Imported original source snapshots

- `orthrus`: original ORTHRUS repository source.
- `velox`: authors' PIDSMaker package containing VELOX.
- `nodlink`: original NODLINK source.

Each has a pinned commit, license, and SHA-256 inventory in `SOURCE.json`. These three source snapshots are not yet integrated into the project baseline CLI or evaluated on THEIA_E3.
