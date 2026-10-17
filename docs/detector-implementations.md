# Detector implementations and provenance

All four models are organized in `src/detectors/models.py`. Data processing is in `src/preprocessing/`. Runtime code does not import an external author or PIDSMaker checkout.

| Method | Reference | Implemented model |
| --- | --- | --- |
| Velox | PIDSMaker `32602734bc9f896be5fc0f03f0a185c967cd6624` | Linear event encoder and edge-type prediction. |
| ORTHRUS-ano | Same PIDSMaker revision | Temporal neighbor sampling and graph attention with edge-type prediction and node aggregation; the selected profile disables memory. |
| OCR-APT detector | CoDS-GCS/OCR-APT `d927daf6057c80a46bdc5e44d7aa373d4a3ad5d3` | Relational degree features and OCRGCN with frozen center/radius. |
| NODLINK | Same PIDSMaker revision | FastText, undirected neighbor-sum encoding and VAE node-feature reconstruction. |

File-level provenance is retained in [detector-source-manifest.json](detector-source-manifest.json), [third-party notices](../THIRD_PARTY_NOTICES.md) and source comments. Source hashes identify the implementation used to produce an artifact; they are not measures of detection quality.

## NODLINK

The reference components are `config/nodlink.yml`, `featurization_fasttext.py`, `feat_inference_fasttext.py`, `sum_aggregation.py`, `nodlink_decoder.py` and `reconstruct_node_feat.py`.

Subjects use command-line text, files use paths and network nodes use remote IP/port fields. NLTK tokenization follows PIDSMaker, inserting spaces around punctuation. The original Sysdig fixed-position sanitizer is not used; the project does not invent an IPv6 rewriting algorithm.

A single FastText model is trained on deduplicated normal training labels. Mean token vectors are L2-normalized. Inference loads the saved text model without fitting it again. The selected reconstruction objective follows PIDSMaker rather than combining it with Sysdig IDF, stability discounts or an additional KL objective.

Native graph batching uses the shared preprocessing implementation. Same-timestamp boundaries may overlap by one nanosecond when event IDs are disjoint; duplicate events or larger overlaps are rejected. Release timing is constrained by the visible stream prefix.

## Training protocol and comparison limits

The approved protocol uses normal-validation loss, patience 5 and restoration of the best checkpoint, while retaining each configured epoch limit. Reaching that limit is not evidence of convergence. NODLINK's configured normal-validation percentile threshold is a disclosed protocol choice; test labels must not select detector parameters.

OCR model parameters are taken from the selected author entry point rather than silently relying on class defaults. The basic OCR detector is distinct from the full typed-model/subgraph/LLM system implemented under `baseline/ocr_apt/`.

## Streaming

`detectors.service` loads frozen models, calibration and feature resources. Features are generated from currently visible events and scored by actual model forward passes. It does not use saved test scores as a substitute for inference or update fitted parameters. Detector state, incomplete native graph batches and random state are checkpointed for restoration.

Engineering tests do not establish original-paper metric reproduction. Dataset scope, labels, validation protocol, thresholds and system boundaries must accompany every comparison.
