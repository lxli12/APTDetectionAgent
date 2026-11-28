# Third-party provenance

Project contributions are distributed under Apache-2.0; see [LICENSE](LICENSE). Original notices are retained for adapted code. This project does not claim ownership of third-party contributions.

## Detector implementations

The following records describe the implementations in [`apt_detection_agent/detectors/`](apt_detection_agent/detectors/). VELOX is derived from PIDSMaker; ORTHRUS, NODLINK and OCR-APT are derived from their respective original repositories. The presence of other system profiles in PIDSMaker does not make PIDSMaker the source of those three detector implementations.

| Detector | Implementation source and pinned revision | Adapted components in this project | License |
| --- | --- | --- | --- |
| VELOX | [PIDSMaker](https://github.com/ubc-provenance/PIDSMaker), release `1.0.0`, revision [`91ba9a1`](https://github.com/ubc-provenance/PIDSMaker/tree/91ba9a1ce20be8099dc9afea270b2031ce59607c) | [Word2Vec features and window batches](apt_detection_agent/detectors/features/velox.py); [linear encoder and relation-prediction network](apt_detection_agent/detectors/models/velox.py). | [Apache-2.0](licenses/PIDSMaker-Apache-2.0.txt), [NOTICE](NOTICE). |
| ORTHRUS | Original [ORTHRUS repository](https://github.com/ubc-provenance/orthrus), revision [`e7f25df`](https://github.com/ubc-provenance/orthrus/tree/e7f25dfee1ddd182a955b88f8a90a8cbd4a8e543) | [Tokenization, Word2Vec features and edge batches](apt_detection_agent/detectors/features/orthrus.py); [graph attention network, temporal neighbors and loss](apt_detection_agent/detectors/models/orthrus.py). | [Apache-2.0](https://github.com/ubc-provenance/orthrus/blob/e7f25dfee1ddd182a955b88f8a90a8cbd4a8e543/LICENSE). |
| NODLINK | Original [NODLINK repository](https://github.com/httpsperanza/NODLINK), revision [`434dbe2`](https://github.com/httpsperanza/NODLINK/tree/434dbe2d0be88bd034c4af0c819aed641d2b3758), Sysdig implementation | [Dual FastText features and stability weights](apt_detection_agent/detectors/features/nodlink.py); [stochastic VAE, weighted scoring and streaming graph state](apt_detection_agent/detectors/models/nodlink.py). | Copyright (c) 2024 PKU-OSLAB; [Research-Only MIT License](licenses/NODLINK-Research-Only-MIT.txt). Research and educational use only; commercial use is prohibited by the upstream license. |
| OCR-APT | Original [OCR-APT repository](https://github.com/CoDS-GCS/OCR-APT), revision [`d927daf`](https://github.com/CoDS-GCS/OCR-APT/tree/d927daf6057c80a46bdc5e44d7aa373d4a3ad5d3) | [Relation-degree and idle-time features](apt_detection_agent/detectors/features/ocr_apt.py); [typed relation convolution and one-class loss](apt_detection_agent/detectors/models/ocr_apt.py); [window-local abnormal subgraphs](apt_detection_agent/detectors/models/ocr_subgraphs.py). | [Apache-2.0](licenses/OCR-APT-Apache-2.0.txt). |

The repository/revision table above is the single project record of detector implementation provenance. Runtime configuration and detector artifacts do not duplicate these upstream repository identifiers. Required author and license notices remain in the adapted source files.

### Project adaptations

The project integrates these components with public UUID evidence, fixed UTC windows, frozen training resources and its own detector training/inference interfaces. Adapted implementations do not establish an identical reproduction of the complete upstream systems or their published experimental results. Training and calibration are implemented in [`training.py`](apt_detection_agent/detectors/training.py), with method parameters in [`configs/detectors/`](configs/detectors/).

- VELOX and ORTHRUS fit text embeddings on benign training data, select the fixed final training epoch and calibrate with the maximum benign-validation loss. The detector paths do not run the upstream test-metric-based epoch selection.
- NODLINK retains minimum-training-loss model selection and training Q80 calibration. The training process-name lookup uses the same stability-weighted score as online inference. Test-label diagnostics are excluded. Native text identities may map to multiple observed public UUIDs; graph updates use 10 seconds of event time.
- OCR-APT uses independent node-type networks on window graphs, selects the fixed final epoch and calibrates per-type thresholds on benign validation scores at `1 - contamination` (Q99.9 with the current `0.001` setting). Idle-time scaling is fitted on benign training windows. The detector path excludes upstream label-dependent evaluation/early stopping and unused plotting. Subgraph construction is restricted to the current window. Relation/idle-time features follow `encode_to_PyG.py`; subgraph processing follows `detect_anomalous_subgraphs.py`. Its sampling seed is changed from 0 to the fixed project seed 42.

## Shared utilities and other sources

| Source | Use | Attribution |
| --- | --- | --- |
| [MITRE ATT&CK](https://github.com/mitre-attack/attack-stix-data) | Historical Enterprise/Mobile STIX 2.1 v19.2 resource; removed from the current runtime. | The original license and source hashes remain in Git history; [upstream license](https://github.com/mitre-attack/attack-stix-data/blob/6cda5ad8462c79e14fbb872f4e09059b18e0cfc4/LICENSE.txt). Historical project mappings were not MITRE findings. |
| [PIDSMaker](https://github.com/ubc-provenance/PIDSMaker) | Shared preprocessing utilities originated from revision [`3260273`](https://github.com/ubc-provenance/PIDSMaker/tree/32602734bc9f896be5fc0f03f0a185c967cd6624); current project modules are under [`apt_detection_agent/preprocessing/`](apt_detection_agent/preprocessing/). VELOX's separate source revision is listed above. | [Apache-2.0](licenses/PIDSMaker-Apache-2.0.txt), [NOTICE](NOTICE). |

Agent-R1, Agent Lightning, Cyber-Zero and Cyber Defense Benchmark were engineering references, not copied implementations. Database dumps, audit logs, private labels, teacher outputs, weights and experimental results are not distributed as source code; their own acquisition and redistribution conditions still apply.
