# Third-party provenance

Project contributions are distributed under Apache-2.0; see [LICENSE](LICENSE). Original notices are retained for adapted code. This project does not claim ownership of third-party contributions.

| Source | Use | Attribution |
| --- | --- | --- |
| [MITRE ATT&CK](https://github.com/mitre-attack/attack-stix-data) | Historical Enterprise/Mobile STIX 2.1 v19.2 resource; removed from the current runtime. | The original license and source hashes remain in Git history; [upstream license](https://github.com/mitre-attack/attack-stix-data/blob/6cda5ad8462c79e14fbb872f4e09059b18e0cfc4/LICENSE.txt). Historical project mappings were not MITRE findings. |
| [PIDSMaker](https://github.com/ubc-provenance/PIDSMaker) | Adapted preprocessing and selected VELOX components. | [Apache-2.0](licenses/PIDSMaker-Apache-2.0.txt), [NOTICE](NOTICE); adapted modules: `preprocessing/`, `detectors/models/velox.py`, detector training. |
| [OCR-APT](https://github.com/CoDS-GCS/OCR-APT) | Adapted relation convolution, one-class loss, degree/time features and window-local subgraph construction. | [Apache-2.0](licenses/OCR-APT-Apache-2.0.txt); source attribution in the corresponding modules. |
| [NODLINK](https://github.com/httpsperanza/NODLINK) | Adapted Sysdig dual FastText, stability weighting, stochastic VAE and streaming graph state at `434dbe2d0be88bd034c4af0c819aed641d2b3758`. | Copyright (c) 2024 PKU-OSLAB; [Research-Only MIT License](licenses/NODLINK-Research-Only-MIT.txt). Restricted to research and educational use. |

Agent-R1, Agent Lightning, Cyber-Zero and Cyber Defense Benchmark were engineering references, not copied implementations. Database dumps, audit logs, private labels, teacher outputs, weights and experimental results are not distributed as source code; their own acquisition and redistribution conditions still apply.

The current VELOX implementation follows PIDSMaker commit `91ba9a1ce20be8099dc9afea270b2031ce59607c`; the shared preprocessing utilities originated from commit `32602734bc9f896be5fc0f03f0a185c967cd6624`. The OCR-APT model implementation is based on commit `d927daf6057c80a46bdc5e44d7aa373d4a3ad5d3`; the project wrapper creates independent node-type networks, uses fixed UTC windows, fixed last-epoch selection and per-type benign-validation Q99.9 thresholds. Time scaling is fitted on benign training windows. Unused upstream plotting and label-dependent evaluation/early-stopping paths are excluded. Attribution is informational and is not hashed or loaded by the runtime.

NODLINK keeps its original minimum-training-loss selection and training Q80 calibration. The training process-name lookup is corrected to use the same stability-weighted score as online inference. Test-label diagnostics are excluded. Text identities remain distinct from public UUID evidence.
