# Third-party provenance

Project contributions are distributed under Apache-2.0; see [LICENSE](LICENSE). Original notices are retained for adapted code. This project does not claim ownership of third-party contributions.

| Source | Use | Attribution |
| --- | --- | --- |
| [MITRE ATT&CK](https://github.com/mitre-attack/attack-stix-data) | Historical Enterprise/Mobile STIX 2.1 v19.2 resource; removed from the current runtime. | The original license and source hashes remain in Git history; [upstream license](https://github.com/mitre-attack/attack-stix-data/blob/6cda5ad8462c79e14fbb872f4e09059b18e0cfc4/LICENSE.txt). Historical project mappings were not MITRE findings. |
| [PIDSMaker](https://github.com/ubc-provenance/PIDSMaker) | Adapted preprocessing and selected Velox, ORTHRUS and NODLINK components. | [Apache-2.0](licenses/PIDSMaker-Apache-2.0.txt), [NOTICE](NOTICE); adapted modules: `preprocessing/`, `detectors/models/velox.py`, `detectors/models/nodlink.py` and detector training. |
| [OCR-APT](https://github.com/CoDS-GCS/OCR-APT) | Adapted model computations and the full-system comparison pipeline. | [Author license](baseline/ocr_apt/LICENSE), source attribution in code and [baseline scope](baseline/README.md). |
| [NODLINK](https://github.com/httpsperanza/NODLINK) | Method reference; the current detector follows the selected PIDSMaker implementation. | The internal detector uses PIDSMaker neighbor aggregation, FastText and reconstruction MSE, with minimum training-loss weights and benign-validation Q90. The original Sysdig sanitizer is not a runtime dependency. |

Agent-R1, Agent Lightning, Cyber-Zero and Cyber Defense Benchmark were engineering references, not copied implementations. Database dumps, audit logs, private labels, teacher outputs, weights and experimental results are not distributed as source code; their own acquisition and redistribution conditions still apply.

The current VELOX implementation follows PIDSMaker commit `91ba9a1ce20be8099dc9afea270b2031ce59607c`; the older reconstruction components originated from commit `32602734bc9f896be5fc0f03f0a185c967cd6624`. The OCR-APT model implementation is based on commit `d927daf6057c80a46bdc5e44d7aa373d4a3ad5d3`; the project wrapper creates independent node-type networks, uses fixed UTC windows, benign-validation TNR stopping and per-type training Q99.9 thresholds. The full-system implementations under `baseline/` remain separate. Attribution is informational and is not hashed or loaded by the runtime.
