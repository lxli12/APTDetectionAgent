# Third-party provenance

Project contributions are distributed under Apache-2.0; see [LICENSE](LICENSE). Original notices are retained for adapted code. This project does not claim ownership of third-party contributions.

| Source | Use | Attribution |
| --- | --- | --- |
| [MITRE ATT&CK](https://github.com/mitre-attack/attack-stix-data) | Enterprise/Mobile STIX 2.1 v19.2 resources. | [License](resources/attack/v19.2/LICENSE.txt), [source hashes](resources/attack/v19.2/SOURCE_MANIFEST.json). Project normalization and retrieval mappings are separate. |
| [PIDSMaker](https://github.com/ubc-provenance/PIDSMaker) | Adapted preprocessing and selected Velox, ORTHRUS and NODLINK components. | [Apache-2.0](licenses/PIDSMaker-Apache-2.0.txt), [NOTICE](NOTICE), [file provenance](docs/detector-source-manifest.json), [implementation scope](docs/detector-implementations.md). |
| [OCR-APT](https://github.com/CoDS-GCS/OCR-APT) | Adapted model computations and the full-system comparison pipeline. | [Author license](baseline/ocr_apt/LICENSE), source attribution in code and [baseline scope](baseline/README.md). |
| [NODLINK](https://github.com/httpsperanza/NODLINK) | Method reference; the current detector follows the selected PIDSMaker implementation. | [Implementation scope and differences](docs/detector-implementations.md). The original Sysdig sanitizer is not a runtime dependency. |

Agent-R1, Agent Lightning, Cyber-Zero and Cyber Defense Benchmark were engineering references, not copied implementations. Database dumps, audit logs, private labels, teacher outputs, weights and experimental results are not distributed as source code; their own acquisition and redistribution conditions still apply.
