# Knowledge access

Knowledge normalization, indexing and retrieval are implemented in `src/env/knowledge.py`. Sources and model revisions are configured in `configs/knowledge/attack.yaml`; provenance-observable mappings are in `configs/knowledge/provenance_observable_map.yaml`.

The bundled ATT&CK STIX source is version 19.2 at commit `6cda5ad8462c79e14fbb872f4e09059b18e0cfc4`. Raw resources, license and source checksums are retained under `resources/attack/`. Source validation checks configured hashes before normalization. Revoked/deprecated objects and disallowed CTI content are excluded from the runtime index.

The observable map is project-authored retrieval guidance, not ground truth or a claim by MITRE. Runtime queries are constrained by the current partition's relation vocabulary. Knowledge cards remain separate from provenance evidence and carry their source identity.

Use the unified CLI:

```bash
apt-agent knowledge normalize --config configs/knowledge/attack.yaml
apt-agent knowledge index --config configs/knowledge/attack.yaml
apt-agent knowledge verify --config configs/knowledge/attack.yaml
```

Index creation requires configured embedding/reranking resources. Downloads are explicit options; listing or checking an index does not authorize downloading models. The policy receives selected knowledge cards through tools rather than raw corpus files or private labels.
