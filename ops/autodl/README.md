# AutoDL operations

These tools manage deployment and isolation; model and evaluation algorithms live in `src/`.

| File | Purpose |
| --- | --- |
| `bootstrap_runtime.sh`, `environment.py` | Prepare an explicitly selected runtime. |
| `common.py`, `layout.py`, `preflight.py` | Shared path configuration, directory setup and resource checks. |
| `postgres.py` | Shared PostgreSQL administration helpers. |
| `download_dumps.py`, `import_training_dump.py` | Resumable official-input download and database restoration. |
| `prepare_training_databases.py` | Verify snapshots and indexes. |
| `prepare_statistics.py` | Launch configured normal-reference preparation. |
| `prepare_roles.py`, `launch.py`, `verify_isolation.py` | Separate runtime identities, launch processes and check access boundaries. |
| `sync.py`, `asset_plan.py` | Optional source staging and static-resource transfer planning. |
| `deduplicate_cache.py` | Verify identical immutable files before sharing their storage. |
| `shutdown_after_agent.py` | Check full completion and optionally perform authorized shutdown. |
| `*.example.json` | Deployment, role-launch and reward-service templates. |

Use each command's `--help` before supplying real paths. Examples contain placeholders and do not authorize remote mutations. Existing environments should be checked before installing packages. Credentials remain outside the repository.

Production entry points are `python -I -m env.tool_server`, `python -I -m main agent`, `python -I -m learning.sft`, `python -I -m learning.rl` and `python -I -m evaluation.system_metrics`. Isolated Python requires the project to be installed in that interpreter. The tool socket and expected peer UID are supplied explicitly; fixture shortcuts are not production settings.

Prepared detector evaluation is `python -m main evaluate-detectors --base DATA_ROOT --runs RUN_DIR`; it is not duplicated under `ops/`.

The normal synchronization route is the reviewed Git commit. `sync.py` remains an explicit staging alternative, defaults to dry-run and does not activate or delete existing code. It excludes credentials, datasets and generated outputs. A stage-only check neither connects to a server nor trains a model.

Source/test checks are not GPU, PostgreSQL or end-to-end experiment evidence. See [deployment](../../docs/development.md) and [storage layout](../../docs/development.md).

For an expanded Agent comparison plan, the public CLI invokes the configured
launcher with `--plan-stdin`. The launcher checks the plan and frozen inputs,
creates role-owned output directories, and records completed runs only after the
data stream is exhausted. `--config PATH --role ROLE` remains the single-role
entry. Privilege changes belong to this deployment layer, not `src/main.py`.

Private model-connectivity probes and retrospective maintenance helpers live in
the local, ignored `tests/diagnostics/` directory and are not required to reproduce
experiments.
