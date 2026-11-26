# APTDetectionAgent

An evidence-grounded LLM Agent for streaming provenance investigation, with reusable detectors and DEC-GRPO decision-level credit assignment.

**Paper: link pending publication.** This is research software; implementation checks do not establish complete experimental reproduction.

## Installation

Run the following commands inside your working container, with the current
folder already set to the APTDetectionAgent checkout. Python 3.11 must be
installed first; the previous setup script selected 3.11.18. Creating a venv
uses an existing interpreter and does not install Python itself. If
`python3.11` is unavailable, ask the container administrator to install it
with its venv support before continuing.

### Install Python 3.11

For Ubuntu releases whose configured repositories provide Python 3.11, an
administrator can install the interpreter and venv support:

```bash
sudo apt update
sudo apt install python3.11 python3.11-venv
```

These commands require administrator privileges and available packages; Ubuntu
20.04's default repositories do not supply Python 3.11. For the school container,
ask the administrator to provide Python 3.11, or agree on a user-space installation
location before installing another interpreter. Creating a venv does not require
sudo once Python and its venv support are available.

### 1. Create and activate the Python environment
（已验证）

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Repeat `source .venv/bin/activate` in each new terminal before running Python
commands. A setup script run with `bash` cannot activate the parent terminal.
Python dependencies and their download locations are declared in requirements.txt.
These instructions do not require installing the project in editable mode.
Launch scripts set the source import path themselves.

The selected GPU build is PyTorch 2.8.0 with CUDA 12.6 wheels and matching PyG
extensions. See the [PyTorch version instructions](https://pytorch.org/get-started/previous-versions/).
The host NVIDIA driver must support the selected build; installing Python
packages does not install or upgrade the host driver. The CUDA version shown
by `nvidia-smi` describes driver capability, not an installed CUDA Toolkit.

### 2. Install and configure PostgreSQL 17

PostgreSQL is a separate service. The psycopg packages in requirements.txt
provide Python clients, not the database server. An administrator can use the
[official Ubuntu installation instructions](https://www.postgresql.org/download/linux/ubuntu/)
to configure the PostgreSQL package repository on a supported Ubuntu release,
then install the selected major version:

```bash
# Administrator only; after configuring the supported PostgreSQL repository.
sudo apt update
sudo apt install postgresql-17 postgresql-client-17
```

Ubuntu 20.04 is not listed among the current supported Ubuntu releases in that
repository. Do not blindly apply these repository instructions to the school's
20.04 host. The administrator must choose an appropriate PostgreSQL 17 deployment
for the container or provide an existing service. Containers also may not run
systemd, so service startup depends on that deployment.

For a copied PostgreSQL 17 data directory, have the administrator configure the
server to use the restored cluster with the correct ownership, extensions and
configuration. Do not run `initdb` over the copied directory. Installing the
server does not automatically import the project's datasets.

The investigation database account needs CONNECT on the chosen database,
USAGE on its data schema, and SELECT on the provenance tables. It must not be a
superuser or have write privileges: the current dataset reader checks this.
An administrator can provision it for an existing restored database, for example:

```sql
CREATE ROLE apt_reader LOGIN;
-- In psql, set its password interactively:
\password apt_reader
GRANT CONNECT ON DATABASE your_dataset_database TO apt_reader;
\connect your_dataset_database
GRANT USAGE ON SCHEMA public TO apt_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO apt_reader;
```

Replace the database and schema names with the restored dataset's actual names.
Inside a container, `127.0.0.1` means that container's network namespace; use the
address supplied by the administrator when PostgreSQL runs elsewhere.

### 3. Configure API keys and database connections

`api_key_env` in configs/agent.yaml or configs/baselines.yaml names the environment
variable holding the key. The current API Agent profile uses DEEPSEEK_API_KEY;
the OCR-APT API profiles use CLOSEAI_API_KEY. Set only the keys needed by the
selected profile, and configure its provider URL/model in the corresponding YAML.
A fully local model does not need the API Agent's key.

```bash
export DEEPSEEK_API_KEY='YOUR_API_KEY'
# Only for the corresponding OCR-APT API profile:
export CLOSEAI_API_KEY='YOUR_API_KEY'

# Example: replace every connection value with the actual restored database.
export APT_DSN_THEIA_E3='host=DATABASE_HOST port=5432 dbname=YOUR_DATABASE user=apt_reader password=YOUR_PASSWORD'
```

The detector registry's `dsn_env` selects the variable for each dataset, for
example APT_DSN_CADETS_E3 or APT_DSN_THEIA_E3. Defining a DSN does not create a
database. Quote/escape values according to PostgreSQL conninfo syntax if a
password contains spaces, quotes or backslashes.

For reuse across terminals, put these assignments in a private, Git-ignored
`.env` file and load your own file explicitly after activating the environment:

```bash
set -a
source .env
set +a
```

Copying a template or creating `.env` alone does not load it. There is currently
no .env.example supplied by this repository; the assignments above document the
required names. Paths stay in configs/paths.yaml, not in a second .env path list.
The current source-export CLI separately accepts a protected JSON credential
file with `host`, `port`, `user` and `password`; its example below documents that existing
interface. It has not yet been unified with the DSN interface.

### Container home directory and writable paths

A private container still has Linux users and file permissions. The school's
entry command runs the shell as UID/GID 1001:1001, not as root. `HOME=/` means
programs are told that this user's home directory is `/`; it does not grant
permission to write there. `cd` changes the working directory, not HOME or
permissions. Ask the administrator to configure a writable home for UID 1001.

If only pip/cache writes are blocking installation, use a project-local cache
without redefining HOME or introducing a .runtime directory:

```bash
mkdir -p "$PWD/.cache/pip"
export PIP_CACHE_DIR="$PWD/.cache/pip"
export XDG_CACHE_HOME="$PWD/.cache"
```

This redirects compatible tools' caches; it is not a substitute for correcting
the container user's home directory. The virtual environment remains in .venv.
Dataset/result/model paths are configured in configs/paths.yaml.

## Download datasets manually

The experiment inputs are PIDSMaker's preprocessed PostgreSQL dumps of DARPA
TC E3/E5 and OpTC, rather than a second automatic raw-log download pipeline.
Sources: [upstream installation guide](https://github.com/ubc-provenance/PIDSMaker/blob/velox/settings/ten-minute-install.md),
[shared download folder](https://drive.google.com/drive/folders/1hqfz8__zVqb3QzBuOI2SxrW4lLIdYqFr),
and [upstream per-dataset download identifiers](https://github.com/ubc-provenance/PIDSMaker/blob/main/download_datasets.sh).
Download the selected files in your browser and transfer them yourself; this
repository does not download datasets or labels during preprocessing.

configs/paths.yaml lists the exact destination of every dump under `dumps`.
Their relative paths are resolved from data_root. Default layout:

```text
data/raw_datasets/
  cadets_e3.dump             cadets_e5.dump
  theia_e3.dump              theia_e5.dump
  clearscope_e3.dump         clearscope_e5.dump
  fivedirections_e3.dump     fivedirections_e5.dump
  trace_e3.dump
  optc_h201.dump             optc_h501.dump             optc_h051.dump
```

| Dataset | Manual download | Dump path relative to data_root |
|---|---|---|
| CADETS_E3 | [Google Drive](https://drive.google.com/file/d/1DGcGBhpavNmXTnCDd_s4NWBNh2n4-6nd/view) | `data/raw_datasets/cadets_e3.dump` |
| THEIA_E3 | [Google Drive](https://drive.google.com/file/d/1p7HoH5SdMEFi0vkrEtMeG7B-hpw741p6/view) | `data/raw_datasets/theia_e3.dump` |
| CLEARSCOPE_E3 | [Google Drive](https://drive.google.com/file/d/1v8vsgJxv4OPFVxx8UlYvixDq8FpkIqkd/view) | `data/raw_datasets/clearscope_e3.dump` |
| FIVEDIRECTIONS_E3 | [Google Drive](https://drive.google.com/file/d/17YHqUMbuNwP05iaOaifxvcQc2oC9pJbZ/view) | `data/raw_datasets/fivedirections_e3.dump` |
| TRACE_E3 | [Google Drive](https://drive.google.com/file/d/1xZNBbhWQO0xGVBsg6ujdPh9UMUXiUQQd/view) | `data/raw_datasets/trace_e3.dump` |
| FIVEDIRECTIONS_E5 | [Google Drive](https://drive.google.com/file/d/1EkxlbReJgMHW4TwAypPggQBA-RTRVxs4/view) | `data/raw_datasets/fivedirections_e5.dump` |
| optc_h201 | [Google Drive](https://drive.google.com/file/d/1OSZXCQrocFSRN7wkPM02p-BqE2WmgdLD/view) | `data/raw_datasets/optc_h201.dump` |
| optc_h501 | [Google Drive](https://drive.google.com/file/d/1046BVjpMql1bb5WHr9yQeB6Uq6RpngbM/view) | `data/raw_datasets/optc_h501.dump` |
| CADETS_E5 | [Google Drive](https://drive.google.com/file/d/1Xiq7w0Ofz4jZG2PVFuNqi_i0fm28kRcT/view) | `data/raw_datasets/cadets_e5.dump` |
| THEIA_E5 | [Google Drive](https://drive.google.com/file/d/1Q0rCCj2KnJeOqJN2NcmHnDBF1sl33g9x/view) | `data/raw_datasets/theia_e5.dump` |
| CLEARSCOPE_E5 | [Google Drive](https://drive.google.com/file/d/1zfQBbpIRIqo5EugAT5Ou0354Ii_naINC/view) | `data/raw_datasets/clearscope_e5.dump` |
| optc_h051 | [Google Drive](https://drive.google.com/file/d/1zzwge346AdAdxldykZOai5FtUrIaWc6q/view) | `data/raw_datasets/optc_h051.dump` |

An upstream archive may bundle several dumps; extract it manually and put each
.dump at its configured destination. These names are input locations, not a
claim that the dumps have already been downloaded or restored.

For labels and dataset date metadata, manually download the upstream PIDSMaker
repository archive from [GitHub](https://github.com/ubc-provenance/PIDSMaker).
Copy `pidsmaker/config/config.py` and `Ground_Truth/orthrus/`, preserving their
relative structure, into the configured data.evaluation_source_metadata folder.
The evaluator reads those files; they are not Agent inputs. This project uses
ORTHRUS node-UUID labels, not labels inferred from model output. The upstream
[dataset documentation](https://ubc-provenance.github.io/PIDSMaker/guide/datasets/)
describes the available label sources. Do not mix a dataset configuration from
one upstream snapshot with labels from an unrelated snapshot.

Edit train_partitions and test_partitions in configs/experiment.yaml to choose
Agent training and evaluation datasets. Attack counts are derived from the
selected label files, not configured beside the partition names. Per-dataset
normal train/validation/test dates are distinct from this Agent-level split.

## Preprocess the downloaded inputs

Start PostgreSQL 17 and configure its connection variables. Use an account
allowed to create and restore databases for this step; the Agent's read-only
account is configured afterwards.

```bash
export PGHOST='DATABASE_HOST'
export PGPORT=5432
export PGUSER='RESTORE_USER'
read -s -p 'PostgreSQL password: ' PGPASSWORD; echo
export PGPASSWORD
bash scripts/run_preprocessing.sh THEIA_E3
```

The script reads each dump path from configs/paths.yaml, creates its configured
database, and runs pg_restore. It does not download files or overwrite an
existing database. Restoring a PostgreSQL dump is the input preparation step;
method-specific graph construction and feature extraction run through
scripts/run_detectors.sh, so the two stages do not duplicate feature pipelines.
A running cluster copied from AutoDL must not be restored over blindly.

After placing the private metadata and labels, generate the split manifests
with the existing `control split` command, specifying those configured paths:

```bash
PYTHONPATH=src python -m main control split --help
```

## Prepare detectors and run the Agent

After input preparation and selecting actual database connections, detector
settings and model credentials, use these entries in order:

```bash
bash scripts/run_detectors.sh
bash scripts/run_agent.sh
```

The current Agent script prepares a job, not a complete unattended deployment:
it still requires a real detector run, job directory and tool UID. Follow the
Agent section for launching that prepared job. SFT and RL are later stages.
All random operations use the fixed constant 42. There are no seed directories
or cross-seed report axes. Internal third-party RNG arguments receive that
constant; they are not experiment configuration choices.

## Quick Start

Display CLI usage without model API or database calls:

```bash
PYTHONPATH=src python -m main --help
```

A real investigation requires prepared graphs, detector weights and model credentials; the commands below use those inputs. Debugging fixtures are not an experiment dependency.

Inspect reusable experiment commands:

```bash
bash scripts/run_agent.sh prepare --help
bash scripts/run_detectors.sh --help
bash scripts/run_baseline.sh --help
```

The four non-baseline launch scripts keep editable defaults at the top. After binding real paths and resource identities, use `bash scripts/run_agent.sh`, `bash scripts/run_detectors.sh`, `bash scripts/train_sft.sh`, or `bash scripts/train_rl.sh` without repeating arguments. Agent defaults prepare a task; they do not start an investigation. Replace the `REPLACE_*` entries before use. Detector defaults prepare the `agent_train` split. Passing options only extends the defaults (for example, `bash scripts/train_sft.sh --config /path/to/sft.yaml`); explicit Agent/detector subcommands retain the full CLI usage below. Scalar options supplied last override defaults; repeatable options such as `--set` accumulate. All four scripts resolve relative paths from the repository root. `PYTHON=/path/to/python` selects the interpreter.

Configure `configs/agent.yaml`, `configs/detectors/registry.yaml` and the relevant method profiles. `configs/paths.yaml` sets the shared root used to expand `/root` paths. Replace path/snapshot placeholders with actual prepared inputs. Credentials belong in environment variables or protected server files, never committed YAML.

## Reproducing Results

Commands below are interfaces, not claims that a complete paper matrix has been reproduced. Run from the repository root after preparing data and dependencies.

### Detectors

For a fresh experiment, use a new `experiment` name and processed-artifact directory in the task YAML. Keep historical artifacts in their original directories. Select `THEIA_E3`; every method uses the fixed random seed 42. The shared public split is April 2–8 for training, April 9 for normal validation, and April 10, 12 and 13 for testing (2018, source dates in US/Eastern); input windows are UTC-aligned half-open 900-second intervals.

After restoring the raw database snapshot, export the shared evaluation population. The source receipt identifies the restored snapshot and dataset; credentials are a protected JSON file containing `host`, `port`, `user` and `password`. This command reads public provenance events, not attack labels.

```bash
PYTHONPATH=src python -m preprocessing.source_cli \
  --source /path/to/verified-source-receipt.json \
  --credentials /path/to/protected-readonly-credentials.json
```

Prepare one configured task:

```bash
apt-detector prepare --config /path/to/task.yaml --split agent_train
```

Run the same public command through the shell entry point:

```bash
bash scripts/run_detectors.sh prepare --config /path/to/detector-config.yaml
```

Select methods, datasets and `workers` in the detector YAML. All methods use the fixed random seed 42. The CLI runs independent preparations in a process pool when `workers > 1`; choose the count for your available hardware. Completed artifacts are reused. The repository does not contain a personal-server scheduler, fixed memory thresholds or embedded database credentials.

Default preparation publishes preprocessing resources, selected model weights, benign-validation calibration and a verified runtime manifest. It does not run test inference, publish test scores, or calculate label-based metrics. The Agent's detector service computes scores for each released window.

For explicit development validation, set `offline_scoring: true` in a **separate experiment configuration/output directory**, run `apt-detector prepare`, then evaluate those saved scores without retraining. The explicit cold/cache equivalence measurement also requires these offline scores; normal Agent execution does not:

```bash
apt-agent evaluate-detectors --base /root/APTDetectionAgent --runs /path/to/detector/run --workers 8
```

Each detector owns its model training, normal validation, model selection and threshold calculation. VELOX and ORTHRUS use the configured final training epoch and a maximum benign-validation score threshold. NODLINK keeps native minimum-training-loss selection and benign-validation Q90. OCR-APT trains type-specific networks independently, retains benign-validation TNR early stopping, and sets each final type threshold to benign-validation Q99.9. Final OCR calibration uses validation node-window score records; early stopping uses per-UUID maxima. Default preparation stops after calibration. Only explicit offline scoring traverses the complete test input; only the independent evaluator reads attack labels. `apt-agent qualify-detectors --config /path/to/qualification.json --private-report /path/to/private-report.json` is a separate developer evaluation command.

The Agent uses the same frozen detectors on newly released UTC 900-second windows; it does not invoke full-system baselines or read their final predictions. Native inference resources, devices, timeouts, concurrency, prefetching and tool page limits are configured in the detector and Agent YAML files. Detector window results and necessary state are committed independently from Agent investigation state, allowing next-window prefetch and replay of an interrupted Agent window without repeating committed detector updates.

Long stages show timestamped progress bars. Interactive terminals update in place; background logs retain periodic completed/total progress. Configure `defaults.progress` in `configs/agent.yaml` for display mode, timezone and refresh intervals. Failures remain visible with their actual traceback. Keep foreground and background launches on the same public CLI; use `tmux` or `nohup` to preserve a run after disconnecting.

### Agent

Prepare the auxiliary normal reference from the same database snapshot before starting an investigation. Its JSON configuration specifies `partition`, `snapshot_id`, `dsn_env` and `interval_ns`; the random seed is fixed at 42. The DSN is read from the named environment variable. Choose a reference interval that divides the 900-second Agent window. This command reads only the public normal training dates, writes one reference JSON and removes temporary fit summaries; it does not train or calibrate a fifth detector.

```bash
apt-control prepare-reference --config /path/to/normal-reference-config.json \
  --output /path/to/normal_profiles.json
```

Prepare one run using a reusable model profile and existing detector artifacts:

```bash
bash scripts/run_agent.sh prepare --partition CADETS_E3 --model deepseek-v4-pro \
  --detector-run RUN_NAME --detector-config /path/to/detectors.yaml \
  --job /path/to/job --tool-uid TOOL_UID \
  --set normal_profiles=/path/to/normal_profiles.json \
  --output /path/to/result
```

Use `--set dotted.key=value` for existing settings. Tool execution settings are frozen in `task.tool_execution`: `--set tool_execution.neighbor_query_events_per_read=1000` limits the events fetched per database read during neighbor aggregation, while `--set tool_execution.neighbor_event_example_limit=3` controls examples per neighbor; neither changes full-range relation counts. `tool_limits.query_entity_events.entity_events_per_page` / `neighbors_per_page` controls the returned page size. Memory ranking and snippet sizes are configured under `memory.retrieval`. These settings are not model-authored tool arguments. All maintained configuration templates under `configs/` include Chinese field explanations. The generated tool configuration and Agent configuration are separate. Start them with an explicitly configured deployment launcher; deployment helpers are local-only and are not part of the public source. The prepare command does not launch an investigation. A directly configured Agent entry is `apt-agent agent --config /path/to/agent.yaml --output /path/to/result`, with `--resume` only for a compatible saved run. Recovery restarts the unfinished Agent window from the last completed-window checkpoint and reuses already committed detector windows. Agent and detector progress are stored separately; `execution.detector_prefetch` enables one-window lookahead and `execution.detector_workers` controls concurrency within a window. Old window-protocol artifacts require rebuilding and retraining; implementation-identity bypasses are not supported.

Evaluate a completed run using its saved configuration:

```bash
bash scripts/run_agent.sh evaluate --output /path/to/result
```

### Full-system baseline

```bash
bash scripts/run_baseline.sh --system ocr_apt --dataset CADETS_E3 \
  --protocol normal_validation --source-run /path/to/ocr/run.json
```

`official` and `normal_validation` are different validation protocols. See [baseline documentation](baseline/README.md).

OCR-APT selects its device through `ocr_apt.model.gpu` in `configs/baselines.yaml`: `0` uses the first visible CUDA device and `-1` uses CPU. `CUDA_VISIBLE_DEVICES` controls which physical GPUs the process can see. Validation metrics are computed on detached CPU tensors while model computation stays on the configured device.

### Background execution and GPU allocation

The public commands run in the foreground and return nonzero on failure. On a remote server, detach them with a shell wrapper that preserves both the log and actual exit status:

```bash
mkdir -p /path/to/job
nohup bash -c '
  trap '\''status=$?; printf "%s\n" "$status" > /path/to/job/exit-status'\'' EXIT
  export PYTHON=/path/to/runtime/bin/python
  export CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=42
  bash scripts/run_detectors.sh prepare --config /path/to/task.yaml
' > /path/to/job/run.log 2>&1 < /dev/null &
echo "$!" > /path/to/job/pid
tail -f /path/to/job/run.log
```

Run this from the source checkout. Use a separate job directory and configuration for each method. On two GPUs, run two independent jobs with `CUDA_VISIBLE_DEVICES=0` and `1`; each job addresses its assigned GPU as `cuda:0`. A saved PID indicates a launch, not completion: inspect the exit status and the method's completed artifacts; evaluation is a separate explicit action. Replace the wrapped command with the corresponding baseline or Agent command for those stages. Baseline products must use a separate `--output-root`, and their `--source-run` must refer to the new detector preparation's public graphs.


`defaults.budgets.window_action_limit` defaults to `20`: successful ordinary tools (including empty reads and memory writes) count across all cases in one window; rejected actions do not. At the limit, the final result is shown and only `advance_time` is accepted. Its optional `updates` reuse ordinary `update_investigation` / `manage_alert` arguments and commit atomically before the checkpoint releases the next window. New IDs are returned through `memory_changes`; unresolved tasks and recent action history enter subsequent contexts. The removed phase-based contract is not compatible with old checkpoints: inspect or resume historical runs with their exact archived source.

Release training jobs before loading a large local policy. For multi-GPU local inference, set `policy.device_map=balanced` and optionally `policy.max_memory` (for example `{0: 28GiB, 1: 28GiB}`); leave `device_map` unset for the ordinary single-device path. Set `context.model_info.context_window`, `context.max_input_tokens` and `context.max_output_tokens` explicitly when comparing models under the same context budget. These limits do not grow with the model's advertised capacity.

The Agent configuration enables Qwen thinking through `context.tokenizer.chat_template_kwargs.enable_thinking: true`. The same template option controls generation and input counting. Thinking tokens share the configured output limit; the raw response and token trace retain them. Only the answer after a completed `</think>` is parsed as a decision. An unfinished thinking response is rejected by the normal validation path. Teacher-generation configuration is separate.

### Teacher generation, SFT and RL

```bash
apt-trajectories --help
bash scripts/train_sft.sh --config configs/learning/sft.yaml
bash scripts/train_rl.sh --config configs/learning/rl.yaml
```

Teacher generation uses the shared Agent loop; filtering precedes SFT conversion. SFT and RL inputs and outputs are resolved from `configs/paths.yaml`. Ground truth is evaluated by an independent process and is not supplied to policy or tool inputs.

## Source conventions

Public commands are implemented in `src/` and invoked through the Bash scripts in `scripts/`. Experiment reproduction does not require `tests/`. Temporary debugging and monitoring checks live in the local, Git-ignored `tests/` directory and are excluded from public releases.

Design documents remain local and are excluded from source releases. Implementation comments may be Chinese; runtime messages and public documentation are English. Source attribution is retained in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [NOTICE](NOTICE) and the component licenses.


## Run artifacts

Keep one run directory per configuration/source identity. Do not copy an existing run into a new output path to change its identity.

| Path within a run | Purpose | Consumer |
| --- | --- | --- |
| `events.jsonl` and referenced content-addressed objects | Append-only actual inputs, model outputs, tool feedback, transactions and compression audit | Replay, trace audit, independent evaluation |
| `state/checkpoint.json` | Latest completed-window state and committed trace boundary | Resume only |
| `state/detector/` | Committed detector windows and their content-addressed state | Detector continuation and window reuse |
| `investigation.json`, `run.json`, `metrics.json` | Final investigation projection, run identity/status and measured usage | Human inspection and downstream evaluation |

Context projection and summaries are model input views; they never replace raw tool evidence. Human progress logs do not establish a committed decision. Checkpoint retention defaults to latest-only; original immutable evidence remains referenced rather than copied into parallel report directories. Historical experiments stay with their exact source/configuration and are not rewritten by source cleanup.

Model capacity discovery and tokenizer-specific counting are assembled in `apt_agent.factory`; `ContextBuilder` consumes the supplied budget and counter without loading model backends. Current model code imports concrete `detectors.models.temporal`, `ocr_apt` and `nodlink` modules. Full-object checkpoints referencing former package-level classes require the corresponding archived source; the current package does not redirect historical class paths.

## Implementation notes

```mermaid
flowchart LR
    D[Provenance events] --> P[Preprocessing]
    P --> M[Velox / ORTHRUS / OCR-APT / NODLINK]
    P --> E[Environment and tools]
    M --> E
    A[Agent: policy, context, memory] <--> E
    E --> T[Traces and evidence]
    T --> G[Teacher filtering and SFT data]
    G --> S[SFT]
    S --> R[RL and DEC-GRPO]
    R --> A
    T --> V[Detection, investigation and timing evaluation]
    GT[Isolated ground truth] --> V
```


The model emits one `{decision_summary, action: {tool_name, arguments}}` object per step. Eight read/control tools use their execution names: `query_detector`, `read_audit_events`, `query_entity_events`, `compare_normal_profile`, `search_observed_entities`, `read_records`, `read_memory`, and `advance_time`. Three memory tools handle cases, investigation notes/tasks/links, and alerts: `manage_case`, `update_investigation`, and `manage_alert`. The runtime derives IDs, time boundaries and configured page sizes; model-side `memory_ops` and separate context card limits are removed.

`time` selects `current`, an explicit UTC `[start,end)` range, or `{record_id}` for a saved record's event range. Results include entity properties and event details; `page_token` continues a frozen query. Waiting tasks record their actual wake trigger. The Agent chooses a task through `read_memory`, which returns its investigation basis; advancing a window preserves unfinished tasks and requires a reason. All consecutive action failures share `budgets.consecutive_rejection_limit`, default 5. A successful action resets it; exhausted corrections enter a bounded submission cycle.

There is no knowledge-base service, tool, dependency or required resource manifest. This is an interface-breaking change for **new runs**. Historical traces/checkpoints require their archived source and configuration; do not resume old experiments under the new contract.

Every new window starts with a successful current-window `query_detector` call before general investigation. This minimum gate does not limit detector queries: the model may compare detectors, investigate, and return to another detector. Empty successful results satisfy the entry condition but do not establish absence of attacks. Already queried scopes, unread pages and exact shared entities/events guide subsequent queries; overlap is navigation, not a fused score or attack label.

Detector pages return up to 100 anomaly cards, ranked by detector score. Other pages default to 10. These are upper bounds: after history compaction, oversized input pages are reduced with exact displayed/unread ranges and continuation tokens. Raw results remain intact; unread rows are not marked as read or added through history summaries. Subgraph member pages retain event endpoints. Cross-window continuation preserves original arguments and visibility; memory pages preserve their result version. Event queries count matches once and reuse the total. `compare_normal_profile` accumulates statistics across pages; retrying a page does not double-count it, and normal percentiles require complete, comparable coverage.

Memory contains cases, notes/hypotheses, tasks, links and alerts. Tasks point to supporting hypotheses/completion notes; notes do not maintain reverse task links. Case-scoped search includes explicitly linked evidence. Context contains environment information and investigation state, relevant memory, chronological feedback and an optional summary of the older prefix. A record's same-version body appears once per input; repeated hits retain its ID without position-path references. Entities directly include their properties.

`ablations.disable_memory`, `disable_detector`, `disable_history`, and `disable_compaction` control cross-window memory, detector access, historical input and summarization. Disabling compaction prevents history summarization; paging remains available, and input that still cannot fit stops explicitly. Memory replacement uses `get_agent(..., memory_factory=...)`; training and evaluation share model/context interfaces.

The default total context cap is 32,768 tokens, matching [Qwen3-8B's native context](https://huggingface.co/Qwen/Qwen3-8B), and further bounded by actual model metadata. With 4,096 output tokens and a 1,024-token margin, input allowance is 27,648. These are configurable allocations. Thinking shares the output allowance. Compaction has a separate 2,048-token output allowance and checks its own complete input against capacity; it starts when candidate decision input exceeds its reserved budget. Its English prompt receives the previous summary, source actions and retained context. Empty summaries are accepted. Updating current memory does not invalidate historical summaries; later budget pressure extends the summarized prefix.

## Investigation prompt

`prompts/agent.txt` separates mission and submission criteria, evidence gathering, node-level reporting, data visibility, memory continuation, and the action protocol. A confirmed attack must be represented by the supported process/file/netflow UUIDs in the alert's `nodes`; prose alone does not submit nodes. Alert updates replace the full node set. Unknown branches remain questions until supported or rejected.

The organization draws on the explicit task/observation separation in [SWE-agent's configuration](https://github.com/SWE-agent/SWE-agent/blob/main/config/default.yaml) and task/context/output examples in [Agentless's prompts](https://github.com/OpenAutoCoder/Agentless/blob/main/agentless/repair/repair.py). Domain criteria and tool contracts here are specific to provenance investigation. These references do not establish detection performance for this prompt.
