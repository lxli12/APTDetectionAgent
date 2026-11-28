# APTDetectionAgent

An evidence-grounded LLM Agent for streaming provenance investigation, with reusable detectors and DEC-GRPO decision-level credit assignment.

**Paper: link pending publication.** This is research software; implementation checks do not establish complete experimental reproduction.

## Installation

Run installation commands inside the working container. Start in the
APTDetectionAgent checkout. Choose either the administrator or ordinary-user
installation method below, according to the permissions available to you.

### 1. Install Python 3.11 and project dependencies

**With administrator access:** on Ubuntu releases whose configured repositories
provide Python 3.11, install the interpreter and venv support:

```bash
sudo apt update
sudo apt install python3.11 python3.11-venv
```

Ubuntu 20.04's default repositories do not provide Python 3.11. Alternatively,
use the ordinary-user method used in the school container below. It needs an
existing Python with pip and a writable `/workspace`; replace that prefix with
your own writable location when deploying elsewhere.

```bash
python3 -m pip install --no-cache-dir --target "$PWD/.cache/uv-tool" uv
export UV_PYTHON_INSTALL_DIR=/workspace/python
export UV_PYTHON_BIN_DIR=/workspace/bin
export UV_CACHE_DIR="$PWD/.cache/uv"
"$PWD/.cache/uv-tool/bin/uv" python install 3.11.18
export PATH="/workspace/bin:$PATH"
```

For either method, create the project environment and install dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If GitHub cloning stalls on the pinned nostril dependency, download its exact
source archive and use a temporary requirements file instead:

```bash
mkdir -p .cache
curl -fL --connect-timeout 30 --speed-limit 1024 --speed-time 120 \
  -o .cache/nostril.zip \
  https://codeload.github.com/casics/nostril/zip/fbc0c91249283a9fbc9036206391ce1138826fd3
python - <<'PYTHON'
from pathlib import Path
source = Path("requirements.txt")
archive = Path(".cache/nostril.zip").resolve()
lines = [str(archive) if line.strip().startswith("nostril @") else line
         for line in source.read_text().splitlines()]
Path(".cache/requirements-local.txt").write_text("\n".join(lines) + "\n")
PYTHON
python -m pip install --no-cache-dir -r .cache/requirements-local.txt
```

Repeat `source .venv/bin/activate` in each new terminal before running Python
commands. A setup script run with `bash` cannot activate the parent terminal.
Python dependencies and their download locations are declared in requirements.txt.
These instructions do not require installing the project in editable mode.
Launch scripts switch to the repository root before invoking the package.
Install the original tokenizer resources once with `python -m nltk.downloader punkt punkt_tab`; use `NLTK_DATA` when they live in a custom directory.

The selected GPU build is PyTorch 2.8.0 with CUDA 12.6 wheels and matching PyG
extensions. See the [PyTorch version instructions](https://pytorch.org/get-started/previous-versions/).
The host NVIDIA driver must support the selected build; installing Python
packages does not install or upgrade the host driver. The CUDA version shown
by `nvidia-smi` describes driver capability, not an installed CUDA Toolkit.

### 2. Download datasets

The experiment inputs are PIDSMaker's preprocessed provenance datasets, published
as Parquet files in the
[`pidsmaker/datasets`](https://huggingface.co/datasets/pidsmaker/datasets)
repository. Datasets are read in place; no database server or import step is
required.

```bash
python -m pip install --upgrade huggingface_hub

hf download pidsmaker/datasets \
  --repo-type dataset \
  --include "cadets_e3/*" "theia_e3/*" \
  --local-dir data/datasets
```

Replace the `--include` patterns with the datasets listed in
configs/experiment.yaml. Each dataset keeps its upstream lower-case folder name,
which is also the dataset name used throughout this repository.
Available datasets and their sizes are listed in the upstream
[dataset documentation](https://ubc-provenance.github.io/PIDSMaker/guide/datasets/).
`configs/paths.yaml` defines the dataset directory (`data.datasets`), with the
default layout:

```text
data/datasets/cadets_e3/
data/datasets/theia_e3/
```

### 3. Configure API keys

`api_key_env` in configs/agent.yaml names the environment
variable holding the key. Set the key for the selected Agent or teacher profile;
frozen detector inference does not call an LLM API. A fully local policy does
not require an API key.

```bash
export DEEPSEEK_API_KEY='YOUR_API_KEY'
```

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

## Labels and splits

Evaluation reads the pinned `data/metadata/labels-manifest.json` and its
`Ground_Truth/orthrus` CSV files. The manifest records campaign time ranges,
UUID counts. Public dataset dates are stored in
`data/metadata/dataset_public.json`. Agent training and test membership
is defined in `configs/experiment.yaml` and must agree with the label manifest.

## Prepare splits

Datasets are read in place from `data/datasets/<DATASET>`; there is no import,
restore or database step before running detectors.

Use the existing `data/metadata/dataset_public.json`, `labels-manifest.json` and label CSV files. The repository does not regenerate them.

## Prepare detectors and run the Agent

After downloading the datasets and configuring detector settings and model
credentials, use these entries in order:

```bash
bash scripts/run_detectors.sh
bash scripts/run_agent.sh
```

The current Agent script prepares a job, not a complete unattended deployment:
it still requires a real detector run and job directory. Follow the
Agent section for launching that prepared job. SFT and RL are later stages.
All random operations use the fixed constant 42. There are no seed directories
or cross-seed report axes. Internal third-party RNG arguments receive that
constant; they are not experiment configuration choices.

## Quick Start

Display CLI usage without model API calls:

```bash
python -m apt_detection_agent --help
```

A real investigation requires prepared graphs, detector weights and model credentials; the commands below use those inputs. Debugging fixtures are not an experiment dependency.

Inspect reusable experiment commands:

```bash
bash scripts/run_agent.sh prepare --help
bash scripts/run_detectors.sh --help
```

The four launch scripts keep editable defaults at the top. After binding real paths and resource identities, use `bash scripts/run_agent.sh`, `bash scripts/run_detectors.sh`, `bash scripts/train_sft.sh`, or `bash scripts/train_rl.sh` without repeating arguments. Agent defaults prepare a task; they do not start an investigation. Replace the `REPLACE_*` entries before use. Detector defaults prepare the `agent_train` split. Passing options only extends the defaults (for example, `bash scripts/train_sft.sh --config /path/to/sft.yaml`); explicit Agent/detector subcommands retain the full CLI usage below. Scalar options supplied last override defaults; repeatable options such as `--set` accumulate. All four scripts resolve relative paths from the repository root. `PYTHON=/path/to/python` selects the interpreter.

Configure `configs/agent.yaml`, `configs/detectors.yaml` and the relevant method profiles. `configs/paths.yaml` sets the shared root for relative paths. Replace path/snapshot placeholders with actual prepared inputs. Credentials belong in environment variables or protected server files, never committed YAML.

## Reproducing Results

Commands below are interfaces, not claims that a complete paper matrix has been reproduced. Run from the repository root after preparing data and dependencies.

### Detectors

For a fresh experiment, use a new `experiment` name and processed-artifact directory in the task YAML. Keep historical artifacts in their original directories. Select `theia_e3`; every method uses the fixed random seed 42. The shared public split is April 2–8 for training, April 9 for normal validation, and April 10, 12 and 13 for testing (2018, source dates in US/Eastern); input windows are UTC-aligned half-open 900-second intervals.

After preparing the dataset, export the shared evaluation population. The source receipt identifies the dataset snapshot. This command reads public provenance events, not attack labels.

```bash
python -m apt_detection_agent export-universe \
  --source /path/to/verified-source-receipt.json
```

Prepare one configured task:

```bash
python -m apt_detection_agent detector train --config /path/to/task.yaml --datasets_name cadets_e3
```

Run the same public command through the shell entry point:

```bash
bash scripts/run_detectors.sh --config configs/detectors.yaml --datasets_name cadets_e3 theia_e3
```

Select methods in `configs/detectors.yaml`, their parameters in `configs/detectors/<method>.yaml`, and available data sources in `configs/preprocessing.yaml`; select actual datasets with `--datasets_name`. Training `workers`, devices and thread counts belong to `configs/execution.yaml`. All methods use the fixed random seed 42. The CLI runs independent preparations in a process pool when `workers > 1`; choose the count for your available hardware. Completed artifacts are reused. The repository does not contain a personal-server scheduler, fixed memory thresholds or embedded credentials.

Default preparation publishes preprocessing resources, selected model weights, method-specific benign calibration and a verified runtime manifest. It does not run test inference, publish test scores, or calculate label-based metrics. The Agent's detector service computes scores for each released window.

Standalone detector testing loads the existing frozen artifacts and reuses the environment's complete 15-minute windows. It runs all enabled detectors concurrently, without an LLM or retraining. Labels are loaded only after inference finishes:

```bash
bash scripts/eval_det_base.sh --config configs/detectors.yaml --datasets_name cadets_e3 theia_e3
```

Each detector run has one `evaluation/` directory containing `metrics.json`, `false-positive-nodes.csv`, `windows.json` and the saved score stream. Results include node confusion counts, precision/recall/F1/MCC, per-attack node coverage and hits, first post-start detection delay, window inference time and peak resources. Undetected attacks have a null delay. Window timing includes visible-node lookup, feature transformation, frozen scoring, state update and IPC. Dataset names select execution inputs; the research train/test partition lists remain metadata and learning boundaries.

`preprocessing/featurization.py` coordinates shared graph preparation and the four method feature pipelines; method-specific feature implementations remain in `detectors/features/`. Only benign train/validation events enter detector preparation. Both preparation and standalone testing read the existing `data/metadata/dataset_public.json`; no additional public date manifest is required. `resources.json` records preprocessing (including featurization) and training/calibration separately: wall time, CPU time, sampled peak RSS and CUDA allocated/reserved peaks where applicable. RSS is sampled every 50 ms; `child_rss_available` indicates whether child-process memory could be read, and unavailable GPU metrics remain null. Backend inference memory peaks include initialization, while total inference RSS includes child processes.

`detectors/training.py` is the shared training entry; each method supplies its feature and model implementation. VELOX and ORTHRUS use the configured final epoch and maximum benign-validation score threshold. NODLINK selects the minimum training-loss checkpoint and computes Q80 on weighted benign-training scores, using the same stability weights as online inference; the original JSON key mismatch is explicitly corrected in code. OCR-APT trains each type for the configured final epoch and uses type-specific benign-validation Q99.9 thresholds. These benign-only selection and calibration adaptations are recorded separately from the original model, feature and loss definitions. Test labels are read only by independent evaluation, never for checkpoint or threshold selection. Training stops after calibration. Testing never changes model weights, feature resources or thresholds.

The Agent uses the same frozen detectors on newly released UTC 900-second windows; it does not invoke full-system baselines or read their final predictions. Frozen inference devices, worker count and timeouts are configured in `configs/execution.yaml`; prefetching and tool page limits are Agent settings. Detector window results and necessary state are committed independently from Agent investigation state, allowing next-window prefetch and replay of an interrupted Agent window without repeating committed detector updates.

Long stages show timestamped progress bars. Interactive terminals update in place; background logs retain periodic completed/total progress. Configure `defaults.progress` in `configs/agent.yaml` for display mode, timezone and refresh intervals. Failures remain visible with their actual traceback. Keep foreground and background launches on the same public CLI; use `tmux` or `nohup` to preserve a run after disconnecting.

### Agent

Prepare the auxiliary normal reference from the same dataset before starting an investigation. Its JSON configuration specifies `partition`, `snapshot_id`, `relations` and `interval_ns`; the random seed is fixed at 42. Choose a reference interval that divides the 900-second Agent window. This command reads only the public normal training dates, writes one reference JSON and removes temporary fit summaries; it does not train or calibrate a fifth detector.

```bash
python -m apt_detection_agent control prepare-reference --config /path/to/normal-reference-config.json \
  --output /path/to/normal_profiles.json
```

Prepare one run using a reusable model profile and existing detector artifacts:

```bash
bash scripts/run_agent.sh prepare --datasets_name cadets_e3 --model deepseek-v4-pro \
  --detector-run RUN_NAME --detector-config /path/to/detectors.yaml \
  --job /path/to/job \
  --set normal_profiles=/path/to/normal_profiles.json \
  --output /path/to/result
```

Use `--set dotted.key=value` for existing settings. Tool execution settings are frozen in `task.tool_execution`: `--set tool_execution.neighbor_query_events_per_read=1000` limits the events fetched per source read during neighbor aggregation, while `--set tool_execution.neighbor_event_example_limit=3` controls examples per neighbor; neither changes full-range relation counts. `tool_limits.query_entity_events.entity_events_per_page` / `neighbors_per_page` controls the returned page size. Memory ranking and snippet sizes are configured under `memory.retrieval`. These settings are not model-authored tool arguments. All maintained configuration templates under `configs/` include Chinese field explanations. The generated Agent configuration embeds its environment configuration. Tools execute directly in that environment; a tool server or separate UID is not required. The prepare command does not launch an investigation. A directly configured Agent entry is `python -m apt_detection_agent agent --config /path/to/agent.yaml --output /path/to/result`, with `--resume` only for a compatible saved run. Recovery restarts the unfinished Agent window from the last completed-window checkpoint and reuses already committed detector windows. Agent and detector progress are stored separately; `defaults.detector_prefetch` enables one-window lookahead, and `configs/execution.yaml` → `detector_inference.workers` controls concurrency within a window. Old window-protocol artifacts require rebuilding and retraining; implementation-identity bypasses are not supported.

Evaluate a completed run using its saved configuration:

```bash
bash scripts/run_agent.sh evaluate --output /path/to/result
```

### Local upstream references

`baseline/` is ignored by Git and retained only as a local source reference. Its former launch script and duplicate configuration are removed from the public repository. Detector training and inference use the project entry points documented above.

### Background execution and GPU allocation

The public commands run in the foreground and return nonzero on failure. On a remote server, detach them with a shell wrapper that preserves both the log and actual exit status:

```bash
mkdir -p /path/to/job
nohup bash -c '
  trap '\''status=$?; printf "%s\n" "$status" > /path/to/job/exit-status'\'' EXIT
  export PYTHON=/path/to/runtime/bin/python
  export CUDA_VISIBLE_DEVICES=0 PYTHONHASHSEED=42
  bash scripts/run_detectors.sh train --config /path/to/task.yaml
' > /path/to/job/run.log 2>&1 < /dev/null &
echo "$!" > /path/to/job/pid
tail -f /path/to/job/run.log
```

Run this from the source checkout. Use a separate job directory and configuration for each method. On two GPUs, run two independent jobs with `CUDA_VISIBLE_DEVICES=0` and `1`; each job addresses its assigned GPU as `cuda:0`. A saved PID indicates a launch, not completion: inspect the exit status and the method's completed artifacts; evaluation is a separate explicit action. Replace the wrapped command with the corresponding Agent command for that stage.


`defaults.budgets.window_action_limit` defaults to `20`: successful ordinary tools (including empty reads and memory writes) count across all cases in one window; rejected actions do not. At the limit, the final result is shown and only `advance_time` is accepted. Its optional `updates` reuse ordinary `update_investigation` / `manage_alert` arguments and commit atomically before the checkpoint releases the next window. New IDs are returned through `memory_changes`; unresolved tasks and recent action history enter subsequent contexts. The removed phase-based contract is not compatible with old checkpoints: inspect or resume historical runs with their exact archived source.

Release training jobs before loading a large local policy. For multi-GPU local inference, set `policy.device_map=balanced` and optionally `policy.max_memory` (for example `{0: 28GiB, 1: 28GiB}`); leave `device_map` unset for the ordinary single-device path. Set `context.model_info.context_window`, `context.max_input_tokens` and `context.max_output_tokens` explicitly when comparing models under the same context budget. These limits do not grow with the model's advertised capacity.

The Agent configuration enables Qwen thinking through `context.tokenizer.chat_template_kwargs.enable_thinking: true`. The same template option controls generation and input counting. Thinking tokens share the configured output limit; the raw response and token trace retain them. Only the answer after a completed `</think>` is parsed as a decision. An unfinished thinking response is rejected by the normal validation path. Teacher-generation configuration is separate.

### Teacher generation, SFT and RL

```bash
python -m apt_detection_agent.learning.trajectories --help
bash scripts/train_sft.sh --config configs/learning/sft.yaml
bash scripts/train_rl.sh --config configs/learning/rl.yaml
```

Teacher generation uses the shared Agent loop; filtering precedes SFT conversion. SFT and RL inputs and outputs are resolved from `configs/paths.yaml`. Ground truth is read only by the evaluation and training-reward code and is not supplied to policy or tool inputs. Local model loading and training initialize seed 42 once; RL candidates continue the random stream rather than resetting it for every episode.

## Source conventions

Public commands are dispatched by `apt_detection_agent/__main__.py` to the responsible module and invoked through the Bash scripts in `scripts/`. Experiment reproduction does not require `tests/`. Temporary debugging and monitoring checks live in the local, Git-ignored `tests/` directory and are excluded from public releases.

Design documents remain local and are excluded from source releases. Every Python module, class and function has a concise Chinese docstring; ordinary code comments are Chinese. Imports stay at the top, followed by definitions, public workflows and their helpers. Original source attribution and license text are retained. Runtime messages and public documentation are English. Source attribution is retained in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [NOTICE](NOTICE) and the component licenses.


## Run artifacts

Keep one run directory per configuration/source identity. Do not copy an existing run into a new output path to change its identity.

| Path within a run | Purpose | Consumer |
| --- | --- | --- |
| `events.jsonl` and referenced content-addressed objects | Append-only actual inputs, model outputs, tool feedback, transactions and compression audit | Replay, trace audit, independent evaluation |
| `state/checkpoint.json` | Latest completed-window state and committed trace boundary | Resume only |
| `state/detector/` | Committed detector windows and their content-addressed state | Detector continuation and window reuse |
| `investigation.json`, `run.json`, `metrics.json` | Final investigation projection, run identity/status and measured usage | Human inspection and downstream evaluation |

Context projection and summaries are model input views; they never replace raw tool evidence. Human progress logs do not establish a committed decision. Checkpoint retention defaults to latest-only; original immutable evidence remains referenced rather than copied into parallel report directories. Historical experiments stay with their exact source/configuration and are not rewritten by source cleanup.

Model capacity discovery and tokenizer-specific counting are assembled in `apt_detection_agent.agent.factory`; `ContextBuilder` consumes the supplied budget and counter without loading model backends. Current model code imports concrete `detectors/models/velox.py`, `orthrus.py`, `ocr_apt.py` and `nodlink.py` modules. Full-object checkpoints referencing former package-level classes require the corresponding archived source; the current package does not redirect historical class paths.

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

The default total context cap is 32,768 tokens, and further bounded by actual model metadata. The defaults allocate 23,552 input tokens, 8,192 output tokens and a 1,024-token margin. These are configurable allocations. Thinking shares the output allowance. History compaction records a deterministic action range and consumes no model tokens.

## Investigation prompt

`apt_detection_agent/prompts/agent.txt` separates mission and submission criteria, evidence gathering, node-level reporting, data visibility, memory continuation, and the action protocol. A confirmed attack must be represented by the supported process/file/netflow UUIDs in the alert's `nodes`; prose alone does not submit nodes. Alert updates replace the full node set. Unknown branches remain questions until supported or rejected.

The organization draws on the explicit task/observation separation in [SWE-agent's configuration](https://github.com/SWE-agent/SWE-agent/blob/main/config/default.yaml) and task/context/output examples in [Agentless's prompts](https://github.com/OpenAutoCoder/Agentless/blob/main/agentless/repair/repair.py). Domain criteria and tool contracts here are specific to provenance investigation. These references do not establish detection performance for this prompt.

### 三个实验脚本：终端与产物

以下路径按当前 `configs/paths.yaml`；`D` 是 `--datasets_name`，`M` 是方法名，`E` 是 `configs/detectors.yaml` 中的 `experiment`，`A` 是已有 Agent 运行目录。

```bash
bash scripts/run_detectors.sh --datasets_name cadets_e3 theia_e3
bash scripts/eval_det_base.sh --datasets_name cadets_e3 theia_e3
bash scripts/eval_agent.sh --output /absolute/path/to/agent/run
```

前两条可加 `--config configs/detectors.yaml`，使用相同配置定位冻结产物。三个脚本均可用 `PYTHON=/path/to/python bash ...` 选择已安装依赖的解释器。Agent 评价从 `A/config.yaml` 读取保存配置，不接受新的数据集或模型覆盖参数。

| 脚本 | 实时终端 | 完成时终端输出 |
| --- | --- | --- |
| run_detectors.sh | 来源窗口、共享图、词向量/特征、训练轮次与发布阶段进度；OCR 还显示训练 loss 和校准阈值。正常进度去 stderr，损失逐步落盘。 | JSON：`datasets_name`、各方法 `status`、`manifest` 等。复用已完成产物时跳过训练。 |
| eval_det_base.sh | 后端初始化/预热；`Detector test windows` 显示当前完成窗口数；随后逐方法显示评分评估进度。 | 每个数据集一条 JSON：`dataset` 、方法到 `metrics.json` 的 `reports` 映射及 `shared_runtime` 路径。 |
| eval_agent.sh | 无训练或推理进度，只读已有调查及标签。 | 节点 TP/FP/TN/FN、Precision/Recall/F1/Accuracy/MCC 的 JSON。完整结果写回 `A/metrics.json`。 |

进度由 `configs/agent.yaml` 的共享 `progress` 配置控制：交互终端原位刷新，重定向日志后限频记录。没有自动另存整段终端 stdout/stderr；四个 detector 的子进程日志单独写入其运行目录。

| 位置与格式 | 内容 |
| --- | --- |
| `data/processed/D/feature_source_views/<key>/feature_views.json`、`train/*.json`、`validation/*.json` | 正常窗口索引及节点、边、时间、输入事件身份。 |
| `data/processed/public_graphs/<key>/graph.sqlite`、`source.json` | VELOX、ORTHRUS、NODLINK 共用的正常图与来源索引。 |
| `result/detectors/D/M/E/config.yaml` | 本次解析后的训练配置。 |
| `result/detectors/D/M/E/run.json` | 状态、输入身份、冻结资源描述、权重/校准位置和装载参数。 |
| `result/detectors/D/M/E/resources.json` | `preprocessing` 与 `training`：`wall_seconds`、`cpu_seconds`、`peak_cpu_rss_bytes`、`peak_cpu_percent`、`peak_gpu_allocated_bytes`、`peak_gpu_reserved_bytes`；含采样周期及子进程内存是否可读。训练项包括正常校准。 |
| VELOX：`training/weights.pt`、`training/word2vec.model` | 网络权重与冻结词向量。 |
| ORTHRUS：`training/model_epoch_<N>/state_dict.pkl`、`neighbors.pt`，`features/feature_word2vec.model`、`features/train/*.pt`、`features/val/*.pt` | 网络与邻居状态、词向量以及训练/正常验证时序张量；验证张量用于冻结装载预热。 |
| NODLINK：`training/weights.pt`、`filepath-embedding.model`、`cmdline-embedding.model`、`tfidf.json`、`stability-embedding.json`、`inference-rng.pt` | VAE、双文本资源、文本统计/稳定性与校准后随机状态。以上均在 `training/` 下。 |
| 上述三种方法：`training/model-selection.json`、`scores/calibration.json`、`native-config.yaml`、`metrics/history.jsonl` | 选模规则与资源清单、阈值及校准单位、算法参数、逐轮原始损失记录。 |
| OCR：`model/weights/weights.pt`、`model/calibration/calibration.json`、`training/fit.json`、`training/metrics/history.jsonl`、`training/metadata/*.json` | 类型模型权重、类型阈值与正常分数参考、训练选择信息、逐类型逐轮损失及实际运行元数据。 |
| `result/detectors/D/M/E/evaluation/metrics.json` | `node_metrics`、`attack`/`per_attack`、`campaign_hits`、`first_hit`、`detection_delay_seconds`、`runtime` 和评价范围；未检出的延迟为 null。 |
| 同目录 `false-positive-nodes.csv` | 一列 `node_uuid`，每行一个误报节点。 |
| 同目录 `windows.json` | JSON 数组，每窗口记录本方法 `total_ms`、事件数、进程内存峰值、显存峰值、`resource_scope`、窗口结束时刻、工作进程 PID、CPU 时间与工作进程耗时。 |
| 同目录 `scores.json` 与 `scores/window-*/scores-*.jsonl`、`inputs/*.json`、`score_index.json` | 总评分索引、逐行节点/边/分数/发布时间/异常判定、共享输入事件引用及分片索引；没有测试标签。 |
| `A/metrics.json` | Agent 评价更新原文件：`node`、`attack`、`alert_graph`、`per_attack`、`per_attack_ttd`、`agent_cost`、`streaming`、`diagnostics`，保留原运行 `runtime`、工具统计与 API 成本。评价不重新生成 detector 分数或调查轨迹。 |

`15min` 表示事件时间区间 `[t,t+900s)`，计算尽快执行，没有等待 900 秒的逻辑。逐方法 `windows_over_15min` 比较该方法实际窗口耗时是否超过 900 秒；共享报告中的同名字段比较整组并行耗时，不是窗口定义。Agent 默认 `detector_prefetch: true`：第 k 窗发布后后台计算 k+1，当前调查仅查询 k；每个方法的时间状态仍按窗口顺序推进。

四种方法均在各自常驻进程执行，`resource_scope=dedicated_detector_process`。逐方法 `metrics.json` 的 `runtime.loading` 记录本方法装载/预热耗时和峰值；`startup_seconds` 另含解释器启动及通信等待。`inference_seconds` 包含本方法可见节点读取、特征转换、评分、状态更新及通信，`worker_seconds` 仅统计工作进程内执行，`cpu_seconds` 为工作进程 CPU 时间。`preparation_resources` 指向本方法训练时生成的 `resources.json`，其中预处理含特征化，训练含校准；评估不会重新执行这些阶段。共享准备资源若已存在，预处理计时记录本次实际读取/复用开销，不虚构一次重建耗时。

每窗口独立采样 RSS（50 ms）并重置 PyTorch 显存峰值，峰值仍包含驻留模型。allocated/reserved 是当前进程分配器峰值，不代表整卡利用率、功耗或独占 GPU；同一卡可以同时承载多个独立进程。各方法峰值不能相加作为同时峰值。`result/evaluation/detectors/D/E/runtime.json` 只保存一次整组装载和窗口流水线统计，包含并行窗口耗时及同时采样 RSS；子进程内存不可读时 `child_rss_available=false`。其中 CPU 时间属于协调主进程，各方法 CPU 时间应读取逐方法报告。
