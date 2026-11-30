# APTDetectionAgent

An evidence-grounded LLM Agent for streaming provenance investigation, with reusable detectors and DEC-GRPO decision-level credit assignment.

**Paper: link pending publication.** This is research software; implementation checks do not establish complete experimental reproduction.

## Source and runtime layout

`src/` contains all deployable code, configuration, documentation, licenses and public metadata. Mirror this directory as a unit, including configuration and defaults; remove obsolete files only inside `src/`. Keep `.venv`, `.env`, caches, datasets and outputs in the outer project directory. Deployment commands are in [development.md](docs/development.md#服务器代码替换与运行资源保留).

## Installation

Run installation commands inside the working container. Start in the
APTDetectionAgent checkout, then enter `src/`. All commands below run from this source directory; environments, datasets, caches and experiment outputs stay in its parent. Choose either the administrator or ordinary-user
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
python3 -m pip install --no-cache-dir --target "$PWD/../.cache/uv-tool" uv
export UV_PYTHON_INSTALL_DIR=/workspace/python
export UV_PYTHON_BIN_DIR=/workspace/bin
export UV_CACHE_DIR="$PWD/../.cache/uv"
"$PWD/../.cache/uv-tool/bin/uv" python install 3.11.18
export PATH="/workspace/bin:$PATH"
```

For either method, create the project environment and install dependencies:

```bash
python3.11 -m venv ../.venv
source ../.venv/bin/activate
python -m pip install -r requirements.txt
```

If GitHub cloning stalls on the pinned nostril dependency, download its exact
source archive and use a temporary requirements file instead:

```bash
mkdir -p ../.cache
curl -fL --connect-timeout 30 --speed-limit 1024 --speed-time 120 \
  -o ../.cache/nostril.zip \
  https://codeload.github.com/casics/nostril/zip/fbc0c91249283a9fbc9036206391ce1138826fd3
python - <<'PYTHON'
from pathlib import Path
source = Path("requirements.txt")
archive = Path("../.cache/nostril.zip").resolve()
lines = [str(archive) if line.strip().startswith("nostril @") else line
         for line in source.read_text().splitlines()]
lines = ["-r " + str(Path(line[3:]).resolve()) if line.startswith("-r ") else line
         for line in lines]
Path("../.cache/requirements-local.txt").write_text("\n".join(lines) + "\n")
PYTHON
python -m pip install --no-cache-dir -r ../.cache/requirements-local.txt
```

Repeat `source ../.venv/bin/activate` in each new terminal before running Python
commands. A setup script run with `bash` cannot activate the parent terminal.
Python dependencies and their download locations are declared in requirements.txt.
These instructions do not require installing the project in editable mode.
Launch scripts switch to `src/` before invoking the package and select the environment in its parent directory. `configs/paths.yaml` uses `root: ..`; metadata is published under `src/data/metadata`, while datasets and outputs remain outside the replaceable source tree.
Install the original tokenizer resources once with `python -m nltk.downloader punkt punkt_tab`; use `NLTK_DATA` when they live in a custom directory.

The unified environment uses PyTorch 2.10.0 with CUDA 12.8 wheels and matching PyG
extensions. `requirements-learning.txt` includes `requirements.txt` and adds local Qwen inference, SFT and RL dependencies to the same `.venv`; follow the staged installation and CUDA validation in [the learning guide](docs/sft-rl.md#统一配置与命名). See the [PyTorch version instructions](https://pytorch.org/get-started/previous-versions/).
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
  --local-dir ../data/datasets
```

Replace the `--include` patterns with the datasets listed in
configs/experiment.yaml. Each dataset keeps its upstream lower-case folder name,
which is also the dataset name used throughout this repository.
Available datasets and their sizes are listed in the upstream
[dataset documentation](https://ubc-provenance.github.io/PIDSMaker/guide/datasets/).
`configs/paths.yaml` defines the dataset directory (`data.datasets`), with the
default layout:

```text
../data/datasets/cadets_e3/
../data/datasets/theia_e3/
```

### 3. Configure API keys

`api_key_env` in configs/agent.yaml names the environment
variable holding the key. Set the key for the selected model profile;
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
mkdir -p "$PWD/../.cache/pip"
export PIP_CACHE_DIR="$PWD/../.cache/pip"
export XDG_CACHE_HOME="$PWD/../.cache"
```

This redirects compatible tools' caches; it is not a substitute for correcting
the container user's home directory. The virtual environment remains in the outer project directory, ../.venv.
Dataset/output/model paths are configured in configs/paths.yaml.

## Labels and splits

Evaluation reads the pinned `data/metadata/labels-manifest.json` and its
`Ground_Truth/orthrus` CSV files. The manifest records campaign time ranges,
UUID counts. Public dataset dates are stored in
`data/metadata/dataset_public.json`. Agent training and test membership
is defined in `configs/experiment.yaml` and must agree with the label manifest.

## Prepare splits

Datasets are read in place from `../data/datasets/<DATASET>`; there is no import,
restore or database step before running detectors.

Use the existing `data/metadata/dataset_public.json`, `labels-manifest.json` and label CSV files. The repository does not regenerate them.

## Prepare detectors and run the Agent

After downloading the datasets and configuring detector settings and model
credentials, use these entries in order:

```bash
bash scripts/data_process.sh --datasets_name theia_e3 --exp_name baseline_v1
bash scripts/run_detectors.sh --datasets_name theia_e3 --detector_name ocr_apt --gpu 6 --exp_name baseline_v1
bash scripts/run_detectors.sh --datasets_name theia_e3 --detector_name flash --gpu 6 --exp_name baseline_v1
bash scripts/run_agent.sh prepare --datasets_name theia_e3 --prepare_path baseline_v1 --exp_name agent_v1 --model glm-5.3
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

The launch scripts select the method configuration; every experiment requires explicit `--datasets_name` and `--exp_name`. Agent preparation does not start an investigation: use the separate `run` command. Scripts resolve relative paths from the source directory (`src/`), and `PYTHON=/path/to/python` selects the interpreter.

Configure `configs/agent.yaml`, `configs/models.yaml`, `configs/detectors.yaml` and the relevant method profiles. `configs/paths.yaml` sets the shared root for relative paths. Replace path/snapshot placeholders with actual prepared inputs. Credentials belong in environment variables or protected server files, never committed YAML.

## Reproducing Results

Commands below are interfaces, not claims that a complete paper matrix has been reproduced. Run from the source directory (`src/`) after preparing data and dependencies.

### Detectors

For a fresh experiment, use a new `experiment` name and processed-artifact directory in the task YAML. Keep historical artifacts in their original directories. Select `theia_e3`; every method uses the fixed random seed 42. The shared public split is April 2–8 for training, April 9 for normal validation, and April 10, 12 and 13 for testing (2018, source dates in US/Eastern); input windows are UTC-aligned half-open 900-second intervals.

After preparing the dataset, export the shared evaluation population. The source receipt identifies the dataset snapshot. This command reads public provenance events, not attack labels.

```bash
python -m apt_detection_agent export-universe \
  --source /path/to/verified-source-receipt.json
```

Prepare shared benign windows and the graph once for the experiment:

```bash
bash scripts/data_process.sh --datasets_name theia_e3 --exp_name baseline_v1
```

Then run one method's feature fitting, model training and normal calibration:

```bash
bash scripts/run_detectors.sh --datasets_name theia_e3 --detector_name velox --gpu 6 --exp_name baseline_v1
```

`--datasets_name`, `--detector_name`, `--gpu` and `--exp_name` are required for training. The GPU is the server's physical index: `--gpu 6` uses `cuda:6`. The training script clears inherited `CUDA_VISIBLE_DEVICES` and sets PCI bus ordering; it does not remap the selected GPU to zero. `--config` optionally chooses a method registry. `configs/detectors.yaml` lists available methods, `configs/detectors/<method>.yaml` contains algorithm parameters, and `configs/preprocessing.yaml` defines data sources. CPU and embedding thread counts remain in `configs/execution.yaml`.

Shared preparation is CPU work and records the first invocation in `results/shared/resources.json` (for an already prepared experiment, this measures reuse overhead). Method training requires the shared stage to exist and never starts a hidden shared rebuild. Each invocation trains one method, with multiple datasets processed sequentially. Separate tmux sessions may train different methods in the same experiment on different GPUs; shared files are reused, method outputs and locks are separate. Re-running a completed method returns its existing deployment. After interruption, select the unfinished method again; its training restarts, while shared preprocessing is reused. This does not introduce epoch-level training recovery. All methods use seed 42. Agent-time concurrency remains controlled independently by `detector_inference.workers` and `detector_inference.devices`.

Default preparation publishes preprocessing resources, selected model weights, method-specific benign calibration and a verified runtime manifest. It does not run test inference, publish test scores, or calculate label-based metrics. The Agent's detector service computes scores for each released window.

Standalone detector testing loads the existing frozen artifacts and reuses the environment's complete 15-minute windows. Each invocation tests only `--detector_name` on the physical `--gpu` index, without an LLM or retraining. Run four independent tmux sessions to test four methods; Agent-time four-detector inference remains unchanged. Labels are loaded only after inference finishes:

```bash
bash scripts/eval_det_base.sh --config configs/detectors.yaml --datasets_name cadets_e3 theia_e3 --exp_name baseline_v1 --detector_name velox --gpu 6
```

Detector preparation, training and standalone evaluation use `outputs/<datasets_name>/<exp_name>/`; Agent investigations use `outputs/<datasets_name>/agent/<exp_name>/`. Evaluation writes metrics, false positives, window measurements and resource summaries to `results/<method>/`; scores have one copy under `predictions/<method>/`. `--exp_name` is required and has no default. Results include node confusion counts, precision/recall/F1/MCC, per-attack node coverage and hits, first post-start detection delay, window inference time and peak resources. Undetected attacks have a null delay. Window timing includes visible-node lookup, feature transformation, frozen scoring, state update and IPC. Dataset names select execution inputs; the research train/test partition lists remain metadata and learning boundaries.

`preprocessing/featurization.py` coordinates shared graph preparation and method feature pipelines; method-specific feature implementations remain in `detectors/features/`. Only benign train/validation events enter detector preparation. Both preparation and standalone testing read the existing `data/metadata/dataset_public.json`; no additional public date manifest is required. `resources.json` records preprocessing (including featurization) and training/calibration separately: wall time, CPU time, sampled peak RSS and CUDA allocated/reserved peaks where applicable. RSS is sampled every 50 ms; `child_rss_available` indicates whether child-process memory could be read, and unavailable GPU metrics remain null. Each enabled model runs in its own persistent process. Inference peaks reset per window and include the resident model; shared pipeline RSS includes children when accessible.

FLASH is available through `--detector_name flash` in both training and standalone evaluation. It uses the official THEIA model parameters as a common profile for the project's registered datasets, the existing data splits and three node types, and no embedding recycling database. Word2Vec fits only normal training data; each validation/test graph uses only its own visible window. All 20 training snapshots are required for inference and are stored together in `artifacts/flash/model/weights.pt`. `calibration.json` records the fixed confidence boundary and benign-validation alarm counts. This is a shared-flow adaptation, not a reproduction of every dataset-specific upstream notebook. The Agent defaults remain the original four methods; select FLASH explicitly in `defaults.detectors` when preparing an Agent experiment.

MAGIC uses the same entries with `--detector_name magic`. It consumes shared type-only window graphs, trains the official 64-dimensional/three-layer/four-head entity model for 50 epochs, and freezes a kNN reference from normal training embeddings. The threshold is the maximum benign-validation score; no test distribution or labels select it. `artifacts/magic/model/weights.pt` holds the selected final network, `model/state/knn-reference.npz` holds the unique training reference and its standardization statistics, and `calibration.json` holds the threshold. Its training device is the physical `--gpu` argument; standalone evaluation independently accepts its own `--gpu`. Agent detector selection and usage for FLASH/MAGIC are not changed by this addition.

Both methods use libraries already listed in `requirements.txt`; DGL and XGBoost are not required. FLASH's `NeighborLoader` additionally needs a working sampling backend supplied by the listed `torch-sparse` extension. The extension pins accept both locally compiled base versions and matching PyG wheel versions. On Ubuntu 20.04/glibc 2.31, retain the working locally compiled extensions; the version constraint alone does not establish a prebuilt wheel's glibc compatibility. Importing PyG alone does not exercise neighbor sampling.

```bash
bash scripts/run_detectors.sh --datasets_name theia_e3 --detector_name magic --gpu 6 --exp_name baseline_v1
bash scripts/eval_det_base.sh --datasets_name theia_e3 --detector_name magic --gpu 6 --exp_name baseline_v1
```

`detectors/training.py` is the shared training entry; each method supplies its feature and model implementation. VELOX and ORTHRUS use the configured final epoch and maximum benign-validation score threshold. NODLINK selects the minimum training-loss checkpoint and computes Q80 on weighted benign-training scores, using the same stability weights as online inference; the original JSON key mismatch is explicitly corrected in code. OCR-APT trains each type for the configured final epoch and uses type-specific benign-validation Q99.9 thresholds. These benign-only selection and calibration adaptations are recorded separately from the original model, feature and loss definitions. Test labels are read only by independent evaluation, never for checkpoint or threshold selection. Training stops after calibration. Testing never changes model weights, feature resources or thresholds.

The Agent uses the same frozen detectors on newly released UTC 900-second windows; it does not invoke full-system baselines or read their final predictions. Frozen inference devices, worker count and timeouts are configured in `configs/execution.yaml`; prefetching and tool page limits are Agent settings. Detector window results and necessary state are committed independently from Agent investigation state, allowing next-window prefetch and replay of an interrupted Agent window without repeating committed detector updates.

Long stages show timestamped progress bars. Interactive terminals update in place; background logs retain periodic completed/total progress. Configure `defaults.progress` in `configs/agent.yaml` for display mode, timezone and refresh intervals. Failures remain visible with their actual traceback. Keep foreground and background launches on the same public CLI; use `tmux` or `nohup` to preserve a run after disconnecting.

### Agent

Prepare the auxiliary normal reference from the same dataset before starting an investigation. Its JSON configuration specifies `partition`, `snapshot_id`, `relations` and `interval_ns`; the random seed is fixed at 42. Choose a reference interval that divides the 900-second Agent window. This command reads only the public normal training dates, writes one reference JSON and removes temporary fit summaries; it does not train or calibrate a fifth detector.

```bash
python -m apt_detection_agent control prepare-reference --config /path/to/normal-reference-config.json \
  --datasets_name cadets_e3 --exp_name baseline_v1
```

Prepare one run using a reusable model profile and existing detector artifacts:

```bash
bash scripts/run_agent.sh prepare --datasets_name cadets_e3 --prepare_path baseline_v1 --exp_name baseline_v1 \
  --model deepseek-v4-pro --detector-config configs/detectors.yaml \
  --set normal_profiles=../outputs/cadets_e3/baseline_v1/artifacts/shared/normal_profiles.json

bash scripts/run_agent.sh run --datasets_name cadets_e3 --prepare_path baseline_v1 --exp_name baseline_v1
```

Use `--set dotted.key=value` for existing settings. Tool execution settings are frozen in `task.tool_execution`: `--set tool_execution.neighbor_query_events_per_read=1000` limits the events fetched per source read during neighbor aggregation, while `--set tool_execution.neighbor_event_example_limit=3` controls examples per neighbor; neither changes full-range relation counts. `tool_limits.query_entity_events.entity_events_per_page` / `neighbors_per_page` controls the returned page size. Memory ranking and snippet sizes are configured under `memory.retrieval`. These settings are not model-authored tool arguments. All maintained configuration templates under `configs/` include Chinese field explanations. The generated Agent configuration embeds its environment configuration. Tools execute directly in that environment; a tool server or separate UID is not required. The prepare command does not launch an investigation. A directly configured Agent entry is `python -m apt_detection_agent agent --config outputs/cadets_e3/agent/baseline_v1/results/agent/config.yaml --datasets_name cadets_e3 --prepare_path baseline_v1 --exp_name baseline_v1`, with `--resume` only for a compatible saved run. Recovery restarts the unfinished Agent window from the last completed-window checkpoint and reuses already committed detector windows. Agent and detector progress are stored separately; `defaults.detector_prefetch` enables one-window lookahead, and `configs/execution.yaml` → `detector_inference.workers` controls concurrency within a window. Old window-protocol artifacts require rebuilding and retraining; implementation-identity bypasses are not supported.

Evaluate a completed run using its saved configuration:

```bash
bash scripts/eval_agent.sh --datasets_name cadets_e3 --prepare_path baseline_v1 --exp_name baseline_v1
```

### Local upstream references

`baseline/` is ignored by Git and retained only as a local source reference. Its former launch script and duplicate configuration are removed from the public repository. Detector training and inference use the project entry points documented above.

### Background execution and GPU allocation

Prepare shared resources first, then create one tmux session for each selected method:

```bash
bash scripts/data_process.sh --datasets_name theia_e3 --exp_name baseline_v1
tmux new -s apt-velox
bash scripts/run_detectors.sh --datasets_name theia_e3 --detector_name velox --gpu 6 --exp_name baseline_v1
# 按 Ctrl+b，松开后按 d，训练会继续运行。
```

In another terminal, use another session name and an available GPU for the next method. Reconnect with `tmux attach -t apt-velox`. The commands run in the foreground inside tmux and return nonzero on failure. A detached session is not proof of completion: inspect the method's status or completed deployment. `bash scripts/run_detectors.sh status --datasets_name theia_e3 --detector_name velox --exp_name baseline_v1` reads status without training or requiring a GPU argument. Evaluation and Agent inference retain their separate GPU configuration.

`defaults.budgets.window_action_limit` defaults to `20`: successful ordinary tools (including empty reads and memory writes) count across all cases in one window; rejected actions do not. At the limit, the final result is shown and only `advance_time` is accepted. Its optional `updates` reuse ordinary `update_investigation` / `manage_alert` arguments and commit atomically before the checkpoint releases the next window. New IDs are returned through `memory_changes`; unresolved tasks and recent action history enter subsequent contexts. The removed phase-based contract is not compatible with old checkpoints: inspect or resume historical runs with their exact archived source.

The `glm-5.3` model profile uses the [official BigModel Chat Completion endpoint](https://docs.bigmodel.cn/cn/guide/models/text/glm-5.3), `https://open.bigmodel.cn/api/paas/v4`, with `ZHIPU_API_KEY` supplied through the environment. Select `--model glm-5.3` when preparing the Agent configuration. It loads the pre-uploaded tokenizer from `@model_root/llm-models/glm-5.3-tokenizer` for input budgeting, with enabled thinking and `reasoning_effort: high`. The shared project cap is 32K even though the documented model capacity is 1M. No API key is stored in YAML. Model profiles live in `configs/models.yaml`; Agent-wide budgets remain in `configs/agent.yaml`. Network requests wait 60 seconds per attempt and allow ten additional retries for transient failures. Request retries preserve one logical call and do not execute tools.

Shared preprocessing indices contain window paths, boundaries and a small reuse identity. They do not contain per-file checksum inventories. Deployment manifests reference the single method configuration by a readable file path; ordinary loading does not hash model or feature files. Training task status records its start time rather than a checksum identifier. The former checksum-based `detector verify` command is removed; `detector status` reports preparation state. Training configuration, selection rules and resource measurements remain under `results/<method>/`. `runtime/` holds task status, start time, locks and recovery state. Detector results do not retain Git commits, source checksum inventories or feature hashes; original resource measurements remain in `resources.json`. Agent calls use path-based event references and JSON files under window/call paths; detector windows are readable `win-*.json` files, while the latest continuation state uses `state.json` and explicitly named binary files. This format is for new experiments; historical artifacts require their exact archived source.

Release training jobs before loading a large local policy. For multi-GPU local inference, set `policy.device_map=balanced` and optionally `policy.max_memory` (for example `{0: 28GiB, 1: 28GiB}`); leave `device_map` unset for the ordinary single-device path. All models use the four numeric limits in `configs/agent.yaml` → `defaults.context`; per-model context settings describe capacity and tokenization only. Advertised capacity never enlarges the shared budget.

The Agent configuration enables Qwen thinking through `context.tokenizer.chat_template_kwargs.enable_thinking: true`. The same template option controls generation and input counting. Thinking tokens share the configured output limit; the raw response and token trace retain them. Only the answer after a completed `</think>` is parsed as a decision. An unfinished thinking response is rejected by the normal validation path. Trajectory generation selects the same model registry by name.

### Model trajectories, SFT and RL

```bash
python -m apt_detection_agent.learning.trajectories --help
bash scripts/train_sft.sh --config configs/learning/sft.yaml --datasets_name cadets_e3 --exp_name sft_v1
# 先在独立终端以 --mode rollout 启动服务，GPU 分配由环境变量指定。
bash scripts/train_rl.sh --config configs/learning/rl.yaml --datasets_name cadets_e3 --exp_name rl_v1
```

Model trajectory generation uses the shared Agent loop; filtering precedes SFT conversion. SFT and RL inputs and outputs are resolved from `configs/paths.yaml`. Ground truth is read only by the evaluation and training-reward code and is not supplied to policy or tool inputs. Local model loading and training initialize seed 42 once; RL candidates continue the random stream rather than resetting it for every episode.

Agent outputs are stored under `outputs/<datasets_name>/agent/<exp_name>/`. The required `--prepare_path` is a preparation directory name, such as `26112802`: graphs and detector deployments are read from `outputs/<datasets_name>/26112802/`. Agent prepare, run, resume and evaluation use the same preparation name.

### Continue from a saved window with any registered model

Window numbers are one-based replay positions, including idle windows, rather than UTC timestamps or decision numbers. A checkpoint is distinct from `calls/`: it restores environment and investigation memory; call JSON files preserve actual model calls. One window may contain multiple investigation and compaction calls. Each new window restarts the call filename sequence. Source model weights and sampling state are not transferred to a different selected model.

```bash
# 使用已完成源运行第 10 窗开始前的状态，只调查第 10 窗（n=10、x=1）。
python -m apt_detection_agent agent-jobs prepare \
  --config configs/agent.yaml --model glm-5.3 \
  --datasets_name theia_e3 --prepare_path baseline_v1 --exp_name glm_win10 \
  --source-run ../outputs/theia_e3/agent/source_run \
  --from-window 10 --window-count 1
python -m apt_detection_agent agent-jobs run \
  --datasets_name theia_e3 --prepare_path baseline_v1 --exp_name glm_win10
```

Use a different experiment name and any name registered in `configs/models.yaml` → `models`. To start an independent full investigation using only the same detector clues, substitute `--reuse-detectors-from ../outputs/theia_e3/agent/source_run` for `--source-run`, omit `--from-window` and optionally set `--window-count`. Current-window and earlier clues are visible; future cached windows remain hidden. Neither mode reruns detector inference. Source checkpoints/cache paths are ordinary filesystem references, so retain source artifacts while branches depend on them. New readers do not support the former JSONL/hash-payload trace format.

For multiple SFT branches, export chosen start states with `python -m apt_detection_agent.learning.trajectories checkpoint --run RUN --window 10 --output /tmp/win10.json`; put checkpoint paths in a JSON array, then use `construct --checkpoints /tmp/paths.json --window-count 3 --output /tmp/episodes.json`. `batch --episodes /tmp/episodes.json --model glm-5.3 --model deepseek-v4-pro --datasets_name theia_e3 --exp_name sft_branches --execute` runs selected model names sequentially through the same Agent loop. Use actual registered names from the model registry. SFT selection supervises each step’s original thinking and JSON decision; compaction calls remain available for inspection and token statistics.

SFT and RL use ms-swift 4.6.1 in a separate Python 3.12 environment ([installation commands](docs/sft-rl.md)). Training scripts default to that interpreter; detector dependencies stay in `requirements.txt`. Thinking is enabled by the shared Agent default and remains consistent across sample export, native training and rollout. DEC-GRPO is the default; set `algorithm: grpo` for native GRPO. Both reuse the same window-segment manifest: rewards cover only nodes first appearing within the segment. Native checkpoint recovery replaces the previous custom optimizer/hash protocol. See [training and artifact contracts](docs/sft-rl.md) for preparation, rollout-server launch and resume commands.

## Source conventions

Public commands are dispatched by `apt_detection_agent/__main__.py` to the responsible module and invoked through the Bash scripts in `scripts/`. Experiment reproduction does not require `tests/`. Temporary debugging and monitoring checks live in the local, Git-ignored `tests/` directory and are excluded from public releases.

Current design and workflow documents are published under [`docs/`](docs/development.md); `docs/archive/` remains local and excluded from source releases. Every Python module, class and function has a concise Chinese docstring; ordinary code comments are Chinese. Imports stay at the top, followed by definitions, public workflows and their helpers. Original source attribution and license text are retained. Runtime messages are English; the current design and workflow documents also provide Chinese explanations. Source attribution is retained in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), [NOTICE](NOTICE) and the component licenses.


## Run artifacts

Keep one run directory per configuration/source identity. Do not copy an existing run into a new output path to change its identity.

| Path within an experiment | Purpose | Consumer |
| --- | --- | --- |
| `traces/agent/calls/win-000010/call-000001.json` | One self-contained investigation or history-compaction call, including original input/output and usage | Human inspection, SFT and evaluation |
| `traces/agent/calls/win-000010/window.json` | Window lifecycle events | Timeline and recovery |
| `runtime/agent/checkpoint.json` | Latest committed recovery position and trace boundary | Same-run resume |
| `runtime/agent/checkpoints/win-000010.json` | Investigation state before window 10 | Start an independent model branch at window 10 |
| `runtime/environment/windows/` | Readable detector windows and the latest continuation state | Detector continuation and window reuse |
| `predictions/agent/investigation.json`, `runtime/agent/run.json`, `results/agent/resources.json` | Final investigation, run status and measured usage | Human inspection and independent evaluation |

Context projection and summaries are model input views; they never replace raw tool evidence. Human progress logs do not establish a committed decision. Agent checkpoints retain every window start; detector internal continuation state keeps only the latest position. Saved detector clue rows remain available for all committed windows. Branches read the source cache without copying it or loading detector models; retain that source directory. Historical experiments stay with their exact source/configuration and are not rewritten by source cleanup.

Model capacity discovery and tokenizer-specific counting are assembled in `apt_detection_agent.agent.factory`; `ContextBuilder` consumes the supplied budget and counter without loading model backends. Current model code imports concrete `detectors/models/velox.py`, `orthrus.py`, `ocr_apt.py`, `nodlink.py`, `flash.py` and `magic.py` modules. Full-object checkpoints referencing former package-level classes require the corresponding archived source; the current package does not redirect historical class paths.

## Implementation notes

```mermaid
flowchart LR
    D[Provenance events] --> P[Preprocessing]
    P --> M[Velox / ORTHRUS / OCR-APT / NODLINK]
    P --> E[Environment and tools]
    M --> E
    A[Agent: policy, context, memory] <--> E
    E --> T[Traces and evidence]
    T --> G[Trajectory filtering and SFT data]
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

The shared total context cap is 32,768 tokens (32K), further bounded by actual model metadata. `configs/agent.yaml` → `defaults.context` allocates 23,552 input tokens, 8,192 output tokens and a 1,024-token margin for every registered API/local model, trajectory generation and RL. Numeric limits have one configuration source. Thinking shares the output allowance. History compaction uses the same policy model and configured token limits, summarizing a continuous prefix while preserving the latest action. Each call, including a rejected summary and its retry, occupies its own `call-*.json` in the current window; malformed summaries receive one format-correction retry. Disabling compaction prevents these model calls.

## Investigation prompt

`apt_detection_agent/prompts/system.txt` separates mission and submission criteria, evidence gathering, node-level reporting, data visibility, memory continuation, and the action protocol. A confirmed attack must be represented by the supported process/file/netflow UUIDs in the alert's `nodes`; prose alone does not submit nodes. Alert updates replace the full node set. Unknown branches remain questions until supported or rejected. `apt_detection_agent/prompts/history_compaction.txt` supplies the historical handoff instructions and format-correction retry template; summaries are navigation aids, not original evidence.

The organization draws on the explicit task/observation separation in [SWE-agent's configuration](https://github.com/SWE-agent/SWE-agent/blob/main/config/default.yaml) and task/context/output examples in [Agentless's prompts](https://github.com/OpenAutoCoder/Agentless/blob/main/agentless/repair/repair.py). Domain criteria and tool contracts here are specific to provenance investigation. These references do not establish detection performance for this prompt.

### 实验入口与产物

`--datasets_name` 指定实际数据集，`--exp_name` 必填且没有默认值；`--config` 选择方法配置。路径仅在 `configs/paths.yaml` 定义，准备和 detector 产物位于 `outputs/<datasets_name>/<exp_name>/`；Agent 产物位于 `outputs/<datasets_name>/agent/<exp_name>/`，并通过必填 `--prepare_path` 指定准备目录名。同一数据集的不同参数或消融使用不同实验名，已有冻结资源按原配置复用，不自动选择最新实验。

```bash
bash scripts/data_process.sh --datasets_name cadets_e3 theia_e3 --exp_name baseline_v1
bash scripts/run_detectors.sh --datasets_name cadets_e3 theia_e3 --detector_name velox --gpu 6 --exp_name baseline_v1
bash scripts/eval_det_base.sh --datasets_name cadets_e3 theia_e3 --exp_name baseline_v1 --detector_name velox --gpu 6
bash scripts/run_agent.sh prepare --datasets_name cadets_e3 --prepare_path baseline_v1 --exp_name baseline_v1 --model local
bash scripts/run_agent.sh run --datasets_name cadets_e3 --prepare_path baseline_v1 --exp_name baseline_v1
bash scripts/eval_agent.sh --datasets_name cadets_e3 --prepare_path baseline_v1 --exp_name baseline_v1
```

脚本均可用 `PYTHON=/path/to/python bash ...` 选择解释器。训练显示来源、构图、特征与训练进度；独立测试显示已完成窗口和评估进度；Agent 评价只读已保存调查。普通终端输出不自动复制到文件；训练损失和检测工作进程日志有各自持久文件。

以下路径均相对当前实验根目录，`M` 为 velox、orthrus、nodlink、ocr_apt、flash、magic 或 agent。

| 路径 | 内容 |
| --- | --- |
| `artifacts/shared/events/` | 正常训练/验证窗口视图及来源索引 |
| `artifacts/shared/graphs/` | 共享正常图 `graph.sqlite` 与来源信息 |
| `artifacts/M/features/` | 冻结词向量、词表、正常特征等方法资源 |
| `artifacts/M/model/` | 统一 `weights.pt`；必需邻居/随机初始化状态放 `state/` |
| `artifacts/M/calibration.json` | detector 的阈值及需要的正常分布；FLASH 保存官方固定门槛和正常验证统计 |
| `artifacts/M/deployment.json` | 发布状态和配置文件路径引用；不复制参数或保存源码摘要 |
| `predictions/M/scores.json`、`windows/<序号>/` | 无标签评分流索引、评分分片及输入引用 |
| `predictions/agent/investigation.json` | 最终案件、活动告警和告警版本历史 |
| `traces/agent/calls/win-*/call-*.json` | 自包含的实际模型输入、输出、工具反馈或历史压缩调用 |
| `runtime/M/run.json` | 执行状态；Agent 恢复检查点也在本目录 |
| `runtime/environment/` | 环境准备资源和已提交的检测器窗口状态 |
| `logs/M/` | 逐轮损失、训练记录与推理工作进程日志 |
| `results/M/config.yaml` | 本方法训练参数和冻结推理配置的唯一正文 |
| `results/shared/resources.json` | 共享准备入口首次调用的资源统计；已有产物时为复用开销，后续调用不覆盖原值 |
| `results/M/fit.json` | detector 的训练划分、选模规则与选定轮次，不重复保存参数 |
| `results/M/metrics.json` | 独立评估效果、攻击命中及检测时延；未检出的延迟为 null |
| `results/M/resources.json` | 检测器预处理、训练校准、装载与推理统计；Agent 保存调查用量 |
| `results/M/windows.json` | 本方法逐窗耗时、工作进程 PID、资源峰值及输入覆盖 |
| `results/M/true-positive-nodes.csv` | TP：正确检出的攻击节点，每行一个 UUID |
| `results/M/false-positive-nodes.csv` | FP：误报节点，每行一个 UUID |
| `results/M/false-negative-nodes.csv` | FN：评估节点总体内未检出的攻击节点，每行一个 UUID |
| `results/M/resources.json` 的 `evaluation_process` | 本方法独立测试的协调进程与子进程开销；各方法分别保存，不写共享统计文件 |

四个 detector 各自在常驻进程中执行，同窗并行、跨窗有序。Agent 在第 k 窗调查时，环境可预取第 k+1 窗，未来评分不进入当前可见数据。15min 是事件时间区间 `[t,t+900s)`，没有等待 900 秒的逻辑。

各方法资源统计包含墙钟耗时、CPU 时间、50 ms 采样峰值 RSS、CPU 使用率峰值和 PyTorch 显存 allocated/reserved 峰值。推理耗时包含节点读取、特征变换、评分、状态更新与通信，另报工作进程内执行耗时。显存峰值每窗重置并包含驻留模型；它不是整卡利用率或功耗。CPU 运行的 GPU 指标为 null，各方法峰值不能相加充当同时峰值。

SFT/RL 同样要求 `--datasets_name` 和 `--exp_name`，分别使用方法目录 sft、rl；配置与摘要在 results，曲线在 logs，ms-swift 原生检查点在 artifacts，任务配置和独立 rollout 在 runtime。模型批次的尝试与调度状态位于 runtime/trajectories，候选索引位于 results/trajectories。内部 rollout 使用相同 Agent 事件、恢复和评价合同。


## Readable artifact layout

Experiment directories and files use ordinary creation permissions, inheriting the parent directory ACL and current umask. Staging directories use the same policy before atomic publication; the code does not force experiment directories/files to owner-only modes or require evaluator-private directories. Existing server files retain their permissions until the one-time server authorization is applied.

Published artifacts use dataset, method and stage names instead of hash directory names or hash index keys. JSON documents use indentation. Shared windows live under `artifacts/shared/events/train/2018-04-03/HH-MM-SS--HH-MM-SS.json` (UTC), with exact nanosecond boundaries in the index and window body. The shared graph is `artifacts/shared/graphs/graph.sqlite`. The shared index uses names such as `shared/events`, `ocr_apt/weights` and `ocr_apt/calibration`; it stores readable configuration once per stage, without duplicating the complete window list into model records.

Detector clue windows are directly readable at `runtime/environment/windows/win-000001.json`; `index.json` lists paths and time boundaries so future windows need not be opened for queries. `latest.json` points to `state/win-000001/state.json`, whose binary backend state references use method/field names. Only the latest detector continuation state is retained; prior clue windows and Agent window-start checkpoints remain available. Model weights and binary backend state retain their native binary formats. No reader for former hash-directory or hash-block formats is retained.

All detectors publish `model/weights.pt` and a method-root `calibration.json`. ORTHRUS stores its initialization neighbors in `model/state/neighbors.pt`; NODLINK stores inference RNG state in `model/state/inference-rng.pt`; MAGIC stores its frozen kNN reference in `model/state/knn-reference.npz`. Selection records live only in `results/<method>/fit.json`; deployment never scans epoch directories or a model-selection file. ORTHRUS, FLASH and MAGIC feature windows use `features/train/win-*.pt` and `features/validation/win-*.pt`; FLASH's weights file contains its complete snapshot ensemble.

Training shows the current epoch and completed batches with the latest batch loss, without an extra completion summary per epoch. Normal calibration has its own progress followed by the actual threshold/source/rule. Unknown-length iterators show completed items and elapsed time rather than a fabricated percentage or remaining time.

Detector evaluation exports TP, FP and FN node lists to separate CSV files with a `node_uuid` header; `true-positive-nodes.csv` means true positives only. Lists are deduplicated across windows and referenced by `metrics.json`, rather than copied into it. FN excludes ground-truth nodes outside the evaluation population. Attack detection delay is event time: the first qualifying anomalous card's window publication boundary minus the official attack start, in seconds; a qualifying card contains at least one node from that campaign and its publication boundary is not earlier than the attack start. Undetected campaigns have null delay. This does not include wall-clock inference or queuing time.
