# 26120302 版：常驻 vLLM 与第 1 窗对照实验

两个调查均使用 THEIA E3、准备目录 `26112802`、第 1 窗和空 Agent 记忆。为对照原版，统一读取完整 35B 实验 `qwen35_35b_mini4_256k_26120302` 的 detector 缓存。该实验的缓存已有 238 窗。两次调查各自保存决策、4B 筛选记录、告警和评估。

本版在分页前估算展示量，最终对完整消息与工具精确计数，复用稳定历史、工具定义和执行前的调用校验；页大小可能随之变化。软阈值摘要保留最近 1 步，按最初待压材料计算 50% 目标，最多 3 个成功轮次，每轮失败可额外重试 3 次。请求种子沿用 `42 + request_index`。调查中断后从空记忆启动新实验。详见[上下文及记忆](memory.md)。

## 1. 从 Mac 上传当前本地源码

目标是宿主机的独立目录 `/data1/lexinLi/APTDetectionAgent/src_26120302`。下列命令用于这次首次部署；目标已存在时停止。以后修改源码时先确认同目录没有正在使用它的作业，再同步或另选新目录。

```bash
(
set -eu
cd /Users/llliiix/APTDetectionAgent
host=yuxin-lexin@182.44.36.83
dest=/data1/lexinLi/APTDetectionAgent/src_26120302
ssh "$host" "mkdir '$dest'"
rsync -a --filter=':- .gitignore' --exclude='.DS_Store' \
  src_26120302/ "$host:$dest/"
rsync -anci --filter=':- .gitignore' --exclude='.DS_Store' \
  src_26120302/ "$host:$dest/"
)
```

末次 rsync 使用校验和进行只读对比，无差异时无文件输出。外层环境、模型、实验输出和 detector 缓存各用原目录。

## 2. 每次开跑先辨认服务与实验

2026-12-06 在调查容器内实际读取了三个服务的 `/v1/models`，并在宿主机核对持有进程、服务收据与 GPU。

| 角色 | 宿主 tmux / 持有者配置实验 | API 端口与模型名 | 路径末级 / 最大长度 | GPU / TP |
|---|---|---|---|---|
| 35B 主模型 | `theia35_w008_011_r02` / `qwen35_35b_mini4_256k_w008_011_r02` 的独立 main 服务 | 50125 / apt-local | Qwen3.5-35B-A3B / 262144 | 5、6 / 2 |
| 共用 4B | `mini4_26120502` / `qwen35_27b_mini4_256k_26120502` 的独立 mini-agent 服务 | 8043 / mini4 | Qwen3.5-4B / 131072 | 5 / 1 |
| 当时的 27B | `theia27_26120506` / `qwen35_27b_mini4_256k_26120506` 的普通 run | 36959 / apt-local，随旧调查退出 | Qwen3.5-27B / 262144 | 4 / 1 |
| 本次规划的常驻 27B | 新会话 `main27_shared` / 第 3 节准备的 27B 配置 | 8027 / main27，当时端口未监听 | Qwen3.5-27B / 262144 | 待旧调查释放 4 / 1 |

端口均在调查容器的 `127.0.0.1`。35B 会话虽带旧窗口号，当前持有的是模型服务；新调查的窗口由自身 prepare 冻结。以后每轮先在宿主机检查：

```bash
ssh yuxin-lexin@182.44.36.83
tmux ls
ps -eo pid,ppid,args | grep -E '[a]gent-jobs (serve-model|run)|[v]llm.entrypoints.openai.api_server'
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
```

以下每个新终端先在宿主机建立独立 tmux，再进容器。准备和运行 35B 可共用第一个会话；27B 服务和 27B 调查分别建立 `main27_shared` 和 `win1_27_r01`。连接已有会话用 `tmux attach -t 会话名`。

```bash
tmux new -s win1_35_r01
# 在新会话内执行
sudo /usr/bin/docker exec -it --user 0 --workdir /workspace lexin_docker /bin/bash
cd /workspace/APTDetectionAgent/src_26120302
```

## 3. 准备两个独立实验（在容器中执行一次）

```bash
(
set -euo pipefail
cd /workspace/APTDetectionAgent/src_26120302
runs=../outputs/theia_e3/agent
cache=$runs/qwen35_35b_mini4_256k_26120302
test -f "$cache/runtime/environment/windows/win-000001.json"
for size in 27 35; do
  name=qwen35_${size}b_mini4_base26120302_w001_r01
  [[ ! -e "$runs/$name" ]] || { echo "实验目录已存在：$runs/$name" >&2; exit 1; }
done
for size in 27 35; do
  name=qwen35_${size}b_mini4_base26120302_w001_r01
  if [[ $size == 27 ]]; then
    model=qwen3.5-27b; port=8027; served=main27; tp=1; util=0.95
  else
    model=qwen3.5-35b-a3b; port=50125; served=apt-local; tp=2; util=0.60
  fi
  bash scripts/run_agent.sh prepare --datasets_name theia_e3 --prepare_path 26112802 \
    --exp_name "$name" --model "$model" --mini-agent-model qwen3.5-4b \
    --start-window 1 --window-count 1 --reuse-detectors-from "$cache" \
    --set context.context_window_tokens=262144 --mini-agent-context-window-tokens 131072 \
    --set policy.vllm.service_url=http://127.0.0.1:$port/v1 \
    --set policy.vllm.served_model_name=$served --set policy.vllm.tensor_parallel_size=$tp \
    --set policy.vllm.gpu_memory_utilization=$util --set policy.vllm.max_num_seqs=1 \
    --set mini_agent.policy.vllm.service_url=http://127.0.0.1:8043/v1 \
    --set mini_agent.policy.vllm.served_model_name=mini4 \
    --set mini_agent.policy.vllm.tensor_parallel_size=1 \
    --set mini_agent.policy.vllm.max_num_seqs=2 \
    --set mini_agent.policy.vllm.gpu_memory_utilization=0.30
done
)
```

## 4. 27B 一次性转为常驻

35B 可以先运行第 5 节。等旧 27B 调查结束、GPU 4 释放且 8027 空闲后，在新的宿主机 tmux 中启动。旧进程的权重在这次切换时需要重新加载一次。以后同配置的调查一直连接 8027。

```bash
tmux new -s main27_shared
# 在新会话内执行
sudo /usr/bin/docker exec -it --user 0 --workdir /workspace lexin_docker /bin/bash
cd /workspace/APTDetectionAgent/src_26120302
export XDG_CACHE_HOME=/workspace/APTDetectionAgent/.cache
export HF_HOME="$XDG_CACHE_HOME/huggingface" VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
bash scripts/run_agent.sh serve-model --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_27b_mini4_base26120302_w001_r01 --role main --llm-gpu 4
```

看到 `service_ready` 后按 **Ctrl+b，再按 d**，服务继续持有显存。35B、4B 当时均已常驻，直接复用。如果以后其中一个已退出，确认原端口空闲、原 GPU 可用后，在对应服务的宿主 tmux 和容器中用原配置重启：

```bash
# 35B 持有者
cd /workspace/APTDetectionAgent/src_w008_011_r02
bash scripts/run_agent.sh serve-model --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_35b_mini4_256k_w008_011_r02 --role main --llm-gpu 5 6
```

```bash
# 4B 持有者
cd /workspace/APTDetectionAgent/src
bash scripts/run_agent.sh serve-model --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name qwen35_27b_mini4_256k_26120502 --role mini-agent --mini-agent-gpu 5
```

## 5. 每轮核对冻结配置和两个实时端点，再运行、评估

分别在 35B 和 27B 的**调查**会话执行下方整块。第一行 35B 用 `SIZE=35`，27B 用 `SIZE=27`。两个实验使用同一套检查：匹配端口、模型名、权重路径、服务上下文容量和本次窗口范围，任一不符即停止。运行时只连接服务；detector 读取冻结缓存。这两个实验均无需传 GPU 参数。

```bash
SIZE=35
(
set -euo pipefail
cd /workspace/APTDetectionAgent/src_26120302
RUN=qwen35_${SIZE}b_mini4_base26120302_w001_r01
OUT=../outputs/theia_e3/agent/$RUN
../.venv/bin/python - "$SIZE" "$OUT/results/agent/config.yaml" <<'PY'
import json
import sys
from pathlib import Path
from urllib.request import urlopen
import yaml

size, path = sys.argv[1:]
cfg = yaml.safe_load(Path(path).read_text())
if (cfg["task"]["start_window"], cfg["task"]["window_count"]) != (1, 1):
    raise SystemExit("窗口配置与本次实验不符")
main = {"27": (8027, "main27", "Qwen3.5-27B"), "35": (50125, "apt-local", "Qwen3.5-35B-A3B")}[size]
for role, section, spec, capacity in (
    ("主模型", cfg, main, 262144),
    ("mini-agent", cfg["mini_agent"], (8043, "mini4", "Qwen3.5-4B"), 131072),
):
    port, name, folder = spec
    endpoint = f"http://127.0.0.1:{port}/v1"
    root = f"/workspace/llm-models/{folder}"
    policy = section["policy"]
    frozen = (policy["vllm"]["service_url"], policy["vllm"]["served_model_name"],
              policy["base_model_path"], section["context"]["context_window_tokens"])
    if frozen != (endpoint, name, root, capacity):
        raise SystemExit(f"{role}冻结配置不符：{frozen}")
    with urlopen(endpoint + "/models", timeout=8) as response:
        models = json.load(response)["data"]
    if not any(m["id"] == name and m.get("root") == root
               and m.get("max_model_len", 0) >= capacity for m in models):
        raise SystemExit(f"{role}端点不符：{models}")
    print(f"{role} 就绪  {endpoint}  {name}  {root}  {capacity}")
PY
args=(--datasets_name theia_e3 --prepare_path 26112802 --exp_name "$RUN")
bash scripts/run_agent.sh run "${args[@]}"
bash scripts/run_agent.sh evaluate "${args[@]}"
)
```

查看本次实验目录下的 `traces/agent/calls/`、`predictions/agent/` 和 `results/agent/`。评估范围标识为 `full_population_at_segment_end`，表示只调查第 1 窗后，以固定测试总体计分。下轮给调查起新名字，prepare 和 run 使用该新名字；端口、服务模型名和实际持有者保持原配对。

## 6. 脱离会话、结束调查和释放缓存

- **继续保温**：调查结束、或在调查会话按 Ctrl+C 中断后，共享服务仍持有权重。离开服务终端只按 Ctrl+b 再按 d。
- **释放 GPU 权重与进程内 KV/prefix 缓存**：先核对哪些调查还在使用该端口，尤其是两个主模型共用的 8043。在宿主机 `tmux attach -t main27_shared`（35B 和 4B 用表中的会话名），确认前台是对应的 `serve-model`，按 Ctrl+C，等待其退出。只在该服务退出后，从容器执行 `curl --max-time 3 http://127.0.0.1:8027/v1/models`（按角色替换端口），预期为连接失败；在宿主机用 `nvidia-smi` 确认该服务显存已释放。共享卡上其他进程仍可占用显存。
- **磁盘编译缓存**：停止服务后保留上述磁盘缓存，供相同环境再次启动时使用。重新启动仍需加载权重，编译产物能否命中取决于启动配置和运行环境。释放 GPU 显存只需结束持有进程。

## 7. DeepSeek Flash 主 Agent，GPU 6 实时 detector

主调查与摘要使用中国官方 Chat Completions 的 `deepseek-flash`，实验预算 256K。Flash 使用容器外层已准备的官方 1017 分词器和聊天模板。筛选沿用 8043 上的 Qwen 4B。API 实验直接读取 26112802 的部署，在 GPU 6 对第 1 窗推理；两个 Qwen 实验仍读取 26120302 已保存的第 1 窗 detector 结果。比较端到端耗时时须单列 detector 阶段。[官方模型与工具能力](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)

先在宿主机建立 `tmux new -s win1_flash_r01`，再执行第 2 节的容器进入命令。在容器 Bash 中一次性保存个人凭据，权限 600。输入在终端隐藏。该环境文件放在项目源码和实验输出之外，同一容器中具有 root 权限的人仍能读取它。

```bash
(
set -eu
set +x
umask 077
cd /workspace/APTDetectionAgent
install -d -m 700 .credentials
read -rsp 'DeepSeek API key: ' key
printf '\n'
test -n "$key"
tmp=$(mktemp .credentials/deepseek.XXXXXX)
printf '%s\n' 'source /workspace/APTDetectionAgent/.venv/bin/activate' > "$tmp"
printf 'export DEEPSEEK_API_KEY=%q\n' "$key" >> "$tmp"
mv -f "$tmp" .credentials/deepseek.env
)
```

以后每个 API 调查终端执行 `source /workspace/APTDetectionAgent/.credentials/deepseek.env`，同时激活项目环境和导出密钥。准备新实验：

```bash
(
set -eu
cd /workspace/APTDetectionAgent/src_26120302
run=deepseek_flash_mini4_base26120302_w001_r01
test ! -e "../outputs/theia_e3/agent/$run"
bash scripts/run_agent.sh prepare --datasets_name theia_e3 --prepare_path 26112802 \
  --exp_name "$run" --model deepseek-flash --detector-gpu 6 \
  --start-window 1 --window-count 1 --set context.context_window_tokens=262144 \
  --mini-agent-model qwen3.5-4b --mini-agent-context-window-tokens 131072 \
  --set mini_agent.policy.vllm.service_url=http://127.0.0.1:8043/v1 \
  --set mini_agent.policy.vllm.served_model_name=mini4 \
  --set mini_agent.policy.vllm.tensor_parallel_size=1 \
  --set mini_agent.policy.vllm.max_num_seqs=2 \
  --set mini_agent.policy.vllm.gpu_memory_utilization=0.30
)
```

运行前核对旧 27B 的 GPU 4 及 detector GPU 6 已释放，核对 35B 与 4B 服务仍在线。GPU 6 还会持有 35B 的一部分权重。以下预检会产生少量真实 API 调用，验证主模型原生工具调用、摘要以及 4B 筛选；通过后启动调查：

```bash
(
set -eu
source /workspace/APTDetectionAgent/.credentials/deepseek.env
cd /workspace/APTDetectionAgent/src_26120302
args=(--datasets_name theia_e3 --prepare_path 26112802 --exp_name deepseek_flash_mini4_base26120302_w001_r01)
bash scripts/run_agent.sh check-model "${args[@]}"
bash scripts/run_agent.sh run "${args[@]}" --detector-gpu 6
bash scripts/run_agent.sh evaluate "${args[@]}"
)
```
