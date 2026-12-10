#!/usr/bin/env bash
# Launch one vLLM OpenAI-compatible server per GPU for multi-GPU sticky evaluation/probing.
# Example:
#   GPUS=4,6,7 MODEL_PATH=checkpoints/sft/cot_proxy/merged bash scripts/07a_start_vllm_pool.sh
set -euo pipefail

raw_gpus=${GPUS:-${CUDA_VISIBLE_DEVICES:-}}
if [[ -z "${raw_gpus// /}" ]]; then
    echo "Set GPUS (e.g. GPUS=4,6,7) or CUDA_VISIBLE_DEVICES." >&2
    exit 2
fi

model_path=${MODEL_PATH:?Set MODEL_PATH to a Hugging Face model ID or checkpoint directory.}
served_model_name=${SERVED_MODEL_NAME:-}
base=${BASE_PORT:-18000}
host=${HOST:-127.0.0.1}
gpu_mem_util=${GPU_MEM_UTIL:-0.85}
max_model_len=${MAX_MODEL_LEN:-65536}
startup_timeout=${STARTUP_TIMEOUT:-600}
vllm_bin=${VLLM_BIN:-vllm}
log_dir=${LOG_DIR:-}

IFS=',' read -r -a raw_gpu_list <<< "$raw_gpus"
gpus=()
for item in "${raw_gpu_list[@]}"; do
    gpu="${item//[[:space:]]/}"
    [[ -z "$gpu" ]] && continue
    if ! [[ $gpu =~ ^[0-9]+$ ]]; then
        echo "Invalid GPU index in GPUS/CUDA_VISIBLE_DEVICES: '$gpu'." >&2
        exit 2
    fi
    gpus+=("$gpu")
done

count=${#gpus[@]}
if (( count < 1 )); then
    echo "Expected at least one GPU index in GPUS or CUDA_VISIBLE_DEVICES." >&2
    exit 2
fi
if ! [[ $base =~ ^[1-9][0-9]*$ ]] || (( base + count - 1 > 65535 )); then
    echo "Expected BASE_PORT to yield a valid port range within 1..65535." >&2
    exit 2
fi
if ! [[ $max_model_len =~ ^[1-9][0-9]*$ && $startup_timeout =~ ^[1-9][0-9]*$ ]]; then
    echo "Expected MAX_MODEL_LEN and STARTUP_TIMEOUT to be positive integers." >&2
    exit 2
fi
if [[ -n "$log_dir" ]]; then
    mkdir -p "$log_dir"
fi

pids=()
ports=()
urls=()
cleanup() {
    if ((${#pids[@]})); then
        kill -TERM "${pids[@]}" 2>/dev/null || true
        wait "${pids[@]}" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for ((i=0; i<count; i++)); do
    gpu="${gpus[i]}"
    port=$((base + i))
    if (: </dev/tcp/"$host"/"$port") 2>/dev/null; then
        echo "Port $port on $host is already in use." >&2
        exit 1
    fi
    cmd=(
        "$vllm_bin" serve "$model_path"
        --host "$host"
        --port "$port"
        --tensor-parallel-size 1
        --gpu-memory-utilization "$gpu_mem_util"
        --max-model-len "$max_model_len"
        --enable-prefix-caching
        --enable-chunked-prefill
    )
    if [[ -n "$served_model_name" ]]; then
        cmd+=(--served-model-name "$served_model_name")
    fi
    if (($#)); then
        cmd+=("$@")
    fi
    if [[ -n "$log_dir" ]]; then
        CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" >"$log_dir/vllm_gpu${gpu}_port${port}.log" 2>&1 &
    else
        CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" >&2 &
    fi
    pids+=("$!")
    ports+=("$port")
    urls+=("http://${host}:${port}/v1")
done

deadline=$((SECONDS + startup_timeout))
for i in "${!ports[@]}"; do
    health_url="http://${host}:${ports[i]}/health"
    until curl --noproxy '*' -fsS --max-time 2 "$health_url" >/dev/null 2>&1; do
        if ! kill -0 "${pids[i]}" 2>/dev/null || (( SECONDS >= deadline )); then
            echo "vLLM worker on GPU ${gpus[i]} failed readiness at ${health_url}." >&2
            exit 1
        fi
        sleep 1
    done
done

(IFS=,; printf 'export VLLM_BASE_URLS=%s\n' "${urls[*]}")
wait -n
echo "A vLLM worker exited." >&2
exit 1
