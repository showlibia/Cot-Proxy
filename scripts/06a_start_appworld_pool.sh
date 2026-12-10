#!/usr/bin/env bash
# Run in the foreground on the rollout node. Use the printed export in the training shell.
set -euo pipefail

count=${1:-${N:-4}}
base=${BASE_PORT:-9000}
bin=${APPWORLD_BIN:-${APPWORLD_VENV:?Set APPWORLD_BIN or APPWORLD_VENV}/bin/appworld}
if ! [[ $count =~ ^[1-9][0-9]*$ && $base =~ ^[1-9][0-9]*$ ]] || (( base + count - 1 > 65535 )); then
    echo "Expected a positive worker count and a port range within 1..65535." >&2
    exit 2
fi
default_timeout=$(( count * 10 > 120 ? count * 10 : 120 ))
startup_timeout=${STARTUP_TIMEOUT:-$default_timeout}
if ! [[ $startup_timeout =~ ^[1-9][0-9]*$ ]]; then
    echo "Expected STARTUP_TIMEOUT to be a positive integer." >&2
    exit 2
fi

pids=()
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
    port=$((base + i))
    url="http://127.0.0.1:$port"
    if (: </dev/tcp/127.0.0.1/"$port") 2>/dev/null; then
        echo "Port $port is already in use." >&2
        exit 1
    fi
    "$bin" serve environment --port "$port" --root "${APPWORLD_ROOT:-.}" --no-show-usage >&2 &
    pids+=("$!")
    urls+=("$url")
done

deadline=$((SECONDS + startup_timeout))
for i in "${!urls[@]}"; do
    until curl --noproxy '*' -fsS --max-time 2 "${urls[i]}/" >/dev/null 2>&1; do
        if ! kill -0 "${pids[i]}" 2>/dev/null || (( SECONDS >= deadline )); then
            echo "AppWorld worker failed readiness at ${urls[i]}." >&2
            exit 1
        fi
        sleep 0.25
    done
done
(IFS=,; printf 'export APPWORLD_ENV_URLS=%s\n' "${urls[*]}")
wait -n
echo "An AppWorld worker exited." >&2
exit 1
