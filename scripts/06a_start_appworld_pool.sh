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

grace=${CLEANUP_GRACE_SECONDS:-5}
watchdog=${WATCHDOG_INTERVAL:-10}
max_rss=${APPWORLD_MAX_RSS_MB:-4096}
if ! [[ $grace =~ ^(0|[1-9][0-9]*)$ && $max_rss =~ ^[1-9][0-9]*$ &&
        $watchdog =~ ^[0-9]+([.][0-9]+)?$ && $watchdog =~ [1-9] ]]; then
    echo "Expected nonnegative integer CLEANUP_GRACE_SECONDS, positive integer APPWORLD_MAX_RSS_MB and positive WATCHDOG_INTERVAL." >&2
    exit 2
fi

pids=()
urls=()
restart_deadlines=()
sleeper=
cleanup() {
    trap '' INT TERM HUP
    if [[ -n $sleeper ]]; then
        kill -TERM "$sleeper" 2>/dev/null || true
        wait "$sleeper" 2>/dev/null || true
    fi
    ((${#pids[@]})) || return 0
    local pid deadline=$((SECONDS + grace))
    kill -TERM "${pids[@]}" 2>/dev/null || true
    while (( SECONDS < deadline )) && kill -0 "${pids[@]}" 2>/dev/null; do
        sleep 0.1
    done
    for pid in "${pids[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            echo "AppWorld worker $pid survived SIGTERM, sending SIGKILL." >&2
            kill -KILL "$pid" 2>/dev/null || true
        fi
    done
    # Even SIGKILL can be delayed by uninterruptible kernel I/O. Bash
    # collects exited children asynchronously. Only wait on those that exited.
    deadline=$((SECONDS + 2))
    while (( SECONDS < deadline )) && kill -0 "${pids[@]}" 2>/dev/null; do
        sleep 0.05
    done
    for pid in "${pids[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            echo "AppWorld worker $pid still pending SIGKILL." >&2
        else
            wait "$pid" 2>/dev/null || true
        fi
    done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

start_worker() {
    local i=$1 port=$((base + $1))
    "$bin" serve environment --port "$port" --root "${APPWORLD_ROOT:-.}" --no-show-usage >&2 &
    pids[i]=$!
}

ready() {
    curl --noproxy '*' -fsS --max-time 1 "${urls[$1]}/" >/dev/null 2>&1
}

for ((i=0; i<count; i++)); do
    port=$((base + i))
    if (: </dev/tcp/127.0.0.1/"$port") 2>/dev/null; then
        echo "Port $port is already in use." >&2
        exit 1
    fi
    urls[i]="http://127.0.0.1:$port"
    start_worker "$i"
done

deadline=$((SECONDS + startup_timeout))
for i in "${!urls[@]}"; do
    until ready "$i"; do
        if ! kill -0 "${pids[i]}" 2>/dev/null || (( SECONDS >= deadline )); then
            echo "AppWorld worker failed readiness at ${urls[i]}." >&2
            exit 1
        fi
        sleep 0.25
    done
done
(IFS=,; printf 'export APPWORLD_ENV_URLS=%s\n' "${urls[*]}")

while :; do
    # A foreground sleep would delay the TERM trap for an entire interval.
    sleep "$watchdog" &
    sleeper=$!
    wait "$sleeper" || true
    sleeper=
    for i in "${!pids[@]}"; do
        pid=${pids[i]}
        rss=0
        # Read /proc with shell builtins. A worker can exit during the read.
        if [[ -r /proc/$pid/status ]]; then
            while read -r field value _; do
                if [[ $field == VmRSS: ]]; then
                    rss=$value
                    break
                fi
            done 2>/dev/null < "/proc/$pid/status" || true
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "AppWorld worker $pid exited at ${urls[i]}." >&2
        elif (( rss > max_rss * 1024 )); then
            echo "AppWorld worker $pid VmRSS=$rss KiB exceeds $max_rss MiB, sending SIGKILL." >&2
            kill -KILL "$pid" 2>/dev/null || true
        elif [[ -n ${restart_deadlines[i]:-} ]] && (( SECONDS >= restart_deadlines[i] )); then
            echo "AppWorld worker $pid failed restart readiness at ${urls[i]}." >&2
            kill -KILL "$pid" 2>/dev/null || true
        else
            continue
        fi
        # A worker in uninterruptible I/O must not stall checks of other ports.
        if kill -0 "$pid" 2>/dev/null; then
            sleep 0.1
            if kill -0 "$pid" 2>/dev/null; then
                continue
            fi
        fi
        wait "$pid" 2>/dev/null || true
        start_worker "$i"
        restart_deadlines[i]=$((SECONDS + startup_timeout))
        echo "Respawned AppWorld worker ${pids[i]} at ${urls[i]}." >&2
    done
    # Probe replacements together, never wait a full startup timeout per port.
    if (( ${#restart_deadlines[@]} )); then
        sleep 0.25
        for i in "${!restart_deadlines[@]}"; do
            if ready "$i"; then
                echo "AppWorld worker ${pids[i]} ready at ${urls[i]}." >&2
                unset 'restart_deadlines[i]'
            fi
        done
    fi
done
