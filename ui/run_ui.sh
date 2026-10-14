#!/bin/bash
# Start the gpuFV UI (bound to 127.0.0.1 only) and print its URL.
#
#   bash ~/gpuFV/ui/run_ui.sh                 # foreground; Ctrl+C stops it
#   bash ~/gpuFV/ui/run_ui.sh --background    # detached; log in ui/.runtime/ui.log
#   bash ~/gpuFV/ui/run_ui.sh --status
#   bash ~/gpuFV/ui/run_ui.sh --stop
#
# Further arguments go to the server: --port N, --replay [log] (play a
# recorded log so the dashboard can be tried without a GPU), --replay-rate R,
# --live (start with dry-run off), --config FILE.
# Open http://localhost:<port> in the Windows browser (WSL forwards localhost).
set -u
UI="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RT="$UI/.runtime"
mkdir -p "$RT"
PY="$UI/.venv/bin/python"
pidf="$RT/ui.pid"

running() { [ -f "$pidf" ] && kill -0 "$(cat "$pidf")" 2>/dev/null; }

case "${1:-}" in
    --stop)
        if running; then
            pid=$(cat "$pidf")
            kill "$pid"
            for _ in $(seq 1 40); do kill -0 "$pid" 2>/dev/null || break; sleep 0.25; done
            kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
            echo "stopped the gpuFV UI (PID $pid)"
            rm -f "$pidf"
        else
            echo "the gpuFV UI is not running"
        fi
        exit 0 ;;
    --status)
        if running; then
            echo "running: PID $(cat "$pidf"), http://localhost:$(cat "$RT/ui.port" 2>/dev/null)"
        else
            echo "not running"
        fi
        exit 0 ;;
esac

if [ ! -x "$PY" ]; then
    echo "no Python environment: run  bash $UI/scripts/setup_venv.sh  first"
    exit 1
fi
if running; then
    echo "already running: PID $(cat "$pidf"), http://localhost:$(cat "$RT/ui.port" 2>/dev/null)"
    exit 0
fi

cd "$UI"
if [ "${1:-}" = "--background" ]; then
    shift
    # nice: the solver's host thread keeps priority over the UI
    setsid nohup nice -n 5 "$PY" -m gpufv_ui "$@" > "$RT/ui.log" 2>&1 < /dev/null &
    echo $! > "$pidf"
    for _ in $(seq 1 60); do
        grep -q "gpuFV UI:" "$RT/ui.log" 2>/dev/null && break
        sleep 0.25
    done
    grep -m1 "gpuFV UI:" "$RT/ui.log" || { echo "did not start; see $RT/ui.log"; exit 1; }
    echo "PID $(cat "$pidf"); stop with:  bash $UI/run_ui.sh --stop"
else
    echo $$ > "$pidf"
    exec nice -n 5 "$PY" -m gpufv_ui "$@"
fi
