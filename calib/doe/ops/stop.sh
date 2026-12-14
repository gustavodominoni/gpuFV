#!/bin/bash
# Stop this PC's DoE runs.
#   bash ~/gpuFV/calib/doe/ops/stop.sh after-this-run   # let the current run finish, then stop
#   bash ~/gpuFV/calib/doe/ops/stop.sh now              # stop the current run now (it writes its state and can be resumed)
set -u
source "$(dirname "$(readlink -f "$0")")/common.sh"
case "${1:-}" in
    after-this-run)
        touch "$STOPF"
        log "stop requested: after this run"
        echo "OK: the chain stops when the current run ends. start.sh starts it again later." ;;
    now)
        touch "$STOPF"
        id="$(cat "$CURF" 2>/dev/null)"
        c="$( [ -n "$id" ] && case_dir "$id")"
        if [ -n "$c" ]; then
            python3 -I "$ROOT/tools/active_window.py" "$c" --stop
            log "stop requested: now ($id)"
            echo "OK: $id is stopping; it writes its current state first (can take a few minutes)."
            echo "    start.sh resumes it from there."
        else
            log "stop requested: now (no run active)"
            echo "OK: no run is active; the chain will not start another one."
        fi ;;
    *)
        echo "Usage: stop.sh after-this-run | now"; exit 2 ;;
esac
