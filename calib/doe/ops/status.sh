#!/bin/bash
# One-screen status of this PC's DoE runs.
#   bash ~/gpuFV/calib/doe/ops/status.sh
set -u
source "$(dirname "$(readlink -f "$0")")/common.sh"
STALL_MIN=30
now=$(date +%s)
echo "== DoE status on $HOST, $(date '+%F %T')"
if p="$(chain_pid)"; then echo "Chain: RUNNING (PID $p)"; else echo "Chain: NOT RUNNING"; fi
[ -f "$STOPF" ] && echo "       (STOP_CHAIN is set: it stops after the current run)"

id="$(cat "$CURF" 2>/dev/null)"
if [ -n "$id" ] && chain_pid >/dev/null; then
    c="$(case_dir "$id")"
    end="$(case_end "$c")"
    rd="$(cat "$c/activeWindow/current" 2>/dev/null)"; [ -d "$rd" ] || rd="$c"
    lg="$rd/log.gpuFVRun"
    t="$(tac "$lg" 2>/dev/null | grep -m1 '^Time = ' | sed 's/^Time = \([0-9.eE+-]*\)s*/\1/')"
    [ -n "$t" ] || t="$(latest_time "$c")"
    age=""; [ -f "$lg" ] && age=$(( (now - $(stat -c %Y "$lg")) / 60 ))
    # rate from the chain log's start line for this ID: "start ID case ... from t T0 epoch E"
    sl="$(grep " start $id case " "$LOG" | tail -1)"
    t0="$(echo "$sl" | sed -n 's/.* from t \([^ ]*\) epoch .*/\1/p')"
    e0="$(echo "$sl" | sed -n 's/.* epoch \([0-9]*\).*/\1/p')"
    python3 - "$id" "${t:-0}" "${end:-0}" "${t0:-0}" "${e0:-$now}" "$now" <<'EOF'
import sys
i, t, end, t0, e0, now = sys.argv[1], *map(float, sys.argv[2:])
pct = 100 * t / end if end else 0
line = f"Current run: {i}  t = {t:.4g} of {end:g} s  ({pct:.0f} %)"
if now > e0 + 300 and t > t0:
    rate = (t - t0) / (now - e0)
    eta = (end - t) / rate
    line += f"  ETA {eta/3600:.1f} h"
print(line)
EOF
    if [ -n "$age" ]; then
        if [ "$age" -ge "$STALL_MIN" ]; then
            echo "Last log write: $age min ago   ** POSSIBLE STALL (no log write for $STALL_MIN min or more) **"
        else
            echo "Last log write: $age min ago"
        fi
    fi
fi

echo "Runs assigned to this PC:"
ids="$(assigned_ids)"
[ -z "$ids" ] && echo "  (none: $ASSIGN is empty)"
for i in $ids; do
    st="$(case_state "$i")"
    last="$(grep " end $i rc " "$LOG" 2>/dev/null | tail -1 | cut -d' ' -f3-)"
    case "$st" in
        finished) echo "  $i  finished" ;;
        partial)  echo "  $i  started, not finished (t $(latest_time "$(case_dir "$i")"))${last:+   last: $last}" ;;
        new)      echo "  $i  not started${last:+   last: $last}" ;;
    esac
done
echo "Free disk: $(free_gb) GB (chain stops below $MIN_FREE_GB GB)"
if [ -z "${DOE_NO_GPU:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then   # the panel's auto-refresh sets DOE_NO_GPU=1
    echo "GPU: $(timeout 20 nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null || echo 'no answer from nvidia-smi')"
fi
echo "Last log lines:"; tail -3 "$LOG" 2>/dev/null | sed 's/^/  /'
