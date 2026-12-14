# Shared settings and helpers for the DoE operator scripts (sourced, not run).
# Everything lives under $HOME/gpuFV; the user name differs between PCs.
ROOT="$HOME/gpuFV"
DOE="$ROOT/calib/doe"
OPS="$DOE/ops"
HOST="$(hostname)"
ASSIGN="$DOE/assign/$HOST.txt"          # this PC's run IDs, one per line (# comments allowed)
CSV="$DOE/runs_stage1X.csv"
SRC_REPO="$DOE/source/calib_ray_e045_P3000_fx90_long"   # dictionaries only (in git)
SRC="$ROOT/runs/calib_ray_e045_P3000_fx90_long"         # built by setup.sh (mesh + setFields)
RUNS="$ROOT/runs"                                       # cases go to $RUNS/doe_<ID>_...
EPS=0.45
LOG="$DOE/${HOST}_chain.log"
PIDF="$DOE/${HOST}_chain.pid"
CURF="$DOE/${HOST}_current"             # the ID the chain is running now
STOPF="$DOE/STOP_CHAIN"
MIN_FREE_GB="${DOE_MIN_FREE_GB:-60}"

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

free_gb() { df -P -BG "$RUNS" 2>/dev/null | awk 'NR==2 {gsub("G","",$4); print $4}'; }

# IDs assigned to this PC, in file order
assigned_ids() {
    [ -f "$ASSIGN" ] || return 0
    sed -e 's/#.*//' -e 's/[[:space:]]//g' "$ASSIGN" | grep -v '^$'
}

case_dir() { ls -d "$RUNS"/doe_"$1"_P* 2>/dev/null | head -1; }

# endTime from the case record (controlDict can hold a segment's end while a run is interrupted)
case_end() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['endTime'])" "$1/doe_case.json" 2>/dev/null; }

latest_time() { ls -d "$1"/[0-9]* 2>/dev/null | xargs -r -n1 basename | sort -g | tail -1; }

# new | finished | partial
case_state() {
    local c; c="$(case_dir "$1")"
    [ -n "$c" ] && [ -f "$c/doe_case.json" ] || { echo new; return; }
    local e t; e="$(case_end "$c")"; t="$(latest_time "$c")"
    if [ -n "$e" ] && [ -n "$t" ] && python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2])*(1-1e-9) else 1)" "$t" "$e"; then
        echo finished
    else
        echo partial
    fi
}

chain_pid() {
    [ -f "$PIDF" ] || return 1
    local p; p="$(cat "$PIDF")"
    [ -n "$p" ] && kill -0 "$p" 2>/dev/null && grep -q 'chain.sh' "/proc/$p/cmdline" 2>/dev/null && { echo "$p"; return 0; }
    return 1
}

# IDs in this PC's file that are also in another PC's file (each ID must run on one PC only)
duplicate_ids() {
    local f id
    for f in "$DOE"/assign/*.txt; do
        [ "$f" = "$ASSIGN" ] && continue
        [ -f "$f" ] || continue
        for id in $(sed -e 's/#.*//' -e 's/[[:space:]]//g' "$f" | grep -v '^$'); do
            assigned_ids | grep -qx "$id" && echo "$id ($(basename "$f" .txt))"
        done
    done
}

unknown_ids() {
    local id
    for id in $(assigned_ids); do
        cut -d, -f1 "$CSV" | grep -qx "$id" || echo "$id"
    done
}
