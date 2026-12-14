#!/bin/bash
# Workstation10-style chain (no assignment file): runs the given IDs in order.
#   bash calib/doe/chain_stage1x.sh 0.45 S1W-01 S1W-02 ...
# Operator PCs use ops/start.sh instead (assignment file, resume, status).
set -u
ROOT="$HOME/gpuFV"; DOE="$ROOT/calib/doe"; RUNS="$ROOT/runs"
SRC="$RUNS/calib_ray_e045_P3000_fx90_long"
LOG="$DOE/chain_stage1x.log"
EPS="$1"; shift
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
log "chain start eps $EPS: $*"
for ID in "$@"; do
    [ -f "$DOE/STOP_CHAIN" ] && { log "STOP_CHAIN: stopped before $ID"; exit 0; }
    fg="$(df -P -BG "$RUNS" | awk 'NR==2 {gsub("G","",$4); print $4}')"
    [ "$fg" -lt 60 ] && { log "low disk ${fg} GB: stopped before $ID"; exit 3; }
    if ! python3 "$DOE/make_doe1.py" "$SRC" "$RUNS" "$ROOT" "$ID" --eps "$EPS" --csv "$DOE/runs_stage1X.csv" >> "$LOG" 2>&1; then
        log "end $ID build-failed"; continue
    fi
    C="$(ls -d "$RUNS"/doe_"$ID"_P* | head -1)"
    log "start $ID $C"
    bash "$C/run_window.sh"
    log "end $ID $?"
done
log "chain done"
