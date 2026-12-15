#!/bin/bash
# The background worker started by start.sh: runs this PC's assigned IDs one after another.
# Do not run it by hand; use start.sh.
set -u
source "$(dirname "$(readlink -f "$0")")/common.sh"
echo $$ > "$PIDF"
trap 'rm -f "$PIDF" "$CURF"' EXIT
log "chain start on $HOST, IDs: $(assigned_ids | tr '\n' ' ')"
# The list is read again before every run, so a list saved while a run is going (DoE panel,
# git pull) is used from the next run on. Each ID is tried at most once per chain.
tried=" "
while :; do
    ID=""
    for i in $(assigned_ids); do
        case "$tried" in *" $i "*) continue ;; esac
        ID="$i"; break
    done
    [ -n "$ID" ] || break
    tried="$tried$ID "
    if [ -f "$STOPF" ]; then
        log "STOP_CHAIN found: chain stopped before $ID (start.sh clears it)"; exit 0
    fi
    st="$(case_state "$ID")"
    if [ "$st" = finished ]; then
        log "skip $ID: already finished"; continue
    fi
    fg="$(free_gb)"
    if [ -n "$fg" ] && [ "$fg" -lt "$MIN_FREE_GB" ]; then
        log "LOW DISK: ${fg} GB free (< ${MIN_FREE_GB} GB). Chain stopped before $ID. Copy finished runs off this PC (pack.sh) and ask before deleting anything."
        exit 3
    fi
    if [ "$st" = new ]; then
        log "build $ID"
        if ! python3 "$DOE/make_doe1.py" "$SRC" "$RUNS" "$ROOT" "$ID" --eps "$EPS" --csv "$CSV" >> "$LOG" 2>&1; then
            log "end $ID rc build-failed (see the lines above); going on with the next ID"
            continue
        fi
    fi
    C="$(case_dir "$ID")"
    t0="$(latest_time "$C")"
    echo "$ID" > "$CURF"
    log "start $ID case $C from t ${t0:-0} epoch $(date +%s)"
    bash "$C/run_window.sh"
    rc=$?
    t1="$(latest_time "$C")"
    st="$(case_state "$ID")"
    if [ "$rc" -ne 0 ]; then
        log "end $ID rc $rc FAILED at t $t1 (see $C/activeWindow/log.activeWindow); going on with the next ID"
    elif [ "$st" = finished ]; then
        log "end $ID rc 0 finished t $t1"
    else
        log "end $ID rc 0 stopped at t $t1 (stop requested); chain stopped"
        exit 0
    fi
done
log "chain done: no assigned IDs left"
