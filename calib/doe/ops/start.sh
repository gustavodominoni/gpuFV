#!/bin/bash
# Start this PC's DoE runs in the background. Safe to close the terminal afterwards.
#   bash ~/gpuFV/calib/doe/ops/start.sh
set -u
source "$(dirname "$(readlink -f "$0")")/common.sh"

if p="$(chain_pid)"; then
    echo "ALREADY RUNNING (PID $p). Use status.sh to see it; nothing started."; exit 1
fi
if [ ! -f "$SRC/constant/polyMesh/owner" ]; then
    echo "FAIL: the source case is not built. Run setup.sh first."; exit 1
fi
ids="$(assigned_ids)"
if [ -z "$ids" ]; then
    echo "FAIL: no run IDs assigned to this PC ($HOST)."
    echo "      The list is $ASSIGN (one ID per line); the IDs come from the project owner."; exit 1
fi
bad="$(unknown_ids)"
if [ -n "$bad" ]; then
    echo "FAIL: these IDs are not in runs_stage1X.csv: $bad"; exit 1
fi
dup="$(duplicate_ids)"
if [ -n "$dup" ]; then
    echo "FAIL: these IDs are also assigned to another PC: $dup"
    echo "      Each ID must run on one PC only. Ask the project owner."; exit 1
fi
fg="$(free_gb)"
if [ -n "$fg" ] && [ "$fg" -lt "$MIN_FREE_GB" ]; then
    echo "FAIL: only ${fg} GB free (need ${MIN_FREE_GB} GB). Copy finished runs off this PC first."; exit 1
fi
if [ -f "$STOPF" ]; then
    rm -f "$STOPF"; echo "Removed the old STOP_CHAIN flag."
fi

echo "IDs for $HOST:"
for id in $ids; do echo "  $id: $(case_state "$id")"; done
setsid nohup bash "$OPS/chain.sh" >> "$LOG" 2>&1 < /dev/null &
sleep 2
if p="$(chain_pid)"; then
    echo "STARTED (PID $p). Log: $LOG"
    echo "Check it with: bash ~/gpuFV/calib/doe/ops/status.sh"
else
    echo "FAIL: the chain did not start. Last log lines:"; tail -5 "$LOG"; exit 1
fi
