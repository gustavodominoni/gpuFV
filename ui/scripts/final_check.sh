#!/bin/bash
# Developer helper: tests, a clean restart (no replay), a probe of every view,
# and a read-only look at the production run (process alive, log growing,
# no file newer than the UI's start in the run's top level except its own outputs).
UI="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN=$HOME/gpuFV/runs/EB_3D_coarse_r05t9_full
bash "$UI/scripts/check.sh" | tail -2
rm -rf "$UI/.runtime/replay"
bash "$UI/scripts/restart_and_probe.sh" | grep -vE ' 200 [0-9]+ $'
echo "--- production run (read-only checks)"
ps -o pid,etimes,pcpu,args -p "$(pgrep -f 'gpufv-binaries/bin/gpuFVRun' | head -1)" | cut -c1-110
s1=$(stat -c %s "$RUN/log.gpuFVRun"); sleep 3; s2=$(stat -c %s "$RUN/log.gpuFVRun")
echo "log.gpuFVRun grew $((s2 - s1)) bytes in 3 s; size $s2"
echo "top-level entries of the run (name, mtime):"
ls -la --time-style=+%H:%M "$RUN" | awk 'NR>1{print $6, $7}'
echo "files under the run not written by gpuFV/launcher (expect none):"
find "$RUN" -maxdepth 2 \( -name '.gpufv-ui' -o -name 'run.sh' -o -name '*.gpufv-ui*' \) -print
echo "--- git status of gpuFV (only ui/ expected)"
git -C "$HOME/gpuFV" status --short
