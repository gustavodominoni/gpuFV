#!/bin/bash
# Developer helper: restart the background UI server and request every view
# once (server-side render check). Read-only towards cases; no GPU.
#   bash ~/gpuFV/ui/scripts/restart_and_probe.sh [server args...]
UI="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bash "$UI/run_ui.sh" --stop >/dev/null
sleep 1
bash "$UI/run_ui.sh" --background "$@" || exit 1
port=$(cat "$UI/.runtime/ui.port")
sleep 2
RUN=${PROBE_CASE:-$HOME/gpuFV/runs/EB_3D_coarse_r05t9_full}
out="$UI/.runtime/probe.html"
for v in dashboard residuals reports gpu meltpool compare_ref preview paraview run queue sweep overview general \
         materials heat_source boundaries controls run_settings runs history logs health; do
    code=$(curl -s -o "$out" -w '%{http_code}' "http://127.0.0.1:$port/?view=$v&case=$RUN")
    echo "$v $code $(stat -c %s "$out") $(grep -o 'This view failed[^"<]*' "$out" | head -1)"
done
rm -f "$out"
echo "--- server log (errors)"
grep -iE 'error|exception|traceback' "$UI/.runtime/ui.log" | head -20
