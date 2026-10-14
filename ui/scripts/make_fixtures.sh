#!/bin/bash
# Re-creates the small test fixtures in ui/tests/fixtures from a run and a
# case. Read-only on both: only head/tail of the log and events are read.
#
#   bash ~/gpuFV/ui/scripts/make_fixtures.sh [run_dir] [case_dir]
set -euo pipefail
UI="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="${1:-$HOME/gpuFV/runs/EB_3D_coarse_r05t9_full}"
CASE="${2:-$HOME/gpuFV/cases/EB_3D_coarse}"
FX="$UI/tests/fixtures"
mkdir -p "$FX"

# Log: the header up to the first complete step, then ~30 complete steps
# from the end, starting at a "Courant Number mean" line
log="$RUN/log.gpuFVRun"
awk '{print} /^ExecutionTime/ {exit}' < <(head -c 400000 "$log") > "$FX/log_excerpt.log"
tail -c 120000 "$log" | awk 'f || /^Courant Number mean/ {f=1; print}' \
    | awk '{buf = buf $0 "\n"} /^ExecutionTime/ {printf "%s", buf; buf = ""; n++} n >= 30 {exit}' \
    >> "$FX/log_excerpt.log"

# Events: the first 6 lines and the last 30
D=$(ls -d "$RUN"/gpuFV/runs/* | tail -1)
{ head -n 6 "$D/events.jsonl"; tail -c 20000 "$D/events.jsonl" | tail -n 30; } > "$FX/events_excerpt.jsonl"
"$UI/.venv/bin/python" - "$D/run.json" "$FX/run.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
d["fields"] = d.get("fields", [])[:2]
json.dump(d, open(sys.argv[2], "w"), indent=2)
EOF
cp "$RUN/log.run" "$FX/log.run"
for f in controlDict fvSolution fvSchemes blockMeshDict setFieldsDict; do cp "$CASE/system/$f" "$FX/$f"; done
for f in physicalProperties.phase1 physicalProperties.phase2 phaseProperties; do cp "$CASE/constant/$f" "$FX/$f"; done
# Start-time field templates (plain text) for the boundary-condition editor
mkdir -p "$FX/initial"
cp "$CASE"/initial/* "$FX/initial/"
ls -la "$FX"
