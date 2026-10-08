#!/usr/bin/env bash
# A melting-regime step pair for gpuFVBeamCheck: restarts the unmodified
# beamWeldFoam (serial, niced) from a written time of an EB_3D_coarse run
# and writes every step for a few steps. Step 2 after the restart starts
# from a written step (no restart quirks: H48 epsilon1, H20 rho old time).
# writePrecision 17 keeps uniform/time's deltaT exact (H66); the fields are
# binary, so nothing computed changes.
#
#   scripts/melt_pair.sh <case> <start time> <copy> [steps]
#
# <copy> must be inside ~/gpuFV and is replaced. The case is only read.
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

src="$(cd "$1" && pwd)"
start="$2"
dst="$(realpath -m "$3")"
steps="${4:-3}"

case "$dst" in
    "$GPUFV_ROOT"/*) ;;
    *) echo "the copy must be inside $GPUFV_ROOT"; exit 1 ;;
esac
[ -d "$src/$start" ] || { echo "$src/$start not found"; exit 1; }

rm -rf "$dst"
mkdir -p "$dst"
cp -r "$src/$start" "$src/constant" "$src/system" "$dst/"
cd "$dst"

t0=$(awk '$1 == "value" {gsub(";", "", $2); print $2}' "$start/uniform/time")
dt=$(awk '$1 == "deltaT" {gsub(";", "", $2); print $2}' "$start/uniform/time")
# deltaT grows by at most 1.2 per step: steps + 0.5 steps of the start's
endTime=$(python3 -c "print(repr($t0 + ($steps + 0.5)*$dt))")

foamDictionary system/controlDict -entry writeControl -set timeStep > /dev/null
foamDictionary system/controlDict -entry writeInterval -set 1 > /dev/null
foamDictionary system/controlDict -entry writePrecision -set 17 > /dev/null
foamDictionary system/controlDict -entry startFrom -set latestTime > /dev/null
foamDictionary system/controlDict -entry stopAt -set endTime > /dev/null
foamDictionary system/controlDict -entry endTime -set "$endTime" > /dev/null

echo "melt_pair: from t = $t0 (deltaT $dt) to $endTime, serial, in $dst"
s=$(date +%s)
nice -n 19 foamRun > log.foamRun 2>&1
echo "melt_pair: done in $(( $(date +%s) - s )) s; times:"
ls -d [0-9]* | sort -g
grep -E '^Correcting epsilon1|Solving for Temperature' log.foamRun
