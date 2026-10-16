#!/usr/bin/env bash
# Phase 9: a short GPU run of a metal-B case from t = 0 to <endTime>,
# written every <writeInterval>, in build/metalB_window/<case name> (the
# case itself untouched), then the metal-B and metal volumes
# (volIntegrate of alpha.metalB and alpha.phase1) at each written time.
#
#   tools/metalB_reference/run_window.sh <case> <endTime> <writeInterval>
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

case="$(cd "${1:?usage: run_window.sh <case> <endTime> <writeInterval>}" && pwd)"
end="${2:?endTime}"
every="${3:?writeInterval}"
w="$GPUFV_ROOT/build/metalB_window/$(basename "$case")"

rm -rf "$w"
mkdir -p "$w"
ln -s "$case/constant" "$w/constant"
cp -r "$case/system" "$case/0" "$w/"
(
    cd "$w"
    foamDictionary system/controlDict -entry endTime -set "$end" > /dev/null
    foamDictionary system/controlDict -entry writeInterval -set "$every" > /dev/null
)
nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader
t1=$(date +%s)
(cd "$w" && gpuFVRun -case . -solver beamWeldFoam > log.gpuFVRun 2>&1) \
    || { echo "gpuFVRun failed:"; tail -40 "$w/log.gpuFVRun"; exit 1; }
echo "run_window: $(grep -c '^Time = ' "$w/log.gpuFVRun") steps in $(( $(date +%s) - t1 )) s"
grep -E '^gpuFV: .* steps|second metal|Metal B ' "$w/log.gpuFVRun" || true
nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv,noheader

# Volumes at every written time (OpenFOAM's volIntegrate, on the CPU)
(cd "$w" && postProcess -func "volIntegrate(alpha.metalB, alpha.phase1)" \
    > log.volIntegrate 2>&1) || tail -20 "$w/log.volIntegrate"
grep -E '^Time =|volIntegrate|alpha' "$w/log.volIntegrate" | grep -vE 'Reading|Create' | head -40 || true
grep -E 'max|Max' "$w/log.gpuFVRun" | grep -i -E 'Temperature|T ' | tail -2 || true
