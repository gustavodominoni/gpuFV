#!/usr/bin/env bash
# Phase 6: the engine's beamWeldFoam physics against one step of an
# unmodified beamWeldFoam run on EB_3D_coarse.
#
# reference/EB_3D_coarse_dump and reference/EB_3D_coarse_dump2 are serial
# runs from t = 0 that wrote (binary) steps 60 and 61; step 60 is the start
# of step 61. The script builds a case with both time directories and runs
# gpuFVBeamCheck on step 61 with the written epsilon1 (no restart between).
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

ref="$GPUFV_ROOT/reference"
work="$GPUFV_ROOT/build/beampair"
start=3.380790861e-07
end=4.056961033e-07

for d in "$ref/EB_3D_coarse_dump/$start" "$ref/EB_3D_coarse_dump2/$end"; do
    [ -d "$d" ] || { echo "run_beam_check: $d not found"; exit 1; }
done

rm -rf "$work"
mkdir -p "$work"
ln -s "$ref/EB_3D_coarse_dump2/constant" "$work/constant"
cp -r "$ref/EB_3D_coarse_dump2/system" "$work/"
cp -r "$ref/EB_3D_coarse_dump/$start" "$work/"
cp -r "$ref/EB_3D_coarse_dump2/$end" "$work/"

GPUFV_PROPERTIES_STATE=written gpuFVBeamCheck -case "$work" -time "$end" \
    > "$work/log.gpuFVBeamCheck" 2>&1 || status=$?
sed -n '/^Time = /,$p' "$work/log.gpuFVBeamCheck"
exit ${status:-0}
