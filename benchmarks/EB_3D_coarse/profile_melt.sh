#!/usr/bin/env bash
# Phase 7 profile: the GPU beamWeldFoam on EB_3D_coarse in the melting
# regime from the restart at t = 0.059 (as run_gpu_melt.sh), two short runs:
#   1. GPUFV_STAGE_TIMING=<every>: the engine's per-stage table (GPU time
#      between CUDA events, host time, device allocations; no added syncs)
#   2. the same under Nsight Systems (-t cuda,nvtx): CUDA API calls per
#      stage (tools/nsys_stages.py). Skipped when nsys is not installed.
#
#   benchmarks/EB_3D_coarse/profile_melt.sh [steps] [every]   (40, 10)
#
# The runs stop at the next multiple of <steps> in the absolute time index
# (stopAt nextWrite), so they take up to <steps> steps.
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

steps="${1:-40}"
every="${2:-10}"
melt="$GPUFV_ROOT/reference/EB_3D_coarse_melt"
work="$GPUFV_ROOT/build/eb_profile"
start=0.059
[ -d "$melt/$start" ] || { echo "profile_melt: $melt/$start not found"; exit 1; }

setup()
{
    rm -rf "$work"
    mkdir -p "$work"
    ln -s "$melt/constant" "$work/constant"
    cp -r "$melt/system" "$melt/$start" "$work/"
    (
        cd "$work"
        foamDictionary system/controlDict -entry startFrom -set latestTime > /dev/null
        foamDictionary system/controlDict -entry writeControl -set timeStep > /dev/null
        foamDictionary system/controlDict -entry writeInterval -set "$steps" > /dev/null
        foamDictionary system/controlDict -entry stopAt -set nextWrite > /dev/null
        foamDictionary system/controlDict -entry endTime -set 0.12 > /dev/null
    )
}

echo "profile_melt: up to $steps steps from t = $start, table every $every steps"
setup
(cd "$work" && GPUFV_STAGE_TIMING="$every" gpuFVRun -case . -solver beamWeldFoam \
    > log.gpuFVRun 2> log.stages) || {
    echo "gpuFVRun failed:"; tail -40 "$work/log.gpuFVRun" "$work/log.stages"; exit 1; }
grep -E '^gpuFV: .* steps' "$work/log.gpuFVRun" || true
cat "$work/log.stages"

nsys=$(command -v nsys || true)
if [ -z "$nsys" ]; then
    echo "profile_melt: nsys not found, no API trace"
    exit 0
fi
setup
rep="$GPUFV_ROOT/build/nsys/eb_profile"
mkdir -p "$(dirname "$rep")"
(cd "$work" && GPUFV_STAGE_TIMING=100000 "$nsys" profile -t cuda,nvtx --sample=none \
    --cpuctxsw=none -o "$rep" --force-overwrite true \
    gpuFVRun -case . -solver beamWeldFoam > log.nsys.gpuFVRun 2>&1) || {
    echo "nsys run failed:"; tail -40 "$work/log.nsys.gpuFVRun"; exit 1; }
grep -E '^gpuFV: .* steps' "$work/log.nsys.gpuFVRun" || true
"$nsys" export --type sqlite --force-overwrite true -o "$rep.sqlite" "$rep.nsys-rep" > /dev/null
echo "CUDA API calls per stage (nsys, host side):"
python3 "$GPUFV_ROOT/tools/nsys_stages.py" "$rep.sqlite"
