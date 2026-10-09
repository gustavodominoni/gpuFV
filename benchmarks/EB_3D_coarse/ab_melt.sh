#!/usr/bin/env bash
# Phase 7 A/B check: the GPU beamWeldFoam on EB_3D_coarse in the melting
# regime from t = 0.059 (as run_gpu_melt.sh), run twice with two
# environment settings, e.g. GPUFV_GMG_GRAPH=0 and GPUFV_GMG_GRAPH=1.
# Reports the s/step of each and compares every written file of the last
# time directory bitwise (cmp): a change that only restructures launches
# must give identical files.
#
#   benchmarks/EB_3D_coarse/ab_melt.sh <steps> "<env A>" "<env B>"
#
# The runs stop at the next multiple of <steps> in the absolute time index
# (stopAt nextWrite), so they take up to <steps> steps.
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

steps="${1:?steps}"
envA="${2:?env A}"
envB="${3:?env B}"
melt="$GPUFV_ROOT/reference/EB_3D_coarse_melt"
start=0.059
[ -d "$melt/$start" ] || { echo "ab_melt: $melt/$start not found"; exit 1; }

run()
{
    local work="$1" settings="$2"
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
        # shellcheck disable=SC2086
        env $settings gpuFVRun -case . -solver beamWeldFoam > log.gpuFVRun 2>&1
    ) || { echo "gpuFVRun failed ($settings):"; tail -40 "$work/log.gpuFVRun"; exit 1; }
    echo "[$settings] $(grep -E '^gpuFV: .* steps' "$work/log.gpuFVRun")"
}

a="$GPUFV_ROOT/build/ab_melt_A"
b="$GPUFV_ROOT/build/ab_melt_B"
run "$a" "$envA"
run "$b" "$envB"

last=$(cd "$a" && ls -d [0-9]* | sort -g | tail -1)
lastB=$(cd "$b" && ls -d [0-9]* | sort -g | tail -1)
if [ "$last" != "$lastB" ]; then
    echo "ab_melt: different last times: $last vs $lastB"
    echo "ab_melt: FAILED"
    exit 1
fi
[ "$last" != "$start" ] || { echo "ab_melt: nothing was written"; exit 1; }

nFiles=0
nDiff=0
while IFS= read -r f; do
    nFiles=$((nFiles + 1))
    if ! cmp -s "$a/$last/$f" "$b/$last/$f"; then
        nDiff=$((nDiff + 1))
        echo "  differs: $last/$f"
    fi
done < <(cd "$a/$last" && find . -type f | sort)
echo "ab_melt: time $last, $nFiles files compared, $nDiff differ"
if [ "$nDiff" = 0 ]; then
    echo "ab_melt: IDENTICAL"
else
    echo "ab_melt: DIFFERENT"
    exit 1
fi
