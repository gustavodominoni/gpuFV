#!/usr/bin/env bash
# Phase 6 benchmark: the GPU beamWeldFoam on EB_3D_coarse in the melting
# regime, N steps from the restart at t = 0.059 of the user's 6-rank run
# (reference/EB_3D_coarse_melt/0.059). GPU only: reports the time per step,
# the epsilon-corrector iterations per step, the solver iterations and the
# peak temperature. CPU references: the user's run 0.92 s/step on 6 ranks
# (docs/baseline.md), serial foamRun about 5 s/step (tests/run_beam_step.sh).
#
#   benchmarks/EB_3D_coarse/run_gpu_melt.sh [steps]   (default 500)
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

steps="${1:-500}"
melt="$GPUFV_ROOT/reference/EB_3D_coarse_melt"
work="$GPUFV_ROOT/build/eb_melt_gpu"
start=0.059
[ -d "$melt/$start" ] || { echo "run_gpu_melt: $melt/$start not found"; exit 1; }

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
    # melt_pair.sh's short endTime would stop the run first
    foamDictionary system/controlDict -entry endTime -set 0.12 > /dev/null
)

echo "run_gpu_melt: $steps GPU steps from t = $start"
t1=$(date +%s.%N)
(cd "$work" && gpuFVRun -case . -solver beamWeldFoam > log.gpuFVRun 2>&1) || {
    echo "gpuFVRun failed:"; tail -40 "$work/log.gpuFVRun"; exit 1; }
t2=$(date +%s.%N)
log="$work/log.gpuFVRun"
echo "wall $(awk -v a="$t1" -v b="$t2" 'BEGIN{printf "%.1f", b-a}') s"
grep -E '^gpuFV: .* steps' "$log" || true
echo "time reached: $(grep '^Time = ' "$log" | tail -1)"
echo "deltaT last: $(grep '^deltaT = ' "$log" | tail -1)"
echo "epsilon-corrector iterations per step (count of steps):"
grep '^Correcting epsilon1' "$log" | awk '{print $3}' | sort -n | uniq -c
echo "p_rgh solver iterations (min/mean/max):"
grep 'Solving for p_rgh' "$log" | sed 's/.*No Iterations //' | \
    awk '{s+=$1; if(min==""||$1<min)min=$1; if($1>max)max=$1; n++} END{printf "%d / %.1f / %d over %d solves\n", min, s/n, max, n}'
echo "Temperature solver iterations (total over the run):"
grep 'Solving for Temperature' "$log" | sed 's/.*No Iterations //' | \
    awk '{s+=$1; n++} END{printf "%d over %d solves\n", s, n}'
echo "last continuity line: $(grep 'continuity errors' "$log" | tail -1)"
