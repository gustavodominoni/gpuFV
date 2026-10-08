#!/usr/bin/env bash
# Phase 6 validation (b)/(d): 1 ms of melting on the GPU against the user's
# 6-rank CPU run of EB_3D_coarse. Restarts the GPU beamWeldFoam from the
# user's written t = 0.058 (copied; the user's case is only read) and runs
# to 0.059 with the case's own controls (adjustableRunTime writes every
# 1 ms, so the GPU writes 0.059). The user's 0.059 is copied next to it
# for the comparison (tools/meltpool.py, compare_fields).
#
#   benchmarks/EB_3D_coarse/run_gpu_1ms.sh [start] [end]   (0.058 0.059)
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

start="${1:-0.058}"
end="${2:-0.059}"
user="$HOME/OpenFOAM/gustavodominoni-13/beamWeldFoam/tutorials/EB_3D_coarse"
work="$GPUFV_ROOT/build/eb_1ms"
for d in "$start" "$end" constant system; do
    [ -e "$user/$d" ] || { echo "run_gpu_1ms: $user/$d not found"; exit 1; }
done

rm -rf "$work"
mkdir -p "$work/gpu" "$work/cpu"
cp -r "$user/constant" "$user/system" "$user/$start" "$work/gpu/"
(
    cd "$work/gpu"
    foamDictionary system/controlDict -entry startFrom -set latestTime > /dev/null
    foamDictionary system/controlDict -entry stopAt -set endTime > /dev/null
    foamDictionary system/controlDict -entry endTime -set "$end" > /dev/null
)
ln -s "$work/gpu/constant" "$work/cpu/constant"
cp -r "$user/system" "$user/$end" "$work/cpu/"

echo "run_gpu_1ms: GPU from $start to $end"
t1=$(date +%s.%N)
(cd "$work/gpu" && gpuFVRun -case . -solver beamWeldFoam > log.gpuFVRun 2>&1) || {
    echo "gpuFVRun failed:"; tail -40 "$work/gpu/log.gpuFVRun"; exit 1; }
t2=$(date +%s.%N)
log="$work/gpu/log.gpuFVRun"
echo "wall $(awk -v a="$t1" -v b="$t2" 'BEGIN{printf "%.1f", b-a}') s"
grep -E '^gpuFV: .* steps' "$log" || true
echo "steps: $(grep -c '^Time = ' "$log"); last: $(grep '^Time = ' "$log" | tail -1)"
echo "epsilon-corrector iterations per step (count of steps):"
grep '^Correcting epsilon1' "$log" | awk '{print $3}' | sort -n | uniq -c
echo "GPU wrote: $(cd "$work/gpu" && ls -d [0-9]* | sort -g | tr '\n' ' ')"
