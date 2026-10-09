#!/usr/bin/env bash
# Phase 7 P1: the structured multigrid's sweep settings on EB_3D_coarse in
# the melting regime (run_gpu_melt.sh, from t = 0.059). For each setting
# "pre post scale": s/step, p_rgh iterations and the p_rgh solve time per
# step (GPUFV_STAGE_TIMING's last table). Settings change the iteration
# path, not the tolerance (1e-12): adopting one needs the gates and the
# 1 ms melt-metric check.
#
#   benchmarks/EB_3D_coarse/gmg_settings.sh [steps] ["pre post scale"]...
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
steps="${1:-40}"
shift || true
if [ $# -eq 0 ]; then
    set -- "3 3 1.5" "2 2 1.5" "1 1 1.5" "2 2 1.0" "1 1 1.0" "4 4 1.5"
fi

log="$GPUFV_ROOT/build/eb_melt_gpu/log.gpuFVRun"
printf "%-14s %9s %22s %16s\n" "pre post scale" "s/step" "p_rgh it min/mean/max" "p_rgh solve ms"
for s in "$@"; do
    read -r pre post scale <<< "$s"
    out=$(GPUFV_GMG_PRE=$pre GPUFV_GMG_POST=$post GPUFV_GMG_SCALE=$scale \
        GPUFV_STAGE_TIMING=10 bash "$GPUFV_ROOT/benchmarks/EB_3D_coarse/run_gpu_melt.sh" "$steps")
    sps=$(echo "$out" | grep -E '^gpuFV: .* steps' | sed 's/.*, \([0-9.]*\) s\/step/\1/')
    its=$(echo "$out" | grep -A1 'p_rgh solver iterations' | tail -1 | awk '{print $1"/"$3"/"$5}')
    solve=$(grep -E '^p_rgh: solve ' "$log" | tail -1 | awk '{print $3}')
    printf "%-14s %9s %22s %16s\n" "$s" "$sps" "$its" "$solve"
done
