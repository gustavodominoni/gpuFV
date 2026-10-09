#!/usr/bin/env bash
# Phase 7 experiment: the structured multigrid's V-cycle in FP32 inside the
# FP64 flexible CG (GPUFV_GMG_FP32=1) against FP64, on EB_3D_coarse in the
# melting regime (run_gpu_melt.sh from t = 0.059). For each: s/step, p_rgh
# iterations, the p_rgh solve time per step (GPUFV_STAGE_TIMING's last
# table), the largest p_rgh final residual (every solve must reach the
# tolerance, 1e-12), and the Temperature and epsilon iteration counts.
#
#   benchmarks/EB_3D_coarse/gmg_fp32.sh [steps]   (default 40)
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
steps="${1:-40}"
work="$GPUFV_ROOT/build/eb_melt_gpu"

printf "%-6s %8s %22s %15s %18s %14s %12s\n" "FP32" "s/step" "p_rgh it min/mean/max" "p_rgh solve ms" "max final resid" "T iterations" "eps hist"
for fp32 in 0 1; do
    out=$(GPUFV_GMG_FP32=$fp32 GPUFV_STAGE_TIMING=10 \
        bash "$GPUFV_ROOT/benchmarks/EB_3D_coarse/run_gpu_melt.sh" "$steps")
    log="$work/log.gpuFVRun"
    sps=$(echo "$out" | grep -E '^gpuFV: .* steps' | sed 's/.*, \([0-9.]*\) s\/step/\1/')
    its=$(echo "$out" | grep -A1 'p_rgh solver iterations' | tail -1 | awk '{print $1"/"$3"/"$5}')
    solve=$(grep -E '^p_rgh: solve ' "$log" | tail -1 | awk '{print $3}')
    resid=$(grep 'Solving for p_rgh' "$log" | sed 's/.*Final residual = \([^,]*\),.*/\1/' | sort -g | tail -1)
    tits=$(echo "$out" | grep -A1 'Temperature solver iterations' | tail -1 | awk '{print $1}')
    eps=$(grep '^Correcting epsilon1' "$log" | awk '{print $3}' | sort -n | uniq -c | awk '{printf "%s:%s ", $2, $1}')
    printf "%-6s %8s %22s %15s %18s %14s %12s\n" "$fp32" "$sps" "$its" "$solve" "$resid" "$tits" "$eps"
    rm -rf "$GPUFV_ROOT/build/gmg_fp32_$fp32"
    cp -r "$work" "$GPUFV_ROOT/build/gmg_fp32_$fp32"
done
echo "runs kept in build/gmg_fp32_0 and build/gmg_fp32_1"
