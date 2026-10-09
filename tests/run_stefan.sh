#!/usr/bin/env bash
# Phase 6 validation (c): the 1-D Stefan problem (cases/stefan1D) with
# foamRun and gpuFVRun, gated by tools/stefan.py: both melt fronts within
# 0.5 % of the exact solution of the mushy enthalpy model, and the GPU
# fields within 1e-5 K (T) and 1e-7 (epsilon1) of foamRun's.
# About 10 s on the CPU and 2 min on the GPU (200 cells, 4000 steps).
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cpu="$GPUFV_ROOT/build/stefan1D_cpu"
gpu="$GPUFV_ROOT/build/stefan1D_gpu"

bash "$GPUFV_ROOT/benchmarks/stefan1D/run_cpu.sh" "$cpu" > "$GPUFV_ROOT/build/stefan1D_cpu.out"
bash "$GPUFV_ROOT/benchmarks/stefan1D/run_gpu.sh" "$gpu" "$cpu" > "$GPUFV_ROOT/build/stefan1D_gpu.out"
grep -E 'wall time|epsilon1 correctors' "$GPUFV_ROOT/build/stefan1D_cpu.out" \
    "$GPUFV_ROOT/build/stefan1D_gpu.out"
python3 "$GPUFV_ROOT/tools/stefan.py" gate "$cpu" "$gpu"
