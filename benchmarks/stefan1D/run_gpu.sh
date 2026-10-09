#!/usr/bin/env bash
# 1-D Stefan (melting) validation on the GPU: gpuFVRun on a copy of
# cases/stefan1D, the comparison with the analytic Neumann solutions, and,
# when the CPU run exists (run_cpu.sh), the GPU-CPU field comparison.
#
#   benchmarks/stefan1D/run_gpu.sh [copy] [cpu copy]
#       (defaults build/stefan1D_gpu, build/stefan1D_cpu)
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

src="$GPUFV_ROOT/cases/stefan1D"
dst="$(realpath -m "${1:-$GPUFV_ROOT/build/stefan1D_gpu}")"
cpu="$(realpath -m "${2:-$GPUFV_ROOT/build/stefan1D_cpu}")"
case "$dst" in
    "$GPUFV_ROOT"/*) ;;
    *) echo "the copy must be inside $GPUFV_ROOT"; exit 1 ;;
esac

rm -rf "$dst"
mkdir -p "$dst"
cp -r "$src/0" "$src/constant" "$src/system" "$dst/"
cd "$dst"
[ -f constant/polyMesh/owner ] || blockMesh > log.blockMesh 2>&1

echo "stefan1D: gpuFVRun -solver beamWeldFoam in $dst"
s=$(date +%s.%N)
gpuFVRun -case . -solver beamWeldFoam > log.gpuFVRun 2>&1 || {
    echo "gpuFVRun failed:"; tail -40 log.gpuFVRun; exit 1; }
e=$(date +%s.%N)
echo "stefan1D: wall time $(awk -v a="$s" -v b="$e" 'BEGIN{printf "%.1f", b-a}') s," \
    "steps $(grep -c '^Time = ' log.gpuFVRun)"

python3 "$GPUFV_ROOT/tools/stefan.py" analyse "$dst"
python3 "$GPUFV_ROOT/tools/stefan.py" iterations "$dst/log.gpuFVRun"
if [ -d "$cpu" ]; then
    python3 "$GPUFV_ROOT/tools/stefan.py" compare "$cpu" "$dst"
fi
