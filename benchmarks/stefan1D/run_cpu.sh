#!/usr/bin/env bash
# 1-D Stefan (melting) validation: the unmodified CPU beamWeldFoam (foamRun,
# serial, niced) on a copy of cases/stefan1D, then the comparison with the
# analytic Neumann solutions (tools/stefan.py). The case itself is only read.
#
#   benchmarks/stefan1D/run_cpu.sh [copy]   (default build/stefan1D_cpu)
#
# GPU counterpart (later): copy the case the same way and run
#   gpuFVRun -case . -solver beamWeldFoam
# then: python3 tools/stefan.py compare build/stefan1D_cpu <gpu copy>
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

src="$GPUFV_ROOT/cases/stefan1D"
dst="$(realpath -m "${1:-$GPUFV_ROOT/build/stefan1D_cpu}")"
case "$dst" in
    "$GPUFV_ROOT"/*) ;;
    *) echo "the copy must be inside $GPUFV_ROOT"; exit 1 ;;
esac

rm -rf "$dst"
mkdir -p "$dst"
cp -r "$src/0" "$src/constant" "$src/system" "$dst/"
cd "$dst"
[ -f constant/polyMesh/owner ] || blockMesh > log.blockMesh 2>&1

echo "stefan1D: foamRun -solver beamWeldFoam (serial, nice 19) in $dst"
s=$(date +%s.%N)
nice -n 19 foamRun -solver beamWeldFoam > log.foamRun 2>&1 || {
    echo "foamRun failed:"; tail -40 log.foamRun; exit 1; }
e=$(date +%s.%N)
echo "stefan1D: wall time $(awk -v a="$s" -v b="$e" 'BEGIN{printf "%.1f", b-a}') s," \
    "steps $(grep -c '^Time = ' log.foamRun)"

python3 "$GPUFV_ROOT/tools/stefan.py" analyse "$dst"
python3 "$GPUFV_ROOT/tools/stefan.py" iterations "$dst/log.foamRun"
