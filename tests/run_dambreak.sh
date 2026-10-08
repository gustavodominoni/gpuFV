#!/usr/bin/env bash
# Phase 5: the GPU incompressibleVoF against OpenFOAM's on the laminar dam
# break (tutorials/incompressibleVoF/damBreakLaminar).
#
#   tests/run_dambreak.sh [endTime] [tight]
#       (defaults: endTime 0.05, the tutorial's first write; tight 1)
#
# With tight 1 the linear solvers converge to 1e-12 (p_rgh PCG DIC relTol 0,
# alpha symGS 1e-12), so the comparison measures the discretisation and not
# the solvers' stopping points (spec H35). foamRun runs with tests/sourceT
# preloaded (OpenFOAM's source transpose), against the GPU's default.
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

endTime="${1:-0.05}"
tight="${2:-1}"
work="$GPUFV_ROOT/build/dambreak"
tutorial="$FOAM_TUTORIALS/incompressibleVoF/damBreakLaminar"

make_case()
{
    local dst="$1"
    rm -rf "$dst"
    mkdir -p "$dst"
    cp -r "$tutorial/0" "$tutorial/constant" "$tutorial/system" "$dst/"
    (
        cd "$dst"
        blockMesh > log.blockMesh 2>&1
        cp 0/alpha.water.orig 0/alpha.water
        setFields > log.setFields 2>&1
        rm -f 0/alpha.water.orig
        foamDictionary system/controlDict -entry endTime -set "$endTime" > /dev/null
        foamDictionary system/controlDict -entry writeControl -set adjustableRunTime > /dev/null
        foamDictionary system/controlDict -entry writeInterval -set "$endTime" > /dev/null
        foamDictionary system/controlDict -entry writePrecision -set 17 > /dev/null
        if [ "$tight" = 1 ]; then
            foamDictionary system/fvSolution -entry solvers/p_rgh/tolerance -set 1e-12 > /dev/null
            foamDictionary system/fvSolution -entry solvers/p_rgh/relTol -set 0 > /dev/null
            foamDictionary system/fvSolution -entry solvers/p_rghFinal/tolerance -set 1e-12 > /dev/null
            foamDictionary system/fvSolution -entry solvers/p_rghFinal/relTol -set 0 > /dev/null
            # The alpha entry's own tolerance (1e-8, written 1e-08 once
            # foamDictionary has rewritten the file), not MULES's
            sed -i 's/^\(        tolerance  *\)1e-0\?8;/\11e-12;/' system/fvSolution
            grep -q 'tolerance  *1e-12;' system/fvSolution \
                || { echo "alpha tolerance not set"; exit 1; }
        fi
    )
}

wmake libso "$GPUFV_ROOT/tests/sourceT" > "$work.sourceT.log" 2>&1 \
    || { tail -20 "$work.sourceT.log"; exit 1; }
sourceT="$GPUFV_LIBBIN/libgpuFVSourceT.so"

echo "run_dambreak: endTime $endTime, tight $tight"
mkdir -p "$work"
make_case "$work/of"
make_case "$work/gpu"

t0=$(date +%s.%N)
(cd "$work/of" && LD_PRELOAD="$sourceT" foamRun > log.foamRun 2>&1)
t1=$(date +%s.%N)
(cd "$work/gpu" && gpuFVRun -case . > log.gpuFVRun 2>&1) || {
    echo "gpuFVRun failed:"; tail -30 "$work/gpu/log.gpuFVRun"; exit 1; }
t2=$(date +%s.%N)
echo "run_dambreak: OpenFOAM $(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}') s," \
    "GPU $(awk -v a="$t1" -v b="$t2" 'BEGIN{printf "%.2f", b-a}') s"
echo "steps: OpenFOAM $(grep -c '^Time = ' "$work/of/log.foamRun")," \
    "GPU $(grep -c '^Time = ' "$work/gpu/log.gpuFVRun")"

last=$(ls -d "$work/of"/[0-9]* | grep -v '/0$' | sort -g | tail -1)
t=$(basename "$last")
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/of/$t" "$work/gpu/$t" \
    alpha.water U p_rgh p phi --tolerance 1e-6 --field-scale \
    --label "damBreak: foamRun + sourceT vs GPU at t = $t"
