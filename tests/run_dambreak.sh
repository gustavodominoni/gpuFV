#!/usr/bin/env bash
# Phase 5: the GPU incompressibleVoF against OpenFOAM's on the laminar dam
# break (tutorials/incompressibleVoF/damBreakLaminar).
#
#   tests/run_dambreak.sh [endTime] [tight] [everyStep]
#       (defaults: endTime 0.05, the tutorial's first write; tight 1;
#        everyStep 0: write at endTime only, 1: write every step)
#
# Environment: DAMBREAK_SUBCYCLES=n sets the alpha nSubCycles (the tutorial
# has 1); GPUFV_EXTRA_LIB=dir puts a side-built library directory first on
# gpuFVRun's library path; GPUFV_FP32_KERNELS is 0 (the FP64 path) unless
# set, as in run_beam_step.sh.
#
# With tight 1 the linear solvers converge to 1e-12 (p_rgh PCG DIC relTol 0,
# alpha symGS 1e-12), so the comparison measures the discretisation and not
# the solvers' stopping points (spec H35); tight 2 tightens p_rgh only,
# tight 3 alpha only, tight 0 keeps the tutorial's settings. foamRun runs
# with tests/sourceT preloaded (OpenFOAM's source transpose), against the
# GPU's default.
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"
export GPUFV_FP32_KERNELS="${GPUFV_FP32_KERNELS:-0}"

endTime="${1:-0.05}"
tight="${2:-1}"
everyStep="${3:-0}"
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
        if [ "$everyStep" = 1 ]; then
            foamDictionary system/controlDict -entry writeControl -set timeStep > /dev/null
            foamDictionary system/controlDict -entry writeInterval -set 1 > /dev/null
        else
            foamDictionary system/controlDict -entry writeControl -set adjustableRunTime > /dev/null
            foamDictionary system/controlDict -entry writeInterval -set "$endTime" > /dev/null
        fi
        foamDictionary system/controlDict -entry writePrecision -set 17 > /dev/null
        if [ -n "${DAMBREAK_SUBCYCLES:-}" ]; then
            sed -i "s/^\(        nSubCycles  *\)1;/\1$DAMBREAK_SUBCYCLES;/" system/fvSolution
            grep -q "nSubCycles  *$DAMBREAK_SUBCYCLES;" system/fvSolution \
                || { echo "nSubCycles not set"; exit 1; }
        fi
        if [ "$tight" = 1 ] || [ "$tight" = 2 ]; then
            foamDictionary system/fvSolution -entry solvers/p_rgh/tolerance -set 1e-12 > /dev/null
            foamDictionary system/fvSolution -entry solvers/p_rgh/relTol -set 0 > /dev/null
            foamDictionary system/fvSolution -entry solvers/p_rghFinal/tolerance -set 1e-12 > /dev/null
            foamDictionary system/fvSolution -entry solvers/p_rghFinal/relTol -set 0 > /dev/null
        fi
        if [ "$tight" = 1 ] || [ "$tight" = 3 ]; then
            # The alpha entry's own tolerance (1e-8, or 1e-08 once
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
(
    cd "$work/gpu"
    if [ -n "${GPUFV_EXTRA_LIB:-}" ]; then
        export LD_LIBRARY_PATH="$GPUFV_EXTRA_LIB:$LD_LIBRARY_PATH"
    fi
    gpuFVRun -case . > log.gpuFVRun 2>&1
) || {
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
