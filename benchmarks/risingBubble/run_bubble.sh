#!/usr/bin/env bash
# Phase 5 benchmark: the 2-D rising bubble of Hysing et al. (2009), test
# case 1: a [0, 1] x [0, 2] box, a bubble of radius 0.25 at (0.5, 0.5);
# liquid rho 1000, mu 10; gas rho 100, mu 1; sigma 24.5; g = 0.98; no-slip
# top and bottom, slip sides. A closed domain: p_rgh needs a reference.
# foamRun (with tests/sourceT) and gpuFVRun run the same case; the script
# reports the bubble's centroid and rise velocity and the field differences.
# Hysing's reference (case 1, t = 3): centroid y 1.0813, the largest rise
# velocity 0.2417 at t = 0.921.
#
#   benchmarks/risingBubble/run_bubble.sh [endTime] [cellsX]
#       (defaults: endTime 0.5, 40 cells across: h = 1/40)
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

endTime="${1:-0.5}"
nx="${2:-40}"
ny=$((2*nx))
work="$GPUFV_ROOT/build/bubble"
tutorial="$FOAM_TUTORIALS/incompressibleVoF/damBreakLaminar"

make_case()
{
    local dst="$1"
    rm -rf "$dst"
    mkdir -p "$dst/0"
    cp -r "$tutorial/constant" "$tutorial/system" "$dst/"
    (
        cd "$dst"
        cat > system/blockMeshDict <<EOF
FoamFile { format ascii; class dictionary; object blockMeshDict; }
convertToMeters 1;
vertices
(
    (0 0 0) (1 0 0) (1 2 0) (0 2 0)
    (0 0 0.01) (1 0 0.01) (1 2 0.01) (0 2 0.01)
);
blocks ( hex (0 1 2 3 4 5 6 7) ($nx $ny 1) simpleGrading (1 1 1) );
boundary
(
    topBottom { type wall; faces ( (0 1 5 4) (3 7 6 2) ); }
    sides { type wall; faces ( (0 4 7 3) (1 2 6 5) ); }
    frontAndBack { type empty; faces ( (0 3 2 1) (4 5 6 7) ); }
);
EOF
        cat > 0/U <<EOF
FoamFile { format ascii; class volVectorField; object U; }
dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField
{
    topBottom { type noSlip; }
    sides { type slip; }
    frontAndBack { type empty; }
}
EOF
        cat > 0/p_rgh <<EOF
FoamFile { format ascii; class volScalarField; object p_rgh; }
dimensions [1 -1 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    topBottom { type fixedFluxPressure; value uniform 0; }
    sides { type fixedFluxPressure; value uniform 0; }
    frontAndBack { type empty; }
}
EOF
        cat > 0/alpha.water <<EOF
FoamFile { format ascii; class volScalarField; object alpha.water; }
dimensions [];
internalField uniform 1;
boundaryField
{
    topBottom { type zeroGradient; }
    sides { type zeroGradient; }
    frontAndBack { type empty; }
}
EOF
        cat > system/setFieldsDict <<EOF
FoamFile { format ascii; class dictionary; object setFieldsDict; }
defaultValues { alpha.water 1; }
zones
{
    bubble
    {
        type cylinder;
        point1 (0.5 0.5 -1);
        point2 (0.5 0.5 1);
        radius 0.25;
        values { alpha.water 0; }
    }
}
EOF
        sed -i 's/^value .*/value           (0 -0.98 0);/' constant/g
        sed -i 's/^sigma .*/sigma           24.5;/' constant/phaseProperties
        foamDictionary constant/physicalProperties.water -entry rho -set 1000 > /dev/null
        foamDictionary constant/physicalProperties.water -entry nu -set 0.01 > /dev/null
        foamDictionary constant/physicalProperties.air -entry rho -set 100 > /dev/null
        foamDictionary constant/physicalProperties.air -entry nu -set 0.01 > /dev/null
        blockMesh > log.blockMesh 2>&1
        setFields > log.setFields 2>&1
        foamDictionary system/controlDict -entry endTime -set "$endTime" > /dev/null
        foamDictionary system/controlDict -entry writeInterval -set "$endTime" > /dev/null
        foamDictionary system/controlDict -entry writePrecision -set 17 > /dev/null
        foamDictionary system/controlDict -entry maxCo -set 0.2 > /dev/null
        foamDictionary system/controlDict -entry maxAlphaCo -set 0.2 > /dev/null
        foamDictionary system/controlDict -entry maxDeltaT -set 2e-3 > /dev/null
        foamDictionary system/controlDict -entry deltaT -set 1e-4 > /dev/null
        foamDictionary system/controlDict -entry DebugSwitches -remove > /dev/null
        foamDictionary system/fvSolution -entry solvers/p_rgh/tolerance -set 1e-12 > /dev/null
        foamDictionary system/fvSolution -entry solvers/p_rgh/relTol -set 0 > /dev/null
        foamDictionary system/fvSolution -entry solvers/p_rghFinal/tolerance -set 1e-12 > /dev/null
        foamDictionary system/fvSolution -entry solvers/p_rghFinal/relTol -set 0 > /dev/null
        foamDictionary system/fvSolution -entry PIMPLE/pRefCell -set 0 > /dev/null
        foamDictionary system/fvSolution -entry PIMPLE/pRefValue -set 0 > /dev/null
        sed -i 's/^\(        tolerance  *\)1e-0\?8;/\11e-12;/' system/fvSolution
    )
}

wmake libso "$GPUFV_ROOT/tests/sourceT" > "$work.sourceT.log" 2>&1 \
    || { tail -20 "$work.sourceT.log"; exit 1; }
sourceT="$GPUFV_LIBBIN/libgpuFVSourceT.so"

echo "run_bubble: endTime $endTime, $nx x $ny cells"
mkdir -p "$work"
make_case "$work/of"
make_case "$work/gpu"

t0=$(date +%s.%N)
(cd "$work/of" && LD_PRELOAD="$sourceT" foamRun > log.foamRun 2>&1) \
    || { echo "foamRun failed:"; tail -20 "$work/of/log.foamRun"; exit 1; }
t1=$(date +%s.%N)
(
    cd "$work/gpu"
    if [ -n "${GPUFV_EXTRA_LIB:-}" ]; then
        export LD_LIBRARY_PATH="$GPUFV_EXTRA_LIB:$LD_LIBRARY_PATH"
    fi
    gpuFVRun -case . > log.gpuFVRun 2>&1
) || { echo "gpuFVRun failed:"; tail -30 "$work/gpu/log.gpuFVRun"; exit 1; }
t2=$(date +%s.%N)
echo "run_bubble: OpenFOAM $(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}') s," \
    "GPU $(awk -v a="$t1" -v b="$t2" 'BEGIN{printf "%.2f", b-a}') s;" \
    "steps OpenFOAM $(grep -c '^Time = ' "$work/of/log.foamRun")," \
    "GPU $(grep -c '^Time = ' "$work/gpu/log.gpuFVRun")"

t=$(ls -d "$work/of"/[0-9]* | grep -v '/0$' | sort -g | tail -1 | xargs basename)
for c in of gpu; do
    (cd "$work/$c" && postProcess -func writeCellCentres -time 0 > log.C 2>&1 \
        && postProcess -func writeCellVolumes -time 0 > log.V 2>&1)
done
python3 "$GPUFV_ROOT/benchmarks/risingBubble/bubble.py" "$work/of" "$work/gpu" "$t"
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/of/$t" "$work/gpu/$t" \
    alpha.water U p_rgh p phi --tolerance 1e-6 --field-scale \
    --label "rising bubble: foamRun + sourceT vs GPU at t = $t" || true
