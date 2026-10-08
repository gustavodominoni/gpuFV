#!/usr/bin/env bash
# Phase 5 benchmark: a static 2-D droplet (a water cylinder of radius R in
# air, no gravity). The Laplace pressure jump is sigma/R = 0.07/0.01 = 7 Pa;
# the velocities are spurious currents. foamRun (with tests/sourceT) and
# gpuFVRun run the same case; the script reports the jump, the largest
# velocity and the field differences.
#
#   benchmarks/droplet/run_droplet.sh [endTime] [cells]
#       (defaults: endTime 0.05, 80 x 80 cells on a 0.04 m square)
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

endTime="${1:-0.05}"
n="${2:-80}"
work="$GPUFV_ROOT/build/droplet"
tutorial="$FOAM_TUTORIALS/incompressibleVoF/damBreakLaminar"

make_case()
{
    local dst="$1"
    rm -rf "$dst"
    mkdir -p "$dst"
    cp -r "$tutorial/0" "$tutorial/constant" "$tutorial/system" "$dst/"
    (
        cd "$dst"
        cat > system/blockMeshDict <<EOF
FoamFile { format ascii; class dictionary; object blockMeshDict; }
convertToMeters 1;
vertices
(
    (0 0 0) (0.04 0 0) (0.04 0.04 0) (0 0.04 0)
    (0 0 0.001) (0.04 0 0.001) (0.04 0.04 0.001) (0 0.04 0.001)
);
blocks ( hex (0 1 2 3 4 5 6 7) ($n $n 1) simpleGrading (1 1 1) );
boundary
(
    walls { type wall; faces ( (0 4 7 3) (1 2 6 5) (0 1 5 4) ); }
    atmosphere { type patch; faces ( (3 7 6 2) ); }
    frontAndBack { type empty; faces ( (0 3 2 1) (4 5 6 7) ); }
);
EOF
        cat > system/setFieldsDict <<EOF
FoamFile { format ascii; class dictionary; object setFieldsDict; }
defaultValues { alpha.water 0; }
zones
{
    droplet
    {
        type cylinder;
        point1 (0.02 0.02 -1);
        point2 (0.02 0.02 1);
        radius 0.01;
        values { alpha.water 1; }
    }
}
EOF
        sed -i 's/^value .*/value           (0 0 0);/' constant/g
        blockMesh > log.blockMesh 2>&1
        cp 0/alpha.water.orig 0/alpha.water
        setFields > log.setFields 2>&1
        rm -f 0/alpha.water.orig
        foamDictionary system/controlDict -entry endTime -set "$endTime" > /dev/null
        foamDictionary system/controlDict -entry writeInterval -set "$endTime" > /dev/null
        foamDictionary system/controlDict -entry writePrecision -set 17 > /dev/null
        foamDictionary system/controlDict -entry maxCo -set 0.2 > /dev/null
        foamDictionary system/controlDict -entry maxAlphaCo -set 0.2 > /dev/null
        foamDictionary system/controlDict -entry maxDeltaT -set 1e-4 > /dev/null
        foamDictionary system/controlDict -entry deltaT -set 1e-5 > /dev/null
        foamDictionary system/controlDict -entry DebugSwitches -remove > /dev/null
        foamDictionary system/fvSolution -entry solvers/p_rgh/tolerance -set 1e-12 > /dev/null
        foamDictionary system/fvSolution -entry solvers/p_rgh/relTol -set 0 > /dev/null
        foamDictionary system/fvSolution -entry solvers/p_rghFinal/tolerance -set 1e-12 > /dev/null
        foamDictionary system/fvSolution -entry solvers/p_rghFinal/relTol -set 0 > /dev/null
        sed -i 's/^\(        tolerance  *\)1e-0\?8;/\11e-12;/' system/fvSolution
    )
}

wmake libso "$GPUFV_ROOT/tests/sourceT" > "$work.sourceT.log" 2>&1 \
    || { tail -20 "$work.sourceT.log"; exit 1; }
sourceT="$GPUFV_LIBBIN/libgpuFVSourceT.so"

echo "run_droplet: endTime $endTime, $n x $n cells"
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
) || { echo "gpuFVRun failed:"; tail -30 "$work/gpu/log.gpuFVRun"; exit 1; }
t2=$(date +%s.%N)
echo "run_droplet: OpenFOAM $(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}') s," \
    "GPU $(awk -v a="$t1" -v b="$t2" 'BEGIN{printf "%.2f", b-a}') s;" \
    "steps OpenFOAM $(grep -c '^Time = ' "$work/of/log.foamRun")," \
    "GPU $(grep -c '^Time = ' "$work/gpu/log.gpuFVRun")"

t=$(ls -d "$work/of"/[0-9]* | grep -v '/0$' | sort -g | tail -1 | xargs basename)
python3 "$GPUFV_ROOT/benchmarks/droplet/laplace.py" "$work/of/$t" "$work/gpu/$t" 7.0
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/of/$t" "$work/gpu/$t" \
    alpha.water U p_rgh phi --tolerance 1e-6 --field-scale \
    --label "droplet: foamRun + sourceT vs GPU at t = $t" || true
