#!/usr/bin/env bash
# Phase 4 benchmark: lid-driven cavity at Re 100 or 1000 against Ghia, Ghia
# & Shin (1982), with the GPU and OpenFOAM's foamRun on the same case.
#
#   [PACKAGE=0] benchmarks/cavity/run_ghia.sh <Re> [N] [endTime]
#       (defaults: N 128, endTime 3 s for Re 100 and 12 s for Re 1000;
#        PACKAGE=0 skips the run of foamRun as installed)
#
# OpenFOAM's cavity tutorial (L = 0.1 m, lid speed 1 m/s), N x N cells,
# nu = 0.1/Re, Delta t for a lid Courant number of 0.5, laminar, linear
# schemes, PISO with 2 correctors. The GPU uses its default (OpenFOAM's
# sources, see docs/status.md Phase 4). Reports both runs' centreline
# velocities against Ghia, their difference, the change over the last
# 10% of the run (steadiness) and the wall times.
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

re="${1:?Re (100 or 1000)}"
n="${2:-128}"
if [ "$re" = 100 ]; then endTime="${3:-3}"; else endTime="${3:-12}"; fi
nu=$(awk -v r="$re" 'BEGIN { printf "%.10g", 0.1/r }')
deltaT=$(awk -v n="$n" 'BEGIN { printf "%.10g", 0.5*0.1/n }')
writeInterval=$(awk -v t="$endTime" 'BEGIN { printf "%.10g", t/10 }')
work="$GPUFV_ROOT/build/benchmarks/ghia_Re${re}_N${n}"
tutorial="$FOAM_TUTORIALS/incompressibleFluid/cavity"

make_case()
{
    local dst="$1"
    rm -rf "$dst"
    mkdir -p "$dst/0"
    cp -r "$tutorial/constant" "$tutorial/system" "$dst/"
    cp "$tutorial/0/U" "$tutorial/0/p" "$dst/0/"
    cat > "$dst/constant/momentumTransport" <<EOF
FoamFile { format ascii; class dictionary; object momentumTransport; }
simulationType laminar;
EOF
    cat > "$dst/constant/physicalProperties" <<EOF
FoamFile { format ascii; class dictionary; object physicalProperties; }
viscosityModel constant;
nu $nu [m^2/s];
EOF
    cat > "$dst/system/fvSchemes" <<EOF
FoamFile { format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
EOF
    cat > "$dst/system/fvSolution" <<EOF
FoamFile { format ascii; class dictionary; object fvSolution; }
solvers
{
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-8; relTol 0.01; }
    pFinal { \$p; relTol 0; }
    "U.*" { solver PBiCGStab; preconditioner diagonal; tolerance 1e-8; relTol 0; }
}
PIMPLE
{
    nCorrectors 2;
    nNonOrthogonalCorrectors 0;
    pRefCell 0;
    pRefValue 0;
}
EOF
    sed -i "s/(20 20 1)/($n $n 1)/" "$dst/system/blockMeshDict"
    foamDictionary "$dst/system/controlDict" -entry endTime -set "$endTime" > /dev/null
    foamDictionary "$dst/system/controlDict" -entry deltaT -set "$deltaT" > /dev/null
    foamDictionary "$dst/system/controlDict" -entry writeControl -set runTime > /dev/null
    foamDictionary "$dst/system/controlDict" -entry writeInterval -set "$writeInterval" > /dev/null
    foamDictionary "$dst/system/controlDict" -entry writePrecision -set 17 > /dev/null
    (cd "$dst" && blockMesh > log.blockMesh 2>&1)
}

wmake libso "$GPUFV_ROOT/tests/sourceT" > /dev/null 2>&1
sourceT="$GPUFV_LIBBIN/libgpuFVSourceT.so"

echo "run_ghia: Re $re, ${n}x${n}, nu $nu, deltaT $deltaT, endTime $endTime"
make_case "$work/gpu"
make_case "$work/of"
make_case "$work/of_package"

# GPU default and OpenFOAM with tests/sourceT both follow OpenFOAM's
# sources; of_package is foamRun as installed (docs/status.md, Phase 4)
t0=$(date +%s.%N)
(cd "$work/gpu" && gpuFVRun -case . > log.gpuFVRun 2>&1)
t1=$(date +%s.%N)
(cd "$work/of" && LD_PRELOAD="$sourceT" foamRun > log.foamRun 2>&1)
t2=$(date +%s.%N)
[ "${PACKAGE:-1}" = 1 ] && (cd "$work/of_package" && foamRun > log.foamRun 2>&1)
steps=$(grep -c '^Time =' "$work/of/log.foamRun")
echo "run_ghia: $steps steps; GPU $(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}') s," \
    "OpenFOAM (serial) $(awk -v a="$t1" -v b="$t2" 'BEGIN{printf "%.1f", b-a}') s (wall)"

last=$(foamListTimes -case "$work/gpu" -latestTime | tail -1)
prev=$(foamListTimes -case "$work/gpu" | tail -2 | head -1)
python3 "$GPUFV_ROOT/benchmarks/cavity/ghia.py" "$work/gpu/$last" "$n" "$re" --label GPU
python3 "$GPUFV_ROOT/benchmarks/cavity/ghia.py" "$work/of/$last" "$n" "$re" \
    --label "OpenFOAM, sources" | tail -1
[ "${PACKAGE:-1}" = 1 ] && python3 "$GPUFV_ROOT/benchmarks/cavity/ghia.py" \
    "$work/of_package/$last" "$n" "$re" --label "OpenFOAM, package as installed" | tail -1
# Report only: with solver tolerances of 1e-8 (relTol 0.01) over thousands
# of steps the two runs agree to about the solver tolerance; the 1e-8 gate
# with tight tolerances is tests/run_piso.sh
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/of/$last" "$work/gpu/$last" U p \
    --tolerance 1e300 --label "GPU vs OpenFOAM (sources) at $last, report only" \
    | grep -E 'internal'
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/gpu/$last" "$work/gpu/$prev" U \
    --tolerance 1e300 --label "GPU steadiness: $prev vs $last" | grep -E 'internal'
