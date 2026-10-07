#!/usr/bin/env bash
# Phase 4 acceptance: the GPU incompressibleFluid against OpenFOAM's on the
# laminar lid-driven cavity.
#
# Builds cases from OpenFOAM's cavity tutorial (laminar Stokes, linear
# convection, PISO with 2 correctors), runs OpenFOAM's foamRun and gpuFVRun
# on copies for the same steps, and compares U, p and phi at the end.
#
#   tests/run_piso.sh [steps] [nu]      (defaults: 100 steps, nu 0.001: Re 100)
#
# Linear solvers: GAMG for p (the GPU's structured multigrid) and
# diagonal-preconditioned PBiCGStab for U, at tolerance 1e-12. The pressure
# solver must converge on the true residual: OpenFOAM's PCG tests its
# recursively updated residual, which on this closed (pure Neumann) cavity
# drifts from the true one, so a PCG-solved pressure depends on rounding.
# OpenFOAM's own result moves by a few percent after one step between two
# builds of the same code (docs/status.md, Phase 4). A second GPU run with
# diagonal PCG for p shows that sensitivity (report only).
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

steps="${1:-100}"
nu="${2:-0.001}"
work="$GPUFV_ROOT/build/piso"
tutorial="$FOAM_TUTORIALS/incompressibleFluid/cavity"
deltaT=0.005
endTime=$(awk -v n="$steps" -v d="$deltaT" 'BEGIN { printf "%.10g", n*d }')

make_case()
{
    local dst="$1" psolver="$2" usolver="$3"
    rm -rf "$dst"
    mkdir -p "$dst/0"
    cp -r "$tutorial/constant" "$tutorial/system" "$dst/"
    # Laminar: U and p only (the tutorial's 0/ also has RAS fields)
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
    p { $psolver }
    pFinal { \$p; }
    "U.*" { $usolver }
}
PIMPLE
{
    nCorrectors 2;
    nNonOrthogonalCorrectors 0;
    pRefCell 0;
    pRefValue 0;
}
EOF
    foamDictionary "$dst/system/controlDict" -entry endTime -set "$endTime" > /dev/null
    foamDictionary "$dst/system/controlDict" -entry deltaT -set "$deltaT" > /dev/null
    foamDictionary "$dst/system/controlDict" -entry writeControl -set timeStep > /dev/null
    foamDictionary "$dst/system/controlDict" -entry writeInterval -set "$steps" > /dev/null
    foamDictionary "$dst/system/controlDict" -entry writePrecision -set 17 > /dev/null
    (cd "$dst" && blockMesh > log.blockMesh 2>&1)
}

p_solver="solver GAMG; smoother GaussSeidel; tolerance 1e-12; relTol 0;"
U_solver="solver PBiCGStab; preconditioner diagonal; tolerance 1e-12; relTol 0;"
pcg_p="solver PCG; preconditioner diagonal; tolerance 1e-10; relTol 0;"

echo "run_piso: cavity, nu $nu, $steps steps of $deltaT s"
make_case "$work/of" "$p_solver" "$U_solver"
make_case "$work/gpu" "$p_solver" "$U_solver"
make_case "$work/of_pcg" "$pcg_p" "$U_solver"
make_case "$work/gpu_pcg" "$pcg_p" "$U_solver"

t0=$(date +%s.%N)
(cd "$work/of" && foamRun > log.foamRun 2>&1)
t1=$(date +%s.%N)
(cd "$work/gpu" && gpuFVRun -case . > log.gpuFVRun 2>&1)
t2=$(date +%s.%N)
(cd "$work/of_pcg" && foamRun > log.foamRun 2>&1)
(cd "$work/gpu_pcg" && gpuFVRun -case . > log.gpuFVRun 2>&1) || true
echo "run_piso: OpenFOAM $(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}') s," \
    "GPU $(awk -v a="$t1" -v b="$t2" 'BEGIN{printf "%.2f", b-a}') s (wall, including start-up)"

python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/of/$endTime" \
    "$work/gpu/$endTime" U p phi --tolerance 1e-8 \
    --label "GAMG/GPU multigrid for p"
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/of_pcg/$endTime" \
    "$work/gpu_pcg/$endTime" U p phi --tolerance 1e300 \
    --label "diagonal PCG for p: rounding-sensitive, report only" || true
