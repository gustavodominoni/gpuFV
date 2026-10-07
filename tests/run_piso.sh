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
# Two comparisons, each with a 1e-8 relative gate:
#   package  foamRun as installed, against the GPU with
#            GPU { emulatePackageTranspose yes; } (fvSolution). The package's
#            compiled dev2(T(grad(U))) in the momentum transport models gets
#            one tensor component wrong in every other cell (docs/status.md,
#            Phase 4); the GPU reproduces it on request.
#   source   foamRun with tests/sourceT preloaded, which restores the
#            transpose OpenFOAM's sources specify, against the GPU's default.
#
# Linear solvers: GAMG for p (the GPU's structured multigrid) and
# diagonal-preconditioned PBiCGStab for U, at tolerance 1e-12.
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
    local dst="$1" gpu="$2"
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
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-12; relTol 0; }
    pFinal { \$p; }
    "U.*" { solver PBiCGStab; preconditioner diagonal; tolerance 1e-12; relTol 0; }
}
PIMPLE
{
    nCorrectors 2;
    nNonOrthogonalCorrectors 0;
    pRefCell 0;
    pRefValue 0;
}
GPU { $gpu }
EOF
    foamDictionary "$dst/system/controlDict" -entry endTime -set "$endTime" > /dev/null
    foamDictionary "$dst/system/controlDict" -entry deltaT -set "$deltaT" > /dev/null
    foamDictionary "$dst/system/controlDict" -entry writeControl -set timeStep > /dev/null
    foamDictionary "$dst/system/controlDict" -entry writeInterval -set "$steps" > /dev/null
    foamDictionary "$dst/system/controlDict" -entry writePrecision -set 17 > /dev/null
    (cd "$dst" && blockMesh > log.blockMesh 2>&1)
}

wmake libso "$GPUFV_ROOT/tests/sourceT" > "$work.sourceT.log" 2>&1 \
    || { tail -20 "$work.sourceT.log"; exit 1; }
sourceT="$GPUFV_LIBBIN/libgpuFVSourceT.so"

echo "run_piso: cavity, nu $nu, $steps steps of $deltaT s"
mkdir -p "$work"
make_case "$work/of" ""
make_case "$work/gpu_compat" "emulatePackageTranspose yes;"
make_case "$work/of_source" ""
make_case "$work/gpu" ""

t0=$(date +%s.%N)
(cd "$work/of" && foamRun > log.foamRun 2>&1)
t1=$(date +%s.%N)
(cd "$work/gpu_compat" && gpuFVRun -case . > log.gpuFVRun 2>&1)
t2=$(date +%s.%N)
(cd "$work/of_source" && LD_PRELOAD="$sourceT" foamRun > log.foamRun 2>&1)
(cd "$work/gpu" && gpuFVRun -case . > log.gpuFVRun 2>&1)
echo "run_piso: OpenFOAM $(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}') s," \
    "GPU $(awk -v a="$t1" -v b="$t2" 'BEGIN{printf "%.2f", b-a}') s (wall, including start-up)"

status=0
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/of/$endTime" \
    "$work/gpu_compat/$endTime" U p phi --tolerance 1e-8 \
    --label "package: foamRun vs GPU emulating its transpose" || status=1
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/of_source/$endTime" \
    "$work/gpu/$endTime" U p phi --tolerance 1e-8 \
    --label "source: foamRun + sourceT vs GPU default" || status=1
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/of/$endTime" \
    "$work/of_source/$endTime" U p phi --tolerance 1e300 \
    --label "package vs source transpose in OpenFOAM (report only)" || true
exit $status
