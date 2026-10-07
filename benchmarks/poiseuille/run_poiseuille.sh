#!/usr/bin/env bash
# Phase 4 benchmark: plane Poiseuille flow against the analytic profile,
# with the GPU and OpenFOAM's foamRun on the same case.
#
#   benchmarks/poiseuille/run_poiseuille.sh [ny] [endTime]
#       (defaults: 20 cells across, 3 s)
#
# 2-D channel, length 1 m, height h = 0.1 m, uniform inflow 1 m/s, outlet at
# p = 0, no-slip walls, nu 0.01 (Re_h 10, entrance length about 0.05 m).
# 10 ny cells along the channel. Laminar, linear schemes, PISO with 2
# correctors. Compares the profile at x = 0.75 m with
# u(y) = 1.5 (1 - (2y/h - 1)^2), and the two runs with each other.
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

ny="${1:-20}"
endTime="${2:-3}"
nx=$((10*ny))
deltaT=$(awk -v n="$ny" 'BEGIN { printf "%.10g", 0.5*(0.1/n)/1.5 }')
work="$GPUFV_ROOT/build/benchmarks/poiseuille_ny${ny}"

make_case()
{
    local dst="$1"
    rm -rf "$dst"
    mkdir -p "$dst/0" "$dst/constant" "$dst/system"
    cat > "$dst/system/blockMeshDict" <<EOF
FoamFile { format ascii; class dictionary; object blockMeshDict; }
convertToMeters 1;
vertices ( (0 0 0) (1 0 0) (1 0.1 0) (0 0.1 0)
           (0 0 0.01) (1 0 0.01) (1 0.1 0.01) (0 0.1 0.01) );
blocks ( hex (0 1 2 3 4 5 6 7) ($nx $ny 1) simpleGrading (1 1 1) );
boundary
(
    inlet { type patch; faces ( (0 4 7 3) ); }
    outlet { type patch; faces ( (1 2 6 5) ); }
    walls { type wall; faces ( (0 1 5 4) (3 7 6 2) ); }
    frontAndBack { type empty; faces ( (0 3 2 1) (4 5 6 7) ); }
);
EOF
    cat > "$dst/system/controlDict" <<EOF
FoamFile { format ascii; class dictionary; object controlDict; }
solver incompressibleFluid;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime $endTime;
deltaT $deltaT;
writeControl runTime;
writeInterval $endTime;
purgeWrite 0;
writeFormat ascii;
writePrecision 17;
writeCompression off;
timeFormat general;
timePrecision 6;
runTimeModifiable false;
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
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-10; relTol 0; }
    pFinal { \$p; }
    "U.*" { solver PBiCGStab; preconditioner diagonal; tolerance 1e-10; relTol 0; }
}
PIMPLE
{
    nCorrectors 2;
    nNonOrthogonalCorrectors 0;
}
EOF
    cat > "$dst/constant/momentumTransport" <<EOF
FoamFile { format ascii; class dictionary; object momentumTransport; }
simulationType laminar;
EOF
    cat > "$dst/constant/physicalProperties" <<EOF
FoamFile { format ascii; class dictionary; object physicalProperties; }
viscosityModel constant;
nu 0.01 [m^2/s];
EOF
    cat > "$dst/0/U" <<EOF
FoamFile { format ascii; class volVectorField; object U; }
dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField
{
    inlet { type fixedValue; value uniform (1 0 0); }
    outlet { type zeroGradient; }
    walls { type noSlip; }
    frontAndBack { type empty; }
}
EOF
    cat > "$dst/0/p" <<EOF
FoamFile { format ascii; class volScalarField; object p; }
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet { type zeroGradient; }
    outlet { type fixedValue; value uniform 0; }
    walls { type zeroGradient; }
    frontAndBack { type empty; }
}
EOF
    (cd "$dst" && blockMesh > log.blockMesh 2>&1)
}

wmake libso "$GPUFV_ROOT/tests/sourceT" > /dev/null 2>&1
sourceT="$GPUFV_LIBBIN/libgpuFVSourceT.so"

echo "run_poiseuille: ${nx}x${ny} cells, deltaT $deltaT, endTime $endTime"
make_case "$work/gpu"
make_case "$work/of"
# Both follow OpenFOAM's sources: the GPU's default, and foamRun with
# tests/sourceT preloaded (docs/status.md, Phase 4)
t0=$(date +%s.%N)
(cd "$work/gpu" && gpuFVRun -case . > log.gpuFVRun 2>&1)
t1=$(date +%s.%N)
(cd "$work/of" && LD_PRELOAD="$sourceT" foamRun > log.foamRun 2>&1)
t2=$(date +%s.%N)
echo "run_poiseuille: GPU $(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}') s," \
    "OpenFOAM $(awk -v a="$t1" -v b="$t2" 'BEGIN{printf "%.1f", b-a}') s (wall)"

python3 - "$work" "$endTime" "$nx" "$ny" "$GPUFV_ROOT/tests" <<'EOF'
import sys
work, t, nx, ny, tests = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sys.path.insert(0, tests)
from compare_fields import read_lists
i = int(0.75*nx)
for label in ("gpu", "of"):
    U = read_lists(f"{work}/{label}/{t}/U")["internal"]
    err = 0.0
    umax = 0.0
    for j in range(ny):
        eta = (j + 0.5)/ny
        exact = 1.5*(1 - (2*eta - 1)**2)
        u = U[i + nx*j][0]
        err = max(err, abs(u - exact))
        umax = max(umax, u)
    print(f"  {label:3s}: profile at x = 0.75 m: max |u - u_exact| = {err:.3e} "
          f"(of 1.5), centre-line u = {umax:.6f} (exact 1.5)")
EOF
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/of/$endTime" "$work/gpu/$endTime" U p \
    --tolerance 1e-8 --label "GPU vs OpenFOAM" | grep -E 'internal|compare'
