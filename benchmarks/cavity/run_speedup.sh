#!/usr/bin/env bash
# Phase 4 benchmark: time per step of a 3-D lid-driven cavity (N^3 cells,
# default 100^3 = 1M) on the GPU and with OpenFOAM's foamRun, serial and on
# MPI ranks, with the same solver settings.
#
#   [GPU_ONLY=1] [GPU_SWEEPS=k] benchmarks/cavity/run_speedup.sh [N] [steps] [ranks]
#       (defaults: N 100, 30 steps, 6 ranks; 0 ranks skips the MPI run,
#        GPU_ONLY=1 all OpenFOAM runs, GPU_SWEEPS sets gpuSweeps for p)
#
# Re 100 (L = 0.1 m, lid 1 m/s, nu 1e-3), Delta t for a lid Courant number
# of 0.5, laminar, linear schemes, PISO with 2 correctors. p: GAMG (the GPU's
# structured multigrid), 1e-6 with relTol 0.05, pFinal relTol 0. U:
# smoothSolver symGaussSeidel, 1e-5 (the cavity tutorial's settings, with
# GAMG instead of PCG for p). The time per step is the mean wall time per
# step after the first 10, from the log lines' arrival times
# (benchmarks/stamp.py).
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

n="${1:-100}"
steps="${2:-30}"
ranks="${3:-6}"
deltaT=$(awk -v n="$n" 'BEGIN { printf "%.10g", 0.5*0.1/n }')
endTime=$(awk -v s="$steps" -v d="$deltaT" 'BEGIN { printf "%.10g", s*d }')
work="$GPUFV_ROOT/build/benchmarks/speedup_N${n}"
# GPU_SWEEPS=k: the GPU-only gpuSweeps control of the p solver (OpenFOAM
# ignores it)
gpuSweeps="${GPU_SWEEPS:+gpuSweeps $GPU_SWEEPS;}"

make_case()
{
    local dst="$1"
    rm -rf "$dst"
    mkdir -p "$dst/0" "$dst/constant" "$dst/system"
    cat > "$dst/system/blockMeshDict" <<EOF
FoamFile { format ascii; class dictionary; object blockMeshDict; }
convertToMeters 0.1;
vertices ( (0 0 0) (1 0 0) (1 1 0) (0 1 0) (0 0 1) (1 0 1) (1 1 1) (0 1 1) );
blocks ( hex (0 1 2 3 4 5 6 7) ($n $n $n) simpleGrading (1 1 1) );
boundary
(
    movingWall { type wall; faces ( (3 7 6 2) ); }
    fixedWalls
    {
        type wall;
        faces ( (0 4 7 3) (2 6 5 1) (1 5 4 0) (0 3 2 1) (4 5 6 7) );
    }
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
writeControl timeStep;
writeInterval $steps;
purgeWrite 0;
writeFormat binary;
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
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-6; relTol 0.05; $gpuSweeps }
    pFinal { \$p; relTol 0; }
    "U.*" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-5; relTol 0; }
}
PIMPLE
{
    nCorrectors 2;
    nNonOrthogonalCorrectors 0;
    pRefCell 0;
    pRefValue 0;
}
EOF
    cat > "$dst/system/decomposeParDict" <<EOF
FoamFile { format ascii; class dictionary; object decomposeParDict; }
numberOfSubdomains $ranks;
method scotch;
EOF
    cat > "$dst/constant/momentumTransport" <<EOF
FoamFile { format ascii; class dictionary; object momentumTransport; }
simulationType laminar;
EOF
    cat > "$dst/constant/physicalProperties" <<EOF
FoamFile { format ascii; class dictionary; object physicalProperties; }
viscosityModel constant;
nu 0.001 [m^2/s];
EOF
    cat > "$dst/0/U" <<EOF
FoamFile { format ascii; class volVectorField; object U; }
dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField
{
    movingWall { type fixedValue; value uniform (1 0 0); }
    fixedWalls { type noSlip; }
}
EOF
    cat > "$dst/0/p" <<EOF
FoamFile { format ascii; class volScalarField; object p; }
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    movingWall { type zeroGradient; }
    fixedWalls { type zeroGradient; }
}
EOF
    (cd "$dst" && blockMesh > log.blockMesh 2>&1)
}

stamp="$GPUFV_ROOT/benchmarks/stamp.py"

# Mean wall time per step after the first 10 steps of a stamped log: the
# arrival times of the "Time = " lines, which open each step
per_step()
{
    awk '$2 == "Time" && $3 == "=" { t[++k] = $1 }
         END { if (k > 11) printf "%.4f", (t[k] - t[11])/(k - 11); else print "n/a" }' "$1"
}

echo "run_speedup: ${n}^3 cells, $steps steps of $deltaT s"
make_case "$work/gpu"
(cd "$work/gpu" && gpuFVRun -case . 2>&1 | python3 "$stamp" > log.gpuFVRun)
gpu=$(per_step "$work/gpu/log.gpuFVRun")
echo "  GPU:                 $gpu s/step"

if [ "${GPU_ONLY:-0}" = 1 ]; then
    exit 0
fi

make_case "$work/of1"
(cd "$work/of1" && foamRun 2>&1 | python3 "$stamp" > log.foamRun)
of1=$(per_step "$work/of1/log.foamRun")
echo "  OpenFOAM serial:     $of1 s/step"

if [ "$ranks" -gt 0 ]; then
    make_case "$work/ofN"
    (cd "$work/ofN" && decomposePar > log.decomposePar 2>&1 \
        && mpirun -np "$ranks" foamRun -parallel 2>&1 | python3 "$stamp" > log.foamRun)
    ofN=$(per_step "$work/ofN/log.foamRun")
    echo "  OpenFOAM $ranks ranks:   $ofN s/step"
fi

awk -v g="$gpu" -v a="$of1" -v b="${ofN:-0}" -v r="$ranks" 'BEGIN {
    printf "  speedup: %.1fx vs serial", a/g
    if (b > 0) printf ", %.1fx vs %d ranks", b/g, r
    printf "\n" }'
echo "  iterations, last step (GPU / serial):"
for f in "$work/gpu/log.gpuFVRun" "$work/of1/log.foamRun"; do
    tac "$f" | grep -m4 'Solving for' | tac | sed -e 's/^/    /' | cut -c1-120
done
