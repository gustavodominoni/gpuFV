#!/usr/bin/env bash
# Linear systems from an unmodified OpenFOAM run, for gpuFV's solver
# acceptance tests and timings: copies a case, wraps its p_rgh and
# Temperature solvers with the dump solver (libgpuFVDump: same solver
# underneath, same log), and runs the case's solver with foamRun, niced,
# for a number of time steps. The systems of the chosen time steps are
# written to <copy>/gpuFV/dump; the log reports the time of every solve.
#
#   scripts/dump_systems.sh <case> <copy> <steps> "<time indices>" [ranks]
#
# With ranks > 1 the copy is decomposed (simple, along z) and run in
# parallel: nothing is written then, but the log still reports the time of
# every solve (the slowest processor), for CPU baselines.
#
# <copy> must be inside ~/gpuFV and is replaced. The original case is only
# read.
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

if [ $# -lt 4 ] || [ $# -gt 5 ]; then
    echo "usage: $0 <case> <copy> <steps> \"<time indices>\" [ranks]"
    exit 1
fi
src="$(cd "$1" && pwd)"
dst="$(realpath -m "$2")"
steps="$3"
indices="$4"
ranks="${5:-1}"

case "$dst" in
    "$GPUFV_ROOT"/*) ;;
    *) echo "the copy must be inside $GPUFV_ROOT"; exit 1 ;;
esac

rm -rf "$dst"
mkdir -p "$dst"
cp -r "$src/0" "$src/constant" "$src/system" "$dst/"
cd "$dst"

# Load the dump solver; stop after the given number of steps
foamDictionary system/controlDict -entry libs \
    -set "(\"$GPUFV_LIBBIN/libgpuFVDump.so\")" > /dev/null
foamDictionary system/controlDict -entry writeControl -set timeStep > /dev/null
foamDictionary system/controlDict -entry writeInterval -set "$steps" > /dev/null
foamDictionary system/controlDict -entry stopAt -set nextWrite > /dev/null

# Wrap the solvers (the Final entries inherit through $p_rgh/$Temperature)
for f in p_rgh Temperature; do
    inner=$(foamDictionary system/fvSolution -entry "solvers/$f/solver" -value)
    foamDictionary system/fvSolution -entry "solvers/$f/innerSolver" \
        -set "$inner" > /dev/null
    foamDictionary system/fvSolution -entry "solvers/$f/solver" \
        -set dump > /dev/null
    foamDictionary system/fvSolution -entry "solvers/$f/dumpTimeIndices" \
        -set "($indices)" > /dev/null
    foamDictionary system/fvSolution -entry "solvers/$f/maxPerStep" \
        -set 3 > /dev/null
done

echo "dump_systems: $steps steps of" \
    "$(foamDictionary system/controlDict -entry solver -value)" \
    "on $ranks rank(s) in $dst"
start=$(date +%s)
if [ "$ranks" -gt 1 ]; then
    cat > system/decomposeParDict <<EOF
FoamFile { format ascii; class dictionary; object decomposeParDict; }
numberOfSubdomains $ranks;
method simple;
simpleCoeffs { n (1 1 $ranks); }
EOF
    decomposePar > log.decomposePar 2>&1
    nice -n 19 mpirun -np "$ranks" foamRun -parallel > log.foamRun 2>&1
else
    nice -n 19 foamRun > log.foamRun 2>&1
fi
echo "dump_systems: done in $(( $(date +%s) - start )) s;" \
    "$(find gpuFV/dump -name system 2>/dev/null | wc -l) systems written"
