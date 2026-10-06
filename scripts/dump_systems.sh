#!/usr/bin/env bash
# Linear systems from an unmodified OpenFOAM run, for gpuFV's solver
# acceptance tests and timings: copies a case, wraps its p_rgh and
# Temperature solvers with the dump solver (libgpuFVDump: same solver
# underneath, same log), and runs the case's solver with foamRun, niced,
# for a number of time steps. The systems of the chosen time steps are
# written to <copy>/gpuFV/dump; the log reports the time of every solve.
#
#   [START_TIME=<t>] scripts/dump_systems.sh <case> <copy> <steps> \
#       "<time indices>" [ranks]
#
# START_TIME: start from that (reconstructed) time directory of the case
# instead of 0; time indices written "+k" then count from its time index.
# <steps> is the number of steps run.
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

start="${START_TIME:-0}"
if [ ! -d "$src/$start" ]; then
    echo "$src/$start not found"
    exit 1
fi

rm -rf "$dst"
mkdir -p "$dst"
cp -r "$src/$start" "$src/constant" "$src/system" "$dst/"
cd "$dst"

# Time indices relative to the start ("+k")
index0=0
if [ -f "$start/uniform/time" ]; then
    index0=$(awk '$1 == "index" {gsub(";", "", $2); print $2}' "$start/uniform/time")
fi
abs=""
for i in $indices; do
    case "$i" in
        +*) abs="$abs $((index0 + ${i#+}))" ;;
        *) abs="$abs $i" ;;
    esac
done
indices="$abs"

# writeControl timeStep writes (and nextWrite stops) at absolute time
# indices that are multiples of the interval
if [ $((index0 % steps)) -ne 0 ]; then
    echo "dump_systems: from index $index0 the run stops after" \
        "$((steps - index0 % steps)) steps (at the next multiple of $steps)"
fi

# Load the dump solver; stop after the given number of steps
foamDictionary system/controlDict -entry libs \
    -set "(\"$GPUFV_LIBBIN/libgpuFVDump.so\")" > /dev/null
foamDictionary system/controlDict -entry writeControl -set timeStep > /dev/null
foamDictionary system/controlDict -entry writeInterval -set "$steps" > /dev/null
foamDictionary system/controlDict -entry stopAt -set nextWrite > /dev/null
foamDictionary system/controlDict -entry startFrom -set latestTime > /dev/null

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
        -set "${MAX_PER_STEP:-3}" > /dev/null
done

echo "dump_systems: $steps steps of" \
    "$(foamDictionary system/controlDict -entry solver -value)" \
    "from t = $start (index $index0) on $ranks rank(s) in $dst;" \
    "writing steps:$indices"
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
