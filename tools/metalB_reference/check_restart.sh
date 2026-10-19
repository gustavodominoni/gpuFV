#!/usr/bin/env bash
# Phase 9 check 4 (from a restart): [steps] steps (default 5) of a metal-B
# case from one of its written times, on the CPU reference (foamRun -solver
# beamWeldFoamMetalB, serial, nice -n 19; a writeObjects function object
# writes the intermediate metal-B fields) and on the GPU
# (GPUFV_METALB_WRITE=1 writes the same fields), from the same files.
# The runs stop at the next multiple of [steps] in the absolute time index
# (stopAt nextWrite), the same step on both. Gate: 1e-6 of the field's
# scale for the phase fractions, T, epsilon1 and p_rgh, and the same
# epsilon-loop iteration counts; every other field, the intermediate ones
# included, is reported. The CPU reference is built (build.sh) when this
# tree has none. tests/run_all.sh runs it with TIGHT=1 for one step from
# reference/EB_3D_coarse_dissimilar_0.001 (melting, evaporation, Marangoni).
#
#   tools/metalB_reference/check_restart.sh <case> <time> [steps]
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"
export LD_LIBRARY_PATH="$GPUFV_LIBBIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GPUFV_FP32_KERNELS="${GPUFV_FP32_KERNELS:-0}"

case="$(cd "${1:?usage: check_restart.sh <case> <time> [steps]}" && pwd)"
start="${2:?start time}"
steps="${3:-5}"
w="$GPUFV_ROOT/build/metalB_restart"
[ -d "$case/$start" ] || { echo "check_restart: $case/$start not found"; exit 1; }
[ -f "$GPUFV_LIBBIN/libbeamWeldFoamMetalB.so" ] \
    || bash "$GPUFV_ROOT/tools/metalB_reference/build.sh"

rm -rf "$w"
for d in cpu gpu; do
    mkdir -p "$w/$d"
    ln -s "$case/constant" "$w/$d/constant"
    cp -r "$case/system" "$case/$start" "$w/$d/"
    (
        cd "$w/$d"
        foamDictionary system/controlDict -entry startFrom -set latestTime > /dev/null
        foamDictionary system/controlDict -entry writeControl -set timeStep > /dev/null
        foamDictionary system/controlDict -entry writeInterval -set "$steps" > /dev/null
        foamDictionary system/controlDict -entry stopAt -set nextWrite > /dev/null
        foamDictionary system/controlDict -entry endTime -set 1 > /dev/null
        if [ "${TIGHT:-0}" = 1 ]; then
            # Every linear solver at 1e-16 on both sides (as run_beam_step.sh)
            sed -i 's/^\(\s*tolerance\s\+\)1e-12;/\11e-16;/' system/fvSolution
            [ "$(grep -c '^\s*tolerance\s\+1e-16;' system/fvSolution)" -ge 5 ] \
                || { echo "TIGHT: tolerances not set"; exit 1; }
        fi
    )
done
cat >> "$w/cpu/system/controlDict" <<'EOF'

functions
{
    metalBFields
    {
        type            writeObjects;
        libs            ("libutilityFunctionObjects.so");
        objects         (metalBSurfaceFraction gradMetalBSurfaceFraction
                         metalBMoleFraction nu);
        writeOption     anyWrite;
        writeControl    writeTime;
    }
}
EOF

# foamRun with tests/sourceT preloaded: OpenFOAM's source transpose in
# divDevTau, as the GPU's default (the package's in-place T() of a reused
# tmp is wrong in one cell of each pair; it matters once U is not ~0)
wmake libso "$GPUFV_ROOT/tests/sourceT" > "$w/log.sourceT" 2>&1 \
    || { tail -20 "$w/log.sourceT"; exit 1; }
sourceT="$GPUFV_LIBBIN/libgpuFVSourceT.so"
t1=$(date +%s)
(cd "$w/cpu" && LD_PRELOAD="$sourceT" nice -n 19 foamRun -solver beamWeldFoamMetalB > log.foamRun 2>&1) \
    || { echo "foamRun failed:"; tail -30 "$w/cpu/log.foamRun"; exit 1; }
echo "CPU: $(grep -c '^Time = ' "$w/cpu/log.foamRun") steps in $(( $(date +%s) - t1 )) s"
t1=$(date +%s)
(cd "$w/gpu" && GPUFV_METALB_WRITE=1 gpuFVRun -case . -solver beamWeldFoam > log.gpuFVRun 2>&1) \
    || { echo "gpuFVRun failed:"; tail -40 "$w/gpu/log.gpuFVRun"; exit 1; }
echo "GPU: $(grep -c '^Time = ' "$w/gpu/log.gpuFVRun") steps in $(( $(date +%s) - t1 )) s"
for d in cpu gpu; do
    log=$(ls "$w/$d"/log.* | head -1)
    echo "$d: $(grep -m1 -E 'Correcting epsilon1' "$log" || true)"
done
epsCounts()  # the epsilon-loop iteration count of every step of a log
{
    grep -E 'Correcting epsilon1' "$1" | awk '{printf "%s ", $3}'
}
ec=$(epsCounts "$w/cpu/log.foamRun"); eg=$(epsCounts "$w/gpu/log.gpuFVRun")
echo "epsilon-loop iterations per step: CPU $ec| GPU $eg"
[ -n "$ec" ] && [ "$ec" = "$eg" ] \
    || { echo "check_restart: epsilon-loop iteration counts differ"; exit 1; }

tc=$(cd "$w/cpu" && ls -d [0-9]* | sort -g | tail -1)
tg=$(cd "$w/gpu" && ls -d [0-9]* | sort -g | tail -1)
echo "start $start; CPU wrote t = $tc; GPU t = $tg"
[ "$tc" = "$tg" ] || { echo "check_restart: different last times"; exit 1; }

for d in cpu gpu; do
    rm -rf "$w/asc_$d"
    mkdir -p "$w/asc_$d"
    cp -r "$w/$d/system" "$w/$d/$tc" "$w/asc_$d/"
    ln -s "$case/constant" "$w/asc_$d/constant"
    foamDictionary -case "$w/asc_$d" system/controlDict -entry writeFormat -set ascii > /dev/null
    foamDictionary -case "$w/asc_$d" system/controlDict -entry writePrecision -set 17 > /dev/null
    foamFormatConvert -case "$w/asc_$d" -time "$tc" > "$w/asc_$d/log.convert" 2>&1
done

status=0
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$w/asc_cpu/$tc" "$w/asc_gpu/$tc" \
    alpha.phase1 alpha.metalB Temperature epsilon1 p_rgh \
    --tolerance 1e-6 --field-scale \
    --label "$(basename "$case") from t = $start, to $tc: foamRun (metal B) vs GPU" || status=1
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$w/asc_cpu/$tc" "$w/asc_gpu/$tc" \
    metalBFraction metalBSurfaceFraction metalBMoleFraction gradMetalBSurfaceFraction \
    nu p U phi cp kappa TSolidus TLiquidus LatentHeat beta rhok DC Marangoni pVap Qv \
    TRHS sourceTerm gradT \
    --tolerance 1e300 --field-scale --label "other fields (report)" || true
[ $status = 0 ] && echo "check_restart: PASSED" || echo "check_restart: FAILED"
exit $status
