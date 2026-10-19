#!/usr/bin/env bash
# Phase 9 check 4 (from t = 0): [steps] steps (default 60) of the metal-B
# tutorial EB_3D_dissimilar on the GPU (gpuFVRun -solver beamWeldFoam)
# against the CPU reference (foamRun -solver beamWeldFoamMetalB, serial,
# nice -n 19, about a minute), from the same mesh and start fields. The CPU
# result is kept in build/metalB_from0/cpu and reused (FRESH=1 reruns it).
# Gate as tests/run_beam_from0.sh: 1e-8 of the field's scale for the
# phase fractions, metal B's fraction, T, epsilon1, p_rgh and p; the other
# fields are reported. Second gate: the GPU run again with every speed-up
# off (GPUFV_SPEEDUP=0) writes the same files bit for bit, with the same
# solver lines. The CPU reference is built (build.sh) when this tree has
# none.
#
#   tools/metalB_reference/check_from0.sh [steps]
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"
export LD_LIBRARY_PATH="$GPUFV_LIBBIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GPUFV_FP32_KERNELS="${GPUFV_FP32_KERNELS:-0}"

steps="${1:-60}"
tut="$GPUFV_ROOT/reference/beamWeldFoam-metalB-f6c23dc/tutorials/EB_3D_dissimilar"
w="$GPUFV_ROOT/build/metalB_from0"

if [ "${FRESH:-0}" = 1 ] || [ ! -f "$w/steps" ] || [ "$(cat "$w/steps")" != "$steps" ]; then
    [ -f "$GPUFV_LIBBIN/libbeamWeldFoamMetalB.so" ] \
        || bash "$GPUFV_ROOT/tools/metalB_reference/build.sh"
    rm -rf "$w"
    mkdir -p "$w"
    cp -r "$tut" "$w/case"
    (
        cd "$w/case"
        cp -r initial 0
        blockMesh > log.blockMesh 2>&1
        setFields > log.setFields 2>&1
        foamDictionary system/controlDict -entry writeControl -set timeStep > /dev/null
        foamDictionary system/controlDict -entry writeInterval -set "$steps" > /dev/null
        foamDictionary system/controlDict -entry stopAt -set nextWrite > /dev/null
    )
    cp -r "$w/case" "$w/cpu"
    t1=$(date +%s)
    (cd "$w/cpu" && nice -n 19 foamRun -solver beamWeldFoamMetalB > log.foamRun 2>&1) \
        || { echo "foamRun failed:"; tail -30 "$w/cpu/log.foamRun"; exit 1; }
    echo "CPU: $(grep -c '^Time = ' "$w/cpu/log.foamRun") steps in $(( $(date +%s) - t1 )) s"
    echo "$steps" > "$w/steps"
fi

rm -rf "$w/gpu"
cp -r "$w/case" "$w/gpu"
t1=$(date +%s)
(cd "$w/gpu" && gpuFVRun -case . -solver beamWeldFoam > log.gpuFVRun 2>&1) \
    || { echo "gpuFVRun failed:"; tail -40 "$w/gpu/log.gpuFVRun"; exit 1; }
echo "GPU: $(grep -c '^Time = ' "$w/gpu/log.gpuFVRun") steps in $(( $(date +%s) - t1 )) s"
grep -E 'second metal|Metal B |gpuFV warning' "$w/gpu/log.gpuFVRun" || true

tc=$(cd "$w/cpu" && ls -d [0-9]* | sort -g | tail -1)
tg=$(cd "$w/gpu" && ls -d [0-9]* | sort -g | tail -1)
echo "CPU wrote t = $tc; GPU t = $tg"
[ "$tc" = "$tg" ] || { echo "check_from0: different last times"; exit 1; }

# ASCII copies for the comparison (the runs' own directories untouched)
for d in cpu gpu; do
    rm -rf "$w/asc_$d"
    mkdir -p "$w/asc_$d"
    cp -r "$w/$d/system" "$w/$d/$tc" "$w/asc_$d/"
    ln -s "$w/$d/constant" "$w/asc_$d/constant"
    foamDictionary -case "$w/asc_$d" system/controlDict -entry writeFormat -set ascii > /dev/null
    foamDictionary -case "$w/asc_$d" system/controlDict -entry writePrecision -set 17 > /dev/null
    foamFormatConvert -case "$w/asc_$d" -time "$tc" > "$w/asc_$d/log.convert" 2>&1
done

status=0
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$w/asc_cpu/$tc" "$w/asc_gpu/$tc" \
    alpha.phase1 alpha.metalB metalBFraction Temperature epsilon1 p_rgh p \
    --tolerance 1e-8 --field-scale \
    --label "EB_3D_dissimilar from t = 0, $steps steps: foamRun (metal B) vs GPU" || status=1
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$w/asc_cpu/$tc" "$w/asc_gpu/$tc" \
    U phi cp kappa TSolidus TLiquidus LatentHeat beta rhok DC Marangoni pVap \
    Qv TRHS sourceTerm ViscousDissipation gradT \
    --tolerance 1e300 --field-scale --label "other fields (report)" || true

# Speed-ups off: the same files and solver lines
rm -rf "$w/gpu0"
cp -r "$w/case" "$w/gpu0"
(cd "$w/gpu0" && GPUFV_SPEEDUP=0 gpuFVRun -case . -solver beamWeldFoam > log.gpuFVRun 2>&1) \
    || { echo "gpuFVRun (GPUFV_SPEEDUP=0) failed:"; tail -40 "$w/gpu0/log.gpuFVRun"; exit 1; }
n=0; nd=0
while IFS= read -r f; do
    n=$((n + 1))
    cmp -s "$w/gpu/$tg/$f" "$w/gpu0/$tg/$f" || { nd=$((nd + 1)); echo "  speed-ups off: $f differs"; }
done < <(cd "$w/gpu/$tg" && find . -type f | sort)
if [ "$nd" = 0 ] && diff -q \
    <(grep -E 'Solving for|Correcting epsilon1' "$w/gpu/log.gpuFVRun") \
    <(grep -E 'Solving for|Correcting epsilon1' "$w/gpu0/log.gpuFVRun") > /dev/null
then
    echo "speed-ups off vs on: $n files and the solver lines identical"
else
    echo "speed-ups off vs on: $nd of $n files or the solver lines differ"
    status=1
fi
[ $status = 0 ] && echo "check_from0: PASSED" || echo "check_from0: FAILED"
exit $status
