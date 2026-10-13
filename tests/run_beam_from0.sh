#!/usr/bin/env bash
# Phase 6: the GPU beamWeldFoam from t = 0 on EB_3D_coarse for 60 steps
# against foamRun's step 60 (reference/EB_3D_coarse_dump: a serial foamRun
# from the same 0 directory, with the dump wrapper around the same linear
# solvers, which does not change the results). No CPU run: the reference
# exists. The GPU run uses the case's own solvers (cases/EB_3D_coarse).
#
#   tests/run_beam_from0.sh [steps]   (default 60, the reference's step)
#
# Environment: GPUFV_FP32_KERNELS is 0 (the FP64 path) unless set, as in
# run_beam_step.sh.
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"
export GPUFV_FP32_KERNELS="${GPUFV_FP32_KERNELS:-0}"

steps="${1:-60}"
ref="$GPUFV_ROOT/reference/EB_3D_coarse_dump"
refTime=3.380790861e-07
work="$GPUFV_ROOT/build/beamfrom0"
[ -d "$ref/$refTime" ] || { echo "run_beam_from0: $ref/$refTime not found"; exit 1; }

rm -rf "$work"
mkdir -p "$work/gpu" "$work/ref"
ln -s "$ref/constant" "$work/gpu/constant"
cp -r "$ref/0" "$work/gpu/"
cp -r "$GPUFV_ROOT/cases/EB_3D_coarse/system" "$work/gpu/"
(
    cd "$work/gpu"
    foamDictionary system/controlDict -entry startFrom -set startTime > /dev/null
    foamDictionary system/controlDict -entry startTime -set 0 > /dev/null
    foamDictionary system/controlDict -entry writeControl -set timeStep > /dev/null
    foamDictionary system/controlDict -entry writeInterval -set "$steps" > /dev/null
    foamDictionary system/controlDict -entry stopAt -set nextWrite > /dev/null
    foamDictionary system/controlDict -entry writePrecision -set 17 > /dev/null
)

# The reference step, copied (the reference stays untouched)
ln -s "$ref/constant" "$work/ref/constant"
cp -r "$ref/system" "$ref/$refTime" "$work/ref/"

echo "run_beam_from0: $steps steps from t = 0"
t1=$(date +%s.%N)
(cd "$work/gpu" && gpuFVRun -case . -solver beamWeldFoam > log.gpuFVRun 2>&1) || {
    echo "gpuFVRun failed:"; tail -40 "$work/gpu/log.gpuFVRun"; exit 1; }
t2=$(date +%s.%N)
echo "run_beam_from0: GPU $(awk -v a="$t1" -v b="$t2" 'BEGIN{printf "%.2f", b-a}') s;" \
    "steps $(grep -c '^Time = ' "$work/gpu/log.gpuFVRun")"
grep -E '^gpuFV: .* steps' "$work/gpu/log.gpuFVRun" || true

t=$(cd "$work/gpu" && ls -d [0-9]* | sort -g | tail -1)
echo "GPU wrote t = $t; reference t = $refTime"
[ "$steps" = 60 ] || { echo "(no comparison: the reference is step 60)"; exit 0; }

for d in gpu ref; do
    foamDictionary -case "$work/$d" system/controlDict \
        -entry writeFormat -set ascii > /dev/null
    foamDictionary -case "$work/$d" system/controlDict \
        -entry writePrecision -set 17 > /dev/null
done
foamFormatConvert -case "$work/gpu" -time "$t" > "$work/gpu/log.convert" 2>&1
foamFormatConvert -case "$work/ref" -time "$refTime" > "$work/ref/log.convert" 2>&1

status=0
# Gate: 2026-10-08 values alpha and epsilon1 bitwise, T 2e-10, p_rgh 6e-11
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/ref/$refTime" "$work/gpu/$t" \
    alpha.phase1 Temperature epsilon1 p_rgh p \
    --tolerance 1e-8 --field-scale \
    --label "beamWeldFoam from t = 0, step 60: foamRun vs GPU" || status=1
# U and phi are ~1e-12 at step 60 (round-off level): report only
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/ref/$refTime" "$work/gpu/$t" \
    U phi --tolerance 1e300 --field-scale \
    --label "U, phi at step 60 (report; ~1e-12 in magnitude)" || true
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/ref/$refTime" "$work/gpu/$t" \
    cp kappa rhok sourceTerm DC pVap Marangoni Qv TRHS ViscousDissipation gradT \
    --tolerance 1e300 --field-scale \
    --label "beamWeldFoam fields, step 60 (report)" || true
exit $status
