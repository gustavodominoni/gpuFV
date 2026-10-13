#!/usr/bin/env bash
# Phase 6: one full beamWeldFoam step on the GPU (gpuFVRun -solver
# beamWeldFoam) against foamRun, both started from the same written time of
# EB_3D_coarse in the melting regime (reference/EB_3D_coarse_melt, made by
# scripts/melt_pair.sh). Both start from the same files, so both apply the
# same restart rules (epsilon1 recomputed from T, H48).
#
#   tests/run_beam_step.sh [steps]     (default 1)
#
# Environment: TIGHT=1 sets every linear solver to tolerance 1e-16 on both
# sides (separates discretisation from solver stopping points).
# GPUFV_FP32_KERNELS: 0 (the FP64 path) unless set; the gate checks the port
# against OpenFOAM, the FP32 kernels are judged by the 1 ms melt check.
#
# foamRun runs niced with tests/sourceT preloaded (OpenFOAM's source
# transpose, as the GPU's default; see run_dambreak.sh).
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"
export GPUFV_FP32_KERNELS="${GPUFV_FP32_KERNELS:-0}"

steps="${1:-1}"
melt="$GPUFV_ROOT/reference/EB_3D_coarse_melt"
work="$GPUFV_ROOT/build/beamstep"
[ -d "$melt" ] || { echo "run_beam_step: $melt not found (scripts/melt_pair.sh)"; exit 1; }
start=$(cd "$melt" && ls -d [0-9]* | sort -g | sed -n 2p)

make_case()
{
    local dst="$1"
    rm -rf "$dst"
    mkdir -p "$dst"
    ln -s "$melt/constant" "$dst/constant"
    cp -r "$melt/system" "$melt/$start" "$dst/"
    (
        cd "$dst"
        foamDictionary system/controlDict -entry startFrom -set latestTime > /dev/null
        foamDictionary system/controlDict -entry writeControl -set timeStep > /dev/null
        foamDictionary system/controlDict -entry writeInterval -set "$steps" > /dev/null
        foamDictionary system/controlDict -entry stopAt -set nextWrite > /dev/null
        foamDictionary system/controlDict -entry writePrecision -set 17 > /dev/null
        if [ "${TIGHT:-0}" = 1 ]; then
            # Every linear solver far below the case's tolerances, on both
            # sides: what remains is not the solvers' stopping points
            # (sed: foamDictionary cannot address the regex keys)
            sed -i 's/^\(\s*tolerance\s\+\)1e-12;/\11e-16;/' system/fvSolution
            [ "$(grep -c '^\s*tolerance\s\+1e-16;' system/fvSolution)" -ge 5 ] \
                || { echo "TIGHT: tolerances not set"; exit 1; }
        fi
    )
}

wmake libso "$GPUFV_ROOT/tests/sourceT" > "$work.sourceT.log" 2>&1 \
    || { tail -20 "$work.sourceT.log"; exit 1; }
sourceT="$GPUFV_LIBBIN/libgpuFVSourceT.so"

echo "run_beam_step: $steps step(s) from t = $start"
mkdir -p "$work"
make_case "$work/of"
make_case "$work/gpu"

t0=$(date +%s.%N)
(cd "$work/of" && LD_PRELOAD="$sourceT" nice -n 19 foamRun > log.foamRun 2>&1)
t1=$(date +%s.%N)
(cd "$work/gpu" && gpuFVRun -case . -solver beamWeldFoam > log.gpuFVRun 2>&1) || {
    echo "gpuFVRun failed:"; tail -30 "$work/gpu/log.gpuFVRun"; exit 1; }
t2=$(date +%s.%N)
echo "run_beam_step: OpenFOAM $(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}') s," \
    "GPU $(awk -v a="$t1" -v b="$t2" 'BEGIN{printf "%.2f", b-a}') s"
echo "steps: OpenFOAM $(grep -c '^Time = ' "$work/of/log.foamRun")," \
    "GPU $(grep -c '^Time = ' "$work/gpu/log.gpuFVRun")"
echo "--- OpenFOAM log (solver lines)"
grep -E 'Solving for|Correcting epsilon1|continuity' "$work/of/log.foamRun" | tail -20
echo "--- GPU log (solver lines)"
grep -E 'Solving for|Correcting epsilon1|continuity' "$work/gpu/log.gpuFVRun" | tail -20

last=$(ls -d "$work/of"/[0-9]* | sort -g | tail -1)
t=$(basename "$last")
[ -d "$work/gpu/$t" ] || { echo "the GPU run did not write $t:"; ls "$work/gpu"; exit 1; }

# The case writes binary; compare_fields reads ascii (17 digits: exact)
for d in of gpu; do
    foamDictionary -case "$work/$d" system/controlDict \
        -entry writeFormat -set ascii > /dev/null
    foamFormatConvert -case "$work/$d" -time "$t" \
        > "$work/$d/log.foamFormatConvert" 2>&1
done

status=0
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/of/$t" "$work/gpu/$t" \
    alpha.phase1 Temperature epsilon1 U p_rgh p phi \
    --tolerance 1e-6 --field-scale \
    --label "beamWeldFoam: foamRun + sourceT vs GPU at t = $t" || status=1
# beamWeldFoam's own fields (report only for now)
python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/of/$t" "$work/gpu/$t" \
    cp kappa rhok TSolidus TLiquidus LatentHeat beta sourceTerm DC pVap \
    Marangoni Qv TRHS ViscousDissipation gradT rho \
    ddte1 nneps1 Num_divU BeamProfile \
    --tolerance 1e300 --field-scale \
    --label "beamWeldFoam fields (report only) at t = $t" || true
exit $status
