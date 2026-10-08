#!/usr/bin/env bash
# Phase 6: the engine's beamWeldFoam physics against single steps of
# unmodified beamWeldFoam runs on EB_3D_coarse (gpuFVBeamCheck).
#
# 1. Heating step (no melting): reference/EB_3D_coarse_dump and
#    reference/EB_3D_coarse_dump2 are serial runs from t = 0 that wrote
#    (binary) steps 60 and 61; step 60 is the start of step 61.
# 2. Melting step (if present): reference/EB_3D_coarse_melt, a serial
#    restart from t = 0.059 of a long run, writing every step
#    (scripts/melt_pair.sh); its second step, which starts from a written
#    step (no restart quirks). Checked at the case's solver tolerance and
#    with both linear solvers at 1e-16 (strict comparison with the OpenFOAM
#    replica of the epsilon-corrector loop).
#
# Each pair is put in a case with both time directories and checked with
# the written epsilon1 (no restart between).
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

ref="$GPUFV_ROOT/reference"
status=0

# check <name> <source of constant/system> <start dir> <end dir> [deltaT]
check()
{
    local name="$1" base="$2" startDir="$3" endDir="$4" deltaT="${5:-}"
    local work="$GPUFV_ROOT/build/beampair_$name"
    for d in "$startDir" "$endDir"; do
        [ -d "$d" ] || { echo "run_beam_check: $d not found"; return 1; }
    done
    rm -rf "$work"
    mkdir -p "$work"
    ln -s "$base/constant" "$work/constant"
    cp -r "$base/system" "$work/"
    cp -r "$startDir" "$endDir" "$work/"
    echo "=== $name: $(basename "$startDir") -> $(basename "$endDir")"
    local rc=0
    env GPUFV_PROPERTIES_STATE=written ${deltaT:+GPUFV_DELTAT=$deltaT} \
        gpuFVBeamCheck -case "$work" -time "$(basename "$endDir")" \
        > "$work/log.gpuFVBeamCheck" 2>&1 || rc=$?
    sed -n '/^Time = /,$p' "$work/log.gpuFVBeamCheck"
    return $rc
}

# Step 61's exact deltaT: the dumps' uniform/time keeps 10 digits only. It
# is 1.2*deltaT of step 60 (foamRun's adjustDeltaT at Co ~ 0, writeControl
# timeStep), deltaT of step 60 being the full-precision value in the dump's
# gpuFV/dump/60/Temperature.1/system; v60 + deltaT == v61 exactly
check heating "$ref/EB_3D_coarse_dump2" \
    "$ref/EB_3D_coarse_dump/3.380790861e-07" \
    "$ref/EB_3D_coarse_dump2/4.056961033e-07" \
    6.7617017223799999e-08 || status=1

melt="$ref/EB_3D_coarse_melt"
if [ -d "$melt" ]; then
    times=($(cd "$melt" && ls -d [0-9]* | sort -g))
    if [ ${#times[@]} -ge 3 ]; then
        # written with writePrecision 17: uniform/time's deltaT is exact
        check melting "$melt" "$melt/${times[1]}" "$melt/${times[2]}" \
            || status=1
        # Both linear solvers (engine and OpenFOAM replica) to 1e-16: the
        # engine's step must then agree with the replica to round-off
        (
            export GPUFV_T_TOLERANCE=1e-16 GPUFV_CPU_T_TOLERANCE=1e-16
            check melting_tight "$melt" "$melt/${times[1]}" "$melt/${times[2]}"
        ) || status=1
    fi
else
    echo "=== melting: $melt not found (scripts/melt_pair.sh), skipped"
fi

exit $status
