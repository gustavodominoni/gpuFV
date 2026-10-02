#!/usr/bin/env bash
# Session self-checks on the real cases: GPU<->OpenFOAM round trip (incl. the
# write path) and boundary-condition evaluation, with the release core and
# the bitwise-oracle core.
#
#   tests/run_session_checks.sh [case ...]   (default: LasSim_1 EB_3D_coarse)
set -uo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cases=("$@")
[ ${#cases[@]} -eq 0 ] && cases=(LasSim_1 EB_3D_coarse)

mkdir -p "$GPUFV_ROOT/build/tests"
status=0

for c in "${cases[@]}"; do
    for oracle in 0 1; do
        log="$GPUFV_ROOT/build/tests/check_${c}_oracle${oracle}.log"
        (
            export GPUFV_ORACLE=$oracle
            source "$GPUFV_ROOT/etc/env.sh"
            gpuFVRun -case "$GPUFV_ROOT/cases/$c" -solver none -noEventsFile \
                -check roundtrip,boundaries,columns
        ) > "$log" 2>&1
        rc=$?
        cells=$(grep -oE 'mesh [0-9]+ cells' "$log" | head -1)
        summary=$(grep -E '^(Round-trip check|Boundary check|Self-check .columns.)' "$log" | tr '\n' ' ')
        printf '%-14s oracle=%d exit=%d  %s  %s\n' "$c" "$oracle" "$rc" "$cells" "$summary"
        grep -E ' [1-9][0-9]* differ' "$log" | sed 's/^/        /'
        [ $rc -ne 0 ] && status=1
    done
done

exit $status
