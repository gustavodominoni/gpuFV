#!/usr/bin/env bash
# Full gpuFV regression suite:
#   1. core unit tests (release and bitwise-oracle builds)
#   2. session self-checks on the real cases (release and oracle cores)
#   3. API contract test + write round trip against OpenFOAM's own write
#   4. operator oracle: fvc/fvm against OpenFOAM on four meshes, both mesh
#      backends (bitwise with the oracle core)
#   5. solver comparisons against foamRun: PISO cavity, VoF damBreak
#   6. isolation check (user work areas untouched, OpenFOAM unaffected)
set -uo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
status=0

step()
{
    echo
    echo "=== $1"
    shift
    if ! "$@"; then
        echo "*** FAILED: $*"
        status=1
    fi
}

step "Unit tests (release)" \
    "$GPUFV_ROOT/build/core/tests/gpuFVUnitTests"
step "Unit tests (oracle)" \
    "$GPUFV_ROOT/build/core-oracle/tests/gpuFVUnitTests"
step "Session self-checks" \
    "$GPUFV_ROOT/tests/run_session_checks.sh" \
    LasSim_1 EB_3D_coarse LasSim_1_45x45x180
step "API contract and write round trip" \
    "$GPUFV_ROOT/tests/run_api_tests.sh"
step "Operator oracle (fvc/fvm vs OpenFOAM)" \
    bash "$GPUFV_ROOT/tests/run_oracle.sh"
step "PISO cavity vs foamRun (Phase 4 gate)" \
    bash "$GPUFV_ROOT/tests/run_piso.sh"
step "VoF damBreak vs foamRun (Phase 5 gate, 80 steps)" \
    bash "$GPUFV_ROOT/tests/run_dambreak.sh" 0.2 1
step "beamWeldFoam physics vs one EB_3D_coarse step (Phase 6)" \
    bash "$GPUFV_ROOT/tests/run_beam_check.sh"
step "Isolation" \
    "$GPUFV_ROOT/scripts/check_isolation.sh"

echo
if [ $status = 0 ]; then
    echo "ALL PASSED"
else
    echo "SOME CHECKS FAILED"
fi
exit $status
