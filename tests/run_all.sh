#!/usr/bin/env bash
# Full gpuFV regression suite:
#   1. core unit tests (release and bitwise-oracle builds)
#   2. session self-checks on the real cases (release and oracle cores)
#   3. API contract test + write round trip against OpenFOAM's own write
#   4. operator oracle: fvc/fvm against OpenFOAM on EB_3D_coarse and three
#      small test meshes, both mesh backends (bitwise with the oracle core)
# The reference case is EB_3D_coarse; LasSim_1 is not part of the suite
# (its setup is not a trustworthy reference). The scripts still take it by
# name.
#   5. solver comparisons against foamRun: PISO cavity, VoF damBreak,
#      beamWeldFoam (EB_3D_coarse), metal B (EB_3D_dissimilar, against the
#      CPU reference tools/metalB_reference builds); solid mode's cooling
#      at two time steps; solid mode's lean steps (bitwise), leaving it,
#      the write at end and the active-window driver; the ray-traced laser
#      heat source (no CPU
#      counterpart: energy balance, the column model and the Fresnel
#      formula)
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
    bash "$GPUFV_ROOT/tests/run_session_checks.sh" EB_3D_coarse
step "API contract and write round trip" \
    bash "$GPUFV_ROOT/tests/run_api_tests.sh"
step "Operator oracle (fvc/fvm vs OpenFOAM)" \
    bash "$GPUFV_ROOT/tests/run_oracle.sh"
step "PISO cavity vs foamRun (Phase 4 gate)" \
    bash "$GPUFV_ROOT/tests/run_piso.sh"
step "VoF damBreak vs foamRun (Phase 5 gate, 80 steps)" \
    bash "$GPUFV_ROOT/tests/run_dambreak.sh" 0.2 1
step "beamWeldFoam physics vs EB_3D_coarse heating and melting steps (Phase 6)" \
    bash "$GPUFV_ROOT/tests/run_beam_check.sh"
step "beamWeldFoam GPU step vs foamRun, melting restart, tight solvers (Phase 6)" \
    env TIGHT=1 bash "$GPUFV_ROOT/tests/run_beam_step.sh" 1
step "beamWeldFoam GPU from t = 0, 60 steps vs foamRun (Phase 6)" \
    bash "$GPUFV_ROOT/tests/run_beam_from0.sh"
step "1-D Stefan problem, foamRun and GPU vs the exact solution (Phase 6)" \
    bash "$GPUFV_ROOT/tests/run_stefan.sh"
step "Solid mode: cooling independent of solidModeMaxDeltaT (engine Δt in energy-only steps)" \
    bash "$GPUFV_ROOT/tests/run_solid_dt.sh"
step "Solid mode lean steps bitwise, leaving solid mode, write at end, active-window driver (2026-11-12)" \
    bash "$GPUFV_ROOT/tests/run_solid_fixes.sh"
step "Ray-traced laser heat source: energy balance, column and Fresnel checks, determinism" \
    bash "$GPUFV_ROOT/tests/run_rays.sh"
step "Ray report: escaped-power split; metal B's Fresnel epsilon (default bit-identical)" \
    bash "$GPUFV_ROOT/tests/run_rays_split.sh"
step "Metal budget report (bit-identical, conserved, patch sums vs phi); device memory by bucket" \
    bash "$GPUFV_ROOT/tests/run_metal_budget.sh"
step "Memory cuts bit-identical: shared boundary sets of operator results; GPUFV_FIELD_POOL" \
    bash "$GPUFV_ROOT/tests/run_field_pool.sh"
step "Sahoo dsigmadT (default and zero activity bit-identical, published values, metal B)" \
    bash "$GPUFV_ROOT/tests/run_marangoni_sahoo.sh"
step "Metal B: GPU from t = 0, 60 steps vs the CPU reference; speed-ups off vs on (Phase 9)" \
    bash "$GPUFV_ROOT/tools/metalB_reference/check_from0.sh" 60
step "Metal B: GPU step vs the CPU reference from a 1 ms melting state, tight solvers (Phase 9)" \
    env TIGHT=1 bash "$GPUFV_ROOT/tools/metalB_reference/check_restart.sh" \
    "$GPUFV_ROOT/reference/EB_3D_coarse_dissimilar_0.001" 0.001 1
step "Isolation" \
    "$GPUFV_ROOT/scripts/check_isolation.sh"

echo
if [ $status = 0 ]; then
    echo "ALL PASSED"
else
    echo "SOME CHECKS FAILED"
fi
exit $status
