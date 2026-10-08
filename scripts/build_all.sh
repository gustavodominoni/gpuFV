#!/usr/bin/env bash
# Build everything: core (CMake, release + oracle), session library and
# apps (wmake, against the system OpenFOAM 13). All outputs stay in
# ~/gpuFV/platforms.
#
#   scripts/build_all.sh [--no-oracle]
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

"$GPUFV_ROOT/scripts/build_core.sh" release
if [ "${1:-}" != "--no-oracle" ]; then
    "$GPUFV_ROOT/scripts/build_core.sh" oracle
fi

mkdir -p "$GPUFV_LIBBIN" "$GPUFV_APPBIN"

# wmake builds with the system g++ (as OpenFOAM); it needs the core library
# in $GPUFV_LIBBIN, which the release core build provides
wmake -j "${GPUFV_JOBS:-4}" libso "$GPUFV_ROOT/session"
wmake "$GPUFV_ROOT/apps/gpuFVRun"
wmake "$GPUFV_ROOT/apps/gpuFVOracle"
wmake libso "$GPUFV_ROOT/apps/gpuFVDump"
wmake "$GPUFV_ROOT/apps/gpuFVSolveDump"
wmake "$GPUFV_ROOT/apps/gpuFVBeamCheck"

echo "Built: $(ls "$GPUFV_LIBBIN") $(ls "$GPUFV_APPBIN")"
