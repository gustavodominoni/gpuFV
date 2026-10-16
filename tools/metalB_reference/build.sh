#!/usr/bin/env bash
# Builds the metal-B CPU reference (libbeamWeldFoamMetalB.so) from the
# sources tools/metalB_reference/make_source.sh exported, into this tree's
# platforms/lib. The sources must still match SOURCE.md5 (PR #4, renamed).
#
#   tools/metalB_reference/build.sh
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"
ref="$GPUFV_ROOT/reference/beamWeldFoam-metalB-f6c23dc"
src="$ref/applications/solvers/beamWeldFoam"

[ -f "$ref/SOURCE.md5" ] || { echo "build: run make_source.sh first"; exit 1; }
(cd "$src" && md5sum --quiet -c "$ref/SOURCE.md5") \
    || { echo "build: the sources differ from PR #4 f6c23dc (renamed)"; exit 1; }

echo "build: wmake in $src -> $GPUFV_LIBBIN"
(cd "$src" && wmake > "$ref/log.wmake" 2>&1) \
    || { echo "build: wmake failed:"; tail -40 "$ref/log.wmake"; exit 1; }
grep -iE 'warning|error' "$ref/log.wmake" | head -20 || true
ls -l "$GPUFV_LIBBIN/libbeamWeldFoamMetalB.so"
