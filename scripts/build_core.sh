#!/usr/bin/env bash
# Configure, build and test the gpuFV core with the project toolchain.
#
#   scripts/build_core.sh            # Release build in build/core
#   scripts/build_core.sh oracle     # bitwise-oracle build in build/core-oracle
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/etc/env.sh"

variant="${1:-release}"
case "$variant" in
    release) build="$GPUFV_ROOT/build/core";        oracle=OFF ;;
    oracle)  build="$GPUFV_ROOT/build/core-oracle"; oracle=ON ;;
    *) echo "Usage: $0 [release|oracle]" >&2; exit 2 ;;
esac

cmake -S "$GPUFV_ROOT" -B "$build" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$GPUFV_ROOT/cmake/GpuFvToolchain.cmake" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGPUFV_ORACLE="$oracle"

cmake --build "$build" --parallel "${GPUFV_JOBS:-4}"

ctest --test-dir "$build" --output-on-failure
