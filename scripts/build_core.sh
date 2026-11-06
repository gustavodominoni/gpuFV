#!/usr/bin/env bash
# Configure, build and test the gpuFV core with the project toolchain.
#
#   scripts/build_core.sh            # Release build in build/core
#   scripts/build_core.sh oracle     # bitwise-oracle build in build/core-oracle
#
# GPUFV_CUDA_ARCHS selects the GPU architecture (default 89 = Ada; 86 = Ampere, 75 = Turing), the same
# variable scripts/build_amgx.sh uses. It is passed on every configure, so it also updates an existing build.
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
    -DCMAKE_CUDA_ARCHITECTURES="${GPUFV_CUDA_ARCHS:-89}" \
    -DGPUFV_ORACLE="$oracle"

cmake --build "$build" --parallel "${GPUFV_JOBS:-4}"

ctest --test-dir "$build" --output-on-failure
