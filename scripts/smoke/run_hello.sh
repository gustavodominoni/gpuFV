#!/usr/bin/env bash
# Compile and run the CUDA toolchain smoke test with the project toolchain.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/etc/env.sh"

out="$GPUFV_ROOT/build/smoke"
mkdir -p "$out"

nvcc -std=c++17 -O2 -arch=sm_${GPUFV_CUDA_ARCHS:-89} --extended-lambda \
    -ccbin "$CUDAHOSTCXX" \
    -Xlinker -rpath -Xlinker "$CUDA_HOME/lib" \
    -o "$out/hello" "$GPUFV_ROOT/scripts/smoke/hello.cu"

"$out/hello"
