#!/usr/bin/env bash
# Build NVIDIA AmgX into ~/gpuFV/third_party/install with the project
# toolchain (single GPU, no MPI, sm_89 by default).
#
#   scripts/build_amgx.sh            # uses GPUFV_AMGX_JOBS (default 3)
#
# nvcc processes compiling AmgX can each take several GB of RAM; WSL sees
# ~7 GB, so parallelism is kept low by default.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/etc/env.sh"

AMGX_TAG="${GPUFV_AMGX_TAG:-v2.5.0}"
CUDA_ARCHS="${GPUFV_CUDA_ARCHS:-89}"
JOBS="${GPUFV_AMGX_JOBS:-3}"

SRC="$GPUFV_ROOT/third_party/src/AMGX"
BUILD="$GPUFV_ROOT/build/amgx"

if [ ! -d "$SRC/.git" ]; then
    git clone --depth 1 --branch "$AMGX_TAG" --recursive \
        https://github.com/NVIDIA/AMGX.git "$SRC"
fi

cmake -S "$SRC" -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$GPUFV_TOOLCHAIN/bin/x86_64-conda-linux-gnu-gcc" \
    -DCMAKE_CXX_COMPILER="$GPUFV_TOOLCHAIN/bin/x86_64-conda-linux-gnu-g++" \
    -DCMAKE_CUDA_COMPILER="$GPUFV_TOOLCHAIN/bin/nvcc" \
    -DCMAKE_CUDA_HOST_COMPILER="$CUDAHOSTCXX" \
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS" \
    -DCUDA_ARCH="$CUDA_ARCHS" \
    -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -DCMAKE_NO_MPI=ON \
    -DCMAKE_INSTALL_PREFIX="$GPUFV_THIRD_PARTY" \
    -DCMAKE_INSTALL_RPATH="$CUDA_HOME/lib;$GPUFV_THIRD_PARTY/lib" \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON

cmake --build "$BUILD" --parallel "$JOBS"
cmake --install "$BUILD"

echo "AmgX $AMGX_TAG installed in $GPUFV_THIRD_PARTY"
