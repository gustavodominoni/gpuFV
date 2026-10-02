#!/usr/bin/env bash
# Install the gpuFV CUDA toolchain entirely inside ~/gpuFV/third_party.
#
# No sudo, no system packages, no changes to ~/.bashrc: a static micromamba
# binary creates a project-local conda environment with
#   - CUDA 12.4 (matches the Windows driver 552.74; WSL provides libcuda)
#   - conda-forge GCC 12 with its own glibc sysroot (avoids the CUDA math
#     header conflict with the system glibc 2.43; conda's nvcc 12.4 pins
#     its host compiler below GCC 13)
#   - cmake, ninja, Catch2, Python + numpy for tooling
#
#   scripts/setup_toolchain.sh
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="$GPUFV_ROOT/third_party"
MAMBA_BIN="$TP/bin/micromamba"
ENV_PREFIX="$TP/conda"
CUDA_VERSION="${GPUFV_CUDA_VERSION:-12.4}"

# Keep every micromamba file (package cache, config) inside third_party
export MAMBA_ROOT_PREFIX="$TP/mamba"
export CONDARC="$TP/mamba/.condarc"
export MAMBARC="$TP/mamba/.mambarc"
mkdir -p "$TP/bin" "$MAMBA_ROOT_PREFIX"
touch "$CONDARC" "$MAMBARC"

if [ ! -x "$MAMBA_BIN" ]; then
    echo "Downloading micromamba"
    # Plain static binary (the .tar.bz2 variant needs bzip2, not installed)
    curl -fsSL -o "$MAMBA_BIN" \
        https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64
    chmod +x "$MAMBA_BIN"
fi
"$MAMBA_BIN" --version

if [ ! -d "$ENV_PREFIX/conda-meta" ]; then
    echo "Creating toolchain environment at $ENV_PREFIX (CUDA $CUDA_VERSION)"
    "$MAMBA_BIN" create -y -p "$ENV_PREFIX" \
        --override-channels -c conda-forge \
        "cuda-version=$CUDA_VERSION" \
        cuda-nvcc cuda-cudart-dev cuda-cccl cuda-nvtx-dev \
        cuda-sanitizer-api cuda-cupti-dev \
        libcusparse-dev libcublas-dev libcusolver-dev libcurand-dev \
        "gcc_linux-64=12" "gxx_linux-64=12" \
        cmake ninja make catch2 \
        python=3.12 numpy
else
    echo "Toolchain environment already present at $ENV_PREFIX"
fi

# Header-only JSON library for the session layer (MIT license)
JSON_HPP="$TP/install/include/nlohmann/json.hpp"
if [ ! -f "$JSON_HPP" ]; then
    mkdir -p "$(dirname "$JSON_HPP")"
    curl -fsSL -o "$JSON_HPP" \
        https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp
fi

# Wrapper commands: the only toolchain entries put on PATH by etc/env.sh.
# The conda bin directory itself is never put on PATH (it would shadow the
# system make, python3, openssl, ... used by OpenFOAM).
WRAP_DIR="$TP/wrappers"
mkdir -p "$WRAP_DIR"
for tool in nvcc cmake ctest ninja compute-sanitizer; do
    printf '#!/bin/sh\nexec "%s/bin/%s" "$@"\n' "$ENV_PREFIX" "$tool" \
        > "$WRAP_DIR/$tool"
done
printf '#!/bin/sh\nexec "%s/bin/python3" "$@"\n' "$ENV_PREFIX" \
    > "$WRAP_DIR/gpufv-python"
chmod +x "$WRAP_DIR"/*

echo "Done. Use: source $GPUFV_ROOT/etc/env.sh"
