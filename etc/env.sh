# gpuFV project-only environment.
#
#   source ~/gpuFV/etc/env.sh
#
# Source this only in shells used for gpuFV work. It never edits ~/.bashrc,
# the OpenFOAM installation or any global setting; closing the shell undoes it.
# The toolchain is created by scripts/setup_toolchain.sh.

if [ -n "${BASH_SOURCE[0]:-}" ]; then
    export GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
else
    export GPUFV_ROOT="$HOME/gpuFV"
fi

# OpenFOAM 13 (already sourced by ~/.bashrc in interactive shells). Its
# bashrc is not 'set -eu' safe, so relax those options while sourcing it.
if [ -z "${WM_PROJECT_DIR:-}" ] && [ -f /opt/openfoam13/etc/bashrc ]; then
    _gpufv_opts="$-"
    set +eu
    . /opt/openfoam13/etc/bashrc
    case "$_gpufv_opts" in *e*) set -e ;; esac
    case "$_gpufv_opts" in *u*) set -u ;; esac
    unset _gpufv_opts
fi

# Project-local toolchain (conda env with CUDA 12.4 + GCC 12 sysroot).
# Its lib directory is deliberately NOT added to LD_LIBRARY_PATH: gpuFV
# binaries find CUDA/AmgX libraries through their RUNPATH instead, so
# OpenFOAM and system tools in this shell keep their own libraries.
export GPUFV_TOOLCHAIN="$GPUFV_ROOT/third_party/conda"
export CUDA_HOME="$GPUFV_TOOLCHAIN"
export CUDAHOSTCXX="$GPUFV_TOOLCHAIN/bin/x86_64-conda-linux-gnu-g++"

# Project-local install prefixes
export GPUFV_THIRD_PARTY="$GPUFV_ROOT/third_party/install"
export GPUFV_PLATFORM="$GPUFV_ROOT/platforms/${WM_OPTIONS:-linux64GccDPInt32Opt}"
export GPUFV_LIBBIN="$GPUFV_PLATFORM/lib"
export GPUFV_APPBIN="$GPUFV_PLATFORM/bin"

_gpufv_prepend()
{
    # _gpufv_prepend VAR dir : prepend dir to colon list VAR if not present
    case ":${!1:-}:" in
        *":$2:"*) ;;
        *) export "$1"="$2${!1:+:${!1}}" ;;
    esac
}

# Only the curated wrappers (nvcc, cmake, ctest, ninja, compute-sanitizer,
# gpufv-python) and gpuFV's own binaries go on PATH
_gpufv_prepend PATH "$GPUFV_ROOT/third_party/wrappers"
_gpufv_prepend PATH "$GPUFV_APPBIN"

# GPUFV_ORACLE=1: run against the bitwise-oracle core library (no FMA)
if [ "${GPUFV_ORACLE:-0}" = 1 ]; then
    export GPUFV_CORE_LIBBIN="$GPUFV_PLATFORM-oracle/lib"
    _gpufv_prepend LD_LIBRARY_PATH "$GPUFV_CORE_LIBBIN"
else
    export GPUFV_CORE_LIBBIN="$GPUFV_LIBBIN"
fi

unset -f _gpufv_prepend
