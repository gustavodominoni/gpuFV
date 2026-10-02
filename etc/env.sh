# gpuFV project-only environment.
#
#   source ~/gpuFV/etc/env.sh
#
# Source this only in shells used for gpuFV work. It never edits ~/.bashrc,
# the OpenFOAM installation or any global setting; closing the shell undoes it.

if [ -n "${BASH_SOURCE[0]:-}" ]; then
    export GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
else
    export GPUFV_ROOT="$HOME/gpuFV"
fi

# OpenFOAM 13 (already sourced by ~/.bashrc in interactive shells)
if [ -z "${WM_PROJECT_DIR:-}" ] && [ -f /opt/openfoam13/etc/bashrc ]; then
    . /opt/openfoam13/etc/bashrc
fi

# CUDA toolkit: newest side-by-side /usr/local/cuda-12.* install, unless the
# caller already chose one with CUDA_HOME
if [ -z "${CUDA_HOME:-}" ]; then
    for d in $(ls -d /usr/local/cuda-12.* 2>/dev/null | sort -V -r); do
        if [ -x "$d/bin/nvcc" ]; then
            export CUDA_HOME="$d"
            break
        fi
    done
fi

# Host compiler for nvcc (CUDA 12.4 supports GCC <= 13; system default is 15)
if [ -z "${CUDAHOSTCXX:-}" ]; then
    for c in g++-13 g++-14; do
        if command -v "$c" > /dev/null 2>&1; then
            export CUDAHOSTCXX="$(command -v "$c")"
            break
        fi
    done
fi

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

[ -n "${CUDA_HOME:-}" ] && _gpufv_prepend PATH "$CUDA_HOME/bin"
[ -n "${CUDA_HOME:-}" ] && _gpufv_prepend LD_LIBRARY_PATH "$CUDA_HOME/lib64"
_gpufv_prepend PATH "$GPUFV_APPBIN"
_gpufv_prepend LD_LIBRARY_PATH "$GPUFV_THIRD_PARTY/lib"
_gpufv_prepend LD_LIBRARY_PATH "$GPUFV_LIBBIN"

# Python tooling venv (created on demand)
if [ -f "$GPUFV_ROOT/.venv/bin/activate" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
    . "$GPUFV_ROOT/.venv/bin/activate"
fi

unset -f _gpufv_prepend
