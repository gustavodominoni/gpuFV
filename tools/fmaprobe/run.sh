#!/usr/bin/env bash
# FMA-contraction probes (docs/fma-contraction.md): OpenFOAM's operators
# compiled like the OpenFOAM 13 package (g++ -O3 -march=x86-64-v3) against
# candidate fused forms written with explicit std::fma (-ffp-contract=off).
#
#   tools/fmaprobe/run.sh [probe...]   builds into build/probe and runs the
#                                      probes (default: loops fields krylov)
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"
set +u
source /opt/openfoam13/etc/bashrc > /dev/null 2>&1 || true
set -u

out="$root/build/probe"
mkdir -p "$out"
cd "$out"

FL="-std=c++14 -m64 -DWM_DP -DWM_LABEL_SIZE=32 -DNoRepository
    -I$FOAM_SRC/OpenFOAM/lnInclude -I$FOAM_SRC/OSspecific/POSIX/lnInclude"

for p in ${*:-loops fields krylov}; do
    g++ $FL -O3 -march=x86-64-v3 -c "$here/${p}_of.C" -o ${p}_of.o
    g++ $FL -O2 -ffp-contract=off -c "$here/${p}_main.C" -o ${p}_main.o
    g++ ${p}_of.o ${p}_main.o -o probe_$p \
        -L"$FOAM_LIBBIN" -lOpenFOAM -Wl,-rpath,"$FOAM_LIBBIN"
    echo "== $p"
    ./probe_$p
done
