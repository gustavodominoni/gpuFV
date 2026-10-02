#!/usr/bin/env bash
# AmgX smoke test: solve the example matrix shipped with AmgX using a
# preconditioned Krylov configuration similar to what gpuFV will use for
# the pressure equation.
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/etc/env.sh"

exe="$GPUFV_THIRD_PARTY/lib/examples/amgx_capi"
config="$GPUFV_THIRD_PARTY/lib/configs/${1:-PCG_AGGREGATION_JACOBI.json}"

# SPD 7-point Poisson system (like the pressure equation), 64^3 unknowns
matrix="$GPUFV_ROOT/build/smoke/poisson64.mtx"
mkdir -p "$(dirname "$matrix")"
if [ ! -f "$matrix" ]; then
    gpufv-python "$GPUFV_ROOT/scripts/smoke/make_poisson_mtx.py" 64 "$matrix"
fi

echo "ldd check:"
ldd "$GPUFV_THIRD_PARTY/lib/libamgxsh.so" | grep -E 'not found|cusparse|cublas|cudart' || true

"$exe" -m "$matrix" -c "$config"
