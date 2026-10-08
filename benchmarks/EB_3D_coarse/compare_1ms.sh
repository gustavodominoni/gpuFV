#!/usr/bin/env bash
# Compare the GPU's 0.059 (run_gpu_1ms.sh) with the user's CPU 0.059:
# melt-pool metrics (tools/meltpool.py) and field differences.
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

end="${1:-0.059}"
work="$GPUFV_ROOT/build/eb_1ms"
[ -d "$work/gpu/$end" ] || { echo "compare_1ms: $work/gpu/$end not found"; exit 1; }

for d in gpu cpu; do
    foamDictionary -case "$work/$d" system/controlDict \
        -entry writeFormat -set ascii > /dev/null
    foamDictionary -case "$work/$d" system/controlDict \
        -entry writePrecision -set 17 > /dev/null
    foamFormatConvert -case "$work/$d" -time "$end" > "$work/$d/log.convert" 2>&1
done
postProcess -case "$work/cpu" -func writeCellCentres -time "$end" \
    > "$work/cpu/log.writeCellCentres" 2>&1

python3 "$GPUFV_ROOT/tools/meltpool.py" "$work/cpu/$end/C" \
    "$work/cpu/$end" "$work/gpu/$end" --label "CPU (user's 6-rank run)" \
    --label "GPU (restart from 0.058)"

python3 "$GPUFV_ROOT/tests/compare_fields.py" "$work/cpu/$end" "$work/gpu/$end" \
    alpha.phase1 Temperature epsilon1 U p_rgh \
    --tolerance 1e300 --field-scale \
    --label "1 ms of melting: CPU vs GPU at t = $end (report)" || true
