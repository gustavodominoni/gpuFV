#!/usr/bin/env bash
# Device memory cuts that must not change a bit (2026-11-13):
#   - operator results share one read-only boundary set (the default;
#     GPUFV_SHARED_BCS=0 gives each its own, as before);
#   - GPUFV_FIELD_POOL=1: one-use results give their memory back after their
#     last use (Engine::releaseField) and share it; =2 also fills a re-made
#     field with NaN, so a read before the operator writes it shows.
# EB_3D_coarse_dissimilar at its 1 ms melting state, to the next write:
#   old     GPUFV_SHARED_BCS=0             (the tree before these cuts)
#   def     defaults
#   pool    GPUFV_FIELD_POOL=1
#   nan     GPUFV_FIELD_POOL=2
#   old0    GPUFV_SHARED_BCS=0 GPUFV_SPEEDUP=0
#   pool0   GPUFV_FIELD_POOL=2 GPUFV_SPEEDUP=0   (the unfused operator paths)
# Gates: def, pool and nan = old, and pool0 = old0: every written file bit for
# bit; device bytes: def < old, pool < def (engine_fields.json).
# About 2-3 min.
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

ref="$GPUFV_ROOT/reference/EB_3D_coarse_dissimilar_0.001"
work="$GPUFV_ROOT/build/field_pool"
[ -d "$ref/0.001" ] || { echo "run_field_pool: $ref/0.001 not found"; exit 1; }

rm -rf "$work"
mkdir -p "$work"

# run <name> [VAR=value]...
run()
{
    local c="$work/$1"
    shift
    mkdir -p "$c"
    ln -s "$ref/constant" "$c/constant"
    cp -r "$ref/0.001" "$c/"
    cp -r "$ref/system" "$c/system"
    foamDictionary "$c/system/controlDict" -entry startFrom -set startTime > /dev/null
    foamDictionary "$c/system/controlDict" -entry startTime -set 0.001 > /dev/null
    foamDictionary "$c/system/controlDict" -entry writeControl -set timeStep > /dev/null
    foamDictionary "$c/system/controlDict" -entry writeInterval -set 5 > /dev/null
    foamDictionary "$c/system/controlDict" -entry stopAt -set nextWrite > /dev/null
    foamDictionary "$c/system/controlDict" -entry endTime -set 1 > /dev/null
    (cd "$c" && env "$@" gpuFVRun -case . -solver beamWeldFoam > log.gpuFVRun 2>&1) || {
        echo "gpuFVRun failed ($(basename "$c")):"; grep -E 'gpuFV|rror|released' "$c/log.gpuFVRun" | tail -12
        tail -5 "$c/log.gpuFVRun"; return 1; }
}

status=0
run old   GPUFV_SHARED_BCS=0 GPUFV_FIELD_POOL=0 || status=1
run def   GPUFV_FIELD_POOL=0 || status=1
run pool  GPUFV_FIELD_POOL=1 || status=1
run nan   GPUFV_FIELD_POOL=2 || status=1
run old0  GPUFV_SHARED_BCS=0 GPUFV_FIELD_POOL=0 GPUFV_SPEEDUP=0 || status=1
run pool0 GPUFV_FIELD_POOL=2 GPUFV_SPEEDUP=0 || status=1
[ $status = 0 ] || { echo "run_field_pool: FAILED (a run failed)"; exit 1; }

# same <a> <b>
same()
{
    local a="$work/$1" b="$work/$2" t n=0 nd=0
    t=$(cd "$a" && ls -d [0-9]* | sort -g | tail -1)
    [ "$t" != 0.001 ] || { echo "FAIL $1 wrote no time"; status=1; return; }
    for f in $(cd "$a/$t" && ls)
    do
        [ -f "$a/$t/$f" ] || continue
        n=$((n+1))
        cmp -s "$a/$t/$f" "$b/$t/$f" || { echo "  $1 vs $2: $f DIFFERS"; nd=$((nd+1)); }
    done
    if [ $nd = 0 ] && [ $n -gt 0 ]
    then
        echo "PASS $2 = $1 bit for bit ($n files at t = $t, $(grep -c '^Time = ' "$b/log.gpuFVRun") steps)"
    else
        echo "FAIL $2 vs $1: $nd of $n files differ"; status=1
    fi
}
same old def
same old pool
same old nan
same old0 pool0

python3 - "$work" <<'EOF' || status=1
import json, sys
from pathlib import Path

work = Path(sys.argv[1])
ok = True

def gate(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok &= bool(cond)

d = {c: json.loads((work / c / "gpuFV" / "engine_fields.json").read_text()) for c in ("old", "def", "pool", "nan")}
n = d["old"]["n_cells"]
for c, x in d.items():
    b = x["device_bytes_by_bucket"]
    print(f"{c:5s} {x['device_bytes_allocated']/1e6:8.1f} MB = {x['device_bytes_allocated']/n:6.0f} B/cell;  "
          + ", ".join(f"{k} {v/n:.0f}" for k, v in sorted(b.items(), key=lambda kv: -kv[1]) if v))
A = {c: x["device_bytes_allocated"] for c, x in d.items()}
gate(A["def"] < A["old"], f"shared boundary sets: {(A['old']-A['def'])/1e6:.1f} MB less ({(A['old']-A['def'])/n:.0f} B/cell, "
                           f"{100*(A['old']-A['def'])/A['old']:.1f} %)")
gate(A["pool"] < A["def"], f"field pool: {(A['def']-A['pool'])/1e6:.1f} MB less again ({(A['def']-A['pool'])/n:.0f} B/cell, "
                            f"{100*(A['def']-A['pool'])/A['old']:.1f} % of old)")
gate("GPUFV_FIELD_POOL 1" in (work / "pool" / "log.gpuFVRun").read_text(), "the pool run logs the switch")
sys.exit(0 if ok else 1)
EOF

if [ $status = 0 ]; then echo "run_field_pool: ALL PASSED"; else echo "run_field_pool: FAILED"; fi
exit $status
