#!/usr/bin/env bash
# Solid mode's time step: cooling must not depend on solidModeMaxDeltaT.
# EB_3D_coarse from the molten state at t = 0.059 (reference/EB_3D_coarse_melt),
# beam off (HS_Q 0), solid mode from the start (solidModeStart 0.059: one full
# step, then energy only), 2 ms of cooling with solidModeMaxDeltaT 1e-5 (A) and
# 1e-4 (B). Before the fix (2026-11-11) the engine kept the full step's Δt in
# solid mode, so B barely cooled; now A and B agree to the Euler time error.
#
#   tests/run_solid_dt.sh [binaries dir with bin/ lib/ (default: the install)]
#
# Gate: in the metal (alpha > 0.5), max |T_B - T_A| < 5 % of max |T_A - T_start|.
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"
bins="${1:-}"
RUN="gpuFVRun"
if [ -n "$bins" ]; then
    RUN="env LD_LIBRARY_PATH=$bins/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} $bins/bin/gpuFVRun"
fi

ref="$GPUFV_ROOT/reference/EB_3D_coarse_melt"
t0=0.059
t1=0.061
work="$GPUFV_ROOT/build/solid_dt${bins:+_$(basename "$bins")}"
[ -d "$ref/$t0" ] || { echo "run_solid_dt: $ref/$t0 not found"; exit 1; }
rm -rf "$work"

for c in A:1e-5 B:1e-4; do
    n=${c%%:*}; dt=${c#*:}
    d="$work/$n"
    mkdir -p "$d"
    ln -s "$ref/constant" "$d/constant"
    cp -r "$ref/$t0" "$d/"
    cp -r "$GPUFV_ROOT/cases/EB_3D_coarse/system" "$d/"
    sed -i -E 's/^(\s*HS_Q\s+)[^;]*;/\10;/' "$d/system/fvSolution"
    sed -i -E "/^\s*MELTING/,/^\}/ s/^\}/solidMode yes;\nsolidModeStart $t0;\nsolidModeMaxDeltaT $dt;\n}/" \
        "$d/system/fvSolution"
    sed -i -E "s/^(\s*startFrom\s+)[^;]*;/\1latestTime;/; s/^(\s*endTime\s+)[^;]*;.*/\1$t1;/; \
s/^(\s*writeInterval\s+)[^;]*;.*/\10.001;/; \
s/^(\s*writeFormat\s+)[^;]*;/\1ascii;/; s/^(\s*writePrecision\s+)[^;]*;/\1 17;/" "$d/system/controlDict"
    grep -qE '^\s*solidModeMaxDeltaT' "$d/system/fvSolution" || { echo "solid mode keys not set"; exit 1; }
    echo "run_solid_dt: $n, solidModeMaxDeltaT $dt"
    (cd "$d" && $RUN -case . -solver beamWeldFoam > log.gpuFVRun 2>&1) || {
        echo "gpuFVRun failed:"; tail -30 "$d/log.gpuFVRun"; exit 1; }
    grep -m1 'solid mode from' "$d/log.gpuFVRun" || { echo "no solid mode in $n"; exit 1; }
    echo "  steps $(grep -c '^Time = ' "$d/log.gpuFVRun"), last $(ls -d "$d"/[0-9]* | xargs -n1 basename | sort -g | tail -1)"
done

foamFormatConvert -case "$work/A" -time $t0 > /dev/null 2>&1 || true
python3 - "$work" "$t0" "$t1" <<'EOF'
import re, sys, os
import numpy as np
work, t0, t1 = sys.argv[1:4]

def read(case, t, f):
    p = f"{work}/{case}/{t}/{f}"
    s = open(p).read()
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\((.*?)\)\s*;", s, re.S)
    if m:
        return np.array(m.group(2).split(), float)
    m = re.search(r"internalField\s+uniform\s+([-\d.eE+]+)", s)
    return float(m.group(1))

last = lambda c: sorted((d for d in os.listdir(f"{work}/{c}") if re.fullmatch(r"[\d.e-]+", d)), key=float)[-1]
tA, tB = last("A"), last("B")
T0 = read("A", t0, "Temperature"); a = read("A", t0, "alpha.phase1")
TA = read("A", tA, "Temperature"); TB = read("B", tB, "Temperature")
m = a > 0.5
dA = np.abs(TA - T0)[m].max(); dB = np.abs(TB - T0)[m].max(); dAB = np.abs(TB - TA)[m].max()
print(f"t {t0} -> A {tA}, B {tB}; metal cells {m.sum()}")
print(f"peak T: start {T0[m].max():.1f}  A {TA[m].max():.1f}  B {TB[m].max():.1f} K")
print(f"max |T - T_start|: A {dA:.2f} K, B {dB:.2f} K;  max |T_B - T_A| {dAB:.2f} K ({100*dAB/dA:.1f} % of A's change)")
ok = tA == tB and dAB < 0.05 * dA
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
EOF
