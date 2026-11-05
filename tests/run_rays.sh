#!/usr/bin/env bash
# The ray-traced laser heat source (MELTING HS_model rayTracing) on
# EB_3D_coarse at t = 0 (flat metal surface), one GPU step per run:
#   col    the default column model (the reference deposit)
#   rayA1  rays, constant absorptivity 1, no reflections
#   rayF   rays, Fresnel epsilon 0.25, run twice (rayF, rayF2)
# Gates:
#   - every ray run: absorbed + escaped + lost = Q within 1e-5 Q (the log
#     line prints 6 digits), lost <= 1e-6 Q;
#   - rayA1: the logged absorbed power equals the integral of sourceTerm,
#     and is within 2 % of the column model's integral;
#   - rayF: absorbed / rayA1's absorbed within 1.5 % of the Fresnel
#     normal-incidence absorptivity 4e/((1+e)^2+1) = 0.3902;
#   - rayF and rayF2: every written file bit-identical (deterministic);
#   - rayF: rayPaths.vtk written at the write, with rays, and
#     rayPaths.vtk.series in the case.
# About 1-2 min (4 GPU steps on 0.36 M cells, plus startup).
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

ref="$GPUFV_ROOT/reference/EB_3D_coarse_dump"
work="$GPUFV_ROOT/build/rays"
[ -d "$ref/0" ] || { echo "run_rays: $ref/0 not found"; exit 1; }

rm -rf "$work"
mkdir -p "$work"

# case <name> [MELTING key value]...
make_case()
{
    local c="$work/$1"
    shift
    mkdir -p "$c"
    ln -s "$ref/constant" "$c/constant"
    cp -r "$ref/0" "$c/"
    cp -r "$GPUFV_ROOT/cases/EB_3D_coarse/system" "$c/"
    foamDictionary "$c/system/controlDict" -entry startFrom -set startTime > /dev/null
    foamDictionary "$c/system/controlDict" -entry startTime -set 0 > /dev/null
    foamDictionary "$c/system/controlDict" -entry writeControl -set timeStep > /dev/null
    foamDictionary "$c/system/controlDict" -entry writeInterval -set 1 > /dev/null
    foamDictionary "$c/system/controlDict" -entry stopAt -set nextWrite > /dev/null
    while [ $# -gt 0 ]
    do
        foamDictionary "$c/system/fvSolution" -entry "MELTING/$1" -add "$2" > /dev/null
        shift 2
    done
}

make_case col
make_case rayA1 HS_model rayTracing HS_rayReportInterval 1 \
    HS_rayAbsorption constant HS_absorptivity 1 HS_rayMaxReflections 0
make_case rayF HS_model rayTracing HS_rayReportInterval 1 \
    HS_fresnelEpsilon 0.25
cp -a "$work/rayF" "$work/rayF2"

for c in col rayA1 rayF rayF2
do
    (cd "$work/$c" && gpuFVRun -case . -solver beamWeldFoam > log.gpuFVRun 2>&1) || {
        echo "gpuFVRun failed ($c):"; tail -30 "$work/$c/log.gpuFVRun"; exit 1; }
    t=$(cd "$work/$c" && ls -d [0-9]* | sort -g | tail -1)
    [ "$t" != 0 ] || { echo "run_rays: $c wrote no time"; exit 1; }
    foamPostProcess -case "$work/$c" -func "volIntegrate(sourceTerm)" -time "$t" \
        > "$work/$c/log.volIntegrate" 2>&1
    echo "$c: t = $t; $(grep -m1 -E 'ray tracing on' "$work/$c/log.gpuFVRun" || echo 'column model')"
done

status=0
t=$(cd "$work/rayF" && ls -d [0-9]* | sort -g | tail -1)
nd=0
for f in $(cd "$work/rayF/$t" && ls)
do
    [ -f "$work/rayF/$t/$f" ] || continue
    cmp -s "$work/rayF/$t/$f" "$work/rayF2/$t/$f" || { echo "  rayF vs rayF2: $f DIFFERS"; nd=$((nd+1)); }
done
if [ $nd = 0 ]
then
    echo "PASS deterministic: rayF and rayF2 bit-identical ($(cd "$work/rayF/$t" && ls | wc -l) files)"
else
    echo "FAIL deterministic: $nd files differ"; status=1
fi

python3 - "$work" "$t" <<'EOF' || status=1
import re, sys
from pathlib import Path

work, t = Path(sys.argv[1]), sys.argv[2]
ok = True

def gate(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok &= bool(cond)

def rays(c):
    """The last 'beam rays' line: Q, absorbed, escaped, lost [W]."""
    pat = re.compile(r"gpuFV: beam rays at t = \S+: (\S+) W in \d+ rays: absorbed (\S+) W, "
                     r"escaped (\S+) W, lost (\S+) W")
    m = [pat.search(l) for l in (work / c / "log.gpuFVRun").read_text().splitlines()]
    m = [x for x in m if x]
    if not m:
        sys.exit(f"FAIL no beam rays line in {c}/log.gpuFVRun")
    return [float(v) for v in m[-1].groups()]

def integral(c):
    txt = (work / c / "log.volIntegrate").read_text()
    m = re.findall(r"of sourceTerm = (\S+)", txt)
    if not m:
        sys.exit(f"FAIL no volIntegrate result in {c}/log.volIntegrate")
    return float(m[-1])

col = integral("col")
print(f"column model: integral of sourceTerm {col:.6g} W")
for c in ("rayA1", "rayF", "rayF2"):
    Q, a, e, l = rays(c)
    print(f"{c}: Q {Q:.6g} W, absorbed {a:.6g}, escaped {e:.6g}, lost {l:.3g}")
    gate(abs(a + e + l - Q) <= 1e-5 * Q and abs(l) <= 1e-6 * Q, f"{c} energy balance")

Q, a1, _, _ = rays("rayA1")
i1 = integral("rayA1")
gate(abs(i1 - a1) <= 1e-5 * a1, f"rayA1 logged absorbed {a1:.6g} W = integral of sourceTerm {i1:.6g} W")
gate(abs(a1 / col - 1) <= 0.02, f"rayA1 absorbed / column deposit = {a1 / col:.4f} (within 2 %)")

_, aF, _, _ = rays("rayF")
eps = 0.25
A0 = 4 * eps / ((1 + eps) ** 2 + 1)
gate(abs(aF / a1 / A0 - 1) <= 0.015,
     f"rayF absorbed / rayA1 absorbed = {aF / a1:.4f}, Fresnel normal incidence {A0:.4f} (within 1.5 %)")

vtk = work / "rayF" / t / "rayPaths.vtk"
series = work / "rayF" / "rayPaths.vtk.series"
n = 0
if vtk.is_file():
    m = re.search(r"^LINES (\d+)", vtk.read_text(), re.M)
    n = int(m.group(1)) if m else 0
gate(n > 0 and series.is_file(), f"rayF rayPaths.vtk with {n} rays, rayPaths.vtk.series present")
sys.exit(0 if ok else 1)
EOF

if [ $status = 0 ]; then echo "run_rays: ALL PASSED"; else echo "run_rays: FAILED"; fi
exit $status
