#!/usr/bin/env bash
# The ray report's escaped-power split, and metal B's own Fresnel epsilon
# (MELTING HS_fresnelEpsilonB), one GPU step per run.
# One metal, EB_3D_coarse at t = 0 (as tests/run_rays.sh):
#   one      rays, Fresnel epsilon 0.25
#   oneKeys  the same with HS_fresnelEpsilonB 0.4 and HS_rayReportBand
# Two metals, EB_3D_coarse_dissimilar at its 1 ms melting state:
#   mb       rays, Fresnel epsilon 0.25
#   mbSame   the same with HS_fresnelEpsilonB 0.25 and HS_rayReportBand
#   mbB      HS_fresnelEpsilonB 0.5
#   mbAll    HS_fresnelEpsilon 0.5 (both metals)
# Gates:
#   - every run: launch side + far side direct + far side reflected + sides
#     = escaped within 1e-5 Q (the log prints 6 digits); the first report
#     line is there in its old form; the band's power <= far side direct;
#   - oneKeys = one and mbSame = mb, every written file bit for bit (the new
#     keys do not change the trace unless epsilon B differs with metal B);
#     oneKeys logs that HS_fresnelEpsilonB is not used;
#   - two metals: 0 < absorbed in metal B < absorbed; mbB logs the blend,
#     and absorbed(mb) < absorbed(mbB) < absorbed(mbAll), absorbed in metal
#     B larger in mbB than in mb.
# About 2-3 min.
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

ref1="$GPUFV_ROOT/reference/EB_3D_coarse_dump"
ref2="$GPUFV_ROOT/reference/EB_3D_coarse_dissimilar_0.001"
work="$GPUFV_ROOT/build/rays_split"
[ -d "$ref1/0" ] || { echo "run_rays_split: $ref1/0 not found"; exit 1; }
[ -d "$ref2/0.001" ] || { echo "run_rays_split: $ref2/0.001 not found"; exit 1; }

rm -rf "$work"
mkdir -p "$work"

# case <name> <reference> <start time> <system directory> [MELTING key value]...
make_case()
{
    local c="$work/$1" ref="$2" t0="$3" sys="$4"
    shift 4
    mkdir -p "$c"
    ln -s "$ref/constant" "$c/constant"
    cp -r "$ref/$t0" "$c/"
    cp -r "$sys" "$c/system"
    foamDictionary "$c/system/controlDict" -entry startFrom -set startTime > /dev/null
    foamDictionary "$c/system/controlDict" -entry startTime -set "$t0" > /dev/null
    foamDictionary "$c/system/controlDict" -entry writeControl -set timeStep > /dev/null
    foamDictionary "$c/system/controlDict" -entry writeInterval -set 1 > /dev/null
    foamDictionary "$c/system/controlDict" -entry stopAt -set nextWrite > /dev/null
    foamDictionary "$c/system/controlDict" -entry endTime -set 1 > /dev/null
    foamDictionary "$c/system/fvSolution" -entry MELTING/HS_model -add rayTracing > /dev/null
    foamDictionary "$c/system/fvSolution" -entry MELTING/HS_rayReportInterval -add 1 > /dev/null
    while [ $# -gt 0 ]
    do
        if foamDictionary "$c/system/fvSolution" -entry "MELTING/$1" -value > /dev/null 2>&1
        then
            foamDictionary "$c/system/fvSolution" -entry "MELTING/$1" -set "$2" > /dev/null
        else
            foamDictionary "$c/system/fvSolution" -entry "MELTING/$1" -add "$2" > /dev/null
        fi
        shift 2
    done
}

sys1="$GPUFV_ROOT/cases/EB_3D_coarse/system"
sys2="$ref2/system"
make_case one     "$ref1" 0     "$sys1" HS_fresnelEpsilon 0.25
make_case oneKeys "$ref1" 0     "$sys1" HS_fresnelEpsilon 0.25 HS_fresnelEpsilonB 0.4 HS_rayReportBand 1e-4
make_case mb      "$ref2" 0.001 "$sys2" HS_fresnelEpsilon 0.25
make_case mbSame  "$ref2" 0.001 "$sys2" HS_fresnelEpsilon 0.25 HS_fresnelEpsilonB 0.25 HS_rayReportBand 1e-4
make_case mbB     "$ref2" 0.001 "$sys2" HS_fresnelEpsilon 0.25 HS_fresnelEpsilonB 0.5
make_case mbAll   "$ref2" 0.001 "$sys2" HS_fresnelEpsilon 0.5

for c in one oneKeys mb mbSame mbB mbAll
do
    (cd "$work/$c" && gpuFVRun -case . -solver beamWeldFoam > log.gpuFVRun 2>&1) || {
        echo "gpuFVRun failed ($c):"; tail -30 "$work/$c/log.gpuFVRun"; exit 1; }
done

status=0
# same <a> <b>: every file of the written time bit-identical
same()
{
    local a="$work/$1" b="$work/$2" t nd=0 n=0
    t=$(cd "$a" && ls -d [0-9]* | sort -g | tail -1)
    for f in $(cd "$a/$t" && ls)
    do
        [ -f "$a/$t/$f" ] || continue
        n=$((n+1))
        cmp -s "$a/$t/$f" "$b/$t/$f" || { echo "  $1 vs $2: $f DIFFERS"; nd=$((nd+1)); }
    done
    if [ $nd = 0 ] && [ $n -gt 0 ]
    then
        echo "PASS $2 = $1 bit for bit ($n files at t = $t)"
    else
        echo "FAIL $2 vs $1: $nd of $n files differ"; status=1
    fi
}
same one oneKeys
same mb mbSame

python3 - "$work" <<'EOF' || status=1
import re, sys
from pathlib import Path

work = Path(sys.argv[1])
ok = True
num = r"([-+0-9.eE]+|nan|inf)"

def gate(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok &= bool(cond)

def report(c):
    """The last ray report of a run: its two lines as a dict [W]."""
    log = (work / c / "log.gpuFVRun").read_text()
    m1 = re.findall(rf"gpuFV: beam rays at t = \S+: {num} W in \d+ rays: absorbed {num} W, "
                    rf"escaped {num} W, lost {num} W\n(.*)\n", log)
    if not m1:
        sys.exit(f"FAIL no beam rays line in {c}/log.gpuFVRun")
    Q, a, e, l, second = m1[-1]
    m2 = re.fullmatch(rf"gpuFV: beam rays escaped: launch side {num} W, far side direct {num} W, "
                      rf"far side reflected {num} W, sides {num} W"
                      rf"(?:; far side direct within \S+ m about x = \S+ {num} W)?"
                      rf"(?:; absorbed in metal B {num} W)?", second)
    if not m2:
        sys.exit(f"FAIL {c}: the line after 'beam rays at t =' is not the escaped split: {second!r}")
    f = lambda v: None if v is None else float(v)
    r = dict(Q=float(Q), absorbed=float(a), escaped=float(e), lost=float(l), log=log)
    r.update(zip(("launch", "direct", "reflected", "sides", "band", "inB"), map(f, m2.groups())))
    return r

R = {c: report(c) for c in ("one", "oneKeys", "mb", "mbSame", "mbB", "mbAll")}
for c, r in R.items():
    parts = r["launch"] + r["direct"] + r["reflected"] + r["sides"]
    print(f"{c}: Q {r['Q']:.6g} W, absorbed {r['absorbed']:.6g}, escaped {r['escaped']:.6g} = launch side "
          f"{r['launch']:.6g} + far direct {r['direct']:.6g} + far reflected {r['reflected']:.6g} + sides "
          f"{r['sides']:.6g}; band {r['band']}, in metal B {r['inB']}")
    gate(abs(parts - r["escaped"]) <= 1e-5 * r["Q"], f"{c} the four exits sum to escaped")
    gate(abs(r["absorbed"] + r["escaped"] + r["lost"] - r["Q"]) <= 1e-5 * r["Q"], f"{c} energy balance")

for c in ("one", "mb", "mbB", "mbAll"):
    gate(R[c]["band"] is None, f"{c} no band in the report without HS_rayReportBand")
for c in ("oneKeys", "mbSame"):
    b = R[c]["band"]
    gate(b is not None and -1e-9 <= b <= R[c]["direct"] * (1 + 1e-6) + 1e-9, f"{c} band power {b} W <= far side direct")
for c in ("one", "oneKeys"):
    gate(R[c]["inB"] is None, f"{c} no metal B figure with one metal")
gate("HS_fresnelEpsilonB 0.4 is not used (no metal B)" in R["oneKeys"]["log"], "oneKeys logs that epsilon B is not used")
for c in ("mb", "mbSame", "mbB", "mbAll"):
    b = R[c]["inB"]
    gate(b is not None and 0 < b < R[c]["absorbed"], f"{c} 0 < absorbed in metal B ({b} W) < absorbed")
gate("gpuFV: ray absorptivity epsilon A 0.25, epsilon B 0.5 (metal B blend)" in R["mbB"]["log"], "mbB logs the blend")
gate("metal B blend" not in R["mb"]["log"] and "metal B blend" not in R["mbSame"]["log"],
     "mb and mbSame log no blend")
a0, aB, aAll = (R[c]["absorbed"] for c in ("mb", "mbB", "mbAll"))
gate(a0 < aB < aAll, f"absorbed: epsilon 0.25 {a0:.6g} W < B at 0.5 {aB:.6g} W < both at 0.5 {aAll:.6g} W")
gate(R["mbB"]["inB"] > R["mb"]["inB"], f"absorbed in metal B: {R['mb']['inB']:.6g} W -> {R['mbB']['inB']:.6g} W with epsilon B 0.5")
sys.exit(0 if ok else 1)
EOF

if [ $status = 0 ]; then echo "run_rays_split: ALL PASSED"; else echo "run_rays_split: FAILED"; fi
exit $status
