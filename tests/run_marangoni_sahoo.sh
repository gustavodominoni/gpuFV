#!/usr/bin/env bash
# The temperature-dependent dsigmadT (phaseProperties dsigmadTModel sahoo,
# gpuFV 2026-11-23) on EB_3D_coarse_dissimilar at its 1 ms melting state,
# 5 steps each:
#   single metal (physicalProperties.metalB removed):
#     const   the case's dsigmadT -4.5e-4
#     model   dsigmadTModel constant written explicitly
#     zero    sahoo with activity 0, A 4.5e-4: exactly -A
#     s10     sahoo, Fe-S, activity 0.010 (ascii writes)
#   two metals (sigma differs, so the Marangoni force is blended):
#     binh    metal A sahoo S 0.010, metal B inherits the model (its
#             dsigmadT -3.5e-4 is reported unused)
#     bboth   metal B's own sahooCoeffs (activity 0.002, A 4.9e-4)
#     bconst  metal A sahoo, metal B dsigmadTModel constant
# Gates:
#   - model = const and zero = const, every written file bit for bit (zero
#     also writes dsigmadT, compared to nothing);
#   - s10: the startup lines (metal A's values at 1800/2000/2200/2500/3000 K
#     within 0.006e-4 of Sahoo's curve, the sign change at 1967 K); the
#     written dsigmadT finite, every value within the formula's range over
#     [Tmin, 4000 K]; a Marangoni field is written;
#   - binh, bboth, bconst run, report metal B's model, write finite fields.
# About 2-3 min.
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

ref="$GPUFV_ROOT/reference/EB_3D_coarse_dissimilar_0.001"
work="$GPUFV_ROOT/build/marangoni_sahoo"
[ -d "$ref/0.001" ] || { echo "run_marangoni_sahoo: $ref/0.001 not found"; exit 1; }

rm -rf "$work"
mkdir -p "$work"

sahoo_dict()
{
    # sahoo_dict <A> <activity> [Tmin]
    echo "sahooCoeffs { A $1; GammaS 1.3e-5; k1 3.18e-3; dH -1.662e5; activity $2; ${3:+Tmin $3;} }"
}

# make_case <name> <single|two> [ascii]
make_case()
{
    local c="$work/$1"
    mkdir -p "$c"
    cp -rL "$ref/constant" "$c/constant"
    rm -rf "$c/constant/polyMesh"
    ln -s "$(readlink -f "$ref/constant/polyMesh")" "$c/constant/polyMesh"
    [ "$2" = single ] && rm -f "$c/constant/physicalProperties.metalB"
    cp -r "$ref/0.001" "$c/"
    cp -r "$ref/system" "$c/system"
    local cd="$c/system/controlDict"
    foamDictionary "$cd" -entry startFrom -set startTime > /dev/null
    foamDictionary "$cd" -entry startTime -set 0.001 > /dev/null
    foamDictionary "$cd" -entry writeControl -set timeStep > /dev/null
    foamDictionary "$cd" -entry writeInterval -set 5 > /dev/null
    foamDictionary "$cd" -entry stopAt -set nextWrite > /dev/null
    foamDictionary "$cd" -entry endTime -set 1 > /dev/null
    [ "${3:-}" = ascii ] && foamDictionary "$cd" -entry writeFormat -set ascii > /dev/null
    return 0
}

append()
{
    # append <file> <text>: a dictionary entry at the end of a dictionary file
    printf '\n%s\n' "$2" >> "$1"
}

make_case const single
make_case model single
append "$work/model/constant/phaseProperties" "dsigmadTModel constant;"
make_case zero single
append "$work/zero/constant/phaseProperties" "dsigmadTModel sahoo;"
append "$work/zero/constant/phaseProperties" "$(sahoo_dict 4.5e-4 0)"
make_case s10 single ascii
append "$work/s10/constant/phaseProperties" "dsigmadTModel sahoo;"
append "$work/s10/constant/phaseProperties" "$(sahoo_dict 4.3e-4 0.010 1700)"
make_case binh two
append "$work/binh/constant/phaseProperties" "dsigmadTModel sahoo;"
append "$work/binh/constant/phaseProperties" "$(sahoo_dict 4.3e-4 0.010)"
make_case bboth two
append "$work/bboth/constant/phaseProperties" "dsigmadTModel sahoo;"
append "$work/bboth/constant/phaseProperties" "$(sahoo_dict 4.3e-4 0.010)"
append "$work/bboth/constant/physicalProperties.metalB" "sahooCoeffs { A 4.9e-4; activity 0.002; }"
make_case bconst two
append "$work/bconst/constant/phaseProperties" "dsigmadTModel sahoo;"
append "$work/bconst/constant/phaseProperties" "$(sahoo_dict 4.3e-4 0.010)"
append "$work/bconst/constant/physicalProperties.metalB" "dsigmadTModel constant;"

for c in const model zero s10 binh bboth bconst
do
    (cd "$work/$c" && gpuFVRun -case . -solver beamWeldFoam > log.gpuFVRun 2>&1) || {
        echo "gpuFVRun failed ($c):"; tail -30 "$work/$c/log.gpuFVRun"; exit 1; }
done

status=0
fail() { echo "FAIL $*"; status=1; }

# Bit for bit against const
t=$(cd "$work/const" && ls -d [0-9]* | sort -g | tail -1)
for c in model zero
do
    n=0; nd=0
    for f in $(cd "$work/const/$t" && ls)
    do
        [ -f "$work/const/$t/$f" ] || continue
        n=$((n+1))
        cmp -s "$work/const/$t/$f" "$work/$c/$t/$f" || { echo "  const vs $c: $f DIFFERS"; nd=$((nd+1)); }
    done
    if [ $nd = 0 ] && [ $n -gt 0 ]
    then
        echo "PASS $c = const bit for bit ($n files at t = $t)"
    else
        fail "$c vs const: $nd of $n files differ"
    fi
done
[ -f "$work/zero/$t/dsigmadT" ] && echo "PASS zero writes dsigmadT" || fail "zero: no dsigmadT written"
grep -q "dsigmadT model sahoo" "$work/const/log.gpuFVRun" && fail "const reports the Sahoo model" || true

# s10: startup lines and the written coefficient
grep -A2 "dsigmadT model sahoo (metal A)" "$work/s10/log.gpuFVRun" | sed 's/^/  /'
# s10 takes its own time steps (its flow differs): its last write
ts=$(cd "$work/s10" && ls -d [0-9]* | sort -g | tail -1)
python3 - "$work/s10" "$ts" <<'EOF' || status=1
import math, re, sys
case, t = sys.argv[1], sys.argv[2]
log = open(f"{case}/log.gpuFVRun").read()
ok = True
m = re.search(r"dsigmadT at 1800/2000/2200/2500/3000 K: (\S+) (\S+) (\S+) (\S+) (\S+)", log)
pub = [2.62, -0.43, -2.41, -3.65, -4.15]
if not m:
    print("FAIL s10: no startup values line"); ok = False
else:
    v = [float(x) * 1e4 for x in m.groups()]
    bad = [(a, b) for a, b in zip(v, pub) if abs(a - b) > 0.006]
    print(("PASS" if not bad else "FAIL") + f" s10 startup values x1e4 {['%.3f' % x for x in v]} vs Sahoo {pub}")
    ok &= not bad
m = re.search(r"changes sign at (\S+) K", log)
if not m or abs(float(m.group(1)) - 1967) > 1:
    print(f"FAIL s10: sign change {m.group(1) if m else None} K, expected 1967"); ok = False
else:
    print(f"PASS s10 sign change at {m.group(1)} K")
txt = open(f"{case}/{t}/dsigmadT").read()
m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(([^)]*)\)", txt, re.S)
if not m:
    print("FAIL s10: dsigmadT internalField not found"); ok = False
else:
    vals = [float(x) for x in m.group(2).split()]
    # The formula's range over [Tmin = 1700, 4000]
    R, Gs, k1, dH, a, A = 8.314, 1.3e-5, 3.18e-3, -1.662e5, 0.010, 4.3e-4
    def s(T):
        Ka = k1 * a * math.exp(-dH / (R * T))
        return -A - R * Gs * math.log1p(Ka) - Gs * dH * Ka / ((1 + Ka) * T)
    rng = [s(T) for T in range(1700, 4001)]
    lo, hi = min(rng), max(rng)
    finite = all(math.isfinite(x) for x in vals)
    inside = all(lo - 1e-12 <= x <= hi + 1e-12 for x in vals)
    print(("PASS" if finite and inside else "FAIL")
          + f" s10 dsigmadT: {len(vals)} cells, min {min(vals):.3e} max {max(vals):.3e}, formula range [{lo:.3e}, {hi:.3e}]")
    ok &= finite and inside
sys.exit(0 if ok else 1)
EOF
if python3 - "$work" "$ts" <<'EOF'
import sys
w, t = sys.argv[1], sys.argv[2]
a = open(f"{w}/s10/{t}/Marangoni").read()
sys.exit(0 if "nonuniform" in a else 1)
EOF
then echo "PASS s10 writes a Marangoni field"; else fail "s10 Marangoni"; fi

# Two metals: the reports and finite fields
for c in binh bboth bconst
do
    log="$work/$c/log.gpuFVRun"
    case $c in
        binh)   want="dsigmadT model sahoo (metal B)" ;;
        bboth)  want="dsigmadT model sahoo (metal B)" ;;
        bconst) want="Metal B surface tension temperature coefficient differs" ;;
    esac
    if grep -q "$want" "$log" && ! grep -qiw "nan" "$log"
    then
        echo "PASS $c: '$want', no nan in the log"
    else
        fail "$c: '$want' missing or nan in the log"
    fi
done
grep -q "metal B's dsigmadT .* is not used" "$work/binh/log.gpuFVRun" \
    && echo "PASS binh reports metal B's unused dsigmadT" \
    || fail "binh: no note on metal B's unused dsigmadT"
grep "dsigmadT model sahoo (metal B)" -A2 "$work/bboth/log.gpuFVRun" | sed 's/^/  /'

if [ $status = 0 ]; then echo "ALL PASS"; else echo "SOME CHECKS FAILED"; fi
exit $status
