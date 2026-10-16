#!/usr/bin/env bash
# Phase 9 check (a): with no metal B, the renamed PR #4 reference
# (foamRun -solver beamWeldFoamMetalB) must reproduce the installed
# beamWeldFoam bit for bit. Reruns the two existing serial references of the
# installed solver (same start time, system/ and dump solver wrapper) and
# compares every file of their written time directory with cmp:
#   EB_3D_coarse_dump   60 steps from t = 0
#   EB_3D_coarse_t0059   5 melting steps from t = 0.059
# plus the "Solving for" lines of both logs. Serial, nice -n 19, a few CPU
# minutes. The references are only read.
#
#   tools/metalB_reference/check_single_metal.sh
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"
export LD_LIBRARY_PATH="$GPUFV_LIBBIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f "$GPUFV_LIBBIN/libbeamWeldFoamMetalB.so" ] || { echo "run build.sh first"; exit 1; }

work="$GPUFV_ROOT/build/metalB_single"
rm -rf "$work"
status=0

check()  # check <reference name> <start time> <written time>
{
    local name=$1 start=$2 t=$3
    local ref="$GPUFV_ROOT/reference/$name" w="$work/$name"
    [ -d "$ref/$t" ] || { echo "$name: $ref/$t not found"; status=1; return; }
    mkdir -p "$w"
    ln -s "$ref/constant" "$w/constant"
    cp -r "$ref/system" "$ref/$start" "$w/"

    local t1=$(date +%s)
    (cd "$w" && nice -n 19 foamRun -solver beamWeldFoamMetalB > log.foamRun 2>&1) \
        || { echo "$name: foamRun failed:"; tail -30 "$w/log.foamRun"; status=1; return; }
    echo "$name: $(grep -c '^Time = ' "$w/log.foamRun") steps in $(( $(date +%s) - t1 )) s;" \
        "$(grep -m1 'Selecting solver' "$w/log.foamRun")"
    [ -d "$w/$t" ] || { echo "$name: no time $t written:"; ls "$w"; status=1; return; }

    local n=0 d=0 f
    while IFS= read -r f; do
        n=$((n + 1))
        cmp -s "$ref/$t/$f" "$w/$t/$f" || { d=$((d + 1)); echo "  differs: $f"; }
    done < <(cd "$ref/$t" && find . -type f | sort)
    echo "$name: t = $t, $n files compared, $d differ"
    [ "$d" = 0 ] || status=1
    local extra
    extra=$(comm -13 <(cd "$ref/$t" && find . -type f | sort) <(cd "$w/$t" && find . -type f | sort))
    [ -z "$extra" ] || echo "  written only by beamWeldFoamMetalB: $extra"

    if diff <(grep 'Solving for' "$ref/log.foamRun") <(grep 'Solving for' "$w/log.foamRun") > /dev/null; then
        echo "$name: solver lines identical ($(grep -c 'Solving for' "$w/log.foamRun"))"
    else
        echo "$name: solver lines DIFFER"; status=1
    fi
}

check EB_3D_coarse_dump 0 3.380790861e-07
check EB_3D_coarse_t0059 0.059 0.05900079416

[ $status = 0 ] && echo "check_single_metal: IDENTICAL" || echo "check_single_metal: FAILED"
exit $status
