#!/usr/bin/env bash
# Build and run the API contract test on a disposable copy of a case, and
# check that the fields written by a pass-through GPU run are identical to
# what OpenFOAM itself writes after reading the same input.
#
#   tests/run_api_tests.sh [case]   (default: LasSim_1_45x45x180)
set -euo pipefail

GPUFV_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$GPUFV_ROOT/etc/env.sh"

case_name="${1:-LasSim_1_45x45x180}"
work="$GPUFV_ROOT/build/tests/work"
rm -rf "$work"
mkdir -p "$work"

copy_case()
{
    mkdir -p "$1"
    cp -r "$GPUFV_ROOT/cases/$case_name/0" \
          "$GPUFV_ROOT/cases/$case_name/constant" \
          "$GPUFV_ROOT/cases/$case_name/system" "$1/"
}

to_ascii()
{
    foamDictionary -case "$1" system/controlDict \
        -entry writeFormat -set ascii > /dev/null
    foamDictionary -case "$1" system/controlDict \
        -entry writePrecision -set 17 > /dev/null
    foamFormatConvert -case "$1" > "$1/convert.log" 2>&1
}

entry()
{
    foamDictionary -entry "$1" -value "$2" 2>/dev/null || true
}

wmake -s "$GPUFV_ROOT/tests/api" > /dev/null
wmake -s "$GPUFV_ROOT/tests/writeReference" > /dev/null

echo "== API contract test ($case_name)"
copy_case "$work/api"
"$GPUFV_ROOT/build/tests/gpufvApiTest" "$work/api"

echo "== Write round trip ($case_name)"
copy_case "$work/gpu"
gpuFVRun -case "$work/gpu" -solver none -steps 25 -writeAtEnd -quiet \
    > "$work/gpu.log" 2>&1
written=$(foamListTimes -case "$work/gpu" -latestTime 2>/dev/null | tail -1)
echo "GPU run wrote time $written"

copy_case "$work/ref"
"$GPUFV_ROOT/build/tests/writeReference" "$written" -case "$work/ref" \
    > "$work/ref.log" 2>&1

to_ascii "$work/gpu"
to_ascii "$work/ref"

status=0
for f in "$work/ref/$written"/*; do
    [ -f "$f" ] || continue
    name=$(basename "$f")
    out="$work/gpu/$written/$name"
    [ -f "$out" ] || { echo "  $name: not written by the GPU run"; status=1; continue; }

    compared=1
    same=1
    [ "$(entry internalField "$f")" = "$(entry internalField "$out")" ] || same=0
    for p in $(foamDictionary -entry boundaryField -keywords "$f" 2>/dev/null); do
        a=$(entry "boundaryField/$p/value" "$f")
        b=$(entry "boundaryField/$p/value" "$out")
        [ -z "$a" ] && [ -z "$b" ] && continue
        compared=$((compared + 1))
        [ "$a" = "$b" ] || { same=0; echo "    $name/$p differs"; }
    done

    if [ $same = 1 ]; then
        echo "  $name: identical to OpenFOAM's write ($compared value entries)"
    else
        echo "  $name: DIFFERENT"
        status=1
    fi
done
exit $status
