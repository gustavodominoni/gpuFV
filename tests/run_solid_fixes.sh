#!/usr/bin/env bash
# The 2026-11-12 solver fixes, on EB_3D_coarse from the molten state at
# t = 0.059 (reference/EB_3D_coarse_melt), as run_solid_dt.sh:
#
#   1 lean   GPUFV_SPEEDUP bit 32 (solid-mode steps skip the flow-only work,
#            zero-power heat sources are not recomputed) changes nothing:
#            beam off, solid mode from 0.059, 2 ms with writes every 1 ms,
#            run with GPUFV_SPEEDUP=31 and 63: every written file the same
#            byte for byte, the same solver lines in the log
#   2 leave  solid mode is left when the beam comes back on: HS_Q_profile
#            0 W to 0.0600 s, then the case's 700 W; solid mode from 0.059;
#            the log says it left, the run goes on with full steps and the
#            metal heats up again
#   3 end    -writeAtEnd writes endTime when it is not a write time (case 2
#            ends at 0.06035, writes every 1 ms): 0.06035 is written
#   4 driver tools/active_window.py with the real solver, full case
#            (--margin 1), --cool-write: the switch is moved to a write time,
#            the run ends at endTime, controlDict's writeInterval and
#            endTime are put back
#
#   tests/run_solid_fixes.sh [binaries dir with bin/ lib/ (default: the install)]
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
work="$GPUFV_ROOT/build/solid_fixes${bins:+_$(basename "$bins")}"
[ -d "$ref/$t0" ] || { echo "run_solid_fixes: $ref/$t0 not found"; exit 1; }
rm -rf "$work"
fail=0

# make_case dir endTime writeInterval [extra MELTING lines]
make_case()
{
    local d=$1 end=$2 wi=$3 extra=${4:-}
    mkdir -p "$d"
    ln -s "$ref/constant" "$d/constant"
    cp -r "$ref/$t0" "$d/"
    cp -r "$GPUFV_ROOT/cases/EB_3D_coarse/system" "$d/"
    sed -i -E "/^\s*MELTING/,/^\}/ s/^\}/solidMode yes;\nsolidModeStart $t0;\nsolidModeMaxDeltaT 1e-4;\n$extra}/" \
        "$d/system/fvSolution"
    sed -i -E "s/^(\s*startFrom\s+)[^;]*;/\1latestTime;/; s/^(\s*endTime\s+)[^;]*;.*/\1$end;/; \
s/^(\s*writeInterval\s+)[^;]*;.*/\1$wi;/; \
s/^(\s*writeFormat\s+)[^;]*;/\1ascii;/; s/^(\s*writePrecision\s+)[^;]*;/\1 17;/" "$d/system/controlDict"
    grep -qE '^\s*solidModeMaxDeltaT' "$d/system/fvSolution" || { echo "solid mode keys not set in $d"; exit 1; }
}

times_of() { ls -d "$1"/[0-9]* 2>/dev/null | xargs -n1 basename | sort -g; }

# ---- 1 lean
for bitsName in 31:full 63:lean; do
    bits=${bitsName%%:*}; n=${bitsName#*:}
    d="$work/lean_$n"
    make_case "$d" 0.061 0.001
    sed -i -E 's/^(\s*HS_Q\s+)[^;]*;/\10;/' "$d/system/fvSolution"
    (cd "$d" && GPUFV_SPEEDUP=$bits $RUN -case . -solver beamWeldFoam > log.gpuFVRun 2>&1) || {
        echo "1 lean: gpuFVRun ($n) failed:"; tail -30 "$d/log.gpuFVRun"; exit 1; }
done
A="$work/lean_full"; B="$work/lean_lean"
echo "1 lean: $(grep -c '^Time = ' "$A/log.gpuFVRun") steps, writes: $(times_of "$A" | tr '\n' ' ')"
if [ "$(times_of "$A")" != "$(times_of "$B")" ]; then
    echo "1 lean: FAIL (different write times: $(times_of "$B" | tr '\n' ' '))"; fail=1
else
    nd=0; nf=0
    for t in $(times_of "$A"); do
        [ "$t" = "$t0" ] && continue
        for f in "$A/$t"/*; do
            [ -f "$f" ] || continue
            nf=$((nf + 1))
            cmp -s "$f" "$B/$t/$(basename "$f")" || { echo "  differs: $t/$(basename "$f")"; nd=$((nd + 1)); }
        done
    done
    keep='Solving for|Correcting epsilon1|^deltaT|^Time = |gpuFV: (solid|beam)'
    if ! diff <(grep -E "$keep" "$A/log.gpuFVRun") <(grep -E "$keep" "$B/log.gpuFVRun") > "$work/lean_log.diff"; then
        echo "  log lines differ ($(wc -l < "$work/lean_log.diff") diff lines, $work/lean_log.diff)"; nd=$((nd + 1))
    fi
    echo "1 lean: $nf files compared, $nd differences: $([ $nd = 0 ] && echo PASS || echo FAIL)"
    [ $nd = 0 ] || fail=1
fi

# ---- 2 leave + 3 end
d="$work/leave"
make_case "$d" 0.06035 0.001 "HS_Q_profile table ((0 0) (0.0600 0) (0.06001 700) (1 700));\n"
(cd "$d" && $RUN -case . -solver beamWeldFoam -writeAtEnd > log.gpuFVRun 2>&1) || {
    echo "2 leave: gpuFVRun failed:"; tail -30 "$d/log.gpuFVRun"; exit 1; }
grep -m1 'solid mode from' "$d/log.gpuFVRun" || { echo "2 leave: FAIL (never in solid mode)"; fail=1; }
if grep -m1 'solid mode left' "$d/log.gpuFVRun"; then
    after=$(sed -n '/solid mode left/,$p' "$d/log.gpuFVRun" | grep -c 'Solving for p_rgh' || true)
    echo "2 leave: p_rgh solves after leaving: $after"
    [ "$after" -gt 0 ] || { echo "2 leave: FAIL (no full steps after leaving)"; fail=1; }
else
    echo "2 leave: FAIL (solid mode not left)"; fail=1
fi
echo "3 end: writes $(times_of "$d" | tr '\n' ' ')"
# the last step ends at or just past endTime (OpenFOAM's run() stops within half a step of it)
last=$(times_of "$d" | tail -1)
if awk -v t="$last" 'BEGIN { exit !(t >= 0.06035 * (1 - 1e-6) && t < 0.0604) }'; then
    echo "3 end: PASS (last write $last)"
else
    echo "3 end: FAIL (last write $last, expected endTime 0.06035)"; fail=1
fi
python3 - "$d" <<'EOF' || fail=1
import re, sys, os
d = sys.argv[1]
def read(t, f):
    s = open(f"{d}/{t}/{f}").read()
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\((.*?)\)\s*;", s, re.S)
    return [float(x) for x in m.group(2).split()]
ts = sorted((x for x in os.listdir(d) if re.fullmatch(r"[\d.e-]+", x)), key=float)
a = read(ts[-1], "alpha.phase1")
pk = {t: max(T for T, al in zip(read(t, "Temperature"), a) if al > 0.5) for t in ("0.06", ts[-1])}
print(f"2 leave: metal peak T {pk['0.06']:.1f} K at 0.06 (beam off) -> {pk[ts[-1]]:.1f} K at {ts[-1]} (beam on)")
ok = pk[ts[-1]] > pk["0.06"]
print("2 leave: PASS" if ok else "2 leave: FAIL (no heating after the beam came back)")
sys.exit(0 if ok else 1)
EOF

# ---- 4 driver
d="$work/driver"
make_case "$d" 0.0612 0.001
sed -i -E 's/^(\s*HS_Q\s+)[^;]*;/\10;/; s/^(\s*tshift\s+)[^;]*;/\10.0595;/' "$d/system/fvSolution"
cp "$d/system/controlDict" "$work/driver_controlDict.orig"
# the driver snapshots the binaries of $GPUFV_APPBIN/$GPUFV_LIBBIN (this tree's build, or bins)
if [ -n "$bins" ]; then
    mkdir -p "$d/gpufv-binaries"; cp -a "$bins/bin" "$bins/lib" "$d/gpufv-binaries/"
    echo "given binaries $bins" > "$d/gpufv-binaries/commit.txt"
fi
python3 -I "$GPUFV_ROOT/tools/active_window.py" "$d" --margin 1 --chunk 0.001 \
    --cool-write 0.0003 --cool-after 0.0005 --env "$GPUFV_ROOT/etc/env.sh" > "$work/driver.out" 2>&1 || {
    echo "4 driver: FAIL (driver exited non-zero)"; tail -20 "$work/driver.out"; fail=1; }
sed 's/^/  /' "$d/activeWindow/log.activeWindow"
echo "4 driver: writes $(times_of "$d" | tr '\n' ' ')"
ok=1
[ -d "$d/0.06" ] || { echo "4 driver: no write at the switch time 0.06"; ok=0; }
[ -d "$d/0.0612" ] || { echo "4 driver: endTime 0.0612 not written"; ok=0; }
ncool=$(times_of "$d" | awk '$1 > 0.06 + 1e-9 && $1 < 0.0612 - 1e-9' | wc -l)
[ "$ncool" -ge 2 ] || { echo "4 driver: $ncool cooling writes between 0.06 and 0.0612 (expected ~3)"; ok=0; }
grep -q 'endTime reached' "$d/activeWindow/log.activeWindow" || { echo "4 driver: no 'endTime reached'"; ok=0; }
diff "$work/driver_controlDict.orig" "$d/system/controlDict" > /dev/null || {
    echo "4 driver: controlDict not restored:"; diff "$work/driver_controlDict.orig" "$d/system/controlDict" || true; ok=0; }
[ -e "$d/activeWindow/writeInterval.orig" ] && { echo "4 driver: writeInterval.orig left behind"; ok=0; }
echo "4 driver: $([ $ok = 1 ] && echo PASS || echo FAIL)"
[ $ok = 1 ] || fail=1

echo
[ $fail = 0 ] && echo "run_solid_fixes: ALL PASS" || echo "run_solid_fixes: FAILED"
exit $fail
