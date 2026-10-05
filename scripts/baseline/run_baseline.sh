#!/usr/bin/env bash
# Phase 0 CPU baseline and tolerance study for LasSim_1.
#
#   scripts/baseline/run_baseline.sh [budget_minutes]
#
# Restarts the user's LasSim_1 run from its last written state (8-rank
# decomposition) in copies under reference/baseline/, never in the original:
#
#   base8   8 ranks, the case's own tolerances (1e-12), 250 steps
#   tol8    8 ranks, p_rgh 1e-8/0.01, p_rghFinal 1e-9/0, Temperature 1e-10
#   base1   1 rank,  the case's own tolerances, 30 steps
#   tol8b   8 ranks, p_rgh 1e-7/0.05, p_rghFinal 1e-8/0, Temperature 1e-9
#           (only if the budget allows)
#
# Every run is niced (19) and time-limited; the whole batch stops starting
# new work once the budget (default 135 min) would be exceeded. Results:
# reference/baseline/<run>/log.foamRun, *.json and summary.txt.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="${GPUFV_BASELINE_SRC:-$HOME/OpenFOAM/gustavodominoni-13/simulations/LasSim_1}"
START="${GPUFV_BASELINE_START:-0.007}"
BUDGET_MIN="${1:-135}"
OUT="$ROOT/reference/baseline"
MASTER="$OUT/master"
NP=8

. "$ROOT/etc/env.sh"
PY="$ROOT/third_party/wrappers/gpufv-python"
HERE="$ROOT/scripts/baseline"

T0=$(date +%s)
DEADLINE=$((T0 + BUDGET_MIN*60))
RESERVE_MIN=8          # kept for reconstruction and comparison at the end

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/driver.log"; }
remaining_min() { echo $(( (DEADLINE - $(date +%s))/60 - RESERVE_MIN )); }

# Kill leftover solver processes of *our* runs only (cwd under $OUT)
kill_ours()
{
    for pid in $(pgrep -f 'foamRun -solver beamWeldFoam' || true); do
        case "$(readlink /proc/$pid/cwd 2>/dev/null)" in
            "$OUT"/*) kill -9 "$pid" 2>/dev/null || true ;;
        esac
    done
}

mkdir -p "$OUT"
log "baseline start: budget ${BUDGET_MIN} min, source $SRC @ $START"
log "machine: $(nproc) CPUs, load $(cut -d' ' -f1-3 /proc/loadavg), $(free -m | awk '/Mem/{print $7}') MB available"

# 1. Master copy of the user's state (read-only access to $SRC)
if [ ! -f "$MASTER/.complete" ]; then
    log "copying $SRC (system, constant, processor*/{constant,$START})"
    rm -rf "$MASTER"
    mkdir -p "$MASTER"
    cp -r "$SRC/system" "$SRC/constant" "$MASTER/"
    for p in $(seq 0 $((NP-1))); do
        mkdir -p "$MASTER/processor$p"
        cp -r "$SRC/processor$p/constant" "$SRC/processor$p/$START" \
            "$MASTER/processor$p/"
    done
    find "$MASTER" -name '*:Zone.Identifier' -delete
    log "reconstructing $START for the serial run"
    (cd "$MASTER" && nice -n 19 reconstructPar -time "$START" \
        > log.reconstructPar 2>&1) || { log "reconstructPar failed"; exit 1; }
    touch "$MASTER/.complete"
fi

# make_case NAME SERIAL(0|1) ENDTIME WRITEINTERVAL
make_case()
{
    local dir="$OUT/$1"
    rm -rf "$dir"
    mkdir -p "$dir"
    cp -r "$MASTER/system" "$MASTER/constant" "$dir/"
    if [ "$2" = 1 ]; then
        cp -r "$MASTER/$START" "$dir/"
    else
        for p in $(seq 0 $((NP-1))); do
            cp -r "$MASTER/processor$p" "$dir/"
        done
    fi
    foamDictionary -entry endTime -set "$3" "$dir/system/controlDict" > /dev/null
    foamDictionary -entry writeInterval -set "$4" "$dir/system/controlDict" > /dev/null
}

# set_tolerances NAME PRGH_TOL PRGH_REL PRGHFINAL_TOL T_TOL
set_tolerances()
{
    local fv="$OUT/$1/system/fvSolution"
    foamDictionary -entry solvers/p_rgh/tolerance -set "$2" "$fv" > /dev/null
    foamDictionary -entry solvers/p_rgh/relTol -set "$3" "$fv" > /dev/null
    foamDictionary -entry solvers/p_rghFinal/tolerance -set "$4" "$fv" > /dev/null
    foamDictionary -entry solvers/p_rghFinal/relTol -set 0 "$fv" > /dev/null
    foamDictionary -entry solvers/Temperature/tolerance -set "$5" "$fv" > /dev/null
    foamDictionary -entry solvers/TemperatureFinal/tolerance -set "$5" "$fv" > /dev/null
}

# run_case NAME SERIAL(0|1) PLANNED_MIN MIN_MIN
run_case()
{
    local name=$1 serial=$2 planned=$3 minimum=$4
    local rem tmo
    rem=$(remaining_min)
    tmo=$(( planned < rem ? planned : rem ))
    if [ "$tmo" -lt "$minimum" ]; then
        log "$name: skipped (only $rem min of budget left)"
        rm -rf "$OUT/$name"
        return 1
    fi
    local dir="$OUT/$name"
    foamDictionary -expand -entry solvers/p_rgh "$dir/system/fvSolution" > "$dir/solvers.used"
    foamDictionary -expand -entry solvers/p_rghFinal "$dir/system/fvSolution" >> "$dir/solvers.used"
    foamDictionary -expand -entry solvers/Temperature "$dir/system/fvSolution" >> "$dir/solvers.used"
    log "$name: start (timeout $tmo min, $([ "$serial" = 1 ] && echo 1 || echo $NP) ranks)"
    local t1=$(date +%s) rc
    if [ "$serial" = 1 ]; then
        (cd "$dir" && nice -n 19 timeout --kill-after=60 "${tmo}m" \
            foamRun -solver beamWeldFoam > log.foamRun 2>&1)
    else
        (cd "$dir" && nice -n 19 timeout --kill-after=60 "${tmo}m" \
            mpirun -np $NP foamRun -solver beamWeldFoam -parallel \
            > log.foamRun 2>&1)
    fi
    rc=$?
    kill_ours
    log "$name: exit $rc after $(( ($(date +%s) - t1)/60 )) min"
    "$PY" "$HERE/parse_log.py" "$dir/log.foamRun" --json "$dir/stats.json" \
        > /dev/null || log "$name: log parse failed"
    "$PY" - "$dir/stats.json" <<'EOF' | tee -a "$OUT/driver.log"
import json, sys
s = json.load(open(sys.argv[1]))
f = s.get("fields", {})
def it(k):
    e = f.get(k)
    return f"{e['iters_per_step']['mean']:.1f}" if e else "-"
print(f"    steps {s.get('steps_completed')}  wall {s.get('wall_s_per_step', float('nan')):.3f} s/step"
      f"  p_rgh it/step {it('p_rgh')}  T it/step {it('Temperature')}"
      f"  alpha it/step {it('alpha.phase1')}"
      f"  eps correctors {s.get('epsilon_correctors', {}).get('mean', float('nan')):.2f}")
EOF
    return 0
}

END8=$("$PY" -c "print(repr(round($START + 1e-4, 12)))")
END1=$("$PY" -c "print(repr(round($START + 30*4e-7, 12)))")

make_case base8 0 "$END8" 1e-4
run_case base8 0 35 20

make_case tol8 0 "$END8" 1e-4
set_tolerances tol8 1e-8 0.01 1e-9 1e-10
run_case tol8 0 30 15

make_case base1 1 "$END1" 1
run_case base1 1 30 12

make_case tol8b 0 "$END8" 1e-4
set_tolerances tol8b 1e-7 0.05 1e-8 1e-9
run_case tol8b 0 25 15

# 2. Reconstruct the end states and compare against base8
if [ -d "$OUT/base8/processor0/$END8" ]; then
    for r in base8 tol8 tol8b; do
        [ -d "$OUT/$r/processor0/$END8" ] || continue
        log "$r: reconstructing $END8"
        (cd "$OUT/$r" && nice -n 19 reconstructPar -time "$END8" \
            > log.reconstructPar 2>&1) || log "$r: reconstructPar failed"
    done
    (cd "$OUT/base8" && nice -n 19 foamPostProcess -func writeCellCentres \
        -time "$END8" > log.writeCellCentres 2>&1 \
     && nice -n 19 foamPostProcess -func writeCellVolumes -time "$END8" \
        > log.writeCellVolumes 2>&1) || log "geometry output failed"
    for r in tol8 tol8b; do
        [ -d "$OUT/$r/$END8" ] || continue
        log "$r vs base8 at $END8"
        (cd "$HERE" && "$PY" compare_fields.py "$OUT/base8/$END8" \
            "$OUT/$r/$END8" --geometry "$OUT/base8/$END8" \
            --json "$OUT/$r/compare.json" > /dev/null) \
            || log "$r: comparison failed"
    done
    # base8 against its own start, for scale: how much the state moves in 250 steps
    if [ -d "$MASTER/$START" ]; then
        (cd "$HERE" && "$PY" compare_fields.py "$MASTER/$START" \
            "$OUT/base8/$END8" --geometry "$OUT/base8/$END8" \
            --json "$OUT/base8/change_over_run.json" > /dev/null) \
            || log "base8 change comparison failed"
    fi
fi

log "baseline done in $(( ($(date +%s) - T0)/60 )) min"
touch "$OUT/.done"
