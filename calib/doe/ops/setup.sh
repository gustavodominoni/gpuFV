#!/bin/bash
# One-time check and preparation of this PC for the DoE runs. Safe to run again.
#   bash ~/gpuFV/calib/doe/ops/setup.sh
set -u
source "$(dirname "$(readlink -f "$0")")/common.sh"
fails=0
ok()   { echo "  OK    $*"; }
bad()  { echo "  FAIL  $*"; fails=$((fails + 1)); }
warn() { echo "  WARN  $*"; }
step() { echo; echo "[$1] $2"; }

echo "DoE setup on $HOST ($(date '+%F %T')), gpuFV at $ROOT"
log "setup.sh started"

step 1 "gpuFV is built"
if source "$ROOT/etc/env.sh" >/dev/null 2>&1 && command -v gpuFVRun >/dev/null; then
    ok "gpuFVRun: $(command -v gpuFVRun)"
else
    bad "gpuFVRun not found after 'source ~/gpuFV/etc/env.sh'. Build gpuFV first (INSTALL.md)."
fi
command -v blockMesh >/dev/null && ok "OpenFOAM: blockMesh found" || bad "OpenFOAM 13 not found (/opt/openfoam13)"

step 2 "GPU and build architecture match"
cap="$(timeout 30 nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' .')"
gpu="$(timeout 30 nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
if [ -z "$cap" ]; then
    bad "nvidia-smi gave no answer: check the Windows NVIDIA driver"
else
    ok "GPU: $gpu (arch $cap)"
    for b in core amgx; do
        a="$(sed -n 's/^CMAKE_CUDA_ARCHITECTURES:STRING=//p' "$ROOT/build/$b/CMakeCache.txt" 2>/dev/null)"
        if [ "$a" = "$cap" ]; then ok "$b built for arch $a"
        else bad "$b built for arch '${a:-unknown}', GPU is $cap: rebuild with export GPUFV_CUDA_ARCHS=$cap (INSTALL.md step 4)"; fi
    done
    if GPUFV_CUDA_ARCHS="$cap" bash "$ROOT/scripts/smoke/run_hello.sh" 2>&1 | grep -q PASSED; then
        ok "GPU test program ran (scripts/smoke/run_hello.sh)"
    else
        bad "GPU test program failed: bash ~/gpuFV/scripts/smoke/run_hello.sh shows why"
    fi
fi

step 3 "Python and numpy"
python3 -c "import numpy" 2>/dev/null && ok "numpy $(python3 -c 'import numpy; print(numpy.__version__)')" \
    || bad "numpy missing: sudo apt install python3-numpy"

step 4 "Disk space"
mkdir -p "$RUNS"
fg="$(free_gb)"
if [ "${fg:-0}" -ge 200 ]; then ok "${fg} GB free"
elif [ "${fg:-0}" -ge "$MIN_FREE_GB" ]; then warn "${fg} GB free: each run needs 13-19 GB, so few runs fit"
else bad "${fg} GB free: below ${MIN_FREE_GB} GB, the chain will not start"; fi

step 5 "Source case (mesh + initial plates)"
if [ -f "$SRC/constant/polyMesh/owner" ] && grep -q 'nonuniform' "$SRC/0/alpha.phase1" 2>/dev/null; then
    ok "already built: $SRC"
else
    rm -rf "$SRC" && cp -r "$SRC_REPO" "$SRC"
    if ( cd "$SRC" && blockMesh > log.blockMesh 2>&1 && setFields > log.setFields 2>&1 ); then
        ok "built with blockMesh + setFields: $SRC"
    else
        bad "blockMesh/setFields failed: see $SRC/log.blockMesh and log.setFields"
    fi
fi

step 6 "Source check (make_doe1.py --check-source)"
out="$(python3 "$DOE/make_doe1.py" "$SRC" --check-source 2>&1)"
echo "$out" | sed 's/^/        /'
if echo "$out" | grep -q 'alpha.metalB: cells 1863000, differ 19800, of which cut cells 19800, max diff outside cut cells 0'; then
    ok "matches the reference (19800 cut cells per field, no other difference)"
else
    bad "does not match the reference numbers"
fi

step 7 "Test build of one case (S1K-01) + checkMesh"
T="$RUNS/_setup_test"; rm -rf "$T"; mkdir -p "$T"
if python3 "$DOE/make_doe1.py" "$SRC" "$T" "$ROOT" S1K-01 --eps "$EPS" --csv "$CSV" > "$T/build.log" 2>&1 \
   && grep -q '90x52x450 = 2106000 cells.*root opening 0.1576 mm; metal 5.35995 mm3/mm, B 2.92218' "$T/build.log"; then
    ok "built, numbers match the reference (2106000 cells, root 0.1576 mm, metal 5.35995 mm3/mm)"
    c="$(ls -d "$T"/doe_S1K-01_* | head -1)"
    if ( cd "$c" && checkMesh > log.checkMesh 2>&1 ) && grep -q 'Mesh OK' "$c/log.checkMesh"; then
        ok "checkMesh: Mesh OK"
    else
        bad "checkMesh did not report Mesh OK: see $c/log.checkMesh"
    fi
else
    bad "test build failed or numbers differ: see $T/build.log"
fi
[ "$fails" -eq 0 ] && rm -rf "$T"

step 8 "Run assignment for this PC"
if [ -n "$(assigned_ids)" ]; then
    ok "$(assigned_ids | wc -l) IDs in $ASSIGN"
    [ -n "$(unknown_ids)" ] && bad "unknown IDs: $(unknown_ids | tr '\n' ' ')"
    [ -n "$(duplicate_ids)" ] && bad "also assigned to another PC: $(duplicate_ids | tr '\n' ' ')"
else
    warn "no IDs assigned yet ($ASSIGN). The project owner decides which runs this PC takes."
fi

echo
if [ "$fails" -eq 0 ]; then
    echo "SETUP OK"; log "setup.sh OK"
else
    echo "SETUP FAILED ($fails problems above)"; log "setup.sh FAILED ($fails)"; exit 1
fi
