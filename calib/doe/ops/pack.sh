#!/bin/bash
# Pack one run's results into a .tar to copy back. Never deletes or changes anything in the case.
#   bash ~/gpuFV/calib/doe/ops/pack.sh S1K-01          # final results (small): setup, last time, logs
#   bash ~/gpuFV/calib/doe/ops/pack.sh S1K-01 --all    # everything: all time directories (13-19 GB)
# Output: ~/gpuFV/calib/doe/packs/<case>_final.tar or _all.tar, plus a .md5 file.
set -u
source "$(dirname "$(readlink -f "$0")")/common.sh"
id="${1:-}"; mode="${2:-final}"
[ -n "$id" ] || { echo "Usage: pack.sh <ID> [--all]"; exit 2; }
c="$(case_dir "$id")"
[ -n "$c" ] || { echo "FAIL: no case for $id in $RUNS"; exit 1; }
[ "$(case_state "$id")" = finished ] || echo "NOTE: $id is not finished; packing what is there."
name="$(basename "$c")"
out="$DOE/packs"; mkdir -p "$out"
cd "$RUNS"
grep " $id " "$LOG" > "$c/chain_log_$id.txt" 2>/dev/null || true   # this run's chain-log lines (new file, nothing changed)
if [ "$mode" = "--all" ]; then
    tarf="$out/${name}_all.tar"
    list=("$name")
else
    t="$(latest_time "$c")"
    list=()
    for p in system constant 0 doe_case.json run_window.sh activeWindow.out "chain_log_$id.txt" "$t" \
             activeWindow/log.activeWindow; do
        [ -e "$c/$p" ] && list+=("$name/$p")
    done
    for p in "$c"/activeWindow/w_*/log.gpuFVRun "$c"/log.gpuFVRun; do
        [ -e "$p" ] && list+=("${p#$RUNS/}")
    done
    tarf="$out/${name}_final.tar"
fi
if [ "$mode" = "--all" ]; then size="$(du -shc "${list[@]}" | tail -1 | cut -f1)"
else size="$(du -shc --exclude=polyMesh "${list[@]}" | tail -1 | cut -f1)"; fi
echo "Packing $id ($mode): about $size into $tarf"
fg="$(df -P -BG "$out" | awk 'NR==2 {gsub("G","",$4); print $4}')"
echo "Free disk: ${fg} GB"
excl=()
[ "$mode" = "--all" ] || excl=(--exclude="$name/constant/polyMesh")   # blockMesh rebuilds it from system/blockMeshDict
tar -cf "$tarf" "${excl[@]}" "${list[@]}" || { echo "FAIL: tar"; exit 1; }
( cd "$out" && md5sum "$(basename "$tarf")" > "$(basename "$tarf").md5" )
echo "DONE: $tarf"
echo "md5: $(cut -d' ' -f1 "$tarf.md5")   (also in $tarf.md5)"
log "packed $id ($mode) -> $tarf md5 $(cut -d' ' -f1 "$tarf.md5")"
