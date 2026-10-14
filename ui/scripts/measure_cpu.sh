#!/bin/bash
# Developer helper: CPU seconds used by the running UI server over a window.
#   bash ~/gpuFV/ui/scripts/measure_cpu.sh [seconds]
UI="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pid=$(cat "$UI/.runtime/ui.pid")
secs=${1:-60}
tck=$(getconf CLK_TCK)
cpu() { awk '{print $14+$15}' "/proc/$pid/stat"; }
a=$(cpu); sleep "$secs"; b=$(cpu)
rss=$(awk '/VmRSS/{print $2}' "/proc/$pid/status")
echo "UI PID $pid: $(( (b - a) )) ticks in ${secs}s = $(awk -v d=$((b-a)) -v t=$tck -v s=$secs 'BEGIN{printf "%.2f%% of one core", 100*d/t/s}'), RSS $((rss/1024)) MiB"
