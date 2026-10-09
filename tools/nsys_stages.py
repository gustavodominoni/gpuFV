#!/usr/bin/env python3
"""CUDA API calls per solver stage, from an Nsight Systems trace.

    nsys_stages.py <report.sqlite> [step mark]

The trace must contain the NVTX marks of Engine::stageMark (a run with
GPUFV_STAGE_TIMING set, profiled with `nsys profile -t cuda,nvtx` and
exported with `nsys export --type sqlite` or `nsys stats`). Each CUDA
runtime call is charged to the first mark at or after its start: the mark
that names the interval. Only the calls between the first and the last step
mark ("(end of step: write, Co, deltaT)") count, and every number is per
step. Works under WSL, where kernel activity is not traced: these are host
API calls (counts and host time), not GPU times.
"""

import bisect
import re
import sqlite3
import sys

STEP_MARK = "(end of step: write, Co, deltaT)"

COLUMNS = [
    ("launch", "cudaLaunchKernel"),
    ("memcpyA", "cudaMemcpyAsync"),
    ("memcpy", "cudaMemcpy"),
    ("memset", "cudaMemsetAsync"),
    ("sync", "cudaStreamSynchronize"),
    ("evSync", "cudaEventSynchronize"),
    ("malloc", "cudaMalloc"),
    ("free", "cudaFree"),
]


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    step_mark = argv[2] if len(argv) > 2 else STEP_MARK
    db = sqlite3.connect(argv[1])
    strings = dict(db.execute("SELECT id, value FROM StringIds"))

    marks = []
    for start, text, text_id in db.execute(
            "SELECT start, text, textId FROM NVTX_EVENTS ORDER BY start"):
        name = text if text is not None else strings.get(text_id)
        if name is not None:
            marks.append((start, name))
    if not marks:
        print("no NVTX marks in the trace")
        return 1
    step_times = [t for t, n in marks if n == step_mark]
    if len(step_times) < 2:
        print(f"fewer than two '{step_mark}' marks")
        return 1
    t0, t1 = step_times[0], step_times[-1]
    n_steps = len(step_times) - 1
    mark_starts = [t for t, _ in marks]

    order = []
    stats = {}
    for start, end, name_id in db.execute(
            "SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME"):
        if start < t0 or start >= t1:
            continue
        api = re.sub(r"_v\d+$", "", strings.get(name_id, "?"))
        k = bisect.bisect_left(mark_starts, start)
        stage = marks[k][1] if k < len(marks) else "(after the last mark)"
        if stage not in stats:
            stats[stage] = {}
            order.append(stage)
        c, d = stats[stage].get(api, (0, 0))
        stats[stage][api] = (c + 1, d + (end - start))

    # Stages in the order of the marks within a step
    first_seen = {}
    for t, n in marks:
        if t0 < t <= t1 and n not in first_seen:
            first_seen[n] = t
    order.sort(key=lambda s: first_seen.get(s, float("inf")))

    head = f"{'stage (per step)':40s}" + "".join(f"{c:>9s}" for c, _ in COLUMNS) \
        + f"{'other':>8s}{'API ms':>9s}"
    print(f"{n_steps} steps")
    print(head)
    totals = [0.0]*(len(COLUMNS) + 2)
    for stage in order:
        s = stats[stage]
        row = []
        known = 0
        for i, (_, api) in enumerate(COLUMNS):
            c = s.get(api, (0, 0))[0]
            known += c
            row.append(c/n_steps)
            totals[i] += c/n_steps
        other = (sum(c for c, _ in s.values()) - known)/n_steps
        ms = sum(d for _, d in s.values())/1e6/n_steps
        totals[-2] += other
        totals[-1] += ms
        print(f"{stage[:40]:40s}" + "".join(f"{v:9.1f}" for v in row)
              + f"{other:8.1f}{ms:9.2f}")
    print(f"{'total':40s}" + "".join(f"{v:9.1f}" for v in totals[:-2])
          + f"{totals[-2]:8.1f}{totals[-1]:9.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
