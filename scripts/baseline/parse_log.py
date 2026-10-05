#!/usr/bin/env python3
"""Per-step statistics from a foamRun (beamWeldFoam) log.

    parse_log.py LOG [--skip N] [--json OUT]

Reports wall and CPU seconds per step, time-step and Courant statistics,
linear-solver iterations per field (p_rgh per corrector) and the
epsilon1-corrector counts. The first --skip steps (start-up) are excluded
from the timing.
"""

import argparse
import json
import re
import sys

import numpy as np

SOLVE = re.compile(r"^(\w+):\s+Solving for (\S+), Initial residual = (\S+), "
                   r"Final residual = (\S+), No Iterations (\d+)")
TIME = re.compile(r"^Time = ([0-9.eE+-]+?)s?$")
DT = re.compile(r"^deltaT = (\S+)")
CO = re.compile(r"^Courant Number mean: (\S+) max: (\S+)")
ICO = re.compile(r"^Interface Courant Number mean: (\S+) max: (\S+)")
EPS = re.compile(r"^Correcting epsilon1: (\d+) iterations, "
                 r"mean residual = (\S+), max residual = (\S+)")
EXEC = re.compile(r"^ExecutionTime = (\S+) s\s+ClockTime = (\S+) s")


def parse(path):
    steps, pending = [], {}
    cur = None
    fatal = []
    ended = False
    with open(path, errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("--> FOAM FATAL") or "FOAM FATAL" in line:
                fatal.append(line)
            if line == "End":
                ended = True
            m = CO.match(line)
            if m:
                pending["co"] = float(m.group(2))
                continue
            m = ICO.match(line)
            if m:
                pending["ico"] = float(m.group(2))
                continue
            m = DT.match(line)
            if m:
                pending["dt"] = float(m.group(1))
                continue
            m = TIME.match(line)
            if m:
                cur = dict(pending, t=float(m.group(1)), solves=[], eps=None)
                pending = {}
                steps.append(cur)
                continue
            if cur is None:
                continue
            m = SOLVE.match(line)
            if m:
                cur["solves"].append((m.group(1), m.group(2), float(m.group(3)),
                                      float(m.group(4)), int(m.group(5))))
                continue
            m = EPS.match(line)
            if m:
                cur["eps"] = (int(m.group(1)), float(m.group(2)),
                              float(m.group(3)))
                continue
            m = EXEC.match(line)
            if m:
                cur["exec"] = float(m.group(1))
                cur["clock"] = float(m.group(2))
    return steps, fatal, ended


def stats(values):
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return None
    return {"mean": float(a.mean()), "min": float(a.min()),
            "max": float(a.max()), "median": float(np.median(a))}


def summarize(path, skip):
    steps, fatal, ended = parse(path)
    done = [s for s in steps if "exec" in s]
    out = {"log": path, "steps_started": len(steps),
           "steps_completed": len(done), "ended": ended,
           "fatal": fatal[:5]}
    if not done:
        return out
    out["t_first"] = done[0]["t"]
    out["t_last"] = done[-1]["t"]

    timed = done[skip:] if len(done) > skip + 1 else done
    base = done[skip - 1] if 0 < skip < len(done) - 1 else None
    n = len(timed)
    if base is not None:
        out["wall_s_per_step"] = (timed[-1]["clock"] - base["clock"]) / n
        out["cpu_s_per_step"] = (timed[-1]["exec"] - base["exec"]) / n
    out["timed_steps"] = n
    out["startup_wall_s"] = done[0]["clock"]
    deltas = np.diff([done[0]["exec"]] + [s["exec"] for s in done[1:]])
    out["cpu_s_per_step_dist"] = stats(deltas[skip:] if deltas.size > skip
                                       else deltas)
    out["dt"] = stats([s["dt"] for s in done if "dt" in s])
    out["co_max"] = stats([s["co"] for s in done if "co" in s])
    out["alpha_co_max"] = stats([s["ico"] for s in done if "ico" in s])

    fields = {}
    for s in done:
        per = {}
        for solver, field, r0, r1, it in s["solves"]:
            per.setdefault(field, []).append((solver, r0, r1, it))
        for field, solves in per.items():
            d = fields.setdefault(field, {"solver": solves[0][0],
                                          "solves_per_step": [],
                                          "iters_per_step": [],
                                          "iters_per_solve": [],
                                          "initial_residual": [],
                                          "by_index": {}})
            d["solves_per_step"].append(len(solves))
            d["iters_per_step"].append(sum(x[3] for x in solves))
            for k, (_, r0, _, it) in enumerate(solves):
                d["iters_per_solve"].append(it)
                d["initial_residual"].append(r0)
                d["by_index"].setdefault(k, []).append(it)
    out["fields"] = {}
    for field, d in fields.items():
        entry = {"solver": d["solver"],
                 "solves_per_step": stats(d["solves_per_step"]),
                 "iters_per_step": stats(d["iters_per_step"]),
                 "iters_per_solve": stats(d["iters_per_solve"]),
                 "initial_residual": stats(d["initial_residual"])}
        if field.startswith("p_rgh"):
            entry["iters_by_corrector"] = {
                str(k + 1): stats(v) for k, v in sorted(d["by_index"].items())}
        out["fields"][field] = entry

    eps = [s["eps"][0] for s in done if s["eps"]]
    if eps:
        out["epsilon_correctors"] = stats(eps)
        hist = np.bincount(eps)
        out["epsilon_correctors_hist"] = {
            str(i): int(c) for i, c in enumerate(hist) if c}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--skip", type=int, default=2)
    ap.add_argument("--json")
    args = ap.parse_args()
    out = summarize(args.log, args.skip)
    text = json.dumps(out, indent=2)
    if args.json:
        with open(args.json, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0 if out.get("steps_completed") else 1


if __name__ == "__main__":
    sys.exit(main())
