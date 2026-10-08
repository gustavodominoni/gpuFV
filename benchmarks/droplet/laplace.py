#!/usr/bin/env python3
"""Laplace pressure jump and spurious currents of static-droplet results.

    laplace.py <timeDir> [<timeDir> ...] <expectedJump>

Per time directory: the jump = mean p_rgh where alpha.water > 0.99 minus
the mean where alpha.water < 0.01 (no gravity, so p_rgh = p), its error
against the expected sigma/R, and the largest |U|.
"""
import math
import re
import sys


def internal(path, vector=False):
    text = open(path).read()
    i = text.find("internalField")
    rest = text[i + len("internalField"):]
    m = re.match(r"\s*nonuniform\s+List<\w+>\s*(\d+)\s*\(", rest)
    if not m:
        raise ValueError(f"{path}: not a nonuniform internalField")
    n = int(m.group(1))
    body = rest[m.end():]
    if vector:
        vals = [tuple(float(x) for x in t.group(1).split())
                for t in re.finditer(r"\(([^()]*)\)", body)][:n]
    else:
        vals = [float(x) for x in body.split(")")[0].split()][:n]
    return vals


dirs, expected = sys.argv[1:-1], float(sys.argv[-1])
for d in dirs:
    a = internal(f"{d}/alpha.water")
    p = internal(f"{d}/p_rgh")
    U = internal(f"{d}/U", vector=True)
    inside = [pi for ai, pi in zip(a, p) if ai > 0.99]
    outside = [pi for ai, pi in zip(a, p) if ai < 0.01]
    jump = sum(inside)/len(inside) - sum(outside)/len(outside)
    umax = max(math.sqrt(x*x + y*y + z*z) for x, y, z in U)
    print(f"  {d}: jump {jump:.6f} Pa (expected {expected:g}, error"
          f" {100*(jump - expected)/expected:+.3f}%), max|U| {umax:.4e} m/s")
