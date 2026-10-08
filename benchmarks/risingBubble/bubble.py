#!/usr/bin/env python3
"""Bubble centroid and rise velocity (Hysing et al. 2009 definitions):

    bubble.py <caseDir> [<caseDir> ...] <time>

yc = sum(y (1 - alpha) V)/sum((1 - alpha) V), vc = the same weighting of
U_y, for the gas phase 1 - alpha.water. Needs 0/C and 0/Vc
(writeCellCentres, writeCellVolumes).
"""
import re
import sys


def internal(path, vector=False):
    text = open(path).read()
    i = text.find("internalField")
    rest = text[i + len("internalField"):]
    m = re.match(r"\s*nonuniform\s+List<\w+>\s*(\d+)\s*\(", rest)
    n = int(m.group(1))
    body = rest[m.end():]
    if vector:
        return [tuple(float(x) for x in t.group(1).split())
                for t in re.finditer(r"\(([^()]*)\)", body)][:n]
    return [float(x) for x in body.split(")")[0].split()][:n]


*cases, t = sys.argv[1:]
for c in cases:
    C = internal(f"{c}/0/C", vector=True)
    V = internal(f"{c}/0/Vc")
    a = internal(f"{c}/{t}/alpha.water")
    U = internal(f"{c}/{t}/U", vector=True)
    w = [(1 - ai)*vi for ai, vi in zip(a, V)]
    sw = sum(w)
    yc = sum(wi*ci[1] for wi, ci in zip(w, C))/sw
    vc = sum(wi*ui[1] for wi, ui in zip(w, U))/sw
    print(f"  {c} t = {t}: centroid y {yc:.10f}, rise velocity {vc:.10f},"
          f" gas area {sw/0.01:.10f}")
