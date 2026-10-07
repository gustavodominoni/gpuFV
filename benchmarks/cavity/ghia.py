#!/usr/bin/env python3
"""Lid-driven cavity centreline velocities against Ghia, Ghia & Shin (1982).

    ghia.py <timeDir> <N> <Re> [--label text]

<timeDir> holds an ASCII U of an N x N single-block cavity (blockMesh order,
x fastest), lid at the top moving in +x with speed 1, side length L. Prints
u along the vertical centreline and v along the horizontal one at Ghia's
points, and the largest absolute deviations (velocities relative to the lid
speed, coordinates relative to L).

Reference: U. Ghia, K. N. Ghia, C. T. Shin, "High-Re solutions for
incompressible flow using the Navier-Stokes equations and a multigrid
method", J. Comput. Phys. 48 (1982) 387-411, Tables I (u) and II (v),
129 x 129 grid.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tests"))
from compare_fields import read_lists  # noqa: E402

GHIA_Y = [1.0000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172,
          0.5000, 0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547,
          0.0000]
GHIA_U = {
    100: [1.00000, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332,
          -0.13641, -0.20581, -0.21090, -0.15662, -0.10150, -0.06434,
          -0.04775, -0.04192, -0.03717, 0.00000],
    1000: [1.00000, 0.65928, 0.57492, 0.51117, 0.46604, 0.33304, 0.18719,
           0.05702, -0.06080, -0.10648, -0.27805, -0.38289, -0.29730,
           -0.22220, -0.20196, -0.18109, 0.00000],
}
GHIA_X = [1.0000, 0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047,
          0.5000, 0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625,
          0.0000]
GHIA_V = {
    100: [0.00000, -0.05906, -0.07391, -0.08864, -0.10313, -0.16914,
          -0.22445, -0.24533, 0.05454, 0.17527, 0.17507, 0.16077, 0.12317,
          0.10890, 0.10091, 0.09233, 0.00000],
    1000: [0.00000, -0.21388, -0.27669, -0.33714, -0.39188, -0.51550,
           -0.42665, -0.31966, 0.02526, 0.32235, 0.33075, 0.37095, 0.32627,
           0.30353, 0.29012, 0.27485, 0.00000],
}


def interp(xs, ys, x):
    for k in range(len(xs) - 1):
        if xs[k] <= x <= xs[k + 1]:
            t = (x - xs[k])/(xs[k + 1] - xs[k])
            return ys[k] + t*(ys[k + 1] - ys[k])
    raise ValueError(x)


def centrelines(U, n):
    """u(y) at x = 1/2 and v(x) at y = 1/2, with the wall values"""
    if n % 2:
        cols = rows = [n//2]
    else:
        cols = rows = [n//2 - 1, n//2]
    pos = [0.0] + [(k + 0.5)/n for k in range(n)] + [1.0]
    u = [0.0] + [sum(U[i + n*j][0] for i in cols)/len(cols) for j in range(n)] + [1.0]
    v = [0.0] + [sum(U[i + n*j][1] for j in rows)/len(rows) for i in range(n)] + [0.0]
    return pos, u, v


def main():
    args = sys.argv[1:]
    label = ""
    if "--label" in args:
        k = args.index("--label")
        label = args[k + 1]
        del args[k:k + 2]
    time_dir, n, re = args[0], int(args[1]), int(args[2])
    U = read_lists(os.path.join(time_dir, "U"))["internal"]
    if len(U) != n*n:
        sys.exit(f"ghia.py: {len(U)} cells, expected {n}x{n}")
    pos, u, v = centrelines(U, n)
    print(f"ghia ({label}) Re {re}, {n}x{n}: {time_dir}")
    print("     y   u(Ghia)   u(here)  |    x   v(Ghia)   v(here)")
    eu = ev = 0.0
    for y, ug, x, vg in zip(GHIA_Y, GHIA_U[re], GHIA_X, GHIA_V[re]):
        uh = interp(pos, u, y)
        vh = interp(pos, v, x)
        eu = max(eu, abs(uh - ug))
        ev = max(ev, abs(vh - vg))
        print(f"  {y:.4f} {ug:9.5f} {uh:9.5f}  | {x:.4f} {vg:9.5f} {vh:9.5f}")
    print(f"ghia ({label}): max |u - u_Ghia| = {eu:.4f}, "
          f"max |v - v_Ghia| = {ev:.4f} (lid speed 1)")


if __name__ == "__main__":
    main()
