#!/usr/bin/env python3
"""Melt-pool metrics of written beamWeldFoam time directories (ASCII).

    meltpool.py <C file> <time dir>... [--label name]...

For each time directory: the cells of the metal (alpha.phase1 > 0.5) that
are molten by two definitions, epsilon1 > 0.5 and Temperature > Tsolidus
(1878 K, EB_3D_coarse's phase 1), and for each the cell count, the extents
of the cell centres along x (width), y (depth direction: the beam enters
from y = 0) and z (length, the travel direction), and the peak temperature.
C is the cell-centre field written by `postProcess -func writeCellCentres`.
The extents are between cell centres (add one cell size for the full
extent; the mesh is uniform). When the time directory has gpuFV's
fusionZone and Tmax (running maxima of alpha1*epsilon1 and T), the fusion
zone is reported by both definitions as well.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
from compare_fields import read_lists  # noqa: E402

TSOLIDUS = 1878.0


def internal(path):
    return read_lists(path)["internal"]


def metrics(cells, C):
    if not cells:
        return None
    xs = [C[i][0] for i in cells]
    ys = [C[i][1] for i in cells]
    zs = [C[i][2] for i in cells]
    return {
        "n": len(cells),
        "x": (min(xs), max(xs)),
        "y": (min(ys), max(ys)),
        "z": (min(zs), max(zs)),
    }


def fmt(m):
    if m is None:
        return "none"
    mm = 1e3
    return (
        f"cells {m['n']:6d}  width x {(m['x'][1]-m['x'][0])*mm:.4f} mm"
        f" [{m['x'][0]*mm:.4f}, {m['x'][1]*mm:.4f}]"
        f"  depth y {(m['y'][1]-m['y'][0])*mm:.4f} mm"
        f" [{m['y'][0]*mm:.4f}, {m['y'][1]*mm:.4f}]"
        f"  length z {(m['z'][1]-m['z'][0])*mm:.4f} mm"
        f" [{m['z'][0]*mm:.4f}, {m['z'][1]*mm:.4f}]"
    )


def main():
    args = sys.argv[1:]
    labels = []
    while "--label" in args:
        k = args.index("--label")
        labels.append(args[k + 1])
        del args[k:k + 2]
    C = internal(args[0])
    for k, d in enumerate(args[1:]):
        name = labels[k] if k < len(labels) else d
        T = [v[0] for v in internal(os.path.join(d, "Temperature"))]
        eps = [v[0] for v in internal(os.path.join(d, "epsilon1"))]
        alpha = [v[0] for v in internal(os.path.join(d, "alpha.phase1"))]
        if len(eps) == 1:
            eps = eps*len(T)
        metal = [i for i in range(len(T)) if alpha[i] > 0.5]
        by_eps = [i for i in metal if eps[i] > 0.5]
        by_T = [i for i in metal if T[i] > TSOLIDUS]
        print(f"{name}:")
        print(f"  peak T {max(T):.4f} K; metal cells {len(metal)}")
        print(f"  molten (epsilon1 > 0.5): {fmt(metrics(by_eps, C))}")
        print(f"  molten (T > {TSOLIDUS:g} K): {fmt(metrics(by_T, C))}")
        # gpuFV's running maxima since the run's start time. fusionZone is
        # the max of alpha1*epsilon1 (epsilon1 is 1 in the gas), so all
        # cells count; Tmax is unmasked, so only the current metal counts
        fz = os.path.join(d, "fusionZone")
        if os.path.exists(fz):
            f = [v[0] for v in internal(fz)]
            fused = [i for i in range(len(f)) if f[i] > 0.5]
            print(f"  fusion zone (max alpha1*epsilon1 > 0.5): {fmt(metrics(fused, C))}")
        tm = os.path.join(d, "Tmax")
        if os.path.exists(tm):
            t = [v[0] for v in internal(tm)]
            hot = [i for i in metal if t[i] > TSOLIDUS]
            print(f"  peak Tmax {max(t):.4f} K;"
                  f" fusion zone (max T > {TSOLIDUS:g} K): {fmt(metrics(hot, C))}")


if __name__ == "__main__":
    main()
