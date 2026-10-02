"""Write a 3-D 7-point Poisson matrix (SPD, Dirichlet walls) and a right-hand
side in AmgX's MatrixMarket format, for solver smoke tests.

    gpufv-python scripts/smoke/make_poisson_mtx.py 40 out.mtx
"""

import sys

import numpy as np


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    path = sys.argv[2] if len(sys.argv) > 2 else "poisson.mtx"

    N = n**3
    idx = np.arange(N).reshape((n, n, n), order="F")

    rows = [idx.ravel(order="F")]
    cols = [idx.ravel(order="F")]
    vals = [np.full(N, 6.0)]

    for axis in range(3):
        lo = [slice(None)]*3
        hi = [slice(None)]*3
        lo[axis] = slice(0, n - 1)
        hi[axis] = slice(1, n)
        a = idx[tuple(lo)].ravel(order="F")
        b = idx[tuple(hi)].ravel(order="F")
        rows += [a, b]
        cols += [b, a]
        vals += [np.full(a.size, -1.0), np.full(a.size, -1.0)]

    r = np.concatenate(rows)
    c = np.concatenate(cols)
    v = np.concatenate(vals)
    order = np.lexsort((c, r))
    r, c, v = r[order], c[order], v[order]

    rhs = np.ones(N)

    with open(path, "w") as f:
        # AmgX reads the rhs that follows the matrix when flagged in the header
        f.write("%%MatrixMarket matrix coordinate real general\n")
        f.write("%%AMGX rhs\n")
        f.write(f"{N} {N} {v.size}\n")
        np.savetxt(f, np.column_stack((r + 1, c + 1, v)), fmt="%d %d %.1f")
        np.savetxt(f, rhs, fmt="%.1f")

    print(f"Wrote {path}: {N} rows, {v.size} non-zeros")


if __name__ == "__main__":
    main()
