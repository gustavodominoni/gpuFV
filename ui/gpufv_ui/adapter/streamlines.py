"""Streamlines (ParaView's Stream Tracer) through a cell-centred velocity field on a structured block.

All seeds are integrated together (numpy, RK4, a step of half the local cell size), forward and backward, with
trilinear interpolation between cell centres (graded meshes: per-axis searchsorted). A line stops when it leaves the
box, when the speed drops to almost 0, when it crosses into the other phase (alpha.phase1 = 0.5, if a phase is
chosen) or after max_steps. tau along a line is the integration time [s] (negative before the seed): the browser
animates dashes with it, so they move at the true relative speed.

Streamlines are the instantaneous flow at one written time. Pathlines (particles followed over time) need the
velocity at time steps of microseconds, far finer than a usual writeInterval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .fields import StructuredGrid

GAS_ALPHA = 0.5


@dataclass
class Lines:
    verts: np.ndarray        # (m, 5) float32: x, y, z [display unit], colour value 0..1, tau [s]; consecutive pairs = segments
    n_lines: int
    n_points: int
    cmin: float
    cmax: float
    tref: float              # median line duration [s] (dash spacing for the animation)
    vmax: float              # max speed along the lines [m/s]


class Interp:
    """Trilinear interpolation of cell-centred values (any trailing shape) on a structured grid."""

    def __init__(self, grid: StructuredGrid) -> None:
        self.g = grid
        self.c = [np.asarray(a, dtype=np.float64) for a in (grid.xc, grid.yc, grid.zc)]
        self.e = [np.asarray(grid.edges(a), dtype=np.float64) for a in "xyz"]
        self.lo = np.array([e[0] for e in self.e])
        self.hi = np.array([e[-1] for e in self.e])
        self.h = [np.diff(e) for e in self.e]

    def _axis(self, a: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = self.c[a]
        if c.size == 1:
            z = np.zeros(x.shape, dtype=np.int64)
            return z, z, np.zeros(x.shape)
        i = np.clip(np.searchsorted(c, x) - 1, 0, c.size - 2)
        w = np.clip((x - c[i]) / (c[i + 1] - c[i]), 0.0, 1.0)
        return i, i + 1, w

    def __call__(self, field: np.ndarray, p: np.ndarray) -> np.ndarray:
        """field: (nz, ny, nx, ...) values; p: (n, 3) points [m]."""
        (i0, i1, wx), (j0, j1, wy), (k0, k1, wz) = (self._axis(a, p[:, a]) for a in range(3))
        sh = (-1,) + (1,) * (field.ndim - 3)
        wx, wy, wz = wx.reshape(sh), wy.reshape(sh), wz.reshape(sh)
        def lerp_x(k, j):
            return field[k, j, i0] * (1 - wx) + field[k, j, i1] * wx
        a0 = lerp_x(k0, j0) * (1 - wy) + lerp_x(k0, j1) * wy
        a1 = lerp_x(k1, j0) * (1 - wy) + lerp_x(k1, j1) * wy
        return a0 * (1 - wz) + a1 * wz

    def cell_size(self, p: np.ndarray) -> np.ndarray:
        """Smallest edge of the cell holding each point."""
        out = np.full(len(p), np.inf)
        for a in range(3):
            i = np.clip(np.searchsorted(self.e[a], p[:, a]) - 1, 0, self.h[a].size - 1)
            out = np.minimum(out, self.h[a][i])
        return out

    def inside(self, p: np.ndarray) -> np.ndarray:
        return np.all((p >= self.lo) & (p <= self.hi), axis=1)


def _grid3(grid: StructuredGrid, v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v.reshape((grid.nz, grid.ny, grid.nx) + v.shape[1:])


def seeds(grid: StructuredGrid, n: int, *, speed: np.ndarray, alpha: np.ndarray | None = None, phase: str = "gas",
          box: tuple[Any, Any] | None = None, weighted: bool = True, rng_seed: int = 1) -> np.ndarray:
    """n seed points [m] at random cells of the phase (inside box if given), chosen with probability ~ speed
    (weighted: the fast flow, e.g. the plume) or uniformly; jittered inside their cell."""
    rng = np.random.default_rng(rng_seed)
    ok = np.isfinite(speed) & (speed > 0)
    if alpha is not None and phase in ("gas", "metal"):
        ok &= (alpha < GAS_ALPHA) if phase == "gas" else (alpha >= GAS_ALPHA)
    xc, yc, zc = (np.asarray(a, dtype=np.float64) for a in (grid.xc, grid.yc, grid.zc))
    kk, jj, ii = np.unravel_index(np.arange(grid.n_cells), (grid.nz, grid.ny, grid.nx))
    if box is not None:
        lo, hi = np.asarray(box[0], float), np.asarray(box[1], float)
        ok &= (xc[ii] >= lo[0]) & (xc[ii] <= hi[0]) & (yc[jj] >= lo[1]) & (yc[jj] <= hi[1]) \
            & (zc[kk] >= lo[2]) & (zc[kk] <= hi[2])
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return np.zeros((0, 3))
    w = speed[idx] if weighted else np.ones(idx.size)
    w = w / w.sum()
    pick = rng.choice(idx, size=min(n, idx.size), replace=False, p=w)
    i, j, k = ii[pick], jj[pick], kk[pick]
    e = [np.asarray(grid.edges(a), dtype=np.float64) for a in "xyz"]
    pts = np.stack([e[0][i] + rng.random(i.size) * (e[0][i + 1] - e[0][i]),
                    e[1][j] + rng.random(j.size) * (e[1][j + 1] - e[1][j]),
                    e[2][k] + rng.random(k.size) * (e[2][k + 1] - e[2][k])], axis=1)
    return pts


def trace(grid: StructuredGrid, U: np.ndarray, seed_pts: np.ndarray, *, alpha: np.ndarray | None = None,
          phase: str = "all", colour: np.ndarray | None = None, crange: tuple[float, float] | None = None,
          max_steps: int = 1500, step_frac: float = 0.5, scale: float = 1e3, max_points: int = 600_000) -> Lines:
    """Streamlines through U ((n_cells, 3) [m/s]) from seed_pts ((n, 3) [m]). colour: a cell field to colour by
    (default: the speed); crange: its range (default: min/max along the lines)."""
    ip = Interp(grid)
    Ug = _grid3(grid, U)
    Ag = None if alpha is None or phase == "all" else _grid3(grid, alpha)
    Cg = _grid3(grid, colour) if colour is not None else None
    n = len(seed_pts)
    vmax_field = float(np.nanmax(np.linalg.norm(U, axis=1))) if len(U) else 0.0
    vmin = 1e-6 * max(vmax_field, 1e-30)

    def vel(p: np.ndarray) -> np.ndarray:
        return ip(Ug, p)

    def wrong_phase(p: np.ndarray) -> np.ndarray:
        if Ag is None:
            return np.zeros(len(p), dtype=bool)
        a = ip(Ag, p)
        return a >= GAS_ALPHA if phase == "gas" else a < GAS_ALPHA

    runs = []                                   # per direction: (pos (s, n, 3), tau (s, n), alive (s, n))
    for d in (1.0, -1.0):
        p = np.array(seed_pts, dtype=np.float64)
        tau = np.zeros(n)
        alive = ip.inside(p) & ~wrong_phase(p)
        P, T, A = [p.copy()], [tau.copy()], [alive.copy()]
        for _ in range(max_steps):
            if not alive.any():
                break
            q = p[alive]
            v1 = vel(q)
            sp = np.linalg.norm(v1, axis=1)
            moving = sp > vmin
            dt = d * step_frac * ip.cell_size(q) / np.maximum(sp, vmin)
            k2 = vel(q + 0.5 * dt[:, None] * v1)
            k3 = vel(q + 0.5 * dt[:, None] * k2)
            k4 = vel(q + dt[:, None] * k3)
            q2 = q + dt[:, None] / 6.0 * (v1 + 2 * k2 + 2 * k3 + k4)
            ok = moving & ip.inside(q2) & ~wrong_phase(q2)
            ai = np.flatnonzero(alive)
            p[ai[ok]] = q2[ok]
            tau[ai[ok]] += dt[ok]
            alive[ai[~ok]] = False
            P.append(p.copy()); T.append(tau.copy()); A.append(alive.copy())
        runs.append((np.array(P), np.array(T), np.array(A)))

    lines, durs = [], []
    total = 0
    for s in range(n):
        parts = []
        for r, (P, T, A) in enumerate(runs):
            m = int(A[:, s].sum())                  # steps taken while alive (the seed counts once)
            if m == 0:
                continue
            seg_p, seg_t = P[:m, s], T[:m, s]
            if r == 1:
                seg_p, seg_t = seg_p[::-1], seg_t[::-1]
            parts.append((r, seg_p, seg_t))
        if not parts:
            continue
        fw = next((x for x in parts if x[0] == 0), None)
        bw = next((x for x in parts if x[0] == 1), None)
        sp_, st_ = [], []
        if bw is not None:                          # backward part, reversed; its last point is the seed
            sp_.append(bw[1][:-1] if fw is not None else bw[1])
            st_.append(bw[2][:-1] if fw is not None else bw[2])
        if fw is not None:
            sp_.append(fw[1])
            st_.append(fw[2])
        pts, tt = np.concatenate(sp_), np.concatenate(st_)
        if len(pts) < 2:
            continue
        if total + len(pts) > max_points:
            break
        total += len(pts)
        lines.append((pts, tt))
        durs.append(tt[-1] - tt[0])

    if not lines:
        return Lines(np.zeros((0, 5), np.float32), 0, 0, 0.0, 1.0, 1.0, 0.0)
    allp = np.concatenate([x[0] for x in lines])
    sp_all = np.linalg.norm(vel(allp), axis=1)
    cval = ip(Cg, allp) if Cg is not None else sp_all
    lo, hi = crange if crange else (0.0 if Cg is None else float(np.nanmin(cval)), float(np.nanmax(cval)))
    span = (hi - lo) or 1.0
    cn = np.clip((cval - lo) / span, 0.0, 1.0)
    out, off = [], 0
    for pts, tt in lines:
        m = len(pts)
        v = np.column_stack([pts * scale, cn[off:off + m], tt]).astype(np.float32)
        off += m
        out.append(np.stack([v[:-1], v[1:]], axis=1).reshape(-1, 5))     # line segments
    return Lines(np.concatenate(out), len(lines), total, float(lo), float(hi),
                 float(np.median(durs)) if durs else 1.0, float(sp_all.max()))
