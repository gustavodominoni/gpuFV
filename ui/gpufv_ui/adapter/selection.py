"""Post-processing of a box of selected cells (pure numpy, no NiceGUI).

A Box is an axis-aligned region in metres; a cell is selected when its
centre is inside (inclusive, with a tolerance of 1e-6 of the smallest cell
along each axis). Volumes are the true cell volumes (graded meshes), never
n x mean. NaN values are ignored; `exclude` (e.g. the gas cells, where a
ratio field means nothing) removes cells from the selection. On an
"indices" grid (no mesh coordinates) lengths are cell indices and volumes
cell counts: see units().
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass, field as dc_field
from pathlib import Path

import numpy as np

from ..config import Config
from .derived import outside, read_field_any
from .fields import StructuredGrid, read_field
from .foamdict import FoamDict
from .materials import to_float

PLANES = {"xy": ("x", "y", "z"), "zy": ("z", "y", "x"), "zx": ("z", "x", "y")}     # (h, v, normal)
_AX = {"x": 2, "y": 1, "z": 0}                                                     # axis in (nz, ny, nx)


@dataclass(frozen=True)
class Box:                      # metres
    lo: tuple[float, float, float]
    hi: tuple[float, float, float]


def units(grid: StructuredGrid) -> tuple[str, float, str, float]:
    """(length unit, metres -> it, volume unit, m^3 -> it)."""
    return ("mm", 1e3, "mm³", 1e9) if grid.source != "indices" else ("cell", 1.0, "cells", 1.0)


def _centres(grid: StructuredGrid, axis: str) -> np.ndarray:
    return np.asarray({"x": grid.xc, "y": grid.yc, "z": grid.zc}[axis], dtype=float)


def _n(grid: StructuredGrid, axis: str) -> int:
    return {"x": grid.nx, "y": grid.ny, "z": grid.nz}[axis]


def box_from_plane(grid: StructuredGrid, plane: str, rect_m: tuple[tuple[float, float], tuple[float, float]],
                   depth_m: tuple[float, float] | None, index: int) -> Box:
    """Box from a rectangle drawn on a slice: rect_m = ((h0, h1), (v0, v1)) along the plane's axes; along the
    normal the range depth_m, or (None) the cell layer at `index` (between that cell's own edges)."""
    if plane not in PLANES:
        raise ValueError(plane)
    h, v, nrm = PLANES[plane]
    if depth_m is None:
        e = grid.edges(nrm)
        k = min(max(int(index), 0), _n(grid, nrm) - 1)
        depth_m = (float(e[k]), float(e[k + 1]))
    rng = {h: rect_m[0], v: rect_m[1], nrm: depth_m}
    lo = tuple(float(min(rng[a])) for a in "xyz")
    hi = tuple(float(max(rng[a])) for a in "xyz")
    return Box(lo, hi)        # type: ignore[arg-type]


def _axis_in(grid: StructuredGrid, box: Box, axis: str) -> np.ndarray:
    c = _centres(grid, axis)
    d = np.abs(np.diff(grid.edges(axis)))
    tol = 1e-6 * float(d.min()) if d.size else 0.0
    k = "xyz".index(axis)
    return (c >= box.lo[k] - tol) & (c <= box.hi[k] + tol)


def box_mask(grid: StructuredGrid, box: Box) -> np.ndarray:
    """(n_cells,) bool in blockMesh order (x fastest, then y, then z)."""
    mx, my, mz = (_axis_in(grid, box, a) for a in "xyz")
    return (mz[:, None, None] & my[None, :, None] & mx[None, None, :]).ravel()


def box_cells(grid: StructuredGrid, box: Box) -> tuple[int, int, int]:
    """Cells of the box along x, y and z."""
    return tuple(int(_axis_in(grid, box, a).sum()) for a in "xyz")        # type: ignore[return-value]


# -- statistics -------------------------------------------------------------------

@dataclass
class Stats:
    cells: int                         # selected minus excluded
    volume_mm3: float                  # their true volume (mm³, or cells on an indices grid)
    valid: int = 0                     # cells with a finite value (the ones the values below use)
    excluded: int = 0                  # selected cells removed by `exclude`
    min: float | None = None
    max: float | None = None
    mean: float | None = None          # plain mean of the cells
    wmean: float | None = None         # volume-weighted mean
    std: float | None = None           # plain standard deviation (population)
    wstd: float | None = None          # volume-weighted standard deviation
    min_at: tuple[float, float, float] | None = None     # cell centre (mm) of the min and max (with a grid)
    max_at: tuple[float, float, float] | None = None


@dataclass
class Above:
    threshold: float
    cells: int
    volume_mm3: float
    fraction: float | None             # of the selection's volume (valid cells)


def _flat(a: np.ndarray | None) -> np.ndarray | None:
    return None if a is None else np.asarray(a).reshape(-1)


def _select(values: np.ndarray, mask: np.ndarray, exclude: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """(selected after exclusion, selected with a finite value) masks."""
    v, m = _flat(values), _flat(mask).astype(bool)
    if v.size != m.size:
        raise ValueError(f"{v.size} values for {m.size} cells")
    sel = m & ~_flat(exclude).astype(bool) if exclude is not None else m
    return sel, sel & np.isfinite(v)


def cell_at(grid: StructuredGrid, flat_index: int) -> tuple[float, float, float]:
    _, s, _, _ = units(grid)
    i, j, k = flat_index % grid.nx, (flat_index // grid.nx) % grid.ny, flat_index // (grid.nx * grid.ny)
    return float(grid.xc[i] * s), float(grid.yc[j] * s), float(grid.zc[k] * s)


def stats(values: np.ndarray, mask: np.ndarray, volumes: np.ndarray, exclude: np.ndarray | None = None, *,
          grid: StructuredGrid | None = None, vol_scale: float | None = None) -> Stats:
    """Statistics of the selected cells; volumes (n_cells,) or (nz, ny, nx) in m³. With `grid` the min/max
    locations (and the volume unit) come from it; vol_scale overrides m³ -> mm³ (1e9)."""
    vs = vol_scale if vol_scale is not None else (units(grid)[3] if grid is not None else 1e9)
    v, w = _flat(values).astype(float), _flat(volumes).astype(float)
    sel, ok = _select(v, mask, exclude)
    m = _flat(mask).astype(bool)
    out = Stats(int(sel.sum()), float(w[sel].sum()) * vs, int(ok.sum()), int((m & ~sel).sum()))
    if out.valid == 0:
        return out
    idx = np.flatnonzero(ok)
    x, wx = v[idx], w[idx]
    out.min, out.max = float(x.min()), float(x.max())
    out.mean, out.std = float(x.mean()), float(x.std())
    ws = float(wx.sum())
    if ws > 0:
        out.wmean = float((x * wx).sum() / ws)
        out.wstd = float(np.sqrt(max(0.0, ((x - out.wmean) ** 2 * wx).sum() / ws)))
    if grid is not None:
        out.min_at, out.max_at = cell_at(grid, int(idx[x.argmin()])), cell_at(grid, int(idx[x.argmax()]))
    return out


def above(values: np.ndarray, mask: np.ndarray, volumes: np.ndarray, threshold: float,
          exclude: np.ndarray | None = None, *, vol_scale: float = 1e9) -> Above:
    """Cells and volume of the selection with value > threshold (e.g. Tsolidus)."""
    v, w = _flat(values).astype(float), _flat(volumes).astype(float)
    _, ok = _select(v, mask, exclude)
    hot = ok & (v > threshold)
    tot = float(w[ok].sum())
    vol = float(w[hot].sum())
    return Above(float(threshold), int(hot.sum()), vol * vol_scale, vol / tot if tot > 0 else None)


@dataclass
class Histogram:
    edges: np.ndarray                  # bins + 1 bin edges (field unit); empty when nothing is selected
    volume_mm3: np.ndarray             # volume per bin
    counts: np.ndarray                 # cells per bin


def histogram(values: np.ndarray, mask: np.ndarray, volumes: np.ndarray, bins: int = 30,
              exclude: np.ndarray | None = None, *, value_range: tuple[float, float] | None = None,
              vol_scale: float = 1e9) -> Histogram:
    """Volume-weighted histogram of the selected finite values."""
    v, w = _flat(values).astype(float), _flat(volumes).astype(float)
    _, ok = _select(v, mask, exclude)
    if not ok.any():
        return Histogram(np.zeros(0), np.zeros(0), np.zeros(0, dtype=int))
    x, wx = v[ok], w[ok]
    lo, hi = value_range if value_range is not None else (float(x.min()), float(x.max()))
    if not hi > lo:
        lo, hi = lo - (abs(lo) * 1e-6 or 0.5), hi + (abs(hi) * 1e-6 or 0.5)
    vol, edges = np.histogram(x, bins=max(1, int(bins)), range=(lo, hi), weights=wx)
    cnt, _ = np.histogram(x, bins=edges)
    return Histogram(edges, vol * vol_scale, cnt)


def profile(grid: StructuredGrid, values: np.ndarray, mask: np.ndarray, axis: str, how: str = "mean",
            exclude: np.ndarray | None = None, volumes: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Along x, y or z: for each cell row (index along the axis) holding selected cells, the volume-weighted
    mean / max / min over them. Returns (cell centres in mm, values); NaN where a row has no finite value."""
    if axis not in _AX or how not in ("mean", "max", "min"):
        raise ValueError(f"profile({axis!r}, {how!r})")
    v = grid.as_3d(_flat(values).astype(float))
    sel, ok = _select(v, mask, exclude)
    s3, o3 = grid.as_3d(sel), grid.as_3d(ok)
    others = tuple(a for a in (0, 1, 2) if a != _AX[axis])
    rows = s3.any(axis=others)
    with np.errstate(invalid="ignore", divide="ignore"):
        if how == "mean":
            w = grid.cell_volumes() if volumes is None else np.asarray(volumes, dtype=float).reshape(v.shape)
            num = np.where(o3, np.nan_to_num(v) * w, 0.0).sum(axis=others)
            den = np.where(o3, w, 0.0).sum(axis=others)
            out = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
        else:
            fill = -np.inf if how == "max" else np.inf
            red = (np.max if how == "max" else np.min)(np.where(o3, v, fill), axis=others)
            out = np.where(np.isfinite(red), red, np.nan)
    _, sc, _, _ = units(grid)
    return _centres(grid, axis)[rows] * sc, out[rows]


# -- material presets ------------------------------------------------------------------

def metal_temperatures(case: Path, rel: str = "constant/physicalProperties.phase1") -> dict[str, float]:
    """{'Tsolidus': .., 'Tliquidus': ..} of the metal, the ones that are written (dimensioned values too)."""
    try:
        fd = FoamDict.from_file(case / rel)
    except OSError:
        return {}
    out = {}
    for k in ("Tsolidus", "Tliquidus"):
        v = to_float(fd.get(k))
        if v is not None:
            out[k] = v
    return out


# -- over the written times ---------------------------------------------------------------

@dataclass
class TimePoint:
    time: float
    time_name: str
    stats: Stats | None = None
    above: list[Above] = dc_field(default_factory=list)    # one per threshold
    error: str = ""


def time_series(case: Path, field: str, times: Sequence[str], mask: np.ndarray, volumes: np.ndarray,
                cfg: Config | None = None, *, thresholds: Sequence[float] = (), exclude_gas: bool = False,
                grid: StructuredGrid | None = None, cancel: threading.Event | None = None,
                progress: list[int] | None = None, region: str | None = None) -> list[TimePoint]:
    """Stats of the selection for each written time (reads the field per time). exclude_gas: the gas cells
    of each time (cfg meltpool.metal_field <= meltpool.metal_threshold) are excluded; region: so are the cells
    outside that pipeline region at each time (derived.outside). Stops early when `cancel` is set (the points so
    far are returned); progress[0] counts the times done."""
    mp = (cfg.get("meltpool", {}) if cfg is not None else {}) or {}
    metal_f, metal_thr = str(mp.get("metal_field", "alpha.phase1")), float(mp.get("metal_threshold", 0.5))
    m, w = _flat(mask).astype(bool), _flat(volumes).astype(float)
    n = m.size
    vs = units(grid)[3] if grid is not None else 1e9
    out: list[TimePoint] = []
    for name in times:
        if cancel is not None and cancel.is_set():
            break
        tp = TimePoint(float(name), name)
        try:
            v = read_field_any(case / name / field, n_cells=n).scalar(n)        # written or derived
            ex = None
            if exclude_gas:
                ex = read_field(case / name / metal_f).scalar(n) <= metal_thr
            if v.size != n or (ex is not None and ex.size != n):
                raise ValueError(f"field size differs from the mesh ({n} cells)")
            out_r = outside(case, name, region, n)
            if out_r is not None:
                ex = out_r if ex is None else (ex | out_r)
            tp.stats = stats(v, m, w, ex, grid=grid, vol_scale=vs)
            tp.above = [above(v, m, w, t, ex, vol_scale=vs) for t in thresholds]
        except (OSError, ValueError) as e:
            tp.error = f"{type(e).__name__}: {e}"
        out.append(tp)
        if progress is not None:
            progress[0] += 1
    return out
