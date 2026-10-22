"""Plot over time (ParaView's "Plot Over Time"): one cell, or the cells of a selection box, followed over every
written time for several fields (pure numpy, no NiceGUI).

A source is a boolean cell mask (point_mask / selection.box_mask); the numbers come from selection.time_series
(one field read per time: ~13 ms binary, ~280 ms ASCII on 486 k cells). Finished series are cached in memory by
(case, field, mask, times, mtimes, gas): changing the statistic or the field list never re-reads a time."""

from __future__ import annotations

import csv
import hashlib
import io
import math
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import Config
from .derived import region_signature
from .fields import StructuredGrid
from .meltpool import MeltMetrics
from .selection import TimePoint, cell_at, time_series, units

STATS = {"mean": "Mean", "wmean": "Mean (volume-weighted)", "min": "Min", "max": "Max"}
SOURCE_POINT, SOURCE_BOX = "point", "box"


# -- sources ---------------------------------------------------------------------------------

def point_index(grid: StructuredGrid, i: int, j: int, k: int) -> int:
    """Flat cell index of (i, j, k) in blockMesh order (x fastest); raises IndexError outside the mesh."""
    if not (0 <= i < grid.nx and 0 <= j < grid.ny and 0 <= k < grid.nz):
        raise IndexError(f"cell ({i}, {j}, {k}) outside the {grid.nx} x {grid.ny} x {grid.nz} mesh")
    return int(i + grid.nx * (j + grid.ny * k))


def point_mask(grid: StructuredGrid, i: int, j: int, k: int) -> np.ndarray:
    m = np.zeros(grid.n_cells, dtype=bool)
    m[point_index(grid, i, j, k)] = True
    return m


def point_from_plane(plane: str, i: int, j: int, normal_index: int) -> tuple[int, int, int]:
    """(i, j, k) of the cell clicked at column i, row j of a slice (see fields.slice_plane) at `normal_index`.
    xy: columns x, rows y, normal z; zy: columns z, rows y, normal x; zx: columns z, rows x, normal y."""
    if plane == "xy":
        return int(i), int(j), int(normal_index)
    if plane == "zy":
        return int(normal_index), int(j), int(i)
    if plane == "zx":
        return int(j), int(normal_index), int(i)
    raise ValueError(plane)


def point_label(grid: StructuredGrid, i: int, j: int, k: int) -> str:
    """'cell (i, j, k) at x, y, z = ... mm' (cell centre)."""
    lunit = units(grid)[0]
    x, y, z = cell_at(grid, point_index(grid, i, j, k))
    return f"cell (i {i}, j {j}, k {k}) at x = {x:.4g}, y = {y:.4g}, z = {z:.4g} {lunit}"


# -- series ----------------------------------------------------------------------------------

@dataclass
class Series:
    field: str
    stat: str                       # 'value' for a point, else a key of STATS
    times: list[float]              # s, every time asked for
    values: list[float | None]      # None: not readable, or no finite value (e.g. a gas cell of a ratio field)
    errors: int = 0                 # times that could not be read


def stat_value(tp: TimePoint, stat: str) -> float | None:
    """The chosen statistic of a time point (None when the time failed or nothing was valid)."""
    if tp.error or tp.stats is None or tp.stats.valid == 0:
        return None
    v = getattr(tp.stats, "mean" if stat == "value" else stat, None)
    return float(v) if v is not None and math.isfinite(v) else None


def series_from_points(field: str, stat: str, points: Sequence[TimePoint]) -> Series:
    return Series(field, stat, [p.time for p in points], [stat_value(p, stat) for p in points],
                  sum(1 for p in points if p.error))


def normalise(values: Sequence[float | None]) -> list[float | None]:
    """Scaled to 0..1 between the series' own min and max (a constant series: 0.5); None stays None."""
    fin = [v for v in values if v is not None]
    if not fin:
        return list(values)
    lo, hi = min(fin), max(fin)
    if not hi > lo:
        return [None if v is None else 0.5 for v in values]
    return [None if v is None else (v - lo) / (hi - lo) for v in values]


# -- cache + compute -------------------------------------------------------------------------

_CACHE: dict[tuple, list[TimePoint]] = {}
_CACHE_LOCK = threading.Lock()
_CACHE_MAX = 24


def _mtime(path: Path) -> float | None:
    for p in (path, path.with_name(path.name + ".gz")):
        try:
            return os.stat(p).st_mtime
        except OSError:
            continue
    return None


def mask_key(mask: np.ndarray) -> str:
    return hashlib.sha1(np.packbits(np.asarray(mask, dtype=bool).reshape(-1)).tobytes()).hexdigest()[:16]


def _cache_key(case: Path, field: str, times: Sequence[str], mask: np.ndarray, gas: bool,
               region: str | None = None) -> tuple:
    # the last time can still be rewritten while a run is going: its mtime is part of the key; a region filter
    # enters with its definition
    return (str(case), field, tuple(times), mask_key(mask), gas, _mtime(case / times[-1] / field) if times else None,
            region_signature(case, region))


def points_for(case: Path, field: str, times: Sequence[str], mask: np.ndarray, volumes: np.ndarray,
               cfg: Config | None, *, grid: StructuredGrid | None = None, exclude_gas: bool = False,
               cancel: threading.Event | None = None, progress: list[int] | None = None,
               region: str | None = None) -> list[TimePoint]:
    """selection.time_series with the in-memory cache; a cancelled (partial) result is not cached. region: only
    the cells of that pipeline region at each time."""
    key = _cache_key(case, field, times, mask, exclude_gas, region)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
    if hit is not None:
        if progress is not None:
            progress[0] += len(times)
        return hit
    pts = time_series(case, field, list(times), mask, volumes, cfg, exclude_gas=exclude_gas, grid=grid,
                      cancel=cancel, progress=progress, region=region)
    if len(pts) == len(times):
        with _CACHE_LOCK:
            _CACHE[key] = pts
            while len(_CACHE) > _CACHE_MAX:
                _CACHE.pop(next(iter(_CACHE)))
    return pts


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


def plot_over_time(case: Path, fields: Sequence[str], times: Sequence[str], mask: np.ndarray, volumes: np.ndarray,
                   cfg: Config | None, *, stat: str = "mean", grid: StructuredGrid | None = None,
                   gas_fields: Sequence[str] = (), cancel: threading.Event | None = None,
                   progress: list[int] | None = None, single_cell: bool = False,
                   region: str | None = None) -> list[Series]:
    """One Series per field over `times` (directory names). gas_fields: fields whose gas cells are left out
    (ratio fields such as metalBFraction). single_cell: the source is one cell, so the value is the cell's own
    ('value'); else `stat` (min / max / mean / wmean) of the box. region: only the cells of that pipeline region
    at each time (a clicked cell outside it is a gap). Stops at `cancel` (the series so far)."""
    if not single_cell and stat not in STATS:
        raise ValueError(f"statistic {stat!r}")
    out = []
    for f in fields:
        if cancel is not None and cancel.is_set():
            break
        pts = points_for(case, f, times, mask, volumes, cfg, grid=grid, exclude_gas=f in gas_fields,
                         cancel=cancel, progress=progress, region=region)
        out.append(series_from_points(f, "value" if single_cell else stat, pts))
    return out


# -- melt-pool metrics (already cached by Results > Melt pool: read only, never computed here) ---------

MELT_LABELS = {"width": "melt-pool width [mm]", "depth": "melt-pool depth [mm]", "length": "melt-pool length [mm]",
               "pool_b_share": "metal B in the pool"}


def melt_series(metrics: dict[str, MeltMetrics], times: Sequence[str]) -> list[Series]:
    """Series (field = a MELT_LABELS key) of the cached melt-pool metrics at the times that have them
    (width / depth / length of the epsilon1 > 0.5 pool; metal B's share when written). Empty when none cached."""
    ts = [float(n) for n in times]
    cols: dict[str, list[float | None]] = {k: [] for k in MELT_LABELS}
    have = False
    for n in times:
        m = metrics.get(n)
        ok = m is not None and not m.error
        have = have or ok
        e = m.molten_eps if ok else None
        cols["width"].append((e.width_mm if e else 0.0) if ok else None)
        cols["depth"].append((e.depth_mm if e else 0.0) if ok else None)
        cols["length"].append((e.length_mm if e else 0.0) if ok else None)
        cols["pool_b_share"].append(m.pool_b_share if ok else None)
    if not have:
        return []
    return [Series(k, "value", ts, v) for k, v in cols.items() if any(x is not None for x in v)]


# -- CSV -------------------------------------------------------------------------------------

def _num(v: float | None) -> str:
    return "" if v is None or not math.isfinite(v) else f"{v:.10g}"


def series_csv(series: Sequence[Series], units_of: dict[str, str] | None = None, *, comment: str = "") -> str:
    """time [s], time [ms], then one column per field ('Temperature max [K]'); the times of the first series
    (all series share the same times). `comment` becomes a '# ' first line (the source)."""
    if not series:
        return ""
    units_of = units_of or {}
    buf = io.StringIO()
    if comment:
        buf.write("# " + comment.replace("\n", " ") + "\n")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["time [s]", "time [ms]"] + [
        f"{s.field}{'' if s.stat == 'value' else ' ' + s.stat}" + (f" [{units_of[s.field]}]" if units_of.get(s.field)
                                                                   else "") for s in series])
    n = max(len(s.times) for s in series)
    times = max(series, key=lambda s: len(s.times)).times
    for k in range(n):
        w.writerow([_num(times[k]), _num(times[k] * 1e3)] + [_num(s.values[k]) if k < len(s.values) else ""
                                                             for s in series])
    return buf.getvalue()
