"""Probes and plots (ParaView's Probe Location + Plot Data Over Time, Plot Over Line, Integrate Variables) on a
structured single-block mesh: pure numpy, no NiceGUI.

Every field is read through adapter.derived (written or derived fields), once per (time, field); the finished numbers
are cached in memory per (case, time, field, file signature, ...), so changing a point, a time range or a quantity
only reads what is new, and revisiting a plot is instant.

Units: points and lines are given in the grid's length unit (mm; cell indices for a mesh without coordinates);
volumes and integrals are in that unit cubed (mm³)."""

from __future__ import annotations

import csv
import io
import json
import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import derived
from .fields import FieldFormatError, StructuredGrid, time_dirs

READ_ERRORS = (OSError, FieldFormatError, derived.DerivedError, ValueError, KeyError, IndexError)
TEMPERATURE_FIELDS = ("Temperature", "T")
T_COOL_HIGH, T_COOL_LOW = 1073.0, 773.0                  # t8/5 [K]
MODES = {"linear": "Trilinear interpolation", "nearest": "Nearest cell"}
QUANTITIES = {"volume": "Region volume", "integral": "Integral of the field", "mean": "Volume-weighted mean",
              "min": "Minimum", "max": "Maximum"}


@dataclass
class Trace:
    """One curve: values over `x` (time [s] for probes and integrals, distance for a line)."""
    name: str
    unit: str
    x: list[float]
    values: list[float | None]
    key: str = ""                  # series group (the field, or the quantity): same key = same y axis
    meta: dict = field(default_factory=dict)


# -- caches ------------------------------------------------------------------------------------

_CACHE: dict[tuple, object] = {}
_LOCK = threading.Lock()
_CACHE_MAX = 60000


def _get(key: tuple):
    with _LOCK:
        return _CACHE.get(key)


def _put(key: tuple, value: object) -> None:
    with _LOCK:
        _CACHE[key] = value
        if len(_CACHE) > _CACHE_MAX:
            for k in list(_CACHE)[: len(_CACHE) - _CACHE_MAX + _CACHE_MAX // 10]:
                _CACHE.pop(k, None)


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()


def cache_size() -> int:
    with _LOCK:
        return len(_CACHE)


def epoch(case: Path) -> str:
    """Changes when the case gets a new time directory (derived temporal fields depend on all times)."""
    ts = time_dirs(case)
    return f"{len(ts)}:{ts[-1][1] if ts else ''}"


def field_sig(case: Path, tname: str, name: str, pipe: derived.Pipeline, ep: str = "") -> str:
    """Identity of a field at a time: the file's mtime/size, or the derived item's definition (+ the case's epoch)."""
    it = pipe.get(name)
    if it is None or not it.is_field:
        p = case / tname / name
        for c in (p, p.with_name(p.name + ".gz")):
            try:
                st = c.stat()
                return f"{st.st_mtime_ns}:{st.st_size}"
            except OSError:
                continue
        return "missing"
    return json.dumps(it.params, sort_keys=True) + "|" + ep


def select_times(names: Sequence[str], first: str | None = None, last: str | None = None,
                 stride: int = 1) -> list[str]:
    """The time names from `first` to `last` (inclusive; None: the ends), every `stride`-th, always keeping the last."""
    names = list(names)
    if not names:
        return []
    a = names.index(first) if first in names else 0
    b = names.index(last) if last in names else len(names) - 1
    if b < a:
        a, b = b, a
    sel = names[a:b + 1]
    st = max(1, int(stride or 1))
    out = sel[::st]
    if sel and out[-1] != sel[-1]:
        out.append(sel[-1])
    return out


# -- interpolation -----------------------------------------------------------------------------

def bracket(centres: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For positions v along an ascending axis of cell centres: lower index, upper index and the fraction t in
    [0, 1] (clamped: outside the centres' range the nearest centre's value holds)."""
    c = np.asarray(centres, float)
    v = np.asarray(v, float)
    n = c.size
    if n == 1:
        z = np.zeros(v.shape, dtype=int)
        return z, z, np.zeros(v.shape)
    i0 = np.clip(np.searchsorted(c, v, side="right") - 1, 0, n - 2)
    span = c[i0 + 1] - c[i0]
    t = np.clip((v - c[i0]) / np.where(span == 0, 1.0, span), 0.0, 1.0)
    return i0, i0 + 1, t


class Sampler:
    """Value at points of a cell field: trilinear interpolation between the 8 surrounding cell centres (clamped at
    the boundary), or the nearest cell. points: (P, 3) in metres; built once, applied to many fields."""

    def __init__(self, grid: StructuredGrid, points_m: np.ndarray, mode: str = "linear") -> None:
        if mode not in MODES:
            raise ValueError(f"interpolation {mode!r}")
        pts = np.asarray(points_m, float).reshape(-1, 3)
        bx, by, bz = (bracket(c, pts[:, a]) for a, c in enumerate((grid.xc, grid.yc, grid.zc)))
        n = pts.shape[0]
        self.idx = np.zeros((n, 8), dtype=np.int64)
        self.w = np.zeros((n, 8))
        if mode == "nearest":
            ii, jj, kk = (np.where(b[2] < 0.5, b[0], b[1]) for b in (bx, by, bz))
            self.idx[:] = (ii + grid.nx * (jj + grid.ny * kk))[:, None]
            self.w[:, 0] = 1.0
        else:
            m = 0
            for dk in (0, 1):
                for dj in (0, 1):
                    for di in (0, 1):
                        i = (bx[1] if di else bx[0])
                        j = (by[1] if dj else by[0])
                        k = (bz[1] if dk else bz[0])
                        wt = ((bx[2] if di else 1 - bx[2]) * (by[2] if dj else 1 - by[2])
                              * (bz[2] if dk else 1 - bz[2]))
                        self.idx[:, m] = i + grid.nx * (j + grid.ny * k)
                        self.w[:, m] = wt
                        m += 1
        self.n_cells = grid.n_cells

    def sample(self, values: np.ndarray) -> np.ndarray:
        v = np.asarray(values, float).reshape(-1)
        if v.size != self.n_cells:
            raise ValueError(f"field has {v.size} values for {self.n_cells} cells")
        g = v[self.idx]
        return np.where(self.w > 0, g * self.w, 0.0).sum(axis=1)


def length_scale(grid: StructuredGrid) -> float:
    """Grid length -> metres factor is 1; mm display factor (1e3), or 1 for a mesh known only by cell indices."""
    return 1.0 if grid.source == "indices" else 1e3


def points_to_m(grid: StructuredGrid, points: Sequence[Sequence[float]]) -> np.ndarray:
    return np.asarray(points, float).reshape(-1, 3) / length_scale(grid)


def cell_centre(grid: StructuredGrid, i: int, j: int, k: int) -> tuple[float, float, float]:
    """Cell centre in the display unit (mm); IndexError outside the mesh."""
    if not (0 <= i < grid.nx and 0 <= j < grid.ny and 0 <= k < grid.nz):
        raise IndexError(f"cell ({i}, {j}, {k}) outside the {grid.nx} x {grid.ny} x {grid.nz} mesh")
    s = length_scale(grid)
    return float(grid.xc[i] * s), float(grid.yc[j] * s), float(grid.zc[k] * s)


def surface_y(grid: StructuredGrid) -> float:
    """y of the surface the beam enters from (the domain's first y face, y = 0), display unit."""
    return float(grid.edges("y")[0] * length_scale(grid))


def beam_point(grid: StructuredGrid, bx: float | None, bz: float | None) -> tuple[float, float, float]:
    """The beam centre at the surface [display unit] from beam x / z in metres (None: the domain's middle)."""
    s = length_scale(grid)
    xe, ze = grid.edges("x"), grid.edges("z")
    x = bx * s if bx is not None else float((xe[0] + xe[-1]) / 2 * s)
    z = bz * s if bz is not None else float((ze[0] + ze[-1]) / 2 * s)
    return x, surface_y(grid), z


# -- point probes over time ------------------------------------------------------------------------

@dataclass
class ThermalMetrics:
    peak: float | None = None
    t_peak: float | None = None
    time_above: float | None = None        # s above the solidus (None: no solidus known)
    t85: float | None = None               # s from 1073 K to 773 K after the peak (None: not reached)


def _cross(t0: float, v0: float, t1: float, v1: float, thr: float) -> float:
    return t0 if v1 == v0 else t0 + (thr - v0) / (v1 - v0) * (t1 - t0)


def thermal_metrics(times: Sequence[float], values: Sequence[float | None], solidus: float | None,
                    high: float = T_COOL_HIGH, low: float = T_COOL_LOW) -> ThermalMetrics:
    """Peak and its time, time above the solidus (linear crossings between the written times) and the cooling time
    from `high` to `low` after the peak (None when the peak stays below `high` or the series ends before `low`)."""
    pts = [(float(t), float(v)) for t, v in zip(times, values) if v is not None and math.isfinite(v)]
    if not pts:
        return ThermalMetrics()
    ip = max(range(len(pts)), key=lambda k: pts[k][1])
    out = ThermalMetrics(peak=pts[ip][1], t_peak=pts[ip][0])
    if solidus is not None:
        above = 0.0
        for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
            a0, a1 = v0 >= solidus, v1 >= solidus
            if a0 and a1:
                above += t1 - t0
            elif a0 != a1:
                tc = _cross(t0, v0, t1, v1, solidus)
                above += (tc - t0) if a0 else (t1 - tc)
        out.time_above = above
    if pts[ip][1] > high:
        t_high = None
        for k in range(ip + 1, len(pts)):
            (t0, v0), (t1, v1) = pts[k - 1], pts[k]
            if t_high is None and v1 <= high:
                t_high = _cross(t0, v0, t1, v1, high)
            if t_high is not None and v1 <= low:
                out.t85 = _cross(t0, v0, t1, v1, low) - t_high
                break
    return out


def probe_traces(case: Path, grid: StructuredGrid, points_mm: Sequence[Sequence[float]], fields: Sequence[str],
                 tnames: Sequence[str], *, mode: str = "linear", units_of: Callable[[str], str] | None = None,
                 pipe: derived.Pipeline | None = None, cancel: threading.Event | None = None,
                 progress: list[int] | None = None, labels: Sequence[str] | None = None
                 ) -> tuple[list[Trace], int]:
    """One Trace per point x field over the times where the field is available (written or derived; a missing field
    skips that time). Returns (traces, readings that failed). Each (time, field) is read once; cached values are
    not read again. Stops at `cancel` (the times done so far)."""
    pipe = pipe if pipe is not None else derived.load(case)
    pts = np.asarray(points_mm, float).reshape(-1, 3)
    labels = list(labels) if labels else [f"P{k + 1}" for k in range(len(pts))]
    sm = Sampler(grid, points_to_m(grid, pts), mode)
    pkeys = [tuple(round(float(c), 6) for c in p) for p in pts]
    ep = epoch(case)
    avail = {f: {n for _, n in derived.times_with(case, f, pipe)} for f in fields}
    data = {(k, f): ([], []) for k in range(len(pts)) for f in fields}
    errors = 0
    for tn in tnames:
        if cancel is not None and cancel.is_set():
            break
        t = float(tn)
        for f in fields:
            if progress is not None:
                progress[0] += 1
            if tn not in avail[f]:
                continue
            sig = field_sig(case, tn, f, pipe, ep)
            keys = [(str(case), "probe", tn, f, sig, mode, pk) for pk in pkeys]
            got = [_get(k) for k in keys]
            if any(g is None for g in got):
                try:
                    vals = derived.read_values(case, tn, f, pipe, grid.n_cells)
                    got = [float(v) for v in sm.sample(vals)]
                except FileNotFoundError:          # not written at this time: skipped, not an error
                    continue
                except READ_ERRORS:
                    errors += 1
                    continue
                for k, v in zip(keys, got):
                    _put(k, v)
            for k, v in enumerate(got):
                data[(k, f)][0].append(t)
                data[(k, f)][1].append(float(v) if math.isfinite(v) else None)
    out = []
    for f in fields:
        u = units_of(f) if units_of else ""
        for k in range(len(pts)):
            xs, ys = data[(k, f)]
            out.append(Trace(f"{labels[k]}: {f}", u, xs, ys, key=f, meta={"point": k, "field": f}))
    return out, errors


# -- plot over line ---------------------------------------------------------------------------------

def line_points(p0: Sequence[float], p1: Sequence[float], n: int) -> tuple[np.ndarray, np.ndarray]:
    """(n, 3) points evenly spaced from p0 to p1 and their distance from p0 (same unit as the input)."""
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    n = max(2, int(n))
    s = np.linspace(0.0, 1.0, n)
    pts = a[None, :] + s[:, None] * (b - a)[None, :]
    return pts, s * float(np.linalg.norm(b - a))


def default_samples(grid: StructuredGrid, p0_mm: Sequence[float], p1_mm: Sequence[float]) -> int:
    """About twice the number of cells the line crosses (cells crossed per axis summed), at least 2, at most 4000."""
    sc = length_scale(grid)
    a, b = np.asarray(p0_mm, float) / sc, np.asarray(p1_mm, float) / sc
    crossed = 0
    for ax, c in enumerate((grid.xc, grid.yc, grid.zc)):
        e = np.asarray(grid.edges("xyz"[ax]), float)
        lo, hi = sorted((a[ax], b[ax]))
        crossed += int(np.count_nonzero((e > lo) & (e < hi)))
    return int(min(4000, max(2, 2 * (crossed + 1))))


def preset_line(name: str, grid: StructuredGrid, bx: float | None, bz: float | None
                ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """End points [display unit] of a preset line through the beam position (bx, bz in metres, None: the middle):
    'depth' = from the surface down, 'transverse' = across the weld (x), 'axis' = along z at the beam's x."""
    sc = length_scale(grid)
    x, ys, z = beam_point(grid, bx, bz)
    ye, xe, ze = grid.edges("y"), grid.edges("x"), grid.edges("z")
    if name == "depth":
        return (x, ys, z), (x, float(ye[-1] * sc), z)
    if name == "transverse":
        return (float(xe[0] * sc), ys, z), (float(xe[-1] * sc), ys, z)
    if name == "axis":
        return (x, ys, float(ze[0] * sc)), (x, ys, float(ze[-1] * sc))
    raise ValueError(f"line preset {name!r}")


def line_traces(case: Path, grid: StructuredGrid, p0_mm: Sequence[float], p1_mm: Sequence[float], n: int,
                fields: Sequence[str], tnames: Sequence[str], *, mode: str = "linear",
                units_of: Callable[[str], str] | None = None, pipe: derived.Pipeline | None = None,
                cancel: threading.Event | None = None, progress: list[int] | None = None
                ) -> tuple[list[Trace], int]:
    """One Trace per field x time along the line (x = distance from p0). Returns (traces, failed readings)."""
    pipe = pipe if pipe is not None else derived.load(case)
    pts, dist = line_points(p0_mm, p1_mm, n)
    sm = Sampler(grid, points_to_m(grid, pts), mode)
    lkey = (tuple(round(float(c), 6) for c in p0_mm), tuple(round(float(c), 6) for c in p1_mm), len(dist))
    ep = epoch(case)
    avail = {f: {nm for _, nm in derived.times_with(case, f, pipe)} for f in fields}
    out, errors = [], 0
    dl = [float(d) for d in dist]
    for tn in tnames:
        for f in fields:
            if cancel is not None and cancel.is_set():
                return out, errors
            if progress is not None:
                progress[0] += 1
            if tn not in avail[f]:
                continue
            key = (str(case), "line", tn, f, field_sig(case, tn, f, pipe, ep), mode, lkey)
            vals = _get(key)
            if vals is None:
                try:
                    vals = [float(v) if math.isfinite(v) else None
                            for v in sm.sample(derived.read_values(case, tn, f, pipe, grid.n_cells))]
                except FileNotFoundError:          # not written at this time: skipped, not an error
                    continue
                except READ_ERRORS:
                    errors += 1
                    continue
                _put(key, vals)
            out.append(Trace(f"{f} at {tn} s", units_of(f) if units_of else "", dl, list(vals), key=f,
                             meta={"field": f, "time": tn}))
    return out, errors


# -- domain integrals over time ------------------------------------------------------------------------

def _region_sig(case: Path, tn: str, conds: list[dict], combine: str, pipe: derived.Pipeline, ep: str) -> str:
    sigs = sorted({f"{c.get('field')}={field_sig(case, tn, c['field'], pipe, ep)}" for c in conds
                   if c.get("field") not in derived.COORDS})
    return json.dumps([conds, combine, sigs], sort_keys=True, default=str)


def region_stats(values: np.ndarray | None, mask: np.ndarray, vols: np.ndarray) -> dict[str, float | None]:
    """volume (same unit as vols), integral, volume-weighted mean, min, max of values over the masked cells
    (non-finite values left out; values None: only the volume)."""
    m = np.asarray(mask, bool).reshape(-1)
    w = np.asarray(vols, float).reshape(-1)[m]
    out: dict[str, float | None] = {"volume": float(w.sum()), "integral": None, "mean": None, "min": None,
                                    "max": None}
    if values is None:
        return out
    v = np.asarray(values, float).reshape(-1)[m]
    ok = np.isfinite(v)
    if ok.any():
        v, w = v[ok], w[ok]
        integ = float((v * w).sum())
        out.update(integral=integ, mean=integ / float(w.sum()) if w.sum() > 0 else None,
                   min=float(v.min()), max=float(v.max()))
    return out


def integral_traces(case: Path, grid: StructuredGrid, regions: Sequence[str], fields: Sequence[str],
                    quantities: Sequence[str], tnames: Sequence[str], *,
                    units_of: Callable[[str], str] | None = None, pipe: derived.Pipeline | None = None,
                    cancel: threading.Event | None = None, progress: list[int] | None = None
                    ) -> tuple[list[Trace], int]:
    """One Trace per region x quantity (x field for the field quantities) over time. Volumes and integrals in mm³
    (cell units for a mesh without coordinates). Per (time, region, field) results are cached against the files'
    signatures. Returns (traces, failed readings)."""
    pipe = pipe if pipe is not None else derived.load(case)
    field_q = [q for q in quantities if q != "volume"]
    use_fields = list(fields) if field_q else []
    want_volume = "volume" in quantities
    vol_scale = 1e9 if grid.source != "indices" else 1.0
    vols = grid.cell_volumes().reshape(-1) * vol_scale
    vunit = "mm³" if grid.source != "indices" else "cells"
    ep = epoch(case)
    cond = {r: derived.region_conditions(r, pipe) for r in regions}
    avail = {f: {n for _, n in derived.times_with(case, f, pipe)} for f in use_fields}
    rows: dict[tuple[str, str | None], tuple[list[float], list[dict]]] = {
        (r, f): ([], []) for r in regions for f in (use_fields or [None])}
    errors = 0
    for tn in tnames:
        if cancel is not None and cancel.is_set():
            break
        t = float(tn)
        for r in regions:
            conds, combine = cond[r]
            rsig = _region_sig(case, tn, conds, combine, pipe, ep)
            mask = None
            for f in (use_fields or [None]):
                if progress is not None:
                    progress[0] += 1
                if f is not None and tn not in avail[f]:
                    continue
                fsig = field_sig(case, tn, f, pipe, ep) if f else ""
                key = (str(case), "integral", tn, r, f, rsig, fsig)
                st = _get(key)
                if st is None:
                    try:
                        if mask is None:
                            mask = derived.region_mask(case, tn, r, pipe, grid.n_cells)
                        vals = derived.read_values(case, tn, f, pipe, grid.n_cells) if f else None
                        st = region_stats(vals, mask, vols)
                    except FileNotFoundError:      # a field of the region is not written at this time: skipped
                        continue
                    except READ_ERRORS:
                        errors += 1
                        continue
                    _put(key, st)
                rows[(r, f)][0].append(t)
                rows[(r, f)][1].append(st)
    out = []
    for r in regions:
        if want_volume:
            xs, sts = rows[(r, use_fields[0] if use_fields else None)]
            out.append(Trace(f"{r}: region volume", vunit, xs, [s["volume"] for s in sts], key=f"{r}|volume",
                             meta={"region": r, "quantity": "volume"}))
        for q in field_q:
            for f in use_fields:
                xs, sts = rows[(r, f)]
                u = (units_of(f) if units_of else "") or ""
                u = "" if u == "-" else u
                unit = {"integral": (f"{u}·{vunit}" if u else vunit)}.get(q, u)
                out.append(Trace(f"{r}: {QUANTITIES[q].lower()} of {f}" if q != "integral"
                                 else f"{r}: ∫{f} dV", unit, xs, [s[q] for s in sts], key=f"{r}|{q}|{f}",
                                 meta={"region": r, "quantity": q, "field": f}))
    return out, errors


# -- CSV ---------------------------------------------------------------------------------------------

def _num(v: float | None) -> str:
    return "" if v is None or not math.isfinite(v) else f"{v:.10g}"


def traces_csv(traces: Sequence[Trace], *, comment: str = "") -> str:
    """time [s], time [ms] and one column per trace (the union of the traces' times; blank where a trace has no
    value)."""
    if not traces:
        return ""
    buf = io.StringIO()
    if comment:
        buf.write("# " + comment.replace("\n", " ") + "\n")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["time [s]", "time [ms]"] + [f"{t.name} [{t.unit}]" if t.unit else t.name for t in traces])
    times = sorted({x for t in traces for x in t.x})
    lut = [dict(zip(t.x, t.values)) for t in traces]
    for x in times:
        w.writerow([_num(x), _num(x * 1e3)] + [_num(m.get(x)) for m in lut])
    return buf.getvalue()


def line_csv(traces: Sequence[Trace], p0_mm: Sequence[float], p1_mm: Sequence[float], *, comment: str = "",
             length_unit: str = "mm") -> str:
    """distance, x, y, z of each sample, then one column per trace (field and time)."""
    if not traces:
        return ""
    buf = io.StringIO()
    if comment:
        buf.write("# " + comment.replace("\n", " ") + "\n")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow([f"distance [{length_unit}]", f"x [{length_unit}]", f"y [{length_unit}]", f"z [{length_unit}]"]
               + [f"{t.name} [{t.unit}]" if t.unit else t.name for t in traces])
    n = len(traces[0].x)
    pts, _ = line_points(p0_mm, p1_mm, n)
    for k in range(n):
        w.writerow([_num(traces[0].x[k])] + [_num(float(c)) for c in pts[k]]
                   + [_num(t.values[k]) if k < len(t.values) else "" for t in traces])
    return buf.getvalue()
