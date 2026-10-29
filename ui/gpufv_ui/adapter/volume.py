"""Volume data for the 3-D view: one scalar field of a structured block as a byte texture.

The browser ray-marches a WebGL2 3-D texture (web/static/gf_volume.js). Two bytes per cell, x fastest, then y, then z
(blockMesh's cell order, so no transpose):
  R: the value, 1..255 over [vmin, vmax] (clamped), times the mask;
  G: the mask, 255 visible, 0 hidden (gas when "hide gas" is on, cells outside the threshold, NaN values).
With linear filtering R/G is the mean of the visible neighbours, and G/255 their share: no dark halo at the gas edge.
Up to two more fields (clip by another field's value, contours coloured by another field) make it four bytes per
cell: B and A hold them like R (1..255 over their own linear range, times the same mask).

Graded meshes keep their true geometry through per-axis lookup tables: a uniform coordinate across the box -> the
texture coordinate (cell i spans [i/n, (i+1)/n]), piecewise linear through the cell edges.

Also the pure parts of the view's filters: threshold conditions, contour lists, ruler points."""

from __future__ import annotations

import hashlib
import json
import re
import zlib
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .fields import StructuredGrid

N_LUT = 1024
MAX_CONTOURS = 6                     # iso-surfaces drawn at once (shader uniform arrays)


@dataclass
class Volume:
    data: bytes                      # RG8, nx*ny*nz*2 bytes
    shape: tuple[int, int, int]      # (nx, ny, nz)
    lo: tuple[float, float, float]   # box corners in the display unit (mm)
    hi: tuple[float, float, float]
    lut: np.ndarray                  # (3, N_LUT) float32: uniform box fraction -> texture coordinate, per axis
    vmin: float
    vmax: float
    visible: int                     # cells with mask 255
    log: bool = False                # colours (and opacity) spread over log10(value)
    nch: int = 2                     # bytes per cell: 2 (RG8) or 4 (RGBA8, extra fields in B and A)
    extra: list[Any] = field(default_factory=list)      # per extra channel: (vmin, vmax) or None
    gz: bytes = b""                  # data gzipped for the download (gzip_bytes), when made


LOG_DECADES = 6                      # a log range whose low end is <= 0 starts this many decades below the top


def log_range(vmin: float, vmax: float, values: Any = None) -> tuple[float, float]:
    """A range usable on a log scale: a low end <= 0 becomes the smallest positive value (of `values`, if given)
    but no more than LOG_DECADES below the top; a top <= 0 gives (1e-12, 1e-6)."""
    if not np.isfinite(vmax) or vmax <= 0:
        return 1e-12, 1e-6
    if np.isfinite(vmin) and vmin > 0:
        return float(vmin), float(vmax)
    floor = vmax * 10.0 ** -LOG_DECADES
    if values is not None:
        v = np.asarray(values, dtype=np.float64).ravel()
        v = v[np.isfinite(v) & (v > 0)]
        if v.size:
            floor = max(float(v.min()), floor)
    return float(min(floor, vmax * 0.5)), float(vmax)


def to_unit(values: Any, vmin: float, vmax: float, log: bool = False) -> Any:
    """Value -> position 0..1 in the colour range (not clamped); on a log scale values <= 0 map to -inf."""
    v = np.asarray(values, dtype=np.float64)
    if log:
        vmin, vmax = log_range(vmin, vmax)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(v > 0, np.log10(np.where(v > 0, v, 1.0)), -np.inf)
        vmin, vmax = np.log10(vmin), np.log10(vmax)
    span = vmax - vmin
    if not np.isfinite(span) or span <= 0:
        span = abs(vmin) * 1e-6 or 1e-12
    return (v - vmin) / span


def from_unit(u: float, vmin: float, vmax: float, log: bool = False) -> float:
    """The inverse of to_unit: place 0..1 in the colour range -> value."""
    if log:
        vmin, vmax = log_range(vmin, vmax)
        return float(10.0 ** (np.log10(vmin) + float(u) * (np.log10(vmax) - np.log10(vmin))))
    return float(vmin + float(u) * (vmax - vmin))


def _levels(v: np.ndarray, ok: np.ndarray, vmin: float, vmax: float, log: bool) -> np.ndarray:
    """1..255 over the range where ok, 0 elsewhere."""
    u = to_unit(np.where(ok, v, np.nan), vmin, vmax, log)
    q = np.clip(np.rint(1.0 + 254.0 * np.nan_to_num(u, nan=0.0, neginf=0.0)), 1, 255).astype(np.uint8)
    return np.where(ok, q, 0).astype(np.uint8)


def n_channels(extra: Any) -> int:
    return 4 if extra and any(e is not None for e in extra) else 2


def quantise(values: Any, vmin: float, vmax: float, hidden: Any = None, log: bool = False,
             extra: Any = None) -> bytes:
    """RG8 bytes of the module docstring. hidden: bool per cell (True = transparent), or None. log: the 254 levels
    are spread over log10 of the range (values <= 0 get the lowest). extra: up to two (values, vmin, vmax) or None,
    for B and A (linear): RGBA8 when any is given."""
    v = np.asarray(values, dtype=np.float64).ravel()
    ok = np.isfinite(v)
    if hidden is not None:
        h = np.asarray(hidden, dtype=bool).ravel()
        if h.shape != v.shape:
            raise ValueError(f"mask has {h.size} values for {v.size} cells")
        ok &= ~h
    nch = n_channels(extra)
    out = np.zeros((v.size, nch), dtype=np.uint8)
    out[:, 0] = _levels(v, ok, vmin, vmax, log)
    out[:, 1] = np.where(ok, 255, 0)
    for k, e in enumerate((extra or [])[:2] if nch == 4 else []):
        if e is None:
            continue
        ev = np.asarray(e[0], dtype=np.float64).ravel()
        if ev.shape != v.shape:
            raise ValueError(f"extra field has {ev.size} values for {v.size} cells")
        out[:, 2 + k] = _levels(ev, ok & np.isfinite(ev), float(e[1]), float(e[2]), False)
    return out.tobytes()


def axis_lookup(edges: Any, n_lut: int = N_LUT, flip: bool = False) -> np.ndarray:
    """Texture coordinate at n_lut uniform points across [edges[0], edges[-1]] (flip: from the far end)."""
    e = np.asarray(edges, dtype=np.float64)
    if e.ndim != 1 or e.size < 2 or np.any(np.diff(e) <= 0):
        raise ValueError("cell edges must be increasing, at least 2")
    f = np.linspace(0.0, 1.0, n_lut)
    x = e[0] + (1.0 - f if flip else f) * (e[-1] - e[0])
    return np.interp(x, e, np.linspace(0.0, 1.0, e.size)).astype(np.float32)


def build_volume(grid: StructuredGrid, values: Any, *, vmin: float, vmax: float, hidden: Any = None,
                 scale: float = 1e3, flip: str = "y", log: bool = False, extra: Any = None) -> Volume:
    """flip: the axis drawn upside down (the depth axis: the beam enters from its min), or ''. log: a log colour
    scale (a low end <= 0 is raised, see log_range; Volume.vmin is the range actually used). extra: see quantise."""
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size != grid.n_cells:
        raise ValueError(f"field has {v.size} values for {grid.n_cells} cells")
    if log:
        vis = v if hidden is None else v[~np.asarray(hidden, dtype=bool).ravel()]
        vmin, vmax = log_range(vmin, vmax, vis)
    data = quantise(v, vmin, vmax, hidden, log, extra)
    nch = n_channels(extra)
    edges = [grid.edges(a) for a in "xyz"]
    lut = np.stack([axis_lookup(e, flip=(a == flip)) for a, e in zip("xyz", edges)])
    return Volume(data=data, shape=(grid.nx, grid.ny, grid.nz),
                  lo=tuple(float(e[0] * scale) for e in edges), hi=tuple(float(e[-1] * scale) for e in edges),
                  lut=lut, vmin=float(vmin), vmax=float(vmax),
                  visible=int(np.count_nonzero(np.frombuffer(data, np.uint8)[1::nch])), log=bool(log), nch=nch,
                  extra=[None if e is None else (float(e[1]), float(e[2])) for e in (extra or [])[:2]]
                  if nch == 4 else [])


def header(vol: Volume, **extra: Any) -> dict[str, Any]:
    """JSON-able description sent next to the bytes."""
    return {"shape": list(vol.shape), "lo": list(vol.lo), "hi": list(vol.hi), "vmin": vol.vmin, "vmax": vol.vmax,
            "log": vol.log, "nlut": int(vol.lut.shape[1]), "lut": [np.round(r, 6).tolist() for r in vol.lut], "visible": vol.visible,
            "nch": vol.nch, **extra}


FRAMES_CAP = 400 * 2 ** 20          # bytes of all the frames of a 3-D playback (browser memory)


def pick_frames(names: list[str], every: int, frame_bytes: int, cap: int = FRAMES_CAP) -> tuple[list[str], int]:
    """Every n-th of the chosen times (the last one kept), n raised until the frames fit in `cap`."""
    n = max(1, int(every))
    while True:
        out = names[::n]
        if names and out[-1] != names[-1]:
            out.append(names[-1])
        if len(out) * frame_bytes <= cap or len(out) <= 2:
            return out, n
        n += 1


class Gzipper:
    """gzip of the volume bytes, fed part by part (a playback's frames as they are built). The view serves it with
    Content-Encoding: gzip and the browser unpacks it itself: gas (hidden) and cold metal repeat, so a playback is
    13-17x smaller with "hide gas" (about 5x without), which matters on the slow WSL -> Windows link. Level 1:
    100-250 MB/s, a few times faster than that link."""

    def __init__(self, level: int = 1) -> None:
        self._co = zlib.compressobj(level, zlib.DEFLATED, 31)           # wbits 31: the gzip format
        self._out: list[bytes] = []
        self.raw = 0

    def add(self, data: bytes) -> None:
        self.raw += len(data)
        self._out.append(self._co.compress(data))

    def done(self) -> bytes:
        self._out.append(self._co.flush())
        out = b"".join(self._out)
        self._out = []
        return out


FRAME_WORKERS = 4                    # threads building a playback's frames (numpy and file reads release the GIL)


def map_frames(fn: Callable[[str], Any], names: Sequence[str], cancel: Any = None,
               workers: int = FRAME_WORKERS) -> Iterator[Any]:
    """fn(name) for every name, in order, on a few threads, a chunk of 2 x workers at a time (so at most that many
    finished frames wait in memory). Yields None once and stops when `cancel` (a threading.Event) is set."""
    names = list(names)
    step = max(1, 2 * workers)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for i in range(0, len(names), step):
            if cancel is not None and cancel.is_set():
                yield None
                return
            yield from ex.map(fn, names[i:i + step])


def gzip_bytes(data: bytes, level: int = 1) -> bytes:
    z = Gzipper(level)
    z.add(data)
    return z.done()


def cache_key(*parts: Any) -> str:
    return hashlib.sha1(json.dumps(parts, default=str).encode()).hexdigest()[:16]


def clip_box(lo: Any, hi: Any, dom_lo: Any, dom_hi: Any) -> tuple[list[float], list[float]] | None:
    """A box clipped to the domain (setFields boxes are often unbounded on purpose), or None outside it."""
    a = [max(float(x), float(d)) for x, d in zip(lo, dom_lo)]
    b = [min(float(x), float(d)) for x, d in zip(hi, dom_hi)]
    return (a, b) if all(y > x for x, y in zip(a, b)) else None


# -- filters of the 3-D view -----------------------------------------------------------------

def _num(s: Any) -> float | None:
    try:
        v = float(str(s).strip())
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def clean_conditions(rows: Any) -> list[dict[str, Any]]:
    """The complete rows of the threshold editor as derived.region_mask conditions: numbers parsed, rows without a
    field, a known operator or their value(s) left out."""
    from .derived import COND_OPS
    out = []
    for r in rows or []:
        if not isinstance(r, dict) or not r.get("field") or r.get("op") not in COND_OPS:
            continue
        v, v2 = _num(r.get("value")), _num(r.get("value2"))
        if v is None or (r["op"] == "between" and v2 is None):
            continue
        c = {"field": str(r["field"]), "op": r["op"], "value": v}
        if r["op"] == "between":
            c["value2"] = v2
        out.append(c)
    return out


def threshold_spec(on: bool, region: str | None, rows: Any, combine: str = "all") -> dict[str, Any] | None:
    """What the threshold keeps: a region (None or "All cells": no restriction) and inline conditions; None when
    it is off or restricts nothing."""
    conds = clean_conditions(rows)
    region = None if not region or region == "All cells" else str(region)
    if not on or (region is None and not conds):
        return None
    return {"region": region, "conditions": conds, "combine": "any" if combine == "any" else "all"}


def threshold_fields(spec: dict[str, Any] | None, pipe: Any) -> list[str]:
    """The fields a threshold reads (coordinates left out), to skip times where one is missing."""
    from .derived import COORDS, region_conditions
    if not spec:
        return []
    conds = list(spec["conditions"])
    if spec.get("region"):
        conds += region_conditions(spec["region"], pipe)[0]
    out: list[str] = []
    for c in conds:
        f = c.get("field", "")
        if f and f not in COORDS and f not in out:
            out.append(f)
    return out


def threshold_keep(case: Path, tname: str, spec: dict[str, Any] | None, pipe: Any, n_cells: int) -> np.ndarray | None:
    """True for the cells the threshold keeps at a time (the region and the conditions), None without one."""
    from .derived import region_mask
    if not spec:
        return None
    keep = np.ones(n_cells, dtype=bool)
    if spec.get("region"):
        keep &= region_mask(case, tname, spec["region"], pipe, n_cells)
    if spec["conditions"]:
        keep &= region_mask(case, tname, spec["conditions"], pipe, n_cells, combine=spec["combine"])
    return keep


_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


def contour_list(rows: Any, unit: Any, max_n: int = MAX_CONTOURS) -> list[dict[str, Any]]:
    """The contours to draw: [{u (place in the colour range), col ("#rrggbb", or None: the colour map at the
    value), a (opacity)}] of the rows switched on with a value inside the colour range, sorted by u, at most max_n.
    unit: value -> place 0..1 in the colour range."""
    out = []
    for r in rows or []:
        if not isinstance(r, dict) or not r.get("on"):
            continue
        v = _num(r.get("value"))
        if v is None:
            continue
        u = float(unit(v))
        if not np.isfinite(u) or not 0.0 < u < 1.0:   # at or beyond the ends the clamped value never crosses it
            continue
        col = str(r.get("colour") or "").strip()
        a = _num(r.get("alpha"))
        out.append({"u": u, "col": col if _HEX.match(col) else None,
                    "a": 0.85 if a is None else min(max(a, 0.05), 1.0)})
    return sorted(out, key=lambda c: c["u"])[:max_n]


def parse_point(text: Any) -> list[float] | None:
    """'x, y, z' (commas, semicolons or spaces) [mm] -> [x, y, z], else None."""
    parts = [s for s in re.split(r"[,;\s]+", str(text or "").strip().strip("()[]")) if s]
    vals = [_num(s) for s in parts]
    return vals if len(vals) == 3 and all(v is not None for v in vals) else None   # type: ignore[return-value]


def measure(a: Any, b: Any) -> dict[str, Any]:
    """Distance between two points [mm] and its components."""
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    return {"a": [float(x) for x in a], "b": [float(x) for x in b], "d": float(np.linalg.norm(d)),
            "delta": [float(x) for x in d]}


RULER_POINTS = {"dist": 2, "radius": 2, "arc": 3}   # the points each kind of ruler measurement takes


def circle_at(centre: Any, edge: Any, normal: Any = None, n: int = 72) -> dict[str, Any] | None:
    """The circle around centre through edge (2-D or 3-D, [mm]), in the plane normal to normal (3-D; default z,
    the weld cross-section): its radius is |edge - centre|. None when the two points are the same."""
    c, e = np.asarray(centre, dtype=np.float64), np.asarray(edge, dtype=np.float64)
    dim = c.size
    c3, d = np.pad(c, (0, 3 - dim)), np.pad(e - c, (0, 3 - dim))
    r = float(np.linalg.norm(d))
    nv = np.asarray(normal if normal is not None and dim == 3 else (0.0, 0.0, 1.0), dtype=np.float64)
    if r == 0.0 or not np.linalg.norm(nv) > 0:
        return None
    nv = nv / np.linalg.norm(nv)
    e1 = d - (d @ nv) * nv                            # the edge direction within the plane
    if np.linalg.norm(e1) < 1e-9 * r:                 # edge along the normal: any direction in the plane
        e1 = np.cross(nv, [1.0, 0.0, 0.0] if abs(nv[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2, th = np.cross(nv, e1), np.linspace(0.0, 2 * np.pi, n + 1)
    ring = c3 + r * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
    return {"pts": [c.tolist(), e.tolist()], "centre": c.tolist(), "r": r, "ring": ring[:, :dim].tolist()}


def circle(pts: Any, n: int = 72) -> dict[str, Any] | None:
    """The circle through three points (2-D or 3-D, [mm]): its centre, radius and n + 1 points around it (closed);
    None when the points are (nearly) on one line."""
    p = np.asarray(pts, dtype=np.float64)
    if p.shape not in ((3, 2), (3, 3)):
        return None
    dim = p.shape[1]
    a, b, c = (np.pad(q, (0, 3 - dim)) for q in p)
    u, v = b - a, c - a
    w = np.cross(u, v)
    ww = float(w @ w)
    if ww <= 1e-12 * float(u @ u) * float(v @ v):     # sin of the angle at a below 1e-6, or two points the same
        return None
    o = a + (float(u @ u) * np.cross(v, w) + float(v @ v) * np.cross(w, u)) / (2 * ww)
    r = float(np.linalg.norm(a - o))
    e1, th = (a - o) / r, np.linspace(0.0, 2 * np.pi, n + 1)
    e2 = np.cross(w / np.sqrt(ww), e1)
    ring = o + r * (np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2)
    return {"pts": p.tolist(), "centre": o[:dim].tolist(), "r": r, "ring": ring[:, :dim].tolist()}


def make_measure(kind: str, pts: Any, normal: Any = None) -> dict[str, Any] | None:
    """A ruler measurement from its picked points (2-D or 3-D, [mm]): 'dist' (two points), 'radius' (the centre
    and a point on the circle; 3-D: in the plane normal to normal) or 'arc' (three points on an edge or arc: the
    circle through them). Adds what drawing it needs: 'lines' (polylines), 'marks' (the points to mark) and 'at'
    (where its label goes). None when the points do not make one (the same point twice, three on a line)."""
    pts = [[float(x) for x in q] for q in pts]
    if len(pts) != RULER_POINTS.get(kind, 0):
        return None
    if kind == "dist":
        mid = [(x + y) / 2 for x, y in zip(pts[0], pts[1])]
        return {**measure(pts[0], pts[1]), "kind": kind, "pts": pts, "lines": [pts], "marks": pts, "at": mid}
    c = circle_at(pts[0], pts[1], normal) if kind == "radius" else circle(pts)
    if c is None:
        return None
    marks = pts if kind == "radius" else pts + [c["centre"]]
    edge = pts[0] if kind == "arc" else pts[1]       # the end of the radius line, on the circle: its label there
    return {**c, "kind": kind, "normal": None if normal is None else [float(x) for x in normal],    # (concentric
            "lines": [c["ring"], [c["centre"], edge]], "marks": marks, "at": edge}          # circles: apart)


def measure_label(m: dict[str, Any], unit: str = "mm", names: Sequence[str] = ()) -> str:
    """'5 mm' or 'R 0.45 mm (Ø 0.9 mm)'; with the axis names, a distance's components too."""
    if m.get("kind") in ("radius", "arc"):
        return f"R {m['r']:.4g} {unit} (Ø {2 * m['r']:.4g} {unit})"
    s = f"{m['d']:.4g} {unit}"
    if names:
        s += "  (" + ", ".join(f"Δ{n} {abs(v):.3g}" for n, v in zip(names, m["delta"])) + f" {unit})"
    return s
