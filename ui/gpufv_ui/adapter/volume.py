"""Volume data for the 3-D view: one scalar field of a structured block as a byte texture.

The browser ray-marches a WebGL2 3-D texture (web/static/gf_volume.js). Two bytes per cell, x fastest, then y, then z
(blockMesh's cell order, so no transpose):
  R: the value, 1..255 over [vmin, vmax] (clamped), times the mask;
  G: the mask, 255 visible, 0 hidden (gas when "hide gas" is on, NaN values).
With linear filtering R/G is the mean of the visible neighbours, and G/255 their share: no dark halo at the gas edge.

Graded meshes keep their true geometry through per-axis lookup tables: a uniform coordinate across the box -> the
texture coordinate (cell i spans [i/n, (i+1)/n]), piecewise linear through the cell edges."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from .fields import StructuredGrid

N_LUT = 1024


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


def quantise(values: Any, vmin: float, vmax: float, hidden: Any = None, log: bool = False) -> bytes:
    """RG8 bytes of the module docstring. hidden: bool per cell (True = transparent), or None. log: the 254 levels
    are spread over log10 of the range (values <= 0 get the lowest)."""
    v = np.asarray(values, dtype=np.float64).ravel()
    ok = np.isfinite(v)
    if hidden is not None:
        h = np.asarray(hidden, dtype=bool).ravel()
        if h.shape != v.shape:
            raise ValueError(f"mask has {h.size} values for {v.size} cells")
        ok &= ~h
    u = to_unit(np.where(ok, v, np.nan), vmin, vmax, log)
    q = np.clip(np.rint(1.0 + 254.0 * np.nan_to_num(u, nan=0.0, neginf=0.0)), 1, 255).astype(np.uint8)
    out = np.empty((v.size, 2), dtype=np.uint8)
    out[:, 0] = np.where(ok, q, 0)
    out[:, 1] = np.where(ok, 255, 0)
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
                 scale: float = 1e3, flip: str = "y", log: bool = False) -> Volume:
    """flip: the axis drawn upside down (the depth axis: the beam enters from its min), or ''. log: a log colour
    scale (a low end <= 0 is raised, see log_range; Volume.vmin is the range actually used)."""
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size != grid.n_cells:
        raise ValueError(f"field has {v.size} values for {grid.n_cells} cells")
    if log:
        vis = v if hidden is None else v[~np.asarray(hidden, dtype=bool).ravel()]
        vmin, vmax = log_range(vmin, vmax, vis)
    data = quantise(v, vmin, vmax, hidden, log)
    edges = [grid.edges(a) for a in "xyz"]
    lut = np.stack([axis_lookup(e, flip=(a == flip)) for a, e in zip("xyz", edges)])
    return Volume(data=data, shape=(grid.nx, grid.ny, grid.nz),
                  lo=tuple(float(e[0] * scale) for e in edges), hi=tuple(float(e[-1] * scale) for e in edges),
                  lut=lut, vmin=float(vmin), vmax=float(vmax), visible=int(len(data) // 2 - data[1::2].count(0)),
                  log=bool(log))


def header(vol: Volume, **extra: Any) -> dict[str, Any]:
    """JSON-able description sent next to the bytes."""
    return {"shape": list(vol.shape), "lo": list(vol.lo), "hi": list(vol.hi), "vmin": vol.vmin, "vmax": vol.vmax,
            "log": vol.log, "nlut": int(vol.lut.shape[1]), "lut": [np.round(r, 6).tolist() for r in vol.lut], "visible": vol.visible,
            **extra}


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


def cache_key(*parts: Any) -> str:
    return hashlib.sha1(json.dumps(parts, default=str).encode()).hexdigest()[:16]


def clip_box(lo: Any, hi: Any, dom_lo: Any, dom_hi: Any) -> tuple[list[float], list[float]] | None:
    """A box clipped to the domain (setFields boxes are often unbounded on purpose), or None outside it."""
    a = [max(float(x), float(d)) for x, d in zip(lo, dom_lo)]
    b = [min(float(x), float(d)) for x, d in zip(hi, dom_hi)]
    return (a, b) if all(y > x for x, y in zip(a, b)) else None
