"""Simulated fusion zone vs an experimental cross-section (Results > Experiment
match), with the definitions of exportmeltg.py (Documents/TestProject):

Experimental contour: X, Y in mm, the last two numbers of each row (ImageJ
exports such as AreaZF.csv work as they are; ',' or ';' separated, ';' rows
may use a decimal comma). Y is made positive and shifted so that its smallest
value (the plate surface) is depth 0.

Simulated: the cells of the x-y cross-section at a z where the zone field says
'fused' (gpuFV's fusionZone > 0.5, the running maximum of epsilon1; or
Tmax > Tsolidus), on the metal side of the original surface (the metal/gas
boundary of alpha.phase1 > 0.5 in the first written time, with the gas above
or below the plate; metal beyond it is reinforcement, which the experimental
contour leaves out). Sizes are full cell extents.

Both are centred on the same axis (bottom: area centroid of the deeper half;
centroid: area centroid; bbox: middle of the widest extent; auto: the best of
the three) and rasterised on one pixel grid: IoU = |S n E| / |S u E|."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import RUNTIME_DIR
from .fields import StructuredGrid, field_exists, read_field, structured_grid, time_dirs

ALIGNS = {"auto": "Auto (best IoU)", "bottom": "Bottom (deeper half)", "centroid": "Area centroid",
          "bbox": "Widest extent"}
SOURCES = {"fusionZone": "fusionZone > 0.5 (gpuFV, running max of epsilon1)",
           "Tmax": "Tmax > Tsolidus (gpuFV running maximum of T)"}
Z_MODES = {"middle": "Middle of the solidified weld", "best": "Best match (solidified)", "z": "Chosen z"}
SETTINGS_FILE = "experiment.json"
STORE = RUNTIME_DIR / "experiment"
CACHE = RUNTIME_DIR / "cache" / "expmatch.json"
VERSION = 5                       # of the computation (part of the cache key): 2 = the gas side detected,
                                  # 3 = only solidified cross-sections are picked, 4 = and not the specks,
                                  # 5 = solidified: no molten metal (gas is allowed)
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


class MatchError(ValueError):
    pass


# -- the experimental contour ---------------------------------------------------------

def parse_contour(text: str) -> np.ndarray:
    """(N, 2) X, Y [mm]: the last two numbers of each row with at least two."""
    pts = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if ";" in s:
            cells = [c.strip().replace(",", ".") for c in s.split(";")]
        else:
            cells = [c.strip() for c in re.split(r"[,\t ]+", s)]
        nums = []
        for c in cells:
            if _NUM.fullmatch(c):
                nums.append(float(c))
        if len(nums) >= 2:
            pts.append(nums[-2:])
    a = np.asarray(pts, dtype=float).reshape(-1, 2)
    if len(a) < 3:
        raise MatchError(f"the contour needs at least 3 points (found {len(a)})")
    return a


def normalise(pts: np.ndarray) -> np.ndarray:
    """X, depth [mm]: Y made positive, the surface (smallest Y) at depth 0."""
    p = np.array(pts, dtype=float)
    if p[:, 1].mean() < 0:
        p[:, 1] = -p[:, 1]
    p[:, 1] -= p[:, 1].min()
    return p


def poly_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def poly_mask(X: np.ndarray, D: np.ndarray, p: np.ndarray) -> np.ndarray:
    """(len(D), len(X)) inside the closed polygon p (even-odd rule) at the pixel centres."""
    xx = X[None, :]
    yy = D[:, None]
    inside = np.zeros((len(D), len(X)), dtype=bool)
    q = np.roll(p, -1, axis=0)
    for (x1, y1), (x2, y2) in zip(p, q):
        if y1 == y2:
            continue
        cond = (y1 > yy) != (y2 > yy)
        xint = x1 + (yy - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cond & (xx < xint)
    return inside


# -- the simulated cross-section ---------------------------------------------------------

@dataclass
class Zone:
    """The simulated zone of one time: (nz, ny, nx) flags, edges [mm], the original surface [mm].
    sign +1: the gas is above the metal (+y), depth = surface - y; -1: below it, depth = y - surface."""
    flags: np.ndarray
    xe: np.ndarray
    ye: np.ndarray
    zc: np.ndarray
    surface: float
    time_name: str
    source: str
    sign: int = 1
    # (nz, ny, nx) zone cells still molten at that time (metal with epsilon1 > 0.5); None: unknown
    open_cells: np.ndarray | None = None

    def settled(self, k: int) -> bool:
        """The cross-section at z index k has solidified: no zone cell on the metal side is molten metal."""
        if self.open_cells is None:
            return True
        de = self.depth_edges()
        side = (np.maximum(de[:-1], de[1:]) > 0)[:, None]
        return not bool((self.open_cells[k] & side).any())

    def depth_edges(self) -> np.ndarray:
        return self.sign * (self.surface - self.ye)

    def y_at(self, depth: np.ndarray) -> np.ndarray:
        return self.surface - self.sign * depth


def _ascending(e: np.ndarray) -> bool:
    return bool(e[-1] >= e[0])


def original_surface(case: Path, grid: StructuredGrid, metal_field: str = "alpha.phase1") -> tuple[float, int]:
    """The metal surface in the first written time [mm] and the side the gas is on (+1: +y, above the metal;
    -1: below it): the metal/gas boundary of the x-z columns, median over the columns that have metal."""
    t = time_dirs(case)
    if not t:
        raise MatchError("no written time")
    a = read_field(case / t[0][1] / metal_field).scalar(grid.n_cells)
    m = grid.as_3d(a > 0.5)                                    # (nz, ny, nx)
    ye = grid.edges("y") * 1e3
    if not _ascending(ye):
        m, ye = m[:, ::-1, :], ye[::-1]
    has = m.any(axis=1)
    if not has.any():
        raise MatchError(f"no metal (alpha.phase1 > 0.5) in {t[0][1]}/")
    ny = m.shape[1]
    top = ny - 1 - np.argmax(m[:, ::-1, :], axis=1)            # highest metal cell per column
    bottom = np.argmax(m, axis=1)                              # lowest
    gas_above = int(np.count_nonzero(top[has] < ny - 1))
    gas_below = int(np.count_nonzero(bottom[has] > 0))
    if gas_below > gas_above:                                  # the beam comes from -y
        return float(np.median(ye[bottom[has]])), -1
    return float(np.median(ye[top[has] + 1])), 1


def load_zone(case: Path, time_name: str, source: str = "fusionZone", cfg_mp: dict | None = None) -> Zone:
    grid = structured_grid(case)
    if grid is None:
        raise MatchError("the mesh is not a single structured block")
    mp = cfg_mp or {}
    d = case / time_name
    n = grid.n_cells
    if source == "fusionZone":
        p = d / str(mp.get("fusion_zone_field", "fusionZone"))
        if not field_exists(p):
            raise MatchError(f"{time_name}/ has no fusionZone (choose Tmax > Tsolidus)")
        flags = read_field(p).scalar(n) > 0.5
    elif source == "Tmax":
        p = d / str(mp.get("tmax_field", "Tmax"))
        if not field_exists(p):
            raise MatchError(f"{time_name}/ has no Tmax")
        tm = read_field(p).scalar(n)
        ts_p = d / "TSolidus"
        ts = read_field(ts_p).scalar(n) if field_exists(ts_p) else float(mp.get("solidus_K", 1878.0))
        flags = tm > ts
    else:
        raise MatchError(f"unknown source {source!r}")
    open_ = None
    try:
        a = read_field(d / str(mp.get("metal_field", "alpha.phase1"))).scalar(n)
        e = read_field(d / str(mp.get("molten_field", "epsilon1"))).scalar(n)
        # molten metal only: an open keyhole always has liquid walls, while gas left in a solid weld
        # (underfill below the original surface, a pore) does not make the cross-section open
        open_ = flags & (a > 0.5) & (e > float(mp.get("molten_threshold", 0.5)))
    except (OSError, ValueError):
        pass
    xe, ye = grid.edges("x") * 1e3, grid.edges("y") * 1e3
    f3 = grid.as_3d(flags)
    o3 = grid.as_3d(open_) if open_ is not None else None
    if not _ascending(xe):
        f3, xe = f3[:, :, ::-1], xe[::-1]
        o3 = o3[:, :, ::-1] if o3 is not None else None
    if not _ascending(ye):
        f3, ye = f3[:, ::-1, :], ye[::-1]
        o3 = o3[:, ::-1, :] if o3 is not None else None
    surface, sign = original_surface(case, grid)
    return Zone(f3, xe, ye, np.asarray(grid.zc, dtype=float) * 1e3, surface, time_name, source, sign, o3)


@dataclass
class Shape:
    """A cross-section in display coordinates: X centred [mm], depth [mm]."""
    area: float
    width: float
    depth: float
    axes: dict[str, float]       # x of each alignment axis (native coordinates)
    x_range: tuple[float, float]


def sim_shape(zone: Zone, k: int) -> Shape | None:
    """Area, extents and the alignment axes of the zone's cells below the surface at z index k (cell level)."""
    m = zone.flags[k]
    jj, ii = np.nonzero(m)
    if jj.size == 0:
        return None
    de = zone.depth_edges()
    d_lo = np.maximum(np.minimum(de[jj], de[jj + 1]), 0.0)      # depth range of each cell, clipped at the surface
    d_hi = np.maximum(de[jj], de[jj + 1])
    h = d_hi - d_lo
    keep = h > 0
    if not keep.any():
        return None
    jj, ii, d_lo, d_hi, h = jj[keep], ii[keep], d_lo[keep], d_hi[keep], h[keep]
    x0, x1 = zone.xe[ii], zone.xe[ii + 1]
    w = x1 - x0
    a = w * h
    xc = (x0 + x1) / 2
    depth = float(d_hi.max())
    deep = (d_lo + d_hi) / 2 >= depth / 2
    axes = {"bbox": float((x0.min() + x1.max()) / 2), "centroid": float((xc * a).sum() / a.sum()),
            "bottom": float((xc[deep] * a[deep]).sum() / a[deep].sum()) if deep.any() else float(xc.mean())}
    return Shape(float(a.sum()), float(x1.max() - x0.min()), depth, axes, (float(x0.min()), float(x1.max())))


def sim_raster(zone: Zone, k: int, X: np.ndarray, D: np.ndarray) -> np.ndarray:
    """(len(D), len(X)) zone flags at pixel centres (X native [mm], D depth [mm])."""
    nx, ny = len(zone.xe) - 1, len(zone.ye) - 1
    i = np.searchsorted(zone.xe, X, side="right") - 1
    j = np.searchsorted(zone.ye, zone.y_at(D), side="right") - 1
    vi, vj = (i >= 0) & (i < nx), (j >= 0) & (j < ny) & (D >= 0)
    m = zone.flags[k][np.clip(j, 0, ny - 1)][:, np.clip(i, 0, nx - 1)]
    return m & vj[:, None] & vi[None, :]


def exp_shape(p: np.ndarray, px: float) -> Shape:
    """The experimental polygon (X, depth): area, extents, axes (bottom from a raster)."""
    x, d = p[:, 0], p[:, 1]
    area = poly_area(p)
    xs, ys = x, d
    xn, yn = np.roll(xs, -1), np.roll(ys, -1)
    cr = xs * yn - xn * ys
    a2 = cr.sum()
    cx = float(((xs + xn) * cr).sum() / (3 * a2)) if a2 else float(x.mean())
    depth = float(d.max())
    X = np.arange(x.min() + px / 2, x.max(), px)
    D = np.arange(depth / 2 + px / 2, depth, px)
    m = poly_mask(X, D, p) if X.size and D.size else np.zeros((0, 0), bool)
    cols = m.sum(axis=0)
    bottom = float((X * cols).sum() / cols.sum()) if cols.sum() else cx
    return Shape(area, float(x.max() - x.min()), depth, {"bbox": float((x.min() + x.max()) / 2), "centroid": cx,
                                                          "bottom": bottom}, (float(x.min()), float(x.max())))


# -- the match ----------------------------------------------------------------------

@dataclass
class Result:
    time_name: str
    source: str
    z_mm: float
    k: int
    align: str                       # the axis used
    iou: float
    scores: dict[str, float]         # IoU per axis (auto)
    sim_area: float
    sim_width: float
    sim_depth: float
    exp_area: float
    exp_width: float
    exp_depth: float
    sim_only: float
    exp_only: float
    surface_mm: float
    px_mm: float
    z_mode: str = "middle"
    profile: list[list[float]] = field(default_factory=list)       # [z, IoU, depth, width, settled 1/0] along z
    sim_outline: list[list[float] | None] = field(default_factory=list)   # segments, None between them
    exp_outline: list[list[float]] = field(default_factory=list)
    settled: bool = True             # the chosen cross-section has solidified
    note: str = ""

    @property
    def area_diff(self) -> float:
        return self.sim_area - self.exp_area

    @property
    def area_diff_pct(self) -> float | None:
        return self.area_diff / self.exp_area * 100 if self.exp_area else None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Result":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _pixel(zone: Zone, exp: np.ndarray) -> float:
    cells = min(float(np.diff(zone.xe).min()), float(np.diff(zone.ye).min()))
    size = max(float(np.ptp(exp[:, 0])), float(exp[:, 1].max()), 1e-3)
    return max(min(cells / 4, size / 300), size / 1500)


def _iou(S: np.ndarray, E: np.ndarray) -> tuple[float, int, int, int]:
    inter = int(np.count_nonzero(S & E))
    union = int(np.count_nonzero(S | E))
    return (inter / union if union else 0.0), inter, int(np.count_nonzero(S & ~E)), int(np.count_nonzero(E & ~S))


def _outline(zone: Zone, k: int, x0: float) -> list[list[float] | None]:
    """Boundary segments of the zone's cells below the surface (display coordinates), None between segments."""
    m = zone.flags[k].copy()
    de = zone.depth_edges()
    m &= (np.maximum(de[:-1], de[1:]) > 0)[:, None]            # cells on the metal side of the surface
    ny, nx = m.shape
    pad = np.zeros((ny + 2, nx + 2), dtype=bool)
    pad[1:-1, 1:-1] = m
    out: list[list[float] | None] = []

    def dep(y: float) -> float:
        return round(max(float(zone.sign * (zone.surface - y)), 0.0), 5)
    xe = zone.xe - x0
    # vertical edges between columns i-1 and i
    v = pad[1:-1, 1:] != pad[1:-1, :-1]
    for j, i in zip(*np.nonzero(v)):
        out += [[round(float(xe[i]), 5), dep(zone.ye[j])], [round(float(xe[i]), 5), dep(zone.ye[j + 1])], None]
    h = pad[1:, 1:-1] != pad[:-1, 1:-1]
    for j, i in zip(*np.nonzero(h)):
        y = zone.ye[j]
        out += [[round(float(xe[i]), 5), dep(y)], [round(float(xe[i + 1]), 5), dep(y)], None]
    return out


def match(zone: Zone, exp_pts: np.ndarray, *, align: str = "auto", z_mode: str = "middle",
          z_mm: float | None = None) -> Result:
    exp = normalise(exp_pts)
    px = _pixel(zone, exp)
    es = exp_shape(exp, px)
    shapes = {k: sim_shape(zone, k) for k in range(zone.flags.shape[0])}
    ks = [k for k, s in shapes.items() if s is not None]
    if not ks:
        raise MatchError(f"no fused cell below the surface in {zone.time_name}/ ({SOURCES[zone.source]})")
    modes = list(ALIGNS)[1:] if align == "auto" else [align]
    # one pixel grid for every z: x centred, wide and deep enough for all the sections
    half = max(max(abs(es.x_range[0] - es.axes[m]), abs(es.x_range[1] - es.axes[m])) for m in modes)
    for k in ks:
        s = shapes[k]
        half = max(half, max(max(abs(s.x_range[0] - s.axes[m]), abs(s.x_range[1] - s.axes[m])) for m in modes))
    depth = max(es.depth, max(shapes[k].depth for k in ks))
    n_x = int(math.ceil(2 * half / px)) + 2
    n_d = int(math.ceil(depth / px)) + 1
    Xc = (np.arange(n_x) - (n_x - 1) / 2) * px
    D = (np.arange(n_d) + 0.5) * px
    E = {m: poly_mask(Xc + es.axes[m], D, exp) for m in modes}

    def at(k: int) -> tuple[str, float, dict[str, float], tuple[int, int]]:
        """The best axis at z index k, its IoU, every axis's IoU, and the sim-only / exp-only pixel counts."""
        s = shapes[k]
        sc: dict[str, float] = {}
        cnt: dict[str, tuple[int, int]] = {}
        for m in modes:
            iou, _, so, eo = _iou(sim_raster(zone, k, Xc + s.axes[m], D), E[m])
            sc[m], cnt[m] = iou, (so, eo)
        best = max(modes, key=lambda m: sc[m])
        return best, sc[best], {m: round(v, 4) for m, v in sc.items()}, cnt[best]

    prof = {k: round(at(k)[1], 4) for k in ks}
    settled = {k: zone.settled(k) for k in ks}
    big = max(shapes[k].area for k in ks)
    full = [k for k in ks if shapes[k].area >= 0.25 * big]     # not the specks at the ends of the weld
    pick = [k for k in full if settled[k]]         # the solidified cross-sections (a macrograph is one of those)
    note = ""
    if not pick:
        pick = full
        note = ("No cross-section has solidified yet (molten metal in every fused one): this is the zone so far, "
                "an open keyhole included, not a final fusion zone.")
    if z_mode == "best":
        k = max(pick, key=lambda q: prof[q])
    elif z_mode == "z" and z_mm is not None:
        k = min(ks, key=lambda q: abs(zone.zc[q] - z_mm))
        if not settled[k] and not note:
            note = f"The cross-section at z = {zone.zc[k]:.3f} mm has not solidified yet (molten metal in it)."
    else:
        zs = zone.zc[pick]
        k = pick[int(np.argmin(np.abs(zs - (zs.min() + zs.max()) / 2)))]
    best, iou, sc, (so, eo) = at(k)
    s = shapes[k]
    pa = px * px
    exp_disp = (exp - [es.axes[best], 0.0]).round(5).tolist()
    return Result(zone.time_name, zone.source, float(zone.zc[k]), int(k), best, float(iou),
                  sc if align == "auto" else {best: sc[best]}, s.area, s.width, s.depth, es.area, es.width, es.depth,
                  so * pa, eo * pa, zone.surface, px, z_mode,
                  [[round(float(zone.zc[q]), 5), prof[q], round(shapes[q].depth, 5), round(shapes[q].width, 5),
                    int(settled[q])] for q in ks],
                  _outline(zone, k, s.axes[best]), exp_disp + exp_disp[:1], settled[k], note)


# -- settings and cache ----------------------------------------------------------------

@dataclass
class Settings:
    name: str = ""                       # where the contour came from (file name)
    points: list[list[float]] = field(default_factory=list)
    align: str = "auto"
    source: str = "fusionZone"
    z_mode: str = "middle"
    z_mm: float | None = None
    time: str = "latest"

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: Any) -> "Settings":
        if not isinstance(d, dict):
            return cls()
        s = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        if s.align not in ALIGNS:
            s.align = "auto"
        if s.source not in SOURCES:
            s.source = "fusionZone"
        if s.z_mode not in Z_MODES:
            s.z_mode = "middle"
        return s

    def key(self) -> str:
        d = self.to_json()
        d.pop("name", None)
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def _store_path(case: Path, writable: bool) -> Path:
    if writable:
        return case / ".gpufv-ui" / SETTINGS_FILE
    h = hashlib.sha1(str(case.resolve()).encode()).hexdigest()[:16]
    return STORE / f"{h}.json"


def load_settings(case: Path) -> Settings | None:
    for p in (case / ".gpufv-ui" / SETTINGS_FILE, _store_path(case, False)):
        try:
            return Settings.from_json(json.loads(p.read_text()))
        except (OSError, ValueError):
            continue
    return None


def last_settings() -> Settings | None:
    try:
        return Settings.from_json(json.loads((STORE / "last.json").read_text()))
    except (OSError, ValueError):
        return None


def save_settings(case: Path, s: Settings, writable: bool) -> None:
    for p in (_store_path(case, writable), STORE / "last.json"):
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(s.to_json(), indent=1))
        os.replace(tmp, p)


def resolve_time(case: Path, s: Settings) -> str | None:
    names = [n for _, n in time_dirs(case)]
    if not names:
        return None
    return names[-1] if s.time == "latest" or s.time not in names else s.time


def _cache_key(case: Path, time_name: str, s: Settings, mp: dict) -> str:
    f = case / time_name / (str(mp.get("tmax_field", "Tmax")) if s.source == "Tmax"
                            else str(mp.get("fusion_zone_field", "fusionZone")))
    try:
        mt = f.stat().st_mtime_ns
    except OSError:
        mt = 0
    return f"{case.resolve()}|{time_name}|{mt}|{VERSION}|{s.key()}"


def _cache_load() -> dict[str, Any]:
    try:
        return json.loads(CACHE.read_text())
    except (OSError, ValueError):
        return {}


def cached(case: Path, s: Settings, mp: dict) -> Result | None:
    t = resolve_time(case, s)
    if t is None:
        return None
    d = _cache_load().get(_cache_key(case, t, s, mp))
    try:
        return Result.from_json(d) if d else None
    except TypeError:
        return None


def compute(case: Path, s: Settings, mp: dict) -> Result:
    """The match for the settings (cached under ui/.runtime, never inside the case)."""
    if len(s.points) < 3:
        raise MatchError("no experimental contour")
    t = resolve_time(case, s)
    if t is None:
        raise MatchError("the case has no written time")
    key = _cache_key(case, t, s, mp)
    data = _cache_load()
    if key in data:
        try:
            return Result.from_json(data[key])
        except TypeError:
            pass
    r = match(load_zone(case, t, s.source, mp), np.asarray(s.points, dtype=float), align=s.align, z_mode=s.z_mode,
              z_mm=s.z_mm)
    data = {k: v for k, v in data.items() if not k.startswith(f"{case.resolve()}|")
            or k.split("|")[-1] != s.key() or k == key}             # one entry per case and settings
    data[key] = r.to_json()
    try:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, CACHE)
    except OSError:
        pass
    return r


def cached_iou(case: Path, mp: dict) -> float | None:
    """The case's IoU with its saved experiment settings, if already computed (never computes)."""
    try:
        s = load_settings(case)
        if s is None or len(s.points) < 3:
            return None
        r = cached(case, s, mp)
    except (OSError, ValueError):
        return None
    return r.iou if r else None


def grade(iou: float | None) -> str:
    """exportmeltg's colours: good >= 0.75, fair >= 0.5, else poor."""
    if iou is None:
        return ""
    return "good" if iou >= 0.75 else ("fair" if iou >= 0.5 else "poor")
