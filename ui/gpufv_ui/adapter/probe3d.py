"""Probes of the 3-D view: the shown field at a point, or its statistics over a sphere or a box, at every time of
a playback (pure numpy, no NiceGUI).

A point reads the field where it is, gas too (trilinear between the 8 surrounding cell centres, adapter.probes.
Sampler). A region (sphere: centre a and radius r; box: corners a and b) takes the cells whose centre lies inside
and that the view shows (hidden: gas with "Hide gas", the cells outside a threshold): volume-weighted mean, min,
max and their number; a region smaller than a cell takes the cell nearest its centre. A probe that moves with the
beam is shifted along z by the beam's travel since it was placed (the beam stops when the laser goes off).

Coordinates are in the display unit (mm; cell indices for a mesh without coordinates)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .fields import StructuredGrid
from .probes import Sampler, Trace, traces_csv

KINDS = {"point": "Point", "sphere": "Sphere", "box": "Box"}
STATS = {"mean": "Mean", "max": "Max", "min": "Min"}
MAX_PROBES = 6


@dataclass
class Probe:
    kind: str                                   # 'point' | 'sphere' | 'box'
    a: list[float]                              # the point, the sphere's centre or a box corner [mm]
    b: list[float] | None = None                # the box's other corner [mm]
    r: float | None = None                      # the sphere's radius [mm]
    follow: bool = False                        # moves with the beam
    ref_z: float | None = None                  # beam z [mm] when it was placed (follow)
    id: int = 0                                 # P<id> in the view

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"probe kind {self.kind!r}")
        self.a = [float(x) for x in self.a]
        if len(self.a) != 3:
            raise ValueError("a probe needs x, y, z")
        if self.kind == "box":
            if self.b is None or len(self.b) != 3:
                raise ValueError("a box needs two corners")
            self.b = [float(x) for x in self.b]
        if self.kind == "sphere":
            if self.r is None or not float(self.r) > 0:
                raise ValueError("a sphere needs a radius > 0")
            self.r = float(self.r)
        if self.follow and self.ref_z is None:
            self.follow = False                 # no beam position: it stays put

    @property
    def region(self) -> bool:
        return self.kind != "point"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "a": self.a, "b": self.b, "r": self.r, "follow": self.follow,
                "ref_z": self.ref_z, "id": self.id}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Probe:
        return cls(kind=str(d.get("kind")), a=list(d.get("a") or []), b=d.get("b"), r=d.get("r"),
                   follow=bool(d.get("follow")), ref_z=d.get("ref_z"), id=int(d.get("id") or 0))

    def label(self, unit: str = "mm") -> str:
        """'P1 point (1.2, 3, 5) mm', 'P2 sphere R 0.3 mm at (...)', 'P3 box (...) – (...) mm'; + 'with the beam'."""
        def pt(q: Sequence[float]) -> str:
            return "(" + ", ".join(f"{x:.4g}" for x in q) + ")"
        if self.kind == "point":
            s = f"point {pt(self.a)} {unit}"
        elif self.kind == "sphere":
            s = f"sphere R {self.r:.4g} {unit} at {pt(self.a)}"
        else:
            s = f"box {pt(self.a)} – {pt(self.b or self.a)} {unit}"
        return f"P{self.id} {s}" + (", with the beam" if self.follow else "")


def shifts(probe: Probe, times: Sequence[float], beam_z: Callable[[float], float | None],
           t_off: float | None = None) -> list[float] | None:
    """The z shift [mm] of a probe that moves with the beam at each time: beam_z(min(t, t_off)) - ref_z (0 where
    the beam position is unknown); None for a probe that stays put."""
    if not probe.follow or probe.ref_z is None:
        return None
    out = []
    for t in times:
        z = beam_z(min(float(t), t_off) if t_off is not None else float(t))
        out.append(0.0 if z is None else float(z) - float(probe.ref_z))
    return out


def _range(c: np.ndarray, lo: float, hi: float) -> tuple[int, int]:
    """Index range [i0, i1) of the ascending centres c within [lo, hi]."""
    return int(np.searchsorted(c, lo, side="left")), int(np.searchsorted(c, hi, side="right"))


def region_cells(grid: StructuredGrid, probe: Probe, dz: float = 0.0, scale: float = 1e3) -> np.ndarray:
    """Flat indices (x fastest) of the cells whose centre is inside the sphere or box (shifted dz along z); the
    cell nearest the centre when none is."""
    cs = [np.asarray(c, float) * scale for c in (grid.xc, grid.yc, grid.zc)]
    a = np.array(probe.a, float) + [0.0, 0.0, dz]
    if probe.kind == "sphere":
        lo, hi = a - probe.r, a + probe.r
    else:
        b = np.array(probe.b, float) + [0.0, 0.0, dz]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
    rg = [_range(c, lo[k], hi[k]) for k, c in enumerate(cs)]
    idx = np.empty(0, dtype=np.int64)
    if all(i1 > i0 for i0, i1 in rg):
        ii, jj, kk = np.meshgrid(*(np.arange(i0, i1) for i0, i1 in rg), indexing="ij")
        ok = np.ones(ii.shape, bool)
        if probe.kind == "sphere":
            d2 = (cs[0][ii] - a[0]) ** 2 + (cs[1][jj] - a[1]) ** 2 + (cs[2][kk] - a[2]) ** 2
            ok = d2 <= probe.r ** 2
        idx = (ii + grid.nx * (jj + grid.ny * kk))[ok].ravel().astype(np.int64)
    if idx.size == 0:                           # smaller than a cell: the cell nearest the centre
        c = (lo + hi) / 2
        i, j, k = (int(np.clip(np.abs(cs[n] - c[n]).argmin(), 0, len(cs[n]) - 1)) for n in range(3))
        idx = np.array([i + grid.nx * (j + grid.ny * k)], dtype=np.int64)
    return np.sort(idx)


def measure(grid: StructuredGrid, probe: Probe, raw: np.ndarray, hidden: np.ndarray | None = None,
            dz: float = 0.0, scale: float = 1e3, vols: np.ndarray | None = None) -> dict[str, float | None]:
    """A point: {'v'}; a region: {'mean', 'min', 'max', 'n'} over its shown cells (None when it shows none)."""
    raw = np.asarray(raw, float).reshape(-1)
    if probe.kind == "point":
        p = np.array(probe.a, float) + [0.0, 0.0, dz]
        v = float(Sampler(grid, p.reshape(1, 3) / scale, "linear").sample(raw)[0])
        return {"v": v if math.isfinite(v) else None}
    idx = region_cells(grid, probe, dz, scale)
    if hidden is not None:
        idx = idx[~np.asarray(hidden, bool).reshape(-1)[idx]]
    vals = raw[idx]
    ok = np.isfinite(vals)
    if not ok.any():
        return {"mean": None, "min": None, "max": None, "n": 0}
    idx, vals = idx[ok], vals[ok]
    w = (vols if vols is not None else grid.cell_volumes().reshape(-1))[idx]
    mean = float((vals * w).sum() / w.sum()) if w.sum() > 0 else float(vals.mean())
    return {"mean": mean, "min": float(vals.min()), "max": float(vals.max()), "n": int(idx.size)}


@dataclass
class Series:
    """The values of one probe at each time of a playback (None where it has none)."""
    probe: Probe
    times: list[float]
    rows: list[dict[str, float | None]] = field(default_factory=list)
    dz: list[float] | None = None

    def values(self, key: str) -> list[float | None]:
        return [r.get(key) for r in self.rows]

    def js(self, colour: str) -> dict[str, Any]:
        """What the view's script draws (gfVolume.probes)."""
        d: dict[str, Any] = {"id": self.probe.id, "kind": self.probe.kind, "a": self.probe.a, "b": self.probe.b,
                             "r": self.probe.r, "colour": colour, "dz": self.dz}
        keys = ("mean", "min", "max") if self.probe.region else ("v",)
        d.update({k: self.values(k) for k in keys})
        return d


def series(grid: StructuredGrid, probes: Sequence[Probe], frames: Sequence[tuple[float, np.ndarray, Any]],
           dzs: Sequence[list[float] | None], scale: float = 1e3) -> list[Series]:
    """The probes' values over frames [(time, raw, hidden)]; dzs: each probe's shifts per frame (or None)."""
    vols = grid.cell_volumes().reshape(-1)
    out = [Series(p, [float(t) for t, _, _ in frames], [], dz) for p, dz in zip(probes, dzs)]
    for k, (_, raw, hidden) in enumerate(frames):
        for s in out:
            s.rows.append(measure(grid, s.probe, raw, hidden, s.dz[k] if s.dz else 0.0, scale, vols))
    return out


def csv_text(items: Sequence[Series], field_name: str, unit: str, comment: str = "") -> str:
    """time [s], time [ms], then per probe its value (a point) or mean, min, max and cells (a region)."""
    traces = []
    for s in items:
        tag = f"P{s.probe.id}"
        if not s.probe.region:
            traces.append(Trace(f"{tag} {field_name}", unit, s.times, s.values("v")))
            continue
        for k in ("mean", "min", "max"):
            traces.append(Trace(f"{tag} {k} {field_name}", unit, s.times, s.values(k)))
        traces.append(Trace(f"{tag} cells", "", s.times, [float(n) if n is not None else None
                                                          for n in s.values("n")]))
    head = "; ".join(s.probe.label() for s in items)
    return traces_csv(traces, comment=(comment + " " if comment else "") + head)
