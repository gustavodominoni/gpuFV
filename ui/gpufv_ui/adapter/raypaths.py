"""Laser ray paths of the ray-tracing heat source (gpuFV laser-rays): <time>/rayPaths.vtk, written at every write for
a sub-grid of the launch rays (MELTING HS_rayPathSpacing, in beam radii w; 0: none) and copied into the full case by
the active-window merge.

Legacy VTK, ASCII, DATASET POLYDATA: POINTS [m]; LINES, one polyline per ray (the launch point, every hit on metal,
the exit point when the ray left the domain); POINT_DATA "power" [W], the power the ray carries on from that vertex;
CELL_DATA "end" (int): 0 = left the domain (out of the top, or through the keyhole at the bottom), 1 = stopped by
HS_rayMaxReflections, HS_rayMinPower or the step limit. The file has no FoamFile header: the time-directory scans
(header-sniffed field lists) skip it.

to_lines() turns it into the 3-D view's streamline segments (adapter/streamlines.Lines), each segment coloured by
the power the ray carries along it."""

from __future__ import annotations

import gzip
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .streamlines import Lines

FILE = "rayPaths.vtk"


class RayPathsError(ValueError):
    pass


@dataclass
class RayPaths:
    points: np.ndarray                     # (n, 3) [m]
    rays: list[np.ndarray]                 # point indices of each ray, in order
    point_data: dict[str, np.ndarray] = field(default_factory=dict)
    cell_data: dict[str, np.ndarray] = field(default_factory=dict)
    title: str = ""                        # the header's second line

    @property
    def traced(self) -> int | None:
        """All rays traced at that step when the title says so ('...: 185 of 31417 rays'), else None."""
        m = re.search(r"\b\d+ of (\d+) rays\b", self.title)
        return int(m.group(1)) if m else None

    @property
    def power(self) -> np.ndarray | None:
        return self.point_data.get("power")

    @property
    def end(self) -> np.ndarray | None:
        e = self.cell_data.get("end")
        return e.astype(int) if e is not None else None


def parse(text: str) -> RayPaths:
    lines = text.splitlines()
    if len(lines) < 4 or not lines[0].lstrip().lower().startswith("# vtk"):
        raise RayPathsError("not a legacy VTK file")
    if lines[2].strip().upper() != "ASCII":
        raise RayPathsError(f"{lines[2].strip()} VTK: only ASCII is read")
    tok = " ".join(lines[3:]).split()
    pts: np.ndarray | None = None
    rays: list[np.ndarray] = []
    data: dict[str, dict[str, np.ndarray]] = {"POINT_DATA": {}, "CELL_DATA": {}}
    section, count = None, 0
    i, n = 0, len(tok)

    def nums(k: int, m: int, dtype=float) -> np.ndarray:
        if k + m > n:
            raise RayPathsError("the file ends early")
        return np.array(tok[k:k + m], dtype=float).astype(dtype)

    try:
        while i < n:
            w = tok[i].upper()
            if w == "DATASET":
                if tok[i + 1].upper() != "POLYDATA":
                    raise RayPathsError(f"DATASET {tok[i + 1]}: POLYDATA expected")
                i += 2
            elif w == "POINTS":
                m = int(tok[i + 1])
                pts = nums(i + 3, 3 * m).reshape(m, 3)
                i += 3 + 3 * m
            elif w == "LINES":
                a, b = int(tok[i + 1]), int(tok[i + 2])
                i += 3
                if i < n and tok[i].upper() == "OFFSETS":             # VTK 5.1: OFFSETS then CONNECTIVITY
                    off = nums(i + 2, a, int)
                    i += 2 + a
                    if tok[i].upper() != "CONNECTIVITY":
                        raise RayPathsError("LINES: CONNECTIVITY expected after OFFSETS")
                    con = nums(i + 2, b, int)
                    i += 2 + b
                    rays = [con[off[k]:off[k + 1]] for k in range(a - 1)]
                else:                                                 # n i0 i1 ... per line
                    flat = nums(i, b, int)
                    i += b
                    k = 0
                    while k < len(flat):
                        c = int(flat[k])
                        rays.append(flat[k + 1:k + 1 + c])
                        k += 1 + c
            elif w in ("POINT_DATA", "CELL_DATA"):
                section, count = w, int(tok[i + 1])
                i += 2
            elif w == "SCALARS":
                if section is None:
                    raise RayPathsError("SCALARS before POINT_DATA / CELL_DATA")
                name, j = tok[i + 1], i + 3
                comp = 1
                if j < n and tok[j].isdigit():
                    comp, j = int(tok[j]), j + 1
                if j < n and tok[j].upper() == "LOOKUP_TABLE":
                    j += 2
                v = nums(j, count * comp)
                data[section][name] = v if comp == 1 else v.reshape(count, comp)
                i = j + count * comp
            elif w == "FIELD":
                if section is None:
                    raise RayPathsError("FIELD before POINT_DATA / CELL_DATA")
                k, i = int(tok[i + 2]), i + 3
                for _ in range(k):
                    name, comp, tup = tok[i], int(tok[i + 1]), int(tok[i + 2])
                    v = nums(i + 4, comp * tup)
                    data[section][name] = v if comp == 1 else v.reshape(tup, comp)
                    i += 4 + comp * tup
            else:
                i += 1
    except (IndexError, ValueError) as e:
        if isinstance(e, RayPathsError):
            raise
        raise RayPathsError(f"cannot read the VTK data near token {i}: {e}") from e
    if pts is None:
        raise RayPathsError("no POINTS")
    rp = RayPaths(pts, [r for r in rays if len(r)], data["POINT_DATA"], data["CELL_DATA"], lines[1].strip())
    if any(len(r) and (r.min() < 0 or r.max() >= len(pts)) for r in rp.rays):
        raise RayPathsError("a line refers to a point that does not exist")
    for name, v in rp.point_data.items():
        if len(v) != len(pts):
            raise RayPathsError(f"POINT_DATA {name}: {len(v)} values for {len(pts)} points")
    return rp


def path_of(time_dir: Path) -> Path | None:
    for n in (FILE, FILE + ".gz"):
        if (time_dir / n).is_file():
            return time_dir / n
    return None


def read(time_dir: Path) -> RayPaths | None:
    """The ray paths written at this time, else None (no file: spacing 0, the column model or an older gpuFV)."""
    p = path_of(time_dir)
    if p is None:
        return None
    raw = gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
    return parse(raw.decode("latin-1"))


@dataclass
class Summary:
    rays: int
    left: int                  # end 0
    stopped: int               # end 1
    launched: float            # [W], power at the first vertex (None-power files: 0)
    escaped: float             # power still carried at the last vertex of rays that left
    stopped_power: float       # ... of rays stopped by the limits
    hits: int                  # metal hits (vertices between the launch and the exit / stop)


def summary(rp: RayPaths) -> Summary:
    pw, end = rp.power, rp.end
    left = stopped = hits = 0
    launched = escaped = stopped_power = 0.0
    for k, r in enumerate(rp.rays):
        e = int(end[k]) if end is not None and k < len(end) else None
        if e == 0:
            left += 1
            hits += max(len(r) - 2, 0)
        else:
            stopped += e == 1
            hits += max(len(r) - 1, 0)
        if pw is not None:
            launched += float(pw[r[0]])
            if e == 0:
                escaped += float(pw[r[-1]])
            elif e == 1:
                stopped_power += float(pw[r[-1]])
    return Summary(len(rp.rays), left, stopped, launched, escaped, stopped_power, hits)


def launch_radius(rp: RayPaths) -> np.ndarray:
    """Distance [m] of each ray's launch point from the beam axis, in the launch plane (x, z; the beam points along
    y). The axis is the launch-power-weighted centre of the launch points (their plain centre without power)."""
    if not rp.rays:
        return np.zeros(0)
    first = np.array([r[0] for r in rp.rays])
    lp = rp.points[first]
    w = rp.power[first] if rp.power is not None else np.ones(len(first))
    w = w if w.sum() > 0 else np.ones(len(first))
    cx, cz = (w * lp[:, 0]).sum() / w.sum(), (w * lp[:, 2]).sum() / w.sum()
    return np.hypot(lp[:, 0] - cx, lp[:, 2] - cz)


CORE_SHARE = math.exp(-1)    # default selection: the rays launched with >= 1/e of the strongest ray's power


def core_radius(rp: RayPaths, share: float = CORE_SHARE) -> float:
    """The default launch radius [m]: it holds the rays launched with >= share of the strongest one's power (the
    beam's core), set halfway to the next ring of rays. All rays when the file has no power."""
    r = launch_radius(rp)
    if not len(r):
        return 0.0
    if rp.power is None:
        return float(r.max())
    p = rp.power[[x[0] for x in rp.rays]]
    keep = p >= share * p.max()
    inside, outside = r[keep].max(), r[~keep]
    outside = outside[outside > inside]
    return float((inside + outside.min()) / 2 if len(outside) else r.max())


def within(rp: RayPaths, radius: float) -> RayPaths:
    """The rays launched within `radius` [m] of the beam axis (points and point data kept whole)."""
    keep = np.flatnonzero(launch_radius(rp) <= radius * (1 + 1e-9))
    cells = {k: v[keep] for k, v in rp.cell_data.items() if len(v) == len(rp.rays)}
    return RayPaths(rp.points, [rp.rays[k] for k in keep], rp.point_data, cells, rp.title)


def to_lines(rp: RayPaths, *, scale: float = 1e3, crange: tuple[float, float] | None = None) -> Lines:
    """Segments for the 3-D view (x, y, z [display unit], colour 0..1, tau): each segment coloured by the power the
    ray carries along it (POINT_DATA power of its first vertex; no power: by the hit number). tau is the path length
    [m] from the launch, so animated dashes run from the laser downwards; tref is the median ray length."""
    pw = rp.power
    segs, lens = [], []
    for r in rp.rays:
        if len(r) < 2:
            continue
        p = rp.points[r]
        d = np.linalg.norm(np.diff(p, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(d)])
        c = pw[r[:-1]] if pw is not None else np.arange(len(r) - 1, dtype=float)
        a = np.column_stack([p[:-1] * scale, c, s[:-1]])
        b = np.column_stack([p[1:] * scale, c, s[1:]])
        segs.append(np.stack([a, b], axis=1).reshape(-1, 5))
        lens.append(s[-1])
    if not segs:
        return Lines(np.zeros((0, 5), np.float32), 0, 0, 0.0, 1.0, 1.0, 0.0)
    v = np.concatenate(segs)
    lo, hi = crange if crange else (0.0, float(np.nanmax(v[:, 3])))
    span = (hi - lo) or 1.0
    vmax = float(np.nanmax(v[:, 3]))
    v[:, 3] = np.clip((v[:, 3] - lo) / span, 0.0, 1.0)
    return Lines(v.astype(np.float32), len(segs), int(sum(len(r) for r in rp.rays if len(r) >= 2)), float(lo),
                 float(hi), float(np.median(lens)) or 1.0, vmax)
