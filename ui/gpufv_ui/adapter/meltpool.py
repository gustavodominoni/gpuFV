"""Melt-pool metrics of a written time directory.

Same definitions as gpuFV's tools/meltpool.py (which needs ASCII fields and
a cell-centre file, so it is not called here): metal = alpha.phase1 > 0.5;
molten = metal and epsilon1 > 0.5 (and, second definition, metal and
T > Tsolidus); width/depth/length are the x/y/z extents between the
centres of the molten cells (add one cell size for the full extent); peak T
over all cells. Fusion zone from gpuFV's running maxima when written.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import RUNTIME_DIR, Config
from .fields import StructuredGrid, field_exists, read_field, structured_grid


@dataclass
class Extent:
    cells: int
    width_mm: float
    depth_mm: float
    length_mm: float
    volume_mm3: float
    x_mm: tuple[float, float]
    y_mm: tuple[float, float]
    z_mm: tuple[float, float]


@dataclass
class MeltMetrics:
    time: float
    time_name: str
    peak_T: float | None
    metal_cells: int
    molten_eps: Extent | None
    molten_T: Extent | None
    fusion_zone: Extent | None = None
    peak_Tmax: float | None = None
    error: str = ""
    # beamWeldFoam's second metal, when alpha.metalB is written: cells where
    # metal B is most of the metal (alpha.metalB/alpha.phase1 > 0.5), the
    # molten ones (epsilon1 definition) and metal B's share of the molten
    # metal (sum alpha.metalB / sum alpha.phase1 over the molten cells)
    metal_b_cells: int | None = None
    molten_b_cells: int | None = None
    pool_b_share: float | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "MeltMetrics":
        def ext(v: Any) -> Extent | None:
            if not isinstance(v, dict):
                return None
            v = dict(v)
            for k in ("x_mm", "y_mm", "z_mm"):
                v[k] = tuple(v.get(k) or (0.0, 0.0))
            return Extent(**v)
        return cls(d["time"], d["time_name"], d.get("peak_T"), d.get("metal_cells", 0), ext(d.get("molten_eps")),
                   ext(d.get("molten_T")), ext(d.get("fusion_zone")), d.get("peak_Tmax"), d.get("error", ""),
                   d.get("metal_b_cells"), d.get("molten_b_cells"), d.get("pool_b_share"))


def extent(mask: np.ndarray, grid: StructuredGrid) -> Extent | None:
    m3 = grid.as_3d(mask)
    n = int(m3.sum())
    if n == 0:
        return None
    kk, jj, ii = np.nonzero(m3)
    x = grid.xc[ii] * 1e3
    y = grid.yc[jj] * 1e3
    z = grid.zc[kk] * 1e3
    vol = float(grid.cell_volumes()[m3].sum())          # true cell volumes (graded meshes)
    return Extent(n, float(x.max() - x.min()), float(y.max() - y.min()), float(z.max() - z.min()),
                  vol * 1e9, (float(x.min()), float(x.max())), (float(y.min()), float(y.max())),
                  (float(z.min()), float(z.max())))


def compute(case: Path, time_name: str, cfg: Config) -> MeltMetrics:
    mp = cfg.get("meltpool", {})
    d = case / time_name
    t = float(time_name)
    grid = structured_grid(case)
    if grid is None:
        return MeltMetrics(t, time_name, None, 0, None, None, error="mesh is not a single structured block")
    n = grid.n_cells
    try:
        T = read_field(d / mp.get("temperature_field", "Temperature")).scalar(n)
        alpha = read_field(d / mp.get("metal_field", "alpha.phase1")).scalar(n)
        eps = read_field(d / mp.get("molten_field", "epsilon1")).scalar(n)
    except (OSError, ValueError) as e:
        return MeltMetrics(t, time_name, None, 0, None, None, error=f"{type(e).__name__}: {e}")
    if not (T.size == alpha.size == eps.size == n):
        return MeltMetrics(t, time_name, None, 0, None, None, error="field sizes differ from the mesh")
    metal = alpha > float(mp.get("metal_threshold", 0.5))
    molten_eps = metal & (eps > float(mp.get("molten_threshold", 0.5)))
    molten_T = metal & (T > float(mp.get("solidus_K", 1878.0)))
    out = MeltMetrics(t, time_name, float(T.max()), int(metal.sum()), extent(molten_eps, grid), extent(molten_T, grid))
    fz = d / mp.get("fusion_zone_field", "fusionZone")
    if field_exists(fz):
        try:
            f = read_field(fz).scalar(n)
            out.fusion_zone = extent(f > 0.5, grid)
        except (OSError, ValueError):
            pass
    tm = d / mp.get("tmax_field", "Tmax")
    if field_exists(tm):
        try:
            out.peak_Tmax = float(read_field(tm).scalar(n).max())
        except (OSError, ValueError):
            pass
    fb = d / mp.get("metal_b_field", "alpha.metalB")
    if field_exists(fb):
        try:
            ab = read_field(fb).scalar(n)
            if ab.size == n:
                b_major = metal & (ab > 0.5 * alpha)
                out.metal_b_cells = int(b_major.sum())
                out.molten_b_cells = int((molten_eps & b_major).sum())
                a_m = float(alpha[molten_eps].sum())
                out.pool_b_share = float(ab[molten_eps].sum()) / a_m if a_m > 0 else None
        except (OSError, ValueError):
            pass
    return out


class MeltCache:
    """Results cached under ui/.runtime (never inside a case), keyed by the
    case path, time and the fields' modification times."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or RUNTIME_DIR / "cache" / "meltpool.json"
        self.data: dict[str, Any] = {}
        try:
            self.data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.data = {}

    @staticmethod
    def _key(case: Path, time_name: str, cfg: Config) -> str:
        mt = 0
        for f, default in (("temperature_field", ""), ("metal_field", ""), ("molten_field", ""),
                           ("metal_b_field", "alpha.metalB")):
            p = case / time_name / str(cfg.get(f"meltpool.{f}", default))
            try:
                mt += p.stat().st_mtime_ns
            except OSError:
                pass
        return f"{case.resolve()}|{time_name}|{mt}"

    def get_or_compute(self, case: Path, time_name: str, cfg: Config) -> MeltMetrics:
        k = self._key(case, time_name, cfg)
        if k in self.data:
            try:
                return MeltMetrics.from_json(self.data[k])
            except (KeyError, TypeError):
                pass
        m = compute(case, time_name, cfg)
        if not m.error:
            self.data[k] = m.to_json()
            self.save()
        return m

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data))
            os.replace(tmp, self.path)
        except OSError:
            pass
