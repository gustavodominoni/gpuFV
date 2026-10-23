"""Contour compare (Results > Contour compare): the fusion-zone cross-sections
of several runs overlaid with one experimental contour, like exportmeltg_gui's
"Compare selected", with gpuFV runs and exportmeltg analyses side by side.

exportmeltg analyses (Simufact screenshots) are read, never written, from its
runs folder (config experiment.exportmeltg_runs): <run>/run.json and
<run>/melted_zone_contour.csv (X_mm_relative, Penetration_mm), plus exp.csv.
Every entry is scored here against the same experimental contour, with the
same centring and raster as the experiment match (adapter/expmatch.py), so
the IoU values are comparable; exportmeltg's own stored IoU is shown too."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import expmatch as em

CONTOUR_FILE = "melted_zone_contour.csv"
MAX_POINTS = 400                 # contour points kept for the raster (exportmeltg writes one per boundary pixel)


@dataclass
class Analysis:
    """One exportmeltg run."""
    dir: Path
    id: str
    name: str
    notes: str
    timestamp: str
    iou: float | None             # exportmeltg's own (its exp.csv and alignment)
    depth: float | None
    width: float | None
    exp_source: str = ""

    @property
    def label(self) -> str:
        return f"{self.timestamp} {self.name}".strip() or self.id


def analyses(root: Path | None) -> list[Analysis]:
    """The exportmeltg runs with a contour, newest first ([] when the folder is missing)."""
    out: list[Analysis] = []
    if root is None:
        return out
    try:
        dirs = sorted((d for d in root.iterdir() if d.is_dir()), reverse=True)
    except OSError:
        return out
    for d in dirs:
        try:
            rec = json.loads((d / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not (d / CONTOUR_FILE).is_file():
            continue
        m = rec.get("metrics") or {}
        out.append(Analysis(d, str(rec.get("id", d.name)), str(rec.get("name") or ""), str(rec.get("notes") or ""),
                            str(rec.get("timestamp") or d.name), _f(m.get("jaccard_index")), _f(m.get("height_mm")),
                            _f(m.get("width_mm")), str((rec.get("settings") or {}).get("exp_csv_source") or "")))
    return out


def _f(v: Any) -> float | None:
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def read_contour(path: Path) -> np.ndarray:
    """(N, 2) X_mm_relative, Penetration_mm of an exportmeltg contour CSV."""
    pts = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("#") or line.startswith("Index"):
            continue
        parts = line.strip().split(",")
        if len(parts) >= 5:
            try:
                pts.append([float(parts[3]), float(parts[4])])
            except ValueError:
                continue
    a = np.asarray(pts, dtype=float).reshape(-1, 2)
    if len(a) < 3:
        raise em.MatchError(f"{path.name}: fewer than 3 contour points")
    return a


def thin(p: np.ndarray, n: int = MAX_POINTS) -> np.ndarray:
    if len(p) <= n:
        return p
    return p[np.linspace(0, len(p) - 1, n).round().astype(int)]


# -- experimental contours offered for the comparison ------------------------------------

@dataclass
class ExpContour:
    key: str                     # hash of the points
    label: str
    points: list[list[float]]


def contour_key(points: Any) -> str:
    return hashlib.sha1(json.dumps(np.asarray(points, dtype=float).round(6).tolist()).encode()).hexdigest()[:12]


def exp_contours(case_settings: em.Settings | None, last: em.Settings | None,
                 runs: list[Analysis]) -> list[ExpContour]:
    """The experiment-match contours (this case, last used) and the distinct exp.csv files of the analyses."""
    out: dict[str, ExpContour] = {}

    def add(pts: Any, label: str) -> None:
        if pts is None or len(pts) < 3:
            return
        k = contour_key(pts)
        if k not in out:
            out[k] = ExpContour(k, label, np.asarray(pts, dtype=float).round(6).tolist())
    if case_settings is not None:
        add(case_settings.points, f"Experiment match of this case: {Path(case_settings.name).name or 'pasted'}")
    if last is not None:
        add(last.points, f"Last used: {Path(last.name).name or 'pasted'}")
    for r in runs:
        p = r.dir / "exp.csv"
        if p.is_file():
            try:
                add(em.parse_contour(p.read_text(errors="replace")),
                    f"exp.csv of {r.label}" + (f" ({Path(r.exp_source).name})" if r.exp_source else ""))
            except (OSError, em.MatchError):
                pass
    return list(out.values())


# -- scoring ---------------------------------------------------------------------------

@dataclass
class Item:
    key: str
    kind: str                    # gpufv | exportmeltg
    label: str
    outline: list[list[float] | None]       # display coordinates (centred X, depth), None between segments
    iou: float
    align: str
    scores: dict[str, float]
    depth: float
    width: float
    area: float
    sim_only: float
    exp_only: float
    detail: str = ""
    stored_iou: float | None = None
    error: str = ""
    exp_outline: list[list[float]] = field(default_factory=list)
    exp_area: float = 0.0                    # of the contour it was scored against
    exp_label: str = ""

    @property
    def aspect(self) -> float | None:
        return self.width / self.depth if self.depth else None


def match_polygon(poly: np.ndarray, exp_pts: np.ndarray, align: str = "auto") -> dict[str, Any]:
    """A closed simulated contour (X, depth [mm], surface at depth 0) against the experimental one."""
    exp = em.normalise(exp_pts)
    sim = np.array(poly, dtype=float)
    sim[:, 1] -= max(sim[:, 1].min(), 0.0) if sim[:, 1].min() > 0 else 0.0
    sim[:, 1] = np.maximum(sim[:, 1], 0.0)
    size = max(float(np.ptp(exp[:, 0])), float(np.ptp(sim[:, 0])), float(exp[:, 1].max()), float(sim[:, 1].max()))
    px = size / 500
    es, ss = em.exp_shape(exp, px), em.exp_shape(sim, px)
    modes = list(em.ALIGNS)[1:] if align == "auto" else [align]
    half = max(max(abs(s.x_range[0] - s.axes[m]), abs(s.x_range[1] - s.axes[m])) for s in (es, ss) for m in modes)
    depth = max(es.depth, ss.depth)
    n_x = int(math.ceil(2 * half / px)) + 2
    Xc = (np.arange(n_x) - (n_x - 1) / 2) * px
    D = (np.arange(int(math.ceil(depth / px)) + 1) + 0.5) * px
    sc: dict[str, float] = {}
    cnt: dict[str, tuple[int, int]] = {}
    for m in modes:
        E = em.poly_mask(Xc + es.axes[m], D, exp)
        S = em.poly_mask(Xc + ss.axes[m], D, sim)
        inter, union = int(np.count_nonzero(E & S)), int(np.count_nonzero(E | S))
        sc[m] = inter / union if union else 0.0
        cnt[m] = (int(np.count_nonzero(S & ~E)), int(np.count_nonzero(E & ~S)))
    best = max(modes, key=lambda m: sc[m])
    out = (sim - [ss.axes[best], 0.0]).round(5).tolist()
    ex = (exp - [es.axes[best], 0.0]).round(5).tolist()
    return {"iou": sc[best], "align": best, "scores": {m: round(v, 4) for m, v in sc.items()},
            "depth": ss.depth, "width": ss.width, "area": em.poly_area(sim), "sim_only": cnt[best][0] * px * px,
            "exp_only": cnt[best][1] * px * px, "outline": out + out[:1], "exp_outline": ex + ex[:1],
            "exp_area": em.poly_area(exp)}


OWN = "own"                      # the experimental-contour choice "each run against its own"


def own_contour(key: str, mp: dict) -> tuple[np.ndarray | None, str]:
    """A run's own experimental contour: an analysis's exp.csv, a gpuFV case's Experiment match contour."""
    if key.startswith("emg:"):
        p = Path(key[4:]) / "exp.csv"
        try:
            return em.parse_contour(p.read_text(errors="replace")), "its exp.csv"
        except (OSError, em.MatchError):
            return None, "no exp.csv"
    s = em.load_settings(Path(key[6:]))
    if s is None or len(s.points) < 3:
        return None, "no Experiment match contour"
    return np.asarray(s.points, dtype=float), Path(s.name).name or "pasted"


def score_analysis(a: Analysis, exp_pts: np.ndarray | None, align: str) -> Item:
    key = f"emg:{a.dir}"
    label = "common"
    if exp_pts is None:
        exp_pts, label = own_contour(key, {})
    try:
        if exp_pts is None:
            raise em.MatchError(f"no experimental contour ({label})")
        r = match_polygon(thin(read_contour(a.dir / CONTOUR_FILE)), exp_pts, align)
    except (OSError, em.MatchError, ValueError) as e:
        return Item(key, "exportmeltg", a.label, [], 0.0, "", {}, 0.0, 0.0, 0.0, 0.0, 0.0, error=str(e))
    return Item(key, "exportmeltg", a.label, r["outline"], r["iou"], r["align"], r["scores"], r["depth"],
                r["width"], r["area"], r["sim_only"], r["exp_only"], a.notes, a.iou, exp_outline=r["exp_outline"],
                exp_area=r["exp_area"], exp_label=label)


def score_case(case: Path, exp_pts: np.ndarray | None, align: str, z_mode: str, source: str, mp: dict) -> Item:
    key = f"gpufv:{case}"
    label = "common"
    if exp_pts is None:
        exp_pts, label = own_contour(key, mp)
    try:
        if exp_pts is None:
            raise em.MatchError(f"no experimental contour ({label}: load one in Results > Experiment match)")
        s = em.Settings(name="compare", points=np.asarray(exp_pts, dtype=float).round(6).tolist(), align=align,
                        source=source, z_mode=z_mode)
        r = em.compute(case, s, mp)
    except (OSError, em.MatchError, ValueError) as e:
        return Item(key, "gpufv", case.name, [], 0.0, "", {}, 0.0, 0.0, 0.0, 0.0, 0.0, error=str(e))
    return Item(key, "gpufv", case.name, r.sim_outline, r.iou, r.align, r.scores, r.sim_depth, r.sim_width,
                r.sim_area, r.sim_only, r.exp_only, f"t = {r.time_name} s, z = {r.z_mm:.2f} mm"
                + ("" if r.settled else " (not solidified)"), em.cached_iou(case, mp), exp_outline=r.exp_outline,
                exp_area=r.exp_area, exp_label=label)


COLUMNS = [("depth", "Depth [mm]", 3), ("width", "Width [mm]", 3), ("area", "Area [mm²]", 3),
           ("aspect", "Aspect W/D", 3), ("iou", "IoU", 4), ("area_pct", "Area vs exp [%]", 1),
           ("sim_only", "Sim only [mm²]", 3), ("exp_only", "Exp only [mm²]", 3)]


def values(it: Item, exp_area: float = 0.0) -> dict[str, float | None]:
    exp_area = it.exp_area or exp_area
    return {"depth": it.depth, "width": it.width, "area": it.area, "aspect": it.aspect, "iou": it.iou,
            "area_pct": (it.area - exp_area) / exp_area * 100 if exp_area else None,
            "sim_only": it.sim_only, "exp_only": it.exp_only}


def table_tsv(items: list[Item], exp_area: float, ref: str | None) -> str:
    """Tab-separated (pastes into Excel): one row per run, the Δ to the reference in its own columns."""
    base = next((values(i, exp_area) for i in items if i.key == ref and not i.error), None)
    head = ["Run", "Source", "Detail"] + [h for _, h, _ in COLUMNS] + [f"Δ {h}" for _, h, _ in COLUMNS] + \
        ["Centring", "Stored IoU", "Experimental contour"]
    lines = ["\t".join(head)]
    for it in items:
        if it.error:
            lines.append("\t".join([it.label, it.kind, it.error]))
            continue
        v = values(it, exp_area)
        cells = [it.label, it.kind, it.detail] + ["" if v[k] is None else f"{v[k]:.{d}f}" for k, _, d in COLUMNS]
        cells += ["" if base is None or v[k] is None or base[k] is None else f"{v[k] - base[k]:+.{d}f}"
                  for k, _, d in COLUMNS]
        cells += [it.align, "" if it.stored_iou is None else f"{it.stored_iou:.4f}", it.exp_label]
        lines.append("\t".join(cells))
    return "\n".join(lines)
