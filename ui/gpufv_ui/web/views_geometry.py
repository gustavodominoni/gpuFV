"""Setup › Geometry & mesh: the single-block domain, its cells and grading,
the metal plate (setFields box), a live schematic, estimates (cells, time
step, run time, GPU memory) and beam/plate checks.

Nothing here writes into the selected case. "Generate new case" copies it
to a NEW directory, writes the edited blockMeshDict/setFieldsDict there
(line-level edits: only the changed numbers) and runs OpenFOAM's CPU tools
blockMesh, setFields and checkMesh (adapter.meshgen). A new mesh starts
from t = 0.
"""

from __future__ import annotations

import difflib
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from nicegui import run, ui

from ..adapter import cooling as co
from ..adapter import geometry as geo
from ..adapter import meshgen, metalb
from ..adapter import power_curve as pc
from ..adapter import speed_options as so
from ..adapter.foamdict import NEW_FILE, FoamDict
from ..adapter.launcher import LaunchError
from ..adapter.logparse import sample_steps
from ..config import expand
from . import actions
from .common import (DASH, banner, button, code_block, dialog_frame, diff_html, esc, fbytes, fdur, fsci, group, kv,
                     text_input)
from .context import Ctx
from .schematic import domain_svg
from .shell import register

AXES = "xyz"
AXIS_HELP = ["across the weld (the beam axis is at HS_bg)",
             "depth: the beam enters from the y-min side",
             "travel direction of the beam (z = HS_velocity*t + HS_lg)"]
CHECK_ICON = {"ok": ("check_circle", "st-good"), "info": ("info", "st-run"), "warn": ("warning", "st-warn"),
              "crit": ("error", "st-crit")}
TOL = 1e-9


@dataclass
class Source:
    """Read once per case (and again when the files or the log change)."""
    bm: geo.BlockMesh | None
    sf: geo.SetFields | None
    steps: list[tuple[float, float | None, float | None]]     # (dt, Co max, interface Co max) samples
    s_per_step: float | None                                  # median measured wall time per step
    sig: tuple


@dataclass
class Draft:
    lo: list[float]                       # mm
    hi: list[float]
    n: list[int]
    g: list[geo.Grading]
    boxes: dict[int, tuple[list[float], list[float]]]        # metres, as written in setFieldsDict
    sig: tuple
    keep_size: bool = True
    plate_to_wall: bool = False
    bands: dict[int, geo.Band] = field(default_factory=dict)   # axes with a fine band (n, g derived)
    errors: dict[str, str] = field(default_factory=dict)
    added: list[geo.NewRegion] = field(default_factory=list)   # regions added here (metres), appended last
    removed: set[int] = field(default_factory=set)             # region indices deleted from the file
    sides: dict[str, str] = field(default_factory=dict)        # block side -> another patch (e.g. an open bottom)


def _stat_sig(*paths: Path) -> tuple:
    out = []
    for p in paths:
        try:
            st = p.stat()
            out.append((st.st_mtime_ns, st.st_size))
        except OSError:
            out.append(None)
    return tuple(out)


def _source(ctx: Ctx) -> Source:
    case = ctx.case
    log = case / str(ctx.cfg.get("files.log", "log.gpuFVRun"))
    sig = _stat_sig(case / "system" / "blockMeshDict", case / "system" / "setFieldsDict", log)
    cache = ctx.prefs.setdefault("geo_src", {})
    got = cache.get(str(case))
    if got is not None and got.sig == sig:
        return got
    steps: list[tuple[float, float | None, float | None]] = []
    sps = None
    if log.is_file():
        recs = sample_steps(log, 48, ctx.state.patterns)
        steps = [(s.delta_t, s.co_max, s.ico_max) for s in recs if s.delta_t]
        walls = [s.wall_step for s in recs if s.wall_step and s.wall_step > 0]
        sps = float(np.median(walls)) if len(walls) >= 5 else None
    src = Source(geo.read_blockmesh(case), geo.read_setfields(case), steps, sps, sig)
    cache[str(case)] = src
    return src


def _draft(ctx: Ctx, src: Source) -> Draft:
    drafts = ctx.prefs.setdefault("geo_drafts", {})
    d = drafts.get(str(ctx.case))
    if d is None or d.sig != src.sig:
        bm, sf = src.bm, src.sf
        boxes = {b.index: (list(b.lo_m), list(b.hi_m)) for b in sf.boxes} if sf else {}
        d = Draft(list(bm.lo_mm), list(bm.hi_mm), list(bm.n), list(bm.grades), boxes, src.sig)
        span = bm.hi_m[1] - bm.lo_m[1]
        d.plate_to_wall = bool(sf and sf.boxes) and all(abs(b.hi_m[1] - bm.hi_m[1]) <= TOL * span for b in sf.boxes)
        for a in range(3):          # a band grading in the file is shown as a band (and kept as written)
            band = geo.band_from(d.lo[a], d.hi[a], d.n[a], d.g[a])
            if band is not None:
                d.bands[a] = band
        drafts[str(ctx.case)] = d
    return d


def _pending_float(ctx: Ctx, docs: dict[str, FoamDict | None], rel: str, path: str) -> float | None:
    if (rel, path) in ctx.pending:
        p = ctx.pending[(rel, path)]
        try:
            return float(p.split()[0]) if p is not None else None     # None: entry removed
        except (ValueError, IndexError):
            return None
    if rel not in docs:
        try:
            docs[rel] = FoamDict.from_file(ctx.case / rel)
        except OSError:
            docs[rel] = None
    d = docs[rel]
    return d.get_float(path) if d else None


def _side_names(bm: geo.BlockMesh, moved: dict[str, str] | None = None) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in bm.patches:
        for s in p.sides:
            out[s] = f"{out[s]} / {p.name}" if s in out else p.name
    out.update(moved or {})
    return out


def _metres(d: Draft) -> tuple[list[float], list[float]]:
    return [v * geo.MM for v in d.lo], [v * geo.MM for v in d.hi]


def _changed(d: Draft, src: Source) -> bool:
    bm, sf = src.bm, src.sf

    def diff(a: list[float], b: list[float]) -> bool:
        return any(abs(x - y) > TOL * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))
    if diff(d.lo, bm.lo_mm) or diff(d.hi, bm.hi_mm) or d.n != bm.n \
            or not all(geo.grading_close(x, y) for x, y in zip(d.g, bm.grades)):
        return True
    if d.added or d.removed or d.sides:
        return True
    for b in sf.boxes if sf else []:
        lo, hi = d.boxes.get(b.index, (b.lo_m, b.hi_m))
        if diff(lo, b.lo_m) or diff(hi, b.hi_m):
            return True
    return False


# ---------------------------------------------------------------------- the view
@register("geometry", "Setup", "Geometry & mesh", "view_in_ar")
def geometry(ctx: Ctx) -> None:
    with ui.element("div").classes("gf-ws"):
        if ctx.case is None:
            banner("No case selected: pick one in the title bar or in Workspace › Runs & cases.")
            return
        src = _source(ctx)
        bm, sf = src.bm, src.sf
        if bm is None:
            banner("This case has no system/blockMeshDict: its mesh was not made with blockMesh, so there is no "
                   "geometry to edit here.", "info", "warn")
            return
        if not bm.valid:
            banner(f"system/blockMeshDict not understood ({bm.reason}): shown in ParaView only.", "info", "warn")
            return
        d = _draft(ctx, src)
        Page(ctx, src, d).build()


class Page:
    def __init__(self, ctx: Ctx, src: Source, d: Draft) -> None:
        self.ctx, self.src, self.d = ctx, src, d
        self.bm, self.sf = src.bm, src.sf
        self.editable = self.bm.editable
        self.busy = False
        self.inputs: dict[str, ui.input] = {}
        self.size_labels: list[ui.label] = []
        self.len_labels: list[ui.label] = []
        self.band_labels: list[ui.label] = []
        self.band_boxes: list[ui.checkbox] = []
        self.cfg = ctx.cfg

    # -------------------------------------------------------------- layout
    def build(self) -> None:
        bm = self.bm
        if not self.editable:
            banner(f"Geometry is read-only here: {bm.reason}.", "lock", "warn")
        banner("Changes here never modify this case. Generate new case copies it into a new folder with the new "
               "mesh (blockMesh, setFields and checkMesh run on the CPU) and starts it from t = 0, with the pending "
               "Setup changes applied.", "info")
        with ui.row().classes("items-center").style("gap:6px"):
            self.gen_btn = button("Generate new case...", self.generate, icon="add_box", primary=True,
                                  tip="Copy this case with the new mesh into a new folder (CPU tools only)")
            button("Show dictionary changes", self.show_diff, icon="difference",
                   tip="blockMeshDict and setFieldsDict as they would be written")
            button("Reset", self.reset, icon="undo", tip="Back to this case's geometry")
            self.state_lbl = ui.label("").classes("gf-muted")
        self.err_box = ui.element("div")
        with ui.row().classes("w-full no-wrap items-start").style("gap:10px"):
            with ui.element("div").style("flex:1 1 0;min-width:0;display:flex;flex-direction:column;gap:10px"):
                self._domain_group()
                self._plate_group()
                self._patch_group()
            with ui.element("div").style("flex:1 1 0;min-width:0;display:flex;flex-direction:column;gap:10px"):
                with group("Schematic", "schema"):
                    self.schem = ui.element("div").style("display:flex;flex-direction:column;gap:4px")
                with group("Estimates", "speed"):
                    self.est_box = ui.element("div")
                with group("Beam, plate and mesh checks", "fact_check"):
                    self.chk_box = ui.element("div")
        self.refresh()

    def _num_input(self, key: str, value: str, handler, *, enabled: bool = True) -> ui.input:
        # without auto-validation: NiceGUI would clear the error that _mark sets right after the handler
        inp = text_input(value).without_auto_validation()
        inp.on_value_change(handler)
        if not enabled:
            inp.disable()
        self.inputs[key] = inp
        return inp

    def _domain_group(self) -> None:
        d, bm = self.d, self.bm
        title = f"Domain (system/blockMeshDict, one hex block{', ' + bm.scale_key + ' ' + geo.fmt_num(bm.scale) if bm.scale_key else ''})"
        with group(title, "crop_free"):
            with ui.element("div").classes("gf-grid").style(
                    "grid-template-columns:64px repeat(4,minmax(62px,1fr)) minmax(92px,auto) minmax(56px,auto)"):
                for h in ("Axis", "Min [mm]", "Max [mm]", "Cells", "Grading", "Cell size", "Length"):
                    ui.label(h).classes("h")
                for a in range(3):
                    with ui.element("div").classes("ax"):
                        ui.label(AXES[a])
                        ui.icon("help_outline").tooltip(f"{AXES[a]}: {AXIS_HELP[a]}")
                    self._num_input(f"lo{a}", geo.fmt_num(d.lo[a]), lambda e, a=a: self.on_axis(e, "lo", a),
                                    enabled=self.editable)
                    self._num_input(f"hi{a}", geo.fmt_num(d.hi[a]), lambda e, a=a: self.on_axis(e, "hi", a),
                                    enabled=self.editable)
                    banded = a in d.bands
                    self._num_input(f"n{a}", str(d.n[a]), lambda e, a=a: self.on_axis(e, "n", a),
                                    enabled=self.editable and not banded)
                    self._num_input(f"g{a}", geo.grading_text(d.g[a]), lambda e, a=a: self.on_axis(e, "g", a),
                                    enabled=self.editable and not banded).tooltip(
                        "simpleGrading: last cell size / first cell size, or blockMesh sections "
                        "((length cells ratio) ...) — set by 'Fine band' below when it is on")
                    self.size_labels.append(ui.label("").classes("d"))
                    self.len_labels.append(ui.label("").classes("d"))
            self._band_table()
            with ui.row().classes("items-center q-mt-sm").style("gap:6px"):
                cb = ui.checkbox("Keep the cell size when changing extents", value=d.keep_size).props("dense")
                cb.on_value_change(lambda e: setattr(d, "keep_size", bool(e.value)))
                if not self.editable:
                    cb.disable()
            with ui.row().classes("items-center q-mt-xs").style("gap:6px"):
                b1 = button("Refine ×2", lambda: self.scale_cells(2.0), icon="grid_on", tip="Twice the cells per axis")
                b2 = button("Coarsen ×½", lambda: self.scale_cells(0.5), icon="grid_off", tip="Half the cells per axis")
                ui.label("Uniform cell size").classes("gf-muted q-ml-sm")
                size_in = text_input(self._fmt(min(self._sizes()[0]) * 1e3), width="80px")
                ui.label("µm").classes("gf-muted")
                b3 = button("Apply", lambda: self.uniform_size(size_in.value), icon="straighten",
                            tip="Cells per axis = length / size (rounded); grading set to 1")
                if not self.editable:
                    for b in (b1, b2, b3):
                        b.disable()
                    size_in.disable()

    def _band_table(self) -> None:
        """Fine band per axis: uniform cells of a chosen size in a band (e.g.
        around the beam track), growing geometrically towards both walls."""
        d = self.d
        ui.label("Fine band: uniform cells in a band, growing towards both walls (blockMesh multi-section "
                 "grading; sets the axis's cells and grading). An optional core in its middle (e.g. a joint gap) "
                 "gets finer cells still; the band's cells shrink towards it.").classes("gf-muted q-mt-sm")\
            .style("font-size:11px")
        # the result of each axis goes on its own line under the inputs: a column for it does not fit the half page
        with ui.element("div").classes("gf-grid").style(
                "grid-template-columns:64px 34px repeat(6,minmax(54px,1fr))"):
            for h in ("Axis", "On", "Centre [mm]", "Width [mm]", "Cell [µm]", "Max growth", "Core [mm]",
                      "Core cell [µm]"):
                ui.label(h).classes("h").style("white-space:normal;line-height:1.15")   # narrow: may take two lines
            for a in range(3):
                band = d.bands.get(a) or self._band_default(a)
                with ui.element("div").classes("ax"):
                    ui.label(AXES[a])
                    ui.icon("help_outline").tooltip(
                        {0: "x: a band around the beam track (centre HS_bg); keep the melt pool inside it",
                         1: "y: a band around the plate surface (fine at the surface, coarser in the gas and deep "
                            "in the plate)",
                         2: "z: a band along the beam path"}[a])
                cb = ui.checkbox("", value=a in d.bands).props("dense")
                cb.on_value_change(lambda e, a=a: self.on_band_toggle(a, bool(e.value)))
                if not self.editable:
                    cb.disable()
                self.band_boxes.append(cb)
                on = self.editable and a in d.bands
                for kind, val, tip in (("c", band.centre, "centre of the band"),
                                       ("w", band.width, "band width (clipped to the domain)"),
                                       ("h", band.cell_um, "cell size in the band (rounded to whole cells)"),
                                       ("r", band.growth, "largest size ratio of neighbouring cells outside the "
                                                          "band (1.05 .. 1.15 is typical; above 1.2 costs accuracy)"),
                                       ("k", band.core_width, "width of a finer core in the middle of the band, e.g. "
                                                              "a joint gap (0: none)"),
                                       ("u", band.core_um, "cell size in the core (smaller than the band cell)")):
                    self._num_input(f"band{kind}{a}", self._fmt(val), lambda e, a=a, k=kind: self.on_band(e, a, k),
                                    enabled=on).tooltip(tip)
                self.band_labels.append(ui.label("").classes("u").style(
                    "grid-column:3 / -1;white-space:normal;overflow-wrap:anywhere;line-height:1.25;font-size:11px;"
                    "margin-bottom:3px"))

    def _band_default(self, a: int) -> geo.Band:
        """A starting band: x around the beam, y around the plate surface, z
        the middle; cell size = this axis's smallest cell; growth 1.1."""
        d = self.d
        lo, hi = d.lo[a], d.hi[a]
        length = hi - lo
        centre, width = (lo + hi) / 2, 0.3 * length
        try:
            if a == 0:
                beam = self._beam({})
                if beam.a and not beam.missing:
                    xa, xb = (v / geo.MM for v in beam.x_range())
                    if lo < (xa + xb) / 2 < hi:
                        centre = (xa + xb) / 2
                    width = max(width, (xb - xa) + 8 * beam.a / geo.MM)
            elif a == 1 and self._plate_boxes():
                top = min(lo_m[1] for lo_m, _ in self._plate_boxes()) / geo.MM
                if lo < top < hi:
                    centre = top
            elif a == 2:
                width = 0.6 * length
        except (ValueError, OSError):
            pass
        width = min(width, length)
        smin = self._sizes()[0][a]
        cell = smin * 1e3 if math.isfinite(smin) and smin > 0 else length / max(1, d.n[a]) * 1e3
        return geo.Band(round(centre, 6), round(width, 6), float(f"{cell:.4g}"), 1.1)

    def _apply_band(self, a: int) -> None:
        """Recompute this axis's cells and grading from its band."""
        d = self.d
        band = d.bands.get(a)
        if band is None:
            return
        try:
            bg = geo.band_grading(d.lo[a], d.hi[a], band)
        except geo.GeometryError as e:
            self._mark(f"bandw{a}", str(e).removeprefix("band: "))
            return
        self._mark(f"bandw{a}", None)
        d.n[a], d.g[a] = bg.n, bg.grading
        self._set_input(f"n{a}", str(bg.n))
        self._set_input(f"g{a}", geo.grading_text(bg.grading))
        d.errors.pop(f"n{a}", None)
        d.errors.pop(f"g{a}", None)

    def _band_text(self, a: int) -> str:
        """What the axis's grading gives: cells per section, band and wall cell sizes."""
        d = self.d
        if f"bandw{a}" in d.errors:
            return d.errors[f"bandw{a}"]
        try:
            e = geo.axis_edges(d.lo[a], d.hi[a], d.n[a], d.g[a])
        except (ValueError, ZeroDivisionError, OverflowError):
            return ""
        sizes = np.diff(e) * 1e3
        counts = geo.section_cells(d.n[a], d.g[a]) if geo.is_sections(d.g[a]) else [d.n[a]]
        r = geo.max_neighbour_ratio(e)
        return (f"{' + '.join(str(c) for c in counts)} = {d.n[a]} cells; band {self._fmt(sizes.min())} µm, "
                f"walls {self._fmt(sizes[0])} / {self._fmt(sizes[-1])} µm; neighbours ×{r:.3g}")

    def on_band_toggle(self, a: int, on: bool) -> None:
        if self.busy:
            return
        d, bm = self.d, self.bm
        if on:
            band = self._band_default(a)
            vals = {}
            for kind in "cwhrku":
                try:
                    vals[kind] = float((self.inputs[f"band{kind}{a}"].value or "").strip())
                except (KeyError, ValueError):
                    pass
            d.bands[a] = geo.Band(vals.get("c", band.centre), vals.get("w", band.width), vals.get("h", band.cell_um),
                                  vals.get("r", band.growth), vals.get("k", 0.0), vals.get("u", 0.0))
            self._apply_band(a)
        else:
            d.bands.pop(a, None)
            # back to this case's cells and grading on that axis
            d.n[a], d.g[a] = bm.n[a], bm.grades[a]
            self._set_input(f"n{a}", str(d.n[a]))
            self._set_input(f"g{a}", geo.grading_text(d.g[a]))
            self.band_labels[a].text = ""
            for kind in "cwhrku":
                self._mark(f"band{kind}{a}", None)
        for key in (f"n{a}", f"g{a}"):
            inp = self.inputs.get(key)
            if inp is not None:
                inp.disable() if on else inp.enable()
        for kind in "cwhrku":
            inp = self.inputs.get(f"band{kind}{a}")
            if inp is not None:
                inp.enable() if on else inp.disable()
        self.refresh()

    def on_band(self, e, a: int, kind: str) -> None:
        if self.busy or a not in self.d.bands:
            return
        key = f"band{kind}{a}"
        try:
            v = float((e.value or "").strip())
            if not math.isfinite(v):
                raise ValueError
        except ValueError:
            self._mark(key, "not a number")
            return self.refresh()
        if kind in "wh" and v <= 0:
            self._mark(key, "must be > 0")
            return self.refresh()
        if kind in "ku" and v < 0:
            self._mark(key, "must be >= 0 (0: no core)")
            return self.refresh()
        if kind == "r" and v < 1:
            self._mark(key, "must be >= 1")
            return self.refresh()
        self._mark(key, None)
        b = self.d.bands[a]
        setattr(b, {"c": "centre", "w": "width", "h": "cell_um", "r": "growth", "k": "core_width",
                    "u": "core_um"}[kind], v)
        self._apply_band(a)
        self.refresh()

    def _plate_group(self) -> None:
        with group("Metal plate (system/setFieldsDict)", "layers"):
            self.plate_box = ui.element("div")
            self._plate_rows()

    def _plate_rows(self) -> None:
        """(Re)build the region rows: after an add/remove the rows and their
        input keys (rg<id><lo|hi><axis>) are made again."""
        for k in [k for k in self.inputs if k.startswith("rg")]:
            self.inputs.pop(k)
        for k in [k for k in self.d.errors if k.startswith("rg")]:
            self.d.errors.pop(k)
        self.plate_box.clear()
        with self.plate_box:
            self._plate_body()

    @staticmethod
    def _chip(metal: str) -> None:
        fill = {"A": "var(--gf-metal)", "B": "var(--gf-metalB)"}.get(metal, "transparent")
        ui.label(geo.METAL_NAMES.get(metal, metal)).classes("gf-chip").style(
            f"background:{fill};border:1px solid var(--gf-text2);border-radius:8px;padding:0 8px;"
            f"font-size:11px;color:var(--gf-text);width:fit-content")

    def _region_box(self, rid: str, lo: list[float], hi: list[float], ub: list[bool] | None = None) -> None:
        d = self.d
        with ui.element("div").classes("gf-grid").style(
                "grid-template-columns:64px repeat(2,minmax(70px,1fr)) minmax(120px,2fr)"):
            for h in ("Axis", "Min [mm]", "Max [mm]", ""):
                ui.label(h).classes("h")
            for a in range(3):
                ui.label(AXES[a]).classes("ax")
                if ub and ub[a]:
                    ui.label("whole domain").classes("d")
                    ui.label(DASH).classes("d")
                    ui.label(f"unbounded: {geo.fmt_num(lo[a])} .. {geo.fmt_num(hi[a])} m in the file, "
                             f"kept as written").classes("u")
                    continue
                self._num_input(f"rg{rid}lo{a}", geo.fmt_num(lo[a] / geo.MM),
                                lambda e, r=rid, a=a: self.on_box(e, r, "lo", a), enabled=self.editable)
                self._num_input(f"rg{rid}hi{a}", geo.fmt_num(hi[a] / geo.MM),
                                lambda e, r=rid, a=a: self.on_box(e, r, "hi", a),
                                enabled=self.editable and not (a == 1 and d.plate_to_wall))
                ui.label({0: "", 1: "top = plate surface (beam side); bottom", 2: ""}[a]).classes("u")

    def _plate_body(self) -> None:
        d, sf, bm = self.d, self.sf, self.bm
        if sf is None:
            ui.label("No system/setFieldsDict: the case gets no metal region from the UI (the start fields are "
                     "used as they are).").classes("gf-note")
            return
        if sf.reason:
            ui.label(f"setFieldsDict: {sf.reason}").classes("gf-note")
        if sf.defaults:
            ui.label(f"Default: {sf.defaults}").classes("gf-note gf-mono")
        if not sf.boxes and not d.added:
            ui.label("No boxToCell region: nothing to edit here.").classes("gf-note")
        else:
            ui.label("setFields applies the regions in this order: a later region overrides an earlier one where "
                     "they overlap.").classes("gf-note")
        order = 0
        for b in sf.boxes:
            if b.index in d.removed:
                with ui.row().classes("items-center q-mt-xs").style("gap:8px"):
                    ui.label(f"Region {b.index + 1} (removed)").classes("gf-muted").style(
                        "text-decoration:line-through")
                    button("Restore", lambda i=b.index: self.restore_region(i), icon="undo", tip="Keep this region")
                continue
            order += 1
            ub = geo.unbounded_axes(b.lo_m, b.hi_m, bm.lo_m, bm.hi_m)
            with ui.row().classes("items-center q-mt-xs").style("gap:8px"):
                ui.label(f"{order}.").style("font-weight:600")
                self._chip(b.metal)
                ui.label(b.values).classes("gf-note gf-mono")
                if self.editable:
                    button("Remove", lambda i=b.index: self.remove_region(i), icon="delete",
                           tip="Delete this boxToCell region from the new setFieldsDict")
            lo, hi = d.boxes[b.index]
            self._region_box(str(b.index), lo, hi, ub)
        for j, r in enumerate(d.added):
            order += 1
            with ui.row().classes("items-center q-mt-xs").style("gap:8px"):
                ui.label(f"{order}.").style("font-weight:600")
                self._chip(r.metal)
                ui.label("added here (appended to the regions list)").classes("gf-note")
                button("Remove", lambda j=j: self.drop_added(j), icon="delete", tip="Do not add this region")
            self._region_box(f"n{j}", r.lo, r.hi)
        if self.editable and (sf.boxes or d.added):
            cb = ui.checkbox("Keep the plate on the y-max wall (its bottom follows the domain)",
                             value=d.plate_to_wall).props("dense").classes("q-mt-xs")
            cb.on_value_change(self.on_plate_to_wall)
        if self.editable and sf.regions_close >= 0:
            with ui.row().classes("q-mt-xs"):
                with button("Add plate region", icon="add_circle_outline",
                            tip="Append a boxToCell region: metal A (alpha.phase1) or metal B (alpha.phase1 and "
                                "alpha.metalB)"):
                    with ui.menu():
                        ui.menu_item("Metal A", lambda: self.add_region("A"))
                        ui.menu_item("Metal B", lambda: self.add_region("B"))
                button("Butt joint...", self.butt_joint, icon="vertical_split",
                       tip="Two plates side by side with a gap along the beam path, gas above and below: sets the "
                           "domain, the x and y bands (a finer core in the gap) and the plate regions in one go")
        for o in sf.others:
            ui.label(o).classes("gf-note")

    # -- region editing
    def _first_box(self) -> tuple[list[float], list[float]] | None:
        boxes = self._plate_boxes()
        return boxes[0] if boxes else None

    def _default_box(self, metal: str) -> tuple[list[float], list[float]]:
        """A new region's box: the first plate's box (the lower half of the domain without one); metal B
        starts at the beam axis HS_bg and runs to the x-max wall."""
        d = self.d
        lo_d, hi_d = _metres(d)
        first = self._first_box()
        if first is not None:
            lo, hi = list(first[0]), list(first[1])
        else:
            lo, hi = list(lo_d), list(hi_d)
            lo[1] = (lo_d[1] + hi_d[1]) / 2
        if d.plate_to_wall:
            hi[1] = hi_d[1]
        if metal == "B":
            try:
                bg = self._beam({}).bg
            except (ValueError, OSError):
                bg = 0.0
            if not lo_d[0] < bg < hi_d[0]:
                bg = (lo_d[0] + hi_d[0]) / 2
            lo[0], hi[0] = bg, hi_d[0]
        return lo, hi

    def add_region(self, metal: str) -> None:
        lo, hi = self._default_box(metal)
        self.d.added.append(geo.NewRegion(metal, lo, hi))
        self._plate_rows()
        self.refresh()

    def drop_added(self, j: int) -> None:
        if 0 <= j < len(self.d.added):
            self.d.added.pop(j)
        self._plate_rows()
        self.refresh()

    def remove_region(self, i: int) -> None:
        self.d.removed.add(i)
        self._plate_rows()
        self.refresh()

    def restore_region(self, i: int) -> None:
        self.d.removed.discard(i)
        self._plate_rows()
        self.refresh()

    def _regions(self) -> list[tuple[str, list[float], list[float], dict[str, float]]]:
        """(metal, lo, hi, values) of the regions as setFields applies them: the kept ones, then the added."""
        d, sf = self.d, self.sf
        out = []
        for b in sf.boxes if sf else []:
            if b.index not in d.removed:
                lo, hi = d.boxes[b.index]
                out.append((b.metal, lo, hi, b.values_d))
        two = self._has_props() or bool(sf and sf.has_metal_b) or any(r.metal == "B" for r in d.added)
        for r in d.added:
            out.append((r.metal, r.lo, r.hi, {f: float(v) for f, v in geo.metal_values(r.metal, two)}))
        return out

    def _plate_boxes(self) -> list[tuple[list[float], list[float]]]:
        """The boxes of the metal regions (A, B); all the regions when none fills metal."""
        regs = self._regions()
        metal = [(lo, hi) for k, lo, hi, _ in regs if k in ("A", "B")]
        return metal or [(lo, hi) for _, lo, hi, _ in regs]

    def _has_props(self) -> bool:
        return (self.ctx.case / metalb.PROPS).exists() or self.ctx.pending.get((metalb.PROPS, NEW_FILE)) is not None

    def _patch_group(self) -> None:
        bm = self.bm
        if not bm.patches:
            return
        with group("Patches (blockMeshDict boundary; edit their conditions in Setup › Boundary conditions)",
                   "border_outer"):
            rows = "".join(f"<tr><td class='gf-mono'>{esc(p.name)}</td><td>{esc(p.type)}</td>"
                           f"<td>{esc(', '.join(p.sides) or DASH)}</td></tr>" for p in bm.patches)
            ui.html(f"<table class='gf-plain'><tr><th>Patch</th><th>Type</th><th>Side(s)</th></tr>{rows}</table>",
                    sanitize=False)
            # each side of the block in one patch: a side can join another patch, e.g. the bottom (y max) the
            # atmosphere of the top for an open bottom; the side then gets that patch's boundary conditions
            single = {}
            for p in bm.patches:
                for s, *_ in p.faces:
                    if s:
                        single.setdefault(s, set()).add(p.name)
            sides = [s for s in (f"{a} {m}" for a in AXES for m in ("min", "max")) if len(single.get(s, ())) == 1]
            if not sides or not self.editable:
                return
            names = [p.name for p in bm.patches]
            ui.label("Side → patch: a side moved to another patch gets that patch's boundary conditions; a "
                     "patch left without a side is removed (its entries in the field files are then ignored).")\
                .classes("gf-muted q-mt-sm").style("font-size:11px")
            self.side_sel: dict[str, ui.select] = {}
            with ui.element("div").classes("gf-grid").style("grid-template-columns:64px minmax(140px,1fr) 1fr"):
                for h in ("Side", "Patch", ""):
                    ui.label(h).classes("h")
                for s in sides:
                    own = next(iter(single[s]))
                    ui.label(s).classes("ax")
                    sel = ui.select(names, value=self.d.sides.get(s, own))\
                        .props("dense outlined options-dense").classes("gf-input")
                    sel.on_value_change(lambda e, s=s, own=own: self.on_side(s, own, e.value))
                    self.side_sel[s] = sel
                    ui.label({"y min": "top: the beam side", "y max": "bottom"}.get(s, "")).classes("u")

    JOINT_FIELDS = (("thickness", "Plate thickness", "mm", ""),
                    ("gap", "Gap", "mm", "0: the plates touch"),
                    ("gas_above", "Gas above", "mm", "the beam side (y min)"),
                    ("gas_below", "Gas below", "mm", "0: the plates sit on the bottom wall"),
                    ("half_width", "Domain half width", "mm", "each side of the gap centre (x)"),
                    ("centre", "Gap centre x", "mm", "the beam axis, HS_bg"),
                    ("gap_um", "Cell in the gap", "µm", "x, a finer core of the pool band"),
                    ("pool_width", "Pool band width", "mm", "x, around the gap: keep the melt pool inside"),
                    ("pool_um", "Cell in the pool band", "µm", "x"),
                    ("plate_um", "Cell through the plates", "µm", "y"),
                    ("growth", "Max growth", "", "neighbour cell ratio into the gap and towards the walls"))

    async def butt_joint(self) -> None:
        d, bm = self.d, self.bm
        j = geo.ButtJoint(half_width=round((d.hi[0] - d.lo[0]) / 2, 6))
        try:
            bg = self._beam({}).bg / geo.MM
            j.centre = round(bg, 6) if d.lo[0] < bg < d.hi[0] else round((d.lo[0] + d.hi[0]) / 2, 6)
        except (ValueError, OSError):
            j.centre = round((d.lo[0] + d.hi[0]) / 2, 6)
        if j.centre - j.half_width < d.lo[0] - TOL or j.centre + j.half_width > d.hi[0] + TOL:
            j.half_width = round(min(j.centre - d.lo[0], d.hi[0] - j.centre), 6)
        top = next((p.name for p in bm.patches if "y min" in p.sides), None)
        inputs: dict[str, ui.input] = {}
        with dialog_frame("Butt joint", "vertical_split", "640px") as (dlg, body, foot):
            with body:
                ui.label("Two plates side by side along the beam path, a gas gap between them, gas above and below. "
                         "Sets the domain's x and y, the x band (with the gap as its finer core), the y band (the "
                         "plate thickness) and replaces the plate regions; z, materials, laser and solver settings "
                         "stay. Review the result on the page, then Generate new case.").classes("gf-note")
                with ui.element("div").classes("gf-form"):
                    for key, label, unit, hint in self.JOINT_FIELDS:
                        ui.label(label).classes("lbl")
                        inputs[key] = text_input(geo.fmt_num(getattr(j, key)))
                        ui.label(unit).classes("unit")
                        ui.label(hint).classes("orig")
                mb = ui.checkbox("The x > gap plate is metal B (dissimilar joint; needs metal B in Setup › "
                                 "Materials)", value=j.metal_b).props("dense")
                ob = ui.checkbox(f"Open bottom: the y-max side joins {top or 'the top patch'} (gas below > 0)",
                                 value=j.open_bottom and top is not None).props("dense")
                if top is None:
                    ob.disable()
            with foot:
                button("Cancel", lambda: dlg.submit(None))
                button("Apply", lambda: dlg.submit("ok"), primary=True)
        if await dlg != "ok":
            return
        try:
            for key, label, *_ in self.JOINT_FIELDS:
                setattr(j, key, float((inputs[key].value or "").strip()))
        except ValueError:
            ui.notify(f"{label}: not a number", type="warning")
            return
        j.metal_b, j.open_bottom = bool(mb.value), bool(ob.value)
        try:
            lay = geo.butt_joint_layout(j, d.lo[2] * geo.MM, d.hi[2] * geo.MM)
            grads = {a: geo.band_grading(lay.lo[a], lay.hi[a], b) for a, b in lay.bands.items()}
        except geo.GeometryError as e:
            ui.notify(str(e), type="warning", multi_line=True)
            return
        for a in (0, 1):
            d.lo[a], d.hi[a] = lay.lo[a], lay.hi[a]
            d.bands[a] = lay.bands[a]
            d.n[a], d.g[a] = grads[a].n, grads[a].grading
        d.removed = {b.index for b in self.sf.boxes} if self.sf else set()
        d.added = [geo.NewRegion(m, lo, hi) for m, lo, hi in lay.regions]
        d.plate_to_wall = j.gas_below <= 0
        if j.open_bottom and j.gas_below > 0 and top is not None:
            own = next((p.name for p in bm.patches if "y max" in p.sides), None)
            if own != top:
                d.sides["y max"] = top
        else:
            d.sides.pop("y max", None)
        d.errors.clear()
        self.ctx.go("geometry")               # the page again, from this draft

    def on_side(self, side: str, own: str, patch: str | None) -> None:
        if self.busy or not patch:
            return
        if patch == own:
            self.d.sides.pop(side, None)
        else:
            self.d.sides[side] = patch
        self.refresh()

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _fmt(v: float) -> str:
        return f"{v:.4g}"

    def _sizes(self) -> tuple[list[float], list[float]]:
        """(smallest, largest) cell size per axis [mm] of the draft."""
        d = self.d
        smin, smax = [], []
        for a in range(3):
            try:
                lo, hi = geo.axis_sizes(d.lo[a], d.hi[a], d.n[a], d.g[a])
            except (ValueError, ZeroDivisionError, OverflowError):
                lo = hi = math.nan
            smin.append(lo)
            smax.append(hi)
        return smin, smax

    def _set_input(self, key: str, text: str) -> None:
        inp = self.inputs.get(key)
        if inp is None:
            return
        self.busy = True
        try:
            inp.value = text
        finally:
            self.busy = False
        inp.props(remove="error error-message")

    def _mark(self, key: str, err: str | None) -> None:
        inp = self.inputs.get(key)
        if err:
            self.d.errors[key] = err
            if inp is not None:
                inp.props(f"error error-message='{esc(err)[:40]}'")
        else:
            self.d.errors.pop(key, None)
            if inp is not None:
                inp.props(remove="error error-message")

    # -------------------------------------------------------------- events
    def on_axis(self, e, kind: str, a: int) -> None:
        if self.busy:
            return
        d = self.d
        key = f"{kind}{a}"
        txt = (e.value or "").strip()
        if kind == "g":
            try:
                d.g[a] = geo.parse_grading_text(txt)
            except geo.GeometryError as err:
                self._mark(key, "a number > 0, or ((length cells ratio) ...)" if "section" not in str(err)
                           else str(err).removeprefix("grading "))
                return self.refresh()
            self._mark(key, None)
            return self.refresh()
        try:
            v = float(txt)
            if not math.isfinite(v):
                raise ValueError
            if kind == "n":
                if v != int(v) or v < 1:
                    self._mark(key, "whole number >= 1")
                    return self.refresh()
                v = int(v)
        except ValueError:
            self._mark(key, "not a number")
            return self.refresh()
        self._mark(key, None)
        if kind in ("lo", "hi"):
            old_len = d.hi[a] - d.lo[a]
            if kind == "lo":
                d.lo[a] = v
            else:
                d.hi[a] = v
            new_len = d.hi[a] - d.lo[a]
            if a in d.bands:
                if new_len > 0:
                    self._apply_band(a)          # the band keeps its cell size; the sides follow
            elif d.keep_size and old_len > 0 and new_len > 0 and geo.is_uniform(d.g[a]) \
                    and not geo.is_sections(d.g[a]) and "n" + str(a) not in d.errors:
                n_new = max(1, round(new_len / (old_len / d.n[a])))
                if n_new != d.n[a]:
                    d.n[a] = n_new
                    self._set_input(f"n{a}", str(n_new))
            if kind == "hi" and a == 1 and d.plate_to_wall:
                self._plate_follow()
        else:
            d.n[a] = int(v)
        self.refresh()

    def _plate_follow(self) -> None:
        d = self.d
        for i, (lo, hi) in d.boxes.items():
            hi = list(hi)
            hi[1] = d.hi[1] * geo.MM
            d.boxes[i] = (lo, hi)
            self._set_input(f"rg{i}hi1", geo.fmt_num(d.hi[1]))
        for j, r in enumerate(d.added):
            r.hi = list(r.hi)
            r.hi[1] = d.hi[1] * geo.MM
            self._set_input(f"rgn{j}hi1", geo.fmt_num(d.hi[1]))

    def on_box(self, e, rid: str, kind: str, a: int) -> None:
        """rid: str(index) of a region in the file, "n<j>" of an added one."""
        if self.busy:
            return
        key = f"rg{rid}{kind}{a}"
        try:
            v = float((e.value or "").strip())
            if not math.isfinite(v):
                raise ValueError
        except ValueError:
            self._mark(key, "not a number")
            return self.refresh()
        self._mark(key, None)
        if rid.startswith("n"):
            r = self.d.added[int(rid[1:])]
            (r.lo if kind == "lo" else r.hi)[a] = v * geo.MM
        else:
            lo, hi = (list(x) for x in self.d.boxes[int(rid)])
            (lo if kind == "lo" else hi)[a] = v * geo.MM
            self.d.boxes[int(rid)] = (lo, hi)
        self.refresh()

    def on_plate_to_wall(self, e) -> None:
        self.d.plate_to_wall = bool(e.value)
        for rid in [str(i) for i in self.d.boxes] + [f"n{j}" for j in range(len(self.d.added))]:
            inp = self.inputs.get(f"rg{rid}hi1")
            if inp is not None:
                inp.disable() if self.d.plate_to_wall else inp.enable()
        if self.d.plate_to_wall:
            self._plate_follow()
        self.refresh()

    def scale_cells(self, f: float) -> None:
        d = self.d
        for a in range(3):
            if a in d.bands:                     # a band: f times finer band cells
                d.bands[a].cell_um = float(f"{d.bands[a].cell_um / f:.4g}")
                self._set_input(f"bandh{a}", self._fmt(d.bands[a].cell_um))
                self._apply_band(a)
                continue
            d.n[a] = max(1, int(round(d.n[a] * f)))
            self._set_input(f"n{a}", str(d.n[a]))
            self.d.errors.pop(f"n{a}", None)
        self.refresh()

    def uniform_size(self, text: str) -> None:
        try:
            um = float(text)
            if not (um > 0 and math.isfinite(um)):
                raise ValueError
        except (TypeError, ValueError):
            ui.notify("Cell size: a positive number in µm", type="warning")
            return
        d = self.d
        for a in range(3):
            length = d.hi[a] - d.lo[a]
            if length > 0:
                if a in d.bands:                 # uniform: the band goes
                    self.band_boxes[a].value = False      # (on_band_toggle restores the case's n, g)
                d.n[a] = max(1, int(round(length / (um / 1e3))))
                d.g[a] = 1.0
                self._set_input(f"n{a}", str(d.n[a]))
                self._set_input(f"g{a}", "1")
                d.errors.pop(f"n{a}", None)
                d.errors.pop(f"g{a}", None)
        self.refresh()

    def reset(self) -> None:
        self.ctx.prefs.get("geo_drafts", {}).pop(str(self.ctx.case), None)
        self.ctx.go("geometry")

    # -------------------------------------------------------------- derived
    def _box_errors(self) -> list[str]:
        d = self.d
        errs = []
        try:
            geo.validate_box(d.lo, d.hi, d.n, d.g)
        except geo.GeometryError as e:
            errs.append(f"Domain {e}")
        boxes = [(f"Plate box {i + 1}", lo, hi) for i, (lo, hi) in d.boxes.items() if i not in d.removed]
        boxes += [(f"Added region {j + 1}", r.lo, r.hi) for j, r in enumerate(d.added)]
        for name, lo, hi in boxes:
            for a in range(3):
                if not hi[a] > lo[a]:
                    errs.append(f"{name}, {AXES[a]}: max must be larger than min")
        max_cells = int(self.cfg.get("mesh.max_cells", 20_000_000))
        if d.n[0] * d.n[1] * d.n[2] > max_cells:
            errs.append(f"{d.n[0] * d.n[1] * d.n[2]:,} cells is above mesh.max_cells ({max_cells:,})")
        return errs

    def _beam(self, docs: dict) -> geo.Beam:
        return geo.Beam.from_values(lambda k: _pending_float(self.ctx, docs, "system/fvSolution", f"MELTING/{k}"))

    def refresh(self) -> None:
        d, bm, sf = self.d, self.bm, self.sf
        smin, smax = self._sizes()
        for a in range(3):
            if math.isnan(smin[a]):
                self.size_labels[a].text = DASH
            elif abs(smax[a] - smin[a]) <= 1e-12 * max(1.0, smax[a]):
                self.size_labels[a].text = f"{self._fmt(smin[a] * 1e3)} µm"
            else:
                self.size_labels[a].text = f"{self._fmt(smin[a] * 1e3)}..{self._fmt(smax[a] * 1e3)} µm"
            self.len_labels[a].text = f"{self._fmt(d.hi[a] - d.lo[a])} mm"
            if a < len(self.band_labels):
                self.band_labels[a].text = self._band_text(a) if a in d.bands else ""
        for key, src_v, cur in ([(f"lo{a}", bm.lo_mm[a], d.lo[a]) for a in range(3)]
                                + [(f"hi{a}", bm.hi_mm[a], d.hi[a]) for a in range(3)]
                                + [(f"n{a}", bm.n[a], d.n[a]) for a in range(3)]):
            inp = self.inputs.get(key)
            if inp is not None:
                same = abs(src_v - cur) <= TOL * max(1.0, abs(src_v))
                inp.classes(remove="changed") if same else inp.classes(add="changed")
        for a in range(3):
            inp = self.inputs.get(f"g{a}")
            if inp is not None:
                inp.classes(remove="changed") if geo.grading_close(bm.grades[a], d.g[a]) \
                    else inp.classes(add="changed")
        errs = list(dict.fromkeys([f"{k}: {v}" for k, v in d.errors.items()] + self._box_errors()))
        self.err_box.clear()
        if errs:
            with self.err_box:
                banner("Fix before generating: " + "; ".join(errs), "error", "crit")
        changed = _changed(d, self.src)
        self.state_lbl.text = ("" if not self.editable else
                               "geometry changed" if changed else "geometry as in this case")
        ok = self.editable and not errs
        self.gen_btn.enable() if ok else self.gen_btn.disable()
        if d.errors or self._box_errors():
            return
        self._draw()

    def _draw(self) -> None:
        d, bm, sf, ctx = self.d, self.bm, self.sf, self.ctx
        docs: dict[str, FoamDict | None] = {}
        beam = self._beam(docs)
        end_time = _pending_float(ctx, docs, "system/controlDict", "endTime")
        regs = self._regions()
        plates_m = self._plate_boxes()
        plates_mm = [([v / geo.MM for v in lo], [v / geo.MM for v in hi], kind) for kind, lo, hi, _ in regs]
        names = _side_names(bm, d.sides)
        self.schem.clear()
        with self.schem:
            ui.label("Side view (beam travel along z) and cross-section (x), depth y downwards; mesh lines: every "
                     "line up to 40 per axis, else every k-th").classes("gf-muted").style("font-size:11px")
            for view, w, h in (("side", 430, 230), ("section", 260, 190)):
                ui.html(domain_svg(view=view, lo_mm=d.lo, hi_mm=d.hi, n=d.n, grading=d.g, plates_mm=plates_mm,
                                   beam=beam, end_time=end_time, side_names=names, width=w, max_height=h),
                        sanitize=False)
        lo_m, hi_m = _metres(d)
        est, basis_dt, basis_sps = self._estimate(docs, lo_m, hi_m)
        self.est_box.clear()
        with self.est_box:
            self._estimates(est, basis_dt, basis_sps, end_time, lo_m, hi_m, regs, docs)
        checks = geo.beam_checks(lo_m, hi_m, d.n, d.g, plates_m, beam, end_time, src_lo_m=bm.lo_m,
                                 src_hi_m=bm.hi_m)
        checks += geo.metal_checks(lo_m, hi_m, d.n, d.g, [(k, lo, hi) for k, lo, hi, _ in regs],
                                   has_props=self._has_props())
        checks += self._mesh_checks(est, beam)
        order = {"crit": 0, "warn": 1, "info": 2, "ok": 3}
        self.chk_box.clear()
        with self.chk_box:
            with ui.element("div").classes("gf-checks"):
                for c in sorted(checks, key=lambda c: order.get(c.level, 4)):
                    icon, cls = CHECK_ICON.get(c.level, CHECK_ICON["info"])
                    with ui.element("div").classes("row1"):
                        ui.icon(icon).classes(cls)
                        ui.label(c.text)

    # -------------------------------------------------------------- estimates
    def _estimate(self, docs: dict, lo_m: list[float], hi_m: list[float]) -> tuple[geo.Estimate, str, str]:
        ctx, bm, d, cfg = self.ctx, self.bm, self.d, self.cfg
        est_cfg = cfg.get("mesh.estimate", {}) or {}
        src_h = min(geo.axis_sizes(bm.lo_m[a], bm.hi_m[a], bm.n[a], bm.grades[a])[0] for a in range(3))
        dtm = geo.dt_model(self.src.steps, src_h,
                           max_dt=_pending_float(ctx, docs, "system/controlDict", "maxDeltaT"),
                           max_co=_pending_float(ctx, docs, "system/controlDict", "maxCo"),
                           max_alpha_co=_pending_float(ctx, docs, "system/controlDict", "maxAlphaCo"),
                           ref_dt=float(est_cfg.get("ref_courant_dt", 2.16e-7)),
                           ref_h=float(est_cfg.get("ref_min_cell_m", 3.3333e-5)), where=ctx.case.name)
        if self.src.s_per_step:
            sps, basis_sps = self.src.s_per_step, f"measured in this case's log ({self.src.s_per_step * 1e3:.0f} ms/step)"
        else:
            ref_sps = float(est_cfg.get("ref_s_per_step", 0.085))
            ref_cells = int(est_cfg.get("ref_cells", 364_500))
            sps = ref_sps * bm.n_cells / ref_cells
            basis_sps = (f"no gpuFV log in this case: gpuFV reference run ({ref_sps * 1e3:.0f} ms/step at "
                         f"{ref_cells:,} cells), scaled with the cell count")
        total = None
        g = ctx.state.gpu[-1] if ctx.state.gpu else None
        if g is not None and g.ok and g.mem_total:
            total = float(g.mem_total) * 2 ** 20
        if not total:
            total = float(est_cfg.get("gpu_memory_mib", 8192)) * 2 ** 20
        est = geo.estimate(lo_m, hi_m, d.n, d.g, src_cells=bm.n_cells, src_h=src_h, dtm=dtm,
                           bytes_per_cell=float(est_cfg.get("gpu_bytes_per_cell", 5760)), gpu_total_bytes=total,
                           warn_cells=int(est_cfg.get("warn_cells", 3_000_000)), src_s_per_step=sps)
        return est, dtm.basis, basis_sps

    def _estimates(self, est: geo.Estimate, basis_dt: str, basis_sps: str, end_time: float | None,
                   lo_m: list[float], hi_m: list[float], regs: list, docs: dict) -> None:
        d, bm, sf = self.d, self.bm, self.sf
        cool = co.load(self.ctx.case)
        cooled = None
        if cool is not None and cool.enabled and end_time:
            # cooling mode on for this case: the laser-off time of this draft (its z extent, pending MELTING edits)
            melt = {k: _pending_float(self.ctx, docs, "system/fvSolution", f"MELTING/{k}") for k in co.MELTING_KEYS}
            key = (pc.FILE, pc.PATH)          # the power curve, pending edit (None: removed) or the file's
            prof = pc.parse(self.ctx.pending[key]) if key in self.ctx.pending else co.melting_profile(self.ctx.case)
            # gpuFV's solid mode (fvSolution with the pending edits): its time step after the switch, no restart
            try:
                spo = so.read(FoamDict.from_file(self.ctx.case / so.FILE), self.ctx.pending)
            except OSError:
                spo = so.Options()
            solid_dt = so.max_delta_t(spo) if spo.solid_mode else None
            cooled = co.cooled_steps(cool, co.laser_off(melt, end_time, (lo_m[2], hi_m[2]), profile=prof),
                                     end_time, est.dt, solid_dt)
            n_restart = co.restarts(cool.settings, solid_dt is not None)
        counts = self._counts(lo_m, hi_m, regs)
        two = any(k == "B" for k, *_ in regs)
        n_a, n_b = geo.metal_split(counts) if counts is not None else (0, 0)
        factor = geo.metal_b_factor(two, self._measured_with_b())
        sizes = " · ".join(f"{AXES[a]} {self._fmt(est.size_min[a] * 1e6)}"
                           + (f"..{self._fmt(est.size_max[a] * 1e6)}"
                              if est.size_max[a] - est.size_min[a] > 1e-12 * est.size_max[a] else "")
                           for a in range(3))
        aspect = max(est.size_max) / min(est.size_min) if min(est.size_min) > 0 else math.nan
        rows: list[tuple[str, str] | tuple[str, str, str]] = [
            ("Cells", f"{est.cells:,} ({est.cells_ratio:.3g}× this case's {bm.n_cells:,})"),
            ("Cell size [µm]", sizes),
            ("Largest cell aspect ratio", f"{aspect:.3g}"),
        ]
        if counts is not None:
            tip = ("cells whose centre is in the regions, in setFields order (later regions override earlier ones)"
                   + ("; only the boxToCell regions are counted" if sf is not None and sf.others else ""))
            if two:
                rows.append(("Metal A cells", f"{n_a:,} ({n_a / est.cells:.0%} of the cells)", tip))
                rows.append(("Metal B cells", f"{n_b:,} ({n_b / est.cells:.0%} of the cells)", tip))
            else:
                rows.append(("Metal cells (plate)", f"{n_a + n_b:,} ({(n_a + n_b) / est.cells:.0%} of the cells)", tip))
        rows.append(("Time step", f"≈ {fsci(est.dt)} s (this case ≈ {fsci(est.dt_src)} s)", basis_dt))
        if end_time:
            steps = end_time / est.dt if est.dt > 0 else math.nan
            steps_src = end_time / est.dt_src if est.dt_src > 0 else math.nan
            rows.append(("Steps to endTime", f"≈ {steps:,.0f} (this case ≈ {steps_src:,.0f}; endTime "
                         f"{end_time * 1e3:.4g} ms)"))
            cool_tip = ""
            if cooled is not None:
                how = (f"gpuFV's solid mode, Δt up to {co.fmt(solid_dt)} s" if solid_dt is not None
                       else f"Δt {co.fmt(cool.settings.max_delta_t)} s")
                cool_tip = (f"cooling mode is on for this case: {how} from about "
                            f"t = {cooled[1] * 1e3:.4g} ms (expected switch: solidification or the set time after laser off), "
                            f"{n_restart} restart(s) of ≈ {co.RESTART_SECONDS:.0f} s")
                rows.append(("Steps with cooling mode", f"≈ {cooled[0]:,.0f} ({cooled[0] / steps:.0%})", cool_tip))
            if est.s_per_step:
                sps = est.s_per_step * factor
                run_s = steps * sps
                src_s = steps_src * (self.src.s_per_step or est.s_per_step / est.cells_ratio)
                if factor != 1.0:
                    basis_sps += (f"; × {factor:g} for two metals (about +{(factor - 1) * 100:.0f} % per step, an "
                                  f"estimate: gpuFV measured +6..17 %)")
                    note = f" (× {factor:g}, two metals)"
                elif two:
                    basis_sps += "; no two-metals factor: the rate was measured on a case that already has metal B"
                    note = ""
                else:
                    note = ""
                rows.append(("GPU time per step", f"≈ {sps * 1e3:.0f} ms{note}", basis_sps))
                rows.append(("Run time to endTime", f"≈ {fdur(run_s)} (this case ≈ {fdur(src_s)})"
                             + (f", incl. × {factor:g} for metal B" if factor != 1.0 else ""),
                             "steps × time per step; the time step varies during a run, so this is a rough guide"))
                if cooled is not None:
                    rows.append(("Run time with cooling mode",
                                 f"≈ {fdur(cooled[0] * sps + n_restart * co.RESTART_SECONDS)}",
                                 cool_tip + "; the same time per step (fewer epsilon iterations make it lower)"))
        rows.append(("Cost per simulated ms", f"≈ {est.cost_ratio:.3g}× this case",
                     "cells ratio × time-step ratio"))
        kv(rows)
        frac = est.gpu_bytes / est.gpu_total_bytes if est.gpu_total_bytes else 0.0
        ui.label(f"GPU memory ≈ {fbytes(est.gpu_bytes)} of {fbytes(est.gpu_total_bytes)} ({frac:.0%})")\
            .classes("gf-note q-mt-sm")
        ui.html(f'<div class="gf-membar {est.gpu_level}"><div style="width:{min(100.0, frac * 100):.1f}%"></div></div>',
                sanitize=False)
        ui.label("Estimates scale this case's measured run (or gpuFV's reference run) with the cell count and the "
                 "smallest cell (Courant-limited time step, capped by maxDeltaT). Hover a row for its basis.")\
            .classes("gf-muted q-mt-xs").style("font-size:11px")

    def _measured_with_b(self) -> bool:
        """Was the s/step figure (or the reference) taken on a case that already has metal B?"""
        return bool(self.src.s_per_step) and (self.ctx.case / metalb.PROPS).exists()

    def _counts(self, lo_m: list[float], hi_m: list[float], regs: list) -> dict[str, int] | None:
        """Cells above 0.5 per field after setFields (defaults, then the regions in order)."""
        sf = self.sf
        if sf is None or not regs:
            return None
        try:
            return geo.setfields_cells(lo_m, hi_m, self.d.n, self.d.g, sf.defaults_d,
                                       [(v, lo, hi) for _, lo, hi, v in regs])
        except (ValueError, ZeroDivisionError, OverflowError):
            return None

    def _mesh_checks(self, est: geo.Estimate, beam: geo.Beam) -> list[geo.Check]:
        d, cfg = self.d, self.cfg
        out: list[geo.Check] = []
        if est.gpu_level == "crit":
            out.append(geo.Check("crit", f"Estimated GPU memory {fbytes(est.gpu_bytes)} is above 90 % of the GPU's "
                                         f"{fbytes(est.gpu_total_bytes)}: the run would not fit."))
        elif est.gpu_level == "warn":
            out.append(geo.Check("warn", f"{est.cells:,} cells is above {int(cfg.get('mesh.estimate.warn_cells', 0)):,}"
                                         f": check the GPU memory ({fbytes(est.gpu_bytes)} estimated)."))
        aspect = max(est.size_max) / min(est.size_min) if min(est.size_min) > 0 else math.nan
        if aspect > 5:
            out.append(geo.Check("warn", f"Cell aspect ratio up to {aspect:.3g}: interface capturing and the "
                                         f"Courant limit prefer near-cubic cells."))
        lo_m, hi_m = _metres(d)
        edges = [geo.axis_edges(lo_m[a], hi_m[a], d.n[a], d.g[a]) for a in range(3)]
        for a in range(3):
            r = geo.max_neighbour_ratio(edges[a])
            if r > 1.2 + 1e-9:
                out.append(geo.Check("warn", f"Neighbouring cells along {AXES[a]} differ in size by up to ×{r:.3g}: "
                                             f"keep it under about 1.2 (sharper jumps cost accuracy)."))
        if beam.a and not beam.missing:
            # resolution where the beam is: the largest cell under the spot (x) and along the path (z)
            xa, xb = beam.x_range()
            hx = geo.max_size_in(edges[0], xa - beam.a, xb + beam.a)
            z0 = beam.zc(0.0)
            end_time = _pending_float(self.ctx, {}, "system/controlDict", "endTime")
            z1 = beam.zc(end_time) if end_time else z0
            hz = geo.max_size_in(edges[2], max(lo_m[2], min(z0, z1)), min(hi_m[2], max(z0, z1)))
            nx = 2 * beam.a / hx if hx else math.nan
            nz = 2 * beam.a / hz if hz else math.nan
            lvl = "warn" if min(nx, nz) < 3 else "ok"
            out.append(geo.Check(lvl, f"The beam diameter 2·HS_a = {2 * beam.a / geo.MM:.3g} mm spans "
                                      f"{nx:.3g} cells in x and {nz:.3g} in z (largest cells under the spot and "
                                      f"along the path)"
                                      + (": fewer than 3, the spot is under-resolved." if lvl == "warn" else ".")))
            band = d.bands.get(0)
            yband = d.bands.get(1)
            if yband is not None and self._plate_boxes() and "bandw1" not in d.errors:
                top = min(lo[1] for lo, _ in self._plate_boxes()) / geo.MM
                y0, y1 = yband.centre - yband.width / 2, yband.centre + yband.width / 2
                if not y0 - 1e-9 <= top <= y1 + 1e-9:
                    out.append(geo.Check("warn", f"The plate surface y = {top:.4g} mm is outside the fine y band "
                                                 f"({max(d.lo[1], y0):.4g} … {min(d.hi[1], y1):.4g} mm)."))
            if band is not None and "bandw0" not in d.errors:
                a0 = max(d.lo[0], band.centre - band.width / 2)
                a1 = min(d.hi[0], band.centre + band.width / 2)
                surf = min((lo[1] for lo, _ in self._plate_boxes()), default=lo_m[1])
                w = beam.radius(surf) / geo.MM
                s0, s1 = xa / geo.MM - w, xb / geo.MM + w
                if s0 < a0 - 1e-9 or s1 > a1 + 1e-9:
                    out.append(geo.Check("warn", f"The beam spot at the surface (x {s0:.4g} … {s1:.4g} mm) reaches "
                                                 f"outside the fine x band ({a0:.4g} … {a1:.4g} mm)."))
                else:
                    out.append(geo.Check("info", f"The beam spot at the surface (x {s0:.4g} … {s1:.4g} mm) is inside "
                                                 f"the fine x band ({a0:.4g} … {a1:.4g} mm). The melt pool is wider "
                                                 f"than the spot: keep it inside the band too (check the fusion zone "
                                                 f"of a run)."))
        return out

    # -------------------------------------------------------------- outputs
    def _texts(self) -> tuple[str, str | None]:
        d, bm, sf = self.d, self.bm, self.sf
        bm_text = bm.render(d.lo, d.hi, d.n, d.g, sides=d.sides)
        if sf is None:
            return bm_text, None
        sf_text = sf.render(dict(d.boxes), removed=frozenset(d.removed), added=list(d.added),
                            two_metals=self._has_props()) if sf.boxes or d.added else sf.text
        return bm_text, sf_text

    def show_diff(self) -> None:
        try:
            bm_text, sf_text = self._texts()
        except geo.GeometryError as e:
            ui.notify(str(e), type="warning")
            return
        parts = []
        for name, old, new in (("system/blockMeshDict", self.bm.text, bm_text),
                               ("system/setFieldsDict", self.sf.text if self.sf else None, sf_text)):
            if old is None or new is None:
                continue
            parts.append("".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                                      f"a/{name}", f"b/{name}", n=1)))
        diff = "".join(parts)
        with dialog_frame("Dictionary changes", "difference", "820px") as (dlg, body, foot):
            with body:
                if diff:
                    ui.label("Only these lines change in the new case; every other byte is kept.").classes("gf-note")
                    ui.html(diff_html(diff), sanitize=False)
                else:
                    ui.label("No change: the geometry is the same as this case's.").classes("gf-note")
            with foot:
                button("Close", dlg.close)
        dlg.open()

    def _initial_candidates(self) -> list[Path]:
        """Cases whose initial/ can rebuild 0/ when this one has no usable 0/."""
        import json
        out: list[Path] = []
        try:
            meta = json.loads((self.ctx.case / ".gpufv-ui" / "origin.json").read_text())
            if meta.get("source"):
                out.append(Path(meta["source"]))
        except (OSError, ValueError):
            pass
        ref = self.cfg.get("reference.case")
        if ref:
            out.append(expand(ref))
        seen, uniq = set(), []
        for p in out:
            if str(p) not in seen and (p / "initial").is_dir() and p != self.ctx.case:
                seen.add(str(p))
                uniq.append(p)
        return uniq

    async def generate(self) -> None:
        ctx, d, cfg = self.ctx, self.d, self.cfg
        if d.errors or self._box_errors():
            return
        try:
            bm_text, sf_text = self._texts()
        except geo.GeometryError as e:
            ui.notify(str(e), type="negative")
            return
        src = ctx.case
        plan, why = meshgen.start_fields_plan(src)
        candidates = [] if plan else self._initial_candidates()
        edits = actions.pending_edits(ctx)
        root = cfg.path_of("roots.new_runs_dir")
        base = src.name.removeprefix("replay_")
        default_name = f"{base}_{d.n[0]}x{d.n[1]}x{d.n[2]}"
        with dialog_frame("Generate new case", "add_box", "780px") as (dlg, body, foot):
            with body:
                ui.label(f"Source: {src}").classes("gf-note gf-mono")
                with ui.element("div").classes("gf-form"):
                    ui.label("Name").classes("lbl")
                    name = text_input(default_name)
                    ui.label("").classes("unit")
                    ui.label("no spaces or slashes").classes("orig")
                    ui.label("Folder").classes("lbl")
                    folder = text_input(str(root))
                    ui.label("").classes("unit")
                    ui.label("must be outside any case").classes("orig")
                    init_sel = None
                    if not plan and candidates:
                        ui.label("Start fields from").classes("lbl")
                        init_sel = ui.select({str(p): f"initial/ of {p.name}" for p in candidates},
                                             value=str(candidates[0])).props("dense outlined options-dense")\
                            .classes("gf-input")
                        ui.label("").classes("unit")
                        ui.label(str(candidates[0].parent)).classes("orig")
                if plan == "initial":
                    ui.label("0/ is rebuilt from this case's initial/, then setFields fills the plate.")\
                        .classes("gf-note")
                elif plan == "copy0":
                    ui.label("0/ is copied from this case (all its fields are uniform), then setFields fills the "
                             "plate.").classes("gf-note")
                elif candidates:
                    ui.label(f"This case cannot provide the start fields ({why}). They come from the initial/ "
                             f"chosen above; the boundary conditions there apply.").classes("gf-note")
                else:
                    banner(f"Cannot generate from this case: {why}. Select a case that has an initial/ folder "
                           f"(e.g. the beamWeldFoam tutorial) and edit the geometry there.", "error", "crit")
                if edits:
                    ui.label(f"{len(edits)} pending Setup change(s) applied to the new case (start-time field "
                             f"edits go to initial/):").classes("gf-note")
                    code_block([f"{e.file}: {e.path} = {e.value if e.value is not None else '(removed)'}"
                                for e in edits], copy=False)
                if ctx.env_overrides:
                    ui.label("gpuFV environment overrides for run.sh (Setup › Run settings):").classes("gf-note")
                    code_block([f"{k}={v}" for k, v in ctx.env_overrides.items()], copy=False)
                open_cb = ui.checkbox("Open the new case when it is ready", value=True).props("dense")
                ui.label("Terminal equivalent:").classes("gf-muted")
                cmd_box = ui.element("div")

                def show_cmds() -> None:
                    cmd_box.clear()
                    with cmd_box:
                        dest = Path(folder.value or str(root)) / (name.value or default_name)
                        code_block(["# the UI copies system/ and constant/ (no polyMesh), writes the edited",
                                    "# blockMeshDict/setFieldsDict and rebuilds 0/ from initial/, then:"]
                                   + meshgen.human_commands(dest, cfg, sf_text is not None))
                name.on_value_change(lambda _: show_cmds())
                folder.on_value_change(lambda _: show_cmds())
                show_cmds()
            with foot:
                button("Cancel", lambda: dlg.submit(None))
                create = button("Generate", lambda: dlg.submit("ok"), primary=True)
                if not plan and not candidates:
                    create.disable()
        if await dlg != "ok":
            return
        try:
            dest = meshgen.check_target(Path(folder.value or str(root)), name.value or "", cfg)
        except LaunchError as e:
            ui.notify(str(e), type="negative", multi_line=True)
            return
        initial_from = Path(init_sel.value) if init_sel is not None and init_sel.value else None
        with ui.dialog().props("persistent") as busy, ui.card().classes("gf-dialog"):
            with ui.element("div").classes("gf-dialog-body"):
                with ui.row().classes("items-center no-wrap").style("gap:10px"):
                    ui.spinner(size="md")
                    ui.label(f"Generating {dest.name}: blockMesh, setFields and checkMesh on the CPU "
                             f"({d.n[0] * d.n[1] * d.n[2]:,} cells)...")
        busy.open()
        lo_m, hi_m = _metres(d)
        regs = self._regions()
        expected_cells = None
        if sf_text is not None and self.sf is not None and not self.sf.others:     # non-box regions cannot be counted
            counts = self._counts(lo_m, hi_m, regs)
            if counts is not None:
                keep = [geo.METAL_FIELD] + ([geo.METAL_B_FIELD] if any(k == "B" for k, *_ in regs) else [])
                expected_cells = {f: counts[f] for f in keep}
        try:
            res = await run.io_bound(meshgen.generate_case, src, dest, cfg, blockmesh_text=bm_text,
                                     setfields_text=sf_text, expected=(lo_m, hi_m, list(d.n), list(d.g)),
                                     plate_boxes_m=self._plate_boxes(), edits=edits, env=dict(ctx.env_overrides),
                                     note=f"generated from {src.name} in Setup › Geometry & mesh",
                                     initial_from=initial_from, expected_cells=expected_cells)
        finally:
            busy.close()
        for line in res.log:
            ctx.log("info" if res.ok else "error", line)
        for c in res.commands:
            ctx.log("command", c)
        if res.ok:
            ctx.pending.clear()
            await run.io_bound(ctx.state.refresh_cases)
        self._result(res, open_cb.value)

    def _result(self, res: meshgen.GenResult, open_new: bool) -> None:
        ctx = self.ctx
        with dialog_frame("New case ready" if res.ok else "Generation failed",
                          "check_circle" if res.ok else "error", "820px") as (dlg, body, foot):
            with body:
                (banner(res.message, "check_circle") if res.ok else banner(res.message, "error", "crit"))
                rows = [("Folder", str(res.dest) + ("" if res.ok else " (removed)"))]
                if res.cells is not None:
                    rows.append(("Cells", f"{res.cells:,}"))
                for fname, (got, exp) in res.field_cells.items():
                    match = "" if got == exp else f" — expected {exp:,}"
                    rows.append((f"{fname} cells after setFields", f"{got:,}{match}"))
                if res.metal_cells is not None and not res.field_cells:
                    match = "" if res.metal_cells == res.expected_metal else f" — expected {res.expected_metal:,}"
                    rows.append(("Metal cells after setFields", f"{res.metal_cells:,}{match}"))
                if res.check_mesh:
                    rows.append(("checkMesh", res.check_mesh))
                kv(rows)
                ui.label("What the UI did:").classes("gf-muted")
                code_block(res.log, copy=False)
                for tool, text in res.tool_logs.items():
                    lines = text.rstrip().splitlines()
                    with ui.expansion(f"log.{tool} (last {min(40, len(lines))} lines)", icon="article")\
                            .props("dense").classes("w-full"):
                        code_block(lines[-40:])
            with foot:
                if res.ok:
                    button("Open the new case", lambda: (dlg.close(), ctx.set_case(res.dest)), icon="folder_open",
                           primary=not open_new)
                button("Close", dlg.close)
        dlg.open()
        if res.ok and open_new:
            ctx.set_case(res.dest)
            ctx.go("geometry")
