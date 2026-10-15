"""Setup > Geometry & mesh: the single-block domain, its cells and grading,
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

from ..adapter import geometry as geo
from ..adapter import meshgen
from ..adapter.foamdict import FoamDict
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
    g: list[float]
    boxes: dict[int, tuple[list[float], list[float]]]        # metres, as written in setFieldsDict
    sig: tuple
    keep_size: bool = True
    plate_to_wall: bool = False
    errors: dict[str, str] = field(default_factory=dict)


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


def _side_names(bm: geo.BlockMesh) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in bm.patches:
        for s in p.sides:
            out[s] = f"{out[s]} / {p.name}" if s in out else p.name
    return out


def _metres(d: Draft) -> tuple[list[float], list[float]]:
    return [v * geo.MM for v in d.lo], [v * geo.MM for v in d.hi]


def _changed(d: Draft, src: Source) -> bool:
    bm, sf = src.bm, src.sf

    def diff(a: list[float], b: list[float]) -> bool:
        return any(abs(x - y) > TOL * max(1.0, abs(x), abs(y)) for x, y in zip(a, b))
    if diff(d.lo, bm.lo_mm) or diff(d.hi, bm.hi_mm) or d.n != bm.n or diff(d.g, bm.grades):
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
            banner("No case selected: pick one in the title bar or in Workspace > Runs & cases.")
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
        self.cfg = ctx.cfg

    # -------------------------------------------------------------- layout
    def build(self) -> None:
        bm = self.bm
        if not self.editable:
            banner(f"Geometry is read-only here: {bm.reason}.", "lock", "warn")
        banner("Edits here never touch this case. 'Generate new case' copies it to a new folder with the new "
               "mesh (blockMesh, setFields and checkMesh run on the CPU, not the GPU); the new case starts from "
               "t = 0. Settings, materials and boundary-condition changes pending in Setup are applied to it too.",
               "info")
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
                    self._num_input(f"n{a}", str(d.n[a]), lambda e, a=a: self.on_axis(e, "n", a),
                                    enabled=self.editable)
                    self._num_input(f"g{a}", geo.fmt_num(d.g[a]), lambda e, a=a: self.on_axis(e, "g", a),
                                    enabled=self.editable).tooltip("simpleGrading: last cell size / first cell size")
                    self.size_labels.append(ui.label("").classes("d"))
                    self.len_labels.append(ui.label("").classes("d"))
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

    def _plate_group(self) -> None:
        d, sf, bm = self.d, self.sf, self.bm
        with group("Metal plate (system/setFieldsDict)", "layers"):
            if sf is None:
                ui.label("No system/setFieldsDict: the case gets no metal region from the UI (the start fields are "
                         "used as they are).").classes("gf-note")
                return
            if sf.reason:
                ui.label(f"setFieldsDict: {sf.reason}").classes("gf-note")
            if sf.defaults:
                ui.label(f"Default: {sf.defaults}").classes("gf-note gf-mono")
            if not sf.boxes:
                ui.label("No boxToCell region: nothing to edit here.").classes("gf-note")
            for b in sf.boxes:
                ub = geo.unbounded_axes(b.lo_m, b.hi_m, bm.lo_m, bm.hi_m)
                ui.label(f"boxToCell region {b.index + 1}: {b.values}").classes("gf-note gf-mono q-mt-xs")
                with ui.element("div").classes("gf-grid").style(
                        "grid-template-columns:64px repeat(2,minmax(70px,1fr)) minmax(120px,2fr)"):
                    for h in ("Axis", "Min [mm]", "Max [mm]", ""):
                        ui.label(h).classes("h")
                    lo, hi = d.boxes[b.index]
                    for a in range(3):
                        ui.label(AXES[a]).classes("ax")
                        if ub[a]:
                            ui.label("whole domain").classes("d")
                            ui.label(DASH).classes("d")
                            ui.label(f"unbounded: {geo.fmt_num(lo[a])} .. {geo.fmt_num(hi[a])} m in the file, "
                                     f"kept as written").classes("u")
                            continue
                        self._num_input(f"b{b.index}lo{a}", geo.fmt_num(lo[a] / geo.MM),
                                        lambda e, i=b.index, a=a: self.on_box(e, i, "lo", a), enabled=self.editable)
                        wall = a == 1
                        self._num_input(f"b{b.index}hi{a}", geo.fmt_num(hi[a] / geo.MM),
                                        lambda e, i=b.index, a=a: self.on_box(e, i, "hi", a),
                                        enabled=self.editable and not (wall and d.plate_to_wall))
                        note = {0: "", 1: "top = plate surface (beam side); bottom", 2: ""}[a]
                        ui.label(note).classes("u")
            if sf.boxes and self.editable:
                cb = ui.checkbox("Keep the plate on the y-max wall (its bottom follows the domain)",
                                 value=d.plate_to_wall).props("dense").classes("q-mt-xs")
                cb.on_value_change(self.on_plate_to_wall)
            for o in sf.others:
                ui.label(o).classes("gf-note")

    def _patch_group(self) -> None:
        bm = self.bm
        if not bm.patches:
            return
        with group("Patches (blockMeshDict boundary; edit their conditions in Setup > Boundary conditions)",
                   "border_outer"):
            rows = "".join(f"<tr><td class='gf-mono'>{esc(p.name)}</td><td>{esc(p.type)}</td>"
                           f"<td>{esc(', '.join(p.sides) or DASH)}</td></tr>" for p in bm.patches)
            ui.html(f"<table class='gf-plain'><tr><th>Patch</th><th>Type</th><th>Side(s)</th></tr>{rows}</table>",
                    sanitize=False)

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
        try:
            v = float(txt)
            if not math.isfinite(v):
                raise ValueError
            if kind == "n":
                if v != int(v) or v < 1:
                    self._mark(key, "whole number >= 1")
                    return self.refresh()
                v = int(v)
            if kind == "g" and v <= 0:
                self._mark(key, "must be > 0")
                return self.refresh()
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
            if d.keep_size and old_len > 0 and new_len > 0 and abs(d.g[a] - 1.0) < 1e-12 and "n" + str(a) not in d.errors:
                n_new = max(1, round(new_len / (old_len / d.n[a])))
                if n_new != d.n[a]:
                    d.n[a] = n_new
                    self._set_input(f"n{a}", str(n_new))
            if kind == "hi" and a == 1 and d.plate_to_wall:
                self._plate_follow()
        elif kind == "n":
            d.n[a] = int(v)
        else:
            d.g[a] = v
        self.refresh()

    def _plate_follow(self) -> None:
        d = self.d
        for i, (lo, hi) in d.boxes.items():
            hi = list(hi)
            hi[1] = d.hi[1] * geo.MM
            d.boxes[i] = (lo, hi)
            self._set_input(f"b{i}hi1", geo.fmt_num(d.hi[1]))

    def on_box(self, e, i: int, kind: str, a: int) -> None:
        if self.busy:
            return
        key = f"b{i}{kind}{a}"
        try:
            v = float((e.value or "").strip())
            if not math.isfinite(v):
                raise ValueError
        except ValueError:
            self._mark(key, "not a number")
            return self.refresh()
        self._mark(key, None)
        lo, hi = (list(x) for x in self.d.boxes[i])
        (lo if kind == "lo" else hi)[a] = v * geo.MM
        self.d.boxes[i] = (lo, hi)
        self.refresh()

    def on_plate_to_wall(self, e) -> None:
        self.d.plate_to_wall = bool(e.value)
        for i in self.d.boxes:
            inp = self.inputs.get(f"b{i}hi1")
            if inp is not None:
                inp.disable() if self.d.plate_to_wall else inp.enable()
        if self.d.plate_to_wall:
            self._plate_follow()
        self.refresh()

    def scale_cells(self, f: float) -> None:
        d = self.d
        for a in range(3):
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
        for i, (lo, hi) in d.boxes.items():
            for a in range(3):
                if not hi[a] > lo[a]:
                    errs.append(f"Plate box {i + 1}, {AXES[a]}: max must be larger than min")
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
        for key, src_v, cur in ([(f"lo{a}", bm.lo_mm[a], d.lo[a]) for a in range(3)]
                                + [(f"hi{a}", bm.hi_mm[a], d.hi[a]) for a in range(3)]
                                + [(f"n{a}", bm.n[a], d.n[a]) for a in range(3)]
                                + [(f"g{a}", bm.grades[a], d.g[a]) for a in range(3)]):
            inp = self.inputs.get(key)
            if inp is not None:
                same = abs(src_v - cur) <= TOL * max(1.0, abs(src_v))
                inp.classes(remove="changed") if same else inp.classes(add="changed")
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
        plates_m = list(d.boxes.values())
        plates_mm = [([v / geo.MM for v in lo], [v / geo.MM for v in hi]) for lo, hi in plates_m]
        names = _side_names(bm)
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
            self._estimates(est, basis_dt, basis_sps, end_time, lo_m, hi_m, plates_m)
        checks = geo.beam_checks(lo_m, hi_m, d.n, d.g, plates_m, beam, end_time, src_lo_m=bm.lo_m,
                                 src_hi_m=bm.hi_m)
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
                   lo_m: list[float], hi_m: list[float], plates_m: list) -> None:
        d, bm = self.d, self.bm
        metal = sum(geo.cells_in_box(lo_m, hi_m, d.n, d.g, blo, bhi) for blo, bhi in plates_m) if plates_m else None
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
        if metal is not None:
            rows.append(("Metal cells (plate)", f"{metal:,} ({metal / est.cells:.0%} of the cells)"))
        rows.append(("Time step", f"≈ {fsci(est.dt)} s (this case ≈ {fsci(est.dt_src)} s)", basis_dt))
        if end_time:
            steps = end_time / est.dt if est.dt > 0 else math.nan
            steps_src = end_time / est.dt_src if est.dt_src > 0 else math.nan
            rows.append(("Steps to endTime", f"≈ {steps:,.0f} (this case ≈ {steps_src:,.0f}; endTime "
                         f"{end_time * 1e3:.4g} ms)"))
            if est.s_per_step:
                run_s = steps * est.s_per_step
                src_s = steps_src * (self.src.s_per_step or est.s_per_step / est.cells_ratio)
                rows.append(("GPU time per step", f"≈ {est.s_per_step * 1e3:.0f} ms", basis_sps))
                rows.append(("Run time to endTime", f"≈ {fdur(run_s)} (this case ≈ {fdur(src_s)})",
                             "steps × time per step; the time step varies during a run, so this is a rough guide"))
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
        if beam.a and not beam.missing:
            nx = 2 * beam.a / est.size_max[0] if est.size_max[0] else math.nan
            nz = 2 * beam.a / est.size_max[2] if est.size_max[2] else math.nan
            lvl = "warn" if min(nx, nz) < 3 else "ok"
            out.append(geo.Check(lvl, f"The beam diameter 2·HS_a = {2 * beam.a / geo.MM:.3g} mm spans "
                                      f"{nx:.3g} cells in x and {nz:.3g} in z"
                                      + (" (fewer than 3: the spot is under-resolved)." if lvl == "warn" else ".")))
        return out

    # -------------------------------------------------------------- outputs
    def _texts(self) -> tuple[str, str | None]:
        d, bm, sf = self.d, self.bm, self.sf
        bm_text = bm.render(d.lo, d.hi, d.n, d.g)
        if sf is None:
            return bm_text, None
        sf_text = sf.render(dict(d.boxes)) if sf.boxes else sf.text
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
                    ui.label("gpuFV environment overrides for run.sh (Setup > Run settings):").classes("gf-note")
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
        try:
            res = await run.io_bound(meshgen.generate_case, src, dest, cfg, blockmesh_text=bm_text,
                                     setfields_text=sf_text, expected=(lo_m, hi_m, list(d.n), list(d.g)),
                                     plate_boxes_m=list(d.boxes.values()), edits=edits, env=dict(ctx.env_overrides),
                                     note=f"generated from {src.name} in Setup > Geometry & mesh",
                                     initial_from=initial_from)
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
                if res.metal_cells is not None:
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
