"""Setup > Boundary conditions, laid out like Fluent's boundary-condition
panel: the mesh patches on the left (name, mesh patch type, side of the
block), the conditions of the selected patch on the right (one group per
start-time field: type, its entries, help), and a patch x field overview.

Editable only while the case has not run (adapter.cases.started_reason):
the solver reads the conditions from the start time, and a run continues
from its latest written time, so a later change would not take effect.
Edits are pending line-level changes of every plain-text start-time file of
the field (initial/<field> and the first time directory): the editor keeps
the desired entries per (field, patch) and replaces that patch's pending
keys with adapter.boundary.sync_pending on every change (removals are None).
Files holding binary data (0/alpha.phase1 after setFields) are never
edited; the page says when an edit therefore reaches the run only after 0/
is rebuilt from initial/.
"""

from __future__ import annotations

from nicegui import ui

from ..adapter import boundary as bc
from ..adapter import geometry as geo
from ..adapter.cases import started_reason
from ..adapter.foamdict import DictEditError
from . import actions
from .common import DASH, banner, button, dialog_frame, esc, group, set_error, text_input
from .context import Ctx
from .shell import register
from .views_setup import _no_case, pending_bar


def _kind_text(kind: str, fkind: str) -> str:
    if kind == "field":
        return "uniform (x y z)" if fkind == "vector" else "uniform <number>"
    return {"sfield": "uniform <number>", "vfield": "uniform (x y z)", "word": "a name",
            "number": "a number"}.get(kind, "any value")


@register("boundaries", "Setup", "Boundary conditions", "border_outer")
def boundaries(ctx: Ctx) -> None:
    if _no_case(ctx):
        return
    BoundaryPage(ctx).build()


class BoundaryPage:
    def __init__(self, ctx: Ctx) -> None:
        cfg = ctx.cfg
        self.ctx = ctx
        self.types = bc.bc_types(cfg)
        self.fields = [f for f in bc.scan_fields(ctx.case, cfg)
                       if any(x.field_class.startswith("vol") for x in f.files)]
        self.started = started_reason(ctx.case, cfg)
        self.t0 = bc.start_time_name(ctx.case)
        self.mesh = bc.mesh_patches(ctx.case)                    # name -> mesh patch type
        bm = geo.read_blockmesh(ctx.case)
        self.sides = {p.name: p.sides for p in bm.patches} if bm is not None else {}
        names = list(self.mesh)
        for f in self.fields:
            for p in (f.reference.patches if f.reference else {}):
                if p not in names:
                    names.append(p)
        self.patches = names
        sel = ctx.prefs.setdefault("bc_patch", {}).get(str(ctx.case))
        self.sel = sel if sel in names else (names[0] if names else None)
        self.desired: dict[tuple[str, str], dict[str, str]] = {}
        self.errors: dict[tuple[str, str, str], str] = {}

    # -------------------------------------------------------------- state
    def desired_of(self, fld: bc.BcField, patch: str) -> dict[str, str]:
        """Desired entries of (field, patch): rebuilt from the pending edits,
        so Discard, Save and case changes always show the true state."""
        key = (fld.name, patch)
        if key not in self.desired:
            self.desired[key] = bc.desired_entries(fld, patch, self.ctx.pending)
        return self.desired[key]

    def mode(self, fld: bc.BcField, patch: str) -> str:
        """'' when (field, patch) is editable, else why not."""
        if self.started:
            return self.started
        if not fld.targets:
            return "; ".join(f"{f.rel}: {f.reason}" for f in fld.files) or "no start-time file"
        if patch not in self.mesh:
            return "not a patch of this mesh (OpenFOAM ignores this entry)"
        pf = bc.pattern_files(fld, patch)
        if pf:
            return f"set through a pattern (regex key) in {', '.join(pf)}"
        if patch not in fld.reference.patches:
            return f"{fld.reference.rel} has no entry for this patch"
        return ""

    def _binary_files(self, fld: bc.BcField) -> list[bc.FieldFile]:
        return [f for f in fld.files if not f.editable and "binary" in f.reason]

    def _set(self, fld: bc.BcField, patch: str, desired: dict[str, str]) -> bool:
        try:
            new = bc.sync_pending(self.ctx.pending, fld, patch, desired)
        except DictEditError as e:
            ui.notify(f"{fld.name} on {patch}: {e}", type="warning", multi_line=True)
            return False
        self.ctx.pending.clear()
        self.ctx.pending.update(new)
        self.desired[(fld.name, patch)] = desired
        self.draw_list()
        self.draw_overview()
        if self.ctx.shell:
            self.ctx.shell.refresh_pending()
        redraw = self.ctx.prefs.get("redraw_pending")
        if redraw:
            redraw()
        return True

    # -------------------------------------------------------------- layout
    def build(self) -> None:
        ctx = self.ctx
        with ui.element("div").classes("gf-ws"):
            pending_bar(ctx)
            self._mode_banner()
            if not self.fields:
                banner("No start-time field files (initial/ or the first time directory) with boundary conditions.",
                       "info", "warn")
                return
            with ui.row().classes("w-full no-wrap items-start").style("gap:10px"):
                with ui.element("div").style("width:270px;flex:none"):
                    with group("Patches", "border_outer"):
                        self.list_box = ui.element("div").classes("gf-patch-list")
                        ui.label("Patch type and side of the block from the mesh (constant/polyMesh/boundary, "
                                 "system/blockMeshDict).").classes("gf-muted q-mt-xs").style("font-size:11px")
                self.editor = ui.element("div").style("flex:1 1 0;min-width:0;display:flex;flex-direction:column;"
                                                      "gap:10px")
            with group(f"Overview: patches × fields at the start time ({self.t0 or DASH})", "table_chart"):
                self.overview = ui.element("div")
        self.draw_list()
        self.draw_editor()
        self.draw_overview()

    def _mode_banner(self) -> None:
        ctx = self.ctx
        if self.started:
            with banner(f"Read-only because {self.started}. The solver reads the boundary conditions from the "
                        f"start time and a run continues from its latest written time, so a change here would not "
                        f"take effect. To change them, make a case that has not run and edit it there: Setup > "
                        f"Geometry & mesh > Generate new case (a fresh case from initial/), or File > New run from a "
                        f"case that has not run.", "lock", "warn"):
                ui.space()
                for text, fn, icon, tip in (
                        ("Geometry & mesh", lambda: ctx.go("geometry"), "view_in_ar",
                         "Generate a new case from initial/ (CPU tools only)"),
                        ("New run...", lambda: actions.new_run_dialog(ctx), "add_circle_outline",
                         "Copy a case (choose the start time)")):
                    button(text, fn, icon=icon, tip=tip).style("white-space:nowrap;flex:none")
        else:
            banner(f"This case has not run: changes are staged as line-level edits of its start-time field files "
                   f"(initial/<field> and {self.t0 or '0'}/<field>), written by Review & save after a diff (backup "
                   f"kept). Files holding binary data are never edited.", "info")

    def _meta(self, patch: str) -> str:
        mt = self.mesh.get(patch)
        sides = ", ".join(self.sides.get(patch, []))
        return " · ".join(x for x in (mt or "not in the mesh", sides) if x)

    def draw_list(self) -> None:
        pend = bc.pending_by_patch(self.ctx.pending)
        self.list_box.clear()
        with self.list_box:
            for p in self.patches:
                cls = "gf-patch" + (" sel" if p == self.sel else "") + ("" if p in self.mesh else " extra")
                el = ui.element("div").classes(cls)
                el.on("click", lambda p=p: self.select(p))
                with el:
                    ui.label(p).classes("n")
                    ui.label(self._meta(p)).classes("t")
                    ui.space()
                    if p in pend:
                        ui.element("div").classes("dot").tooltip("Pending changes: " + ", ".join(sorted(pend[p])))

    def select(self, patch: str) -> None:
        self.sel = patch
        self.ctx.prefs.setdefault("bc_patch", {})[str(self.ctx.case)] = patch
        self.draw_list()
        self.draw_editor()
        self.draw_overview()

    def draw_editor(self) -> None:
        self.editor.clear()
        p = self.sel
        if p is None:
            return
        with self.editor:
            with ui.row().classes("items-baseline").style("gap:10px"):
                ui.label(p).style("font-size:14px;font-weight:600")
                ui.label(self._meta(p)).classes("gf-muted")
            for fld in self.fields:
                self._field_group(fld, p)

    # -------------------------------------------------------------- one field
    def _field_group(self, fld: bc.BcField, patch: str) -> None:
        why = self.mode(fld, patch)
        with group(f"{fld.name}  ({fld.kind})", "data_object"):
            ui.label("Files: " + "  ·  ".join(f.rel + ("" if f.editable else " (read-only)") for f in fld.files))\
                .classes("gf-muted gf-mono").style("font-size:11px;margin-bottom:4px")
            binary = self._binary_files(fld)
            if fld.targets and binary and not self.started:
                names = ", ".join(f.rel for f in binary)
                targets = ", ".join(f.rel for f in fld.targets)
                banner(f"{names} holds binary data (written by setFields) and is never edited: only {targets} "
                       f"changes. The solver reads {binary[0].rel.split('/')[0]}/, so an edit here reaches the run "
                       f"only when it is rebuilt from initial/: Setup > Geometry & mesh > Generate new case does that "
                       f"and reruns setFields.", "warning", "warn")
            if patch in self.mesh:
                ref = fld.reference
                for rel in fld.out_of_sync(patch):
                    more = (" A change here writes the same condition into both files." if not why else "")
                    banner(f"{rel} differs from {ref.rel} on this patch (shown: {ref.rel}).{more}", "sync_problem",
                           "warn")
            if why:
                if not self.started:
                    ui.label(f"Read-only: {why}.").classes("gf-note")
                self._static(fld, patch)
            else:
                self._editor(fld, patch)

    def _grid(self) -> ui.element:
        g = ui.element("div").classes("gf-grid gf-bc").style(
            "grid-template-columns:minmax(120px,170px) minmax(200px,340px) minmax(140px,1fr)")
        with g:
            for h in ("Entry", "Value", ""):
                ui.label(h).classes("h")
        return g

    def _static(self, fld: bc.BcField, patch: str) -> None:
        d = fld.entries(patch)
        if not d:
            ui.label(f"No entry for {patch}.").classes("gf-note")
            return
        bt = self.types.get(d.get("type", ""))
        with self._grid():
            ui.label("type").classes("ax mono")
            ui.label(d.get("type", "?")).classes("d")
            ui.label(bt.help if bt else "not in gpuFV's list of types").classes("desc")
            for k, v in d.items():
                if k == "type":
                    continue
                ui.label(k).classes("ax mono")
                ui.label(bc.summarize(v)).classes("d").tooltip(v if len(v) < 400 else bc.summarize(v, 200))
                ui.label("per-face values" if bc.is_nonuniform(v) else "").classes("desc")

    def _editor(self, fld: bc.BcField, patch: str) -> None:
        d = self.desired_of(fld, patch)
        ref = fld.entries(patch)
        cur_t, ref_t = d.get("type", ""), ref.get("type", "")
        offered = bc.allowed_types(self.types, fld.kind, self.mesh.get(patch))
        opts = {t: t for t in offered}
        for t in (ref_t, cur_t):
            if t and t not in opts:
                opts[t] = f"{t} (in the file; not offered here)"
        bt = self.types.get(cur_t)
        with self._grid():
            ui.label("type").classes("ax mono")
            sel = ui.select(opts, value=cur_t or None).props("dense outlined options-dense").classes("gf-input")
            if cur_t != ref_t:
                sel.classes("changed")
            sel.on_value_change(lambda e, fld=fld: self.on_type(fld, e.value))
            if bt is None:
                ui.label(f"{cur_t} is not in gpuFV's list of types (config.toml [[boundary.types]]): pick one of "
                         f"the offered types.").classes("desc st-warn")
            else:
                ui.label(bt.help).classes("desc")
            keys = [k for k in d if k != "type"] + [k for k in (bt.required if bt else {}) if k not in d]
            for k in keys:
                self._entry_row(fld, d, ref, bt, k)
        missing = [k for k in (bt.optional if bt else {}) if k not in d]
        with ui.row().classes("items-center q-mt-sm").style("gap:6px"):
            if missing:
                with button("Add entry", icon="add", tip="Optional entries of this type"):
                    with ui.menu().props("square"):
                        for k in missing:
                            ui.menu_item(f"{k}  ({_kind_text(bt.optional[k], fld.kind)})",
                                         on_click=lambda k=k, fld=fld: self.add_entry(fld, k))
            if len(self.patches) > 1:
                button("Apply to other patches...", lambda fld=fld: self.apply_to_others(fld), icon="content_copy",
                       tip=f"Copy this {fld.name} condition to other patches")
            if d != ref:
                button("Back to the file", lambda fld=fld: self.reset(fld), icon="undo",
                       tip=f"Discard the pending {fld.name} changes of this patch")

    def _entry_row(self, fld: bc.BcField, d: dict[str, str], ref: dict[str, str], bt: bc.BcType | None,
                   k: str) -> None:
        kind = bt.kind_of(k) if bt else "text"
        if bt and k in bt.required:
            role = "required"
        elif bt and k in bt.optional:
            role = "optional"
        else:
            role = "not used by this type"
        lbl = ui.label(k).classes("ax mono")
        lbl.tooltip(f"{role}: {_kind_text(kind, fld.kind)}")
        v = d.get(k)
        if v is not None and bc.is_nonuniform(v):
            ui.label(bc.summarize(v)).classes("d").tooltip("Per-face values (the current boundary state): kept as "
                                                          "they are in each file")
            with ui.element("div").classes("note"):
                ui.label("kept")
                if kind in ("field", "sfield", "vfield"):
                    ui.button("Make uniform", on_click=lambda k=k, kind=kind, fld=fld: self.set_entry(
                        fld, k, bc.default_for(kind, fld.kind, k), rebuild=True))\
                        .props("flat dense no-caps size=sm").classes("gf-tb")
                if role != "required":
                    self._remove_btn(fld, k)
            return
        inp = text_input(v or "", placeholder=_kind_text(kind, fld.kind))
        if v is None:
            set_error(inp, "required: missing in the file")
        if v is not None and v != ref.get(k):
            inp.classes("changed")
        inp.on_value_change(lambda e, k=k, kind=kind, inp=inp, fld=fld, req=role == "required":
                            self.on_entry(e, fld, k, kind, inp, req))
        with ui.element("div").classes("note"):
            ui.label(role)
            if role != "required":
                self._remove_btn(fld, k)

    def _remove_btn(self, fld: bc.BcField, k: str) -> None:
        ui.button(icon="close", on_click=lambda k=k, fld=fld: self.remove_entry(fld, k))\
            .props("flat dense size=sm").classes("gf-tb").tooltip(f"Remove {k}")

    # -------------------------------------------------------------- events
    def on_type(self, fld: bc.BcField, new: str | None) -> None:
        patch = self.sel
        d = self.desired_of(fld, patch)
        if not new or new == d.get("type"):
            return
        ref = fld.entries(patch)
        if new == ref.get("type"):
            nd = dict(ref)                       # back to the file's condition
        else:
            bt = self.types.get(new)
            if bt is None:
                return
            nd = bc.switch_type(d, new, bt, fld.kind)
        self._set(fld, patch, nd)
        self.draw_editor()

    def on_entry(self, e, fld: bc.BcField, k: str, kind: str, inp: ui.input, required: bool = False) -> None:
        patch = self.sel
        v = (e.value or "").strip()
        if v:
            err = bc.validate_param(kind, fld.kind, v)
        else:
            err = "required" if required else "empty: remove the entry instead"
        set_error(inp, err)
        ekey = (fld.name, patch, k)
        if err:
            self.errors[ekey] = err
            return
        self.errors.pop(ekey, None)
        if self.set_entry(fld, k, v):
            ref_v = fld.entries(patch).get(k)
            inp.classes(add="changed") if v != ref_v else inp.classes(remove="changed")

    def set_entry(self, fld: bc.BcField, k: str, v: str, rebuild: bool = False) -> bool:
        patch = self.sel
        d = dict(self.desired_of(fld, patch))
        d[k] = v
        ok = self._set(fld, patch, d)
        if ok and rebuild:
            self.draw_editor()
        return ok

    def add_entry(self, fld: bc.BcField, k: str) -> None:
        bt = self.types.get(self.desired_of(fld, self.sel).get("type", ""))
        kind = bt.kind_of(k) if bt else "text"
        self.set_entry(fld, k, bc.default_for(kind, fld.kind, k), rebuild=True)

    def remove_entry(self, fld: bc.BcField, k: str) -> None:
        patch = self.sel
        d = {kk: vv for kk, vv in self.desired_of(fld, patch).items() if kk != k}
        self.errors.pop((fld.name, patch, k), None)
        if self._set(fld, patch, d):
            self.draw_editor()

    def reset(self, fld: bc.BcField) -> None:
        patch = self.sel
        for key in [x for x in self.errors if x[0] == fld.name and x[1] == patch]:
            self.errors.pop(key)
        if self._set(fld, patch, dict(fld.entries(patch))):
            self.draw_editor()

    async def apply_to_others(self, fld: bc.BcField) -> None:
        patch = self.sel
        src = dict(self.desired_of(fld, patch))
        t = src.get("type", "")
        bt = self.types.get(t)
        shown = "; ".join(f"{k} {bc.summarize(v, 40)}" for k, v in src.items() if k != "type")
        with dialog_frame(f"Apply the {fld.name} condition to other patches", "content_copy", "560px") \
                as (dlg, body, foot):
            with body:
                ui.label(f"{fld.name} on {patch}: {t}" + (f" ({shown})" if shown else "")).classes("gf-note gf-mono")
                ui.label("The selected patches get the same type and entries (their own per-face values are "
                         "kept). Pending until Review & save.").classes("gf-note")
                boxes: dict[str, ui.checkbox] = {}
                for q in self.patches:
                    if q == patch:
                        continue
                    why = self.mode(fld, q)
                    if not why and t not in bc.allowed_types(self.types, fld.kind, self.mesh.get(q)):
                        why = f"{t} is not allowed on a {self.mesh.get(q)} patch"
                    cb = ui.checkbox(f"{q}  ({self._meta(q)})" + (f": {why}" if why else ""), value=False)\
                        .props("dense")
                    if why:
                        cb.disable()
                    boxes[q] = cb
            with foot:
                button("Cancel", lambda: dlg.submit(None))
                button("Apply", lambda: dlg.submit("ok"), primary=True)
        if await dlg != "ok":
            return
        n = 0
        for q, cb in boxes.items():
            if not cb.value:
                continue
            nd = {k: v for k, v in src.items() if not bc.is_nonuniform(v)}
            for k, v in self.desired_of(fld, q).items():
                if bc.is_nonuniform(v) and (bt is None or bt.allows(k)):
                    nd[k] = v
            for k, kind in (bt.required.items() if bt else []):
                nd.setdefault(k, bc.default_for(kind, fld.kind, k))
            if self._set(fld, q, nd):
                n += 1
        ui.notify(f"{fld.name}: the condition of {patch} applied to {n} patch{'es' if n != 1 else ''} (pending)")
        self.draw_editor()

    # -------------------------------------------------------------- overview
    def draw_overview(self) -> None:
        pend = bc.pending_by_patch(self.ctx.pending)
        head = "".join(f"<th>{esc(f.name)}</th>" for f in self.fields)
        rows = []
        for p in self.patches:
            cells = []
            for f in self.fields:
                d = self.desired_of(f, p) if f.reference and p in f.reference.patches else {}
                if not d:
                    cells.append(f"<td class='gf-muted'>{DASH}</td>")
                    continue
                extra = "; ".join(f"{k} {bc.summarize(v, 32)}" for k, v in d.items()
                                  if k != "type" and not bc.is_nonuniform(v))
                pending = f.name in pend.get(p, set())
                note = ""
                if pending and self._binary_files(f):
                    note = " <span class='st-warn' title='The solver reads the binary start-time file: this reaches " \
                           "the run when 0/ is rebuilt from initial/'>(initial/ only)</span>"
                cells.append(f"<td{' class=pend' if pending else ''}><span class='gf-mono'>{esc(d.get('type', '?'))}"
                             f"</span>{note}"
                             + (f"<br><span class='gf-muted gf-mono'>{esc(extra)}</span>" if extra else "") + "</td>")
            cls = " class='sel'" if p == self.sel else ""
            rows.append(f"<tr{cls}><td><span class='gf-mono'>{esc(p)}</span><br><span class='gf-muted'>"
                        f"{esc(self._meta(p))}</span></td>{''.join(cells)}</tr>")
        self.overview.clear()
        with self.overview:
            ui.html(f"<table class='gf-plain gf-bc-table'><tr><th>Patch</th>{head}</tr>{''.join(rows)}</table>",
                    sanitize=False)
            ui.label("Highlighted: pending changes (with the pending values). Click a patch on the left to edit it.")\
                .classes("gf-muted q-mt-xs").style("font-size:11px")
