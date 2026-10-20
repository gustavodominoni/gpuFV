"""Setup > Materials: phase properties (constant/physicalProperties.phase1
and .phase2) and interface/vaporisation properties (constant/phaseProperties).

The entries come from config.toml [[materials.phase]] / [[materials.interface]]
(label, unit, help, default_from). Only the number of a value is edited: a
dimension prefix ("[0 2 -1 0 0 0 0] 2e-06", "nu [0 2 -1 0 0] 2e-06") is kept
as written, and the pending value is the whole text (prefix + number). An
absent entry can be added by typing a value; an absent entry with a
default_from shows the value the solver uses instead ("= cp (1100)").
Changes are pending (file, key) -> text, saved like every Setup page:
Review & save (line-level diff, backup) or Save as new run.

Metal B (beamWeldFoam's second metal, adapter/metalb.py): a column after phase 1
(and in the interface table for the entries that can differ), "Add metal B"
(stages the new files, NEW_FILE) and "Remove metal B" (drops staged files or
stages DELETE_FILE), with metal B's checks in the Checks panel.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from nicegui import ui

from ..adapter import materials as mat
from ..adapter import metalb
from ..adapter.cases import unsupported_files
from ..adapter.foamdict import NEW_FILE, Entry, FoamDict, entry_comments
from ..config import MaterialSpec
from .common import DASH, banner, button, confirm, dialog_frame, esc, group, set_error, text_input
from .context import Ctx
from .shell import register
from .views_setup import _no_case, pending_bar

LEVEL_ICON = {"crit": ("error", "st-crit"), "warn": ("warning", "st-warn"), "": ("functions", "st-run")}


@dataclass
class Source:
    rel: str                                  # e.g. constant/physicalProperties.phase1
    doc: FoamDict | None
    comments: dict[str, str] = field(default_factory=dict)

    def top(self, key: str) -> Entry | None:
        """The top-level entry `key` (the last definition wins), or None."""
        if self.doc is None:
            return None
        e = self.doc.find(key)
        return e if e is not None and not e.parent else None

    def raw(self, key: str) -> str | None:
        e = self.top(key)
        if e is None:
            return None
        return " ".join(self.doc.raw(e).split()) if e.is_block else self.doc.raw(e)


def _load(ctx: Ctx, rel: str) -> Source:
    staged = ctx.pending.get((rel, NEW_FILE))
    if staged is not None:                                  # a file Add metal B stages, not yet saved
        return Source(rel, FoamDict(staged, ctx.case / rel), entry_comments(staged))
    try:
        text = (ctx.case / rel).read_bytes().decode("latin-1")
    except OSError:
        return Source(rel, None)
    return Source(rel, FoamDict(text, ctx.case / rel), entry_comments(text))


@dataclass
class Cell:
    src: Source
    spec: MaterialSpec
    raw: str | None          # the value in the file; None when the entry is absent
    prefix: str              # dimension prefix kept as written ('' for plain numbers)
    num: str                 # the number in the file ('' when absent)
    inp: ui.input
    from_a: tuple[str, str] | None = None    # metal B cell: (file, key) of metal A's value when absent


@register("materials", "Setup", "Materials", "science")
def materials(ctx: Ctx) -> None:
    if _no_case(ctx):
        return
    MaterialsPage(ctx).build()


class MaterialsPage:
    def __init__(self, ctx: Ctx) -> None:
        cfg = ctx.cfg
        self.ctx = ctx
        self.phase_rels = [str(p) for p in cfg.get("materials.phase_files", []) or []]
        self.b_rel = str(cfg.get("materials.metal_b_file") or "")
        self.b_label = str(cfg.get("materials.metal_b_label") or "Metal B")
        # metal B: the solver enables it by physicalProperties.metalB (pending changes included)
        self.b_on = bool(self.b_rel) and metalb.is_on(ctx.case, ctx.pending)
        labels = [str(x) for x in cfg.get("materials.phase_labels_two_metals" if self.b_on
                                           else "materials.phase_labels", []) or []]
        self.labels = [labels[i] if i < len(labels) else f"Phase {i + 1}" for i in range(len(self.phase_rels))]
        if self.b_on and self.phase_rels:                   # metal B right after phase 1
            self.phase_rels.insert(1, self.b_rel)
            self.labels.insert(1, self.b_label)
        self.iface_rel = str(cfg.get("materials.interface_file") or "")
        self.pspecs = cfg.materials("phase")
        self.ispecs = cfg.materials("interface")
        self.src = {rel: _load(ctx, rel) for rel in self.phase_rels + ([self.iface_rel] if self.iface_rel else [])}
        self.cells: dict[tuple[str, str], Cell] = {}
        self.chk_box: ui.element | None = None
        self.errors: dict[tuple[str, str], str] = {}

    # -------------------------------------------------------------- values
    def num_text(self, rel: str, key: str) -> str | None:
        """The number of an entry, pending edits included (None: absent/removed)."""
        k = (rel, key)
        raw = self.ctx.pending[k] if k in self.ctx.pending else self.src[rel].raw(key)
        sv = mat.split_value(raw)
        return sv[1] if sv else None

    def value(self, rel: str, key: str) -> float | None:
        t = self.num_text(rel, key) if rel in self.src else None
        return float(t) if t is not None else None

    # -------------------------------------------------------------- layout
    def build(self) -> None:
        ctx = self.ctx
        with ui.element("div").classes("gf-ws"):
            pending_bar(ctx)
            for w in unsupported_files(ctx.case, ctx.cfg):
                banner(w, "warning", "warn")
            banner("Only the numbers change: a dimension prefix such as [0 2 -1 0 0 0 0] stays as written, and so "
                   "does every other byte of the files. Review & save shows the line-level diff first and keeps a "
                   "backup; a read-only or running case takes the changes into a new run.", "info")
            with ui.row().classes("w-full no-wrap items-start").style("gap:10px"):
                with ui.element("div").style("flex:2.2 1 0;min-width:0;display:flex;flex-direction:column;gap:10px"):
                    self._metal_b_group()
                    self._phase_group()
                    self._iface_group()
                    self._other_group()
                with ui.element("div").style("flex:1 1 0;min-width:250px;display:flex;flex-direction:column;"
                                             "gap:10px"):
                    with group("Checks", "fact_check"):
                        self.chk_box = ui.element("div")
        self.refresh()

    def _desc(self, spec: MaterialSpec, rels: list[str]) -> str:
        if spec.help:
            return spec.help
        return next((self.src[r].comments[spec.key] for r in rels if spec.key in self.src[r].comments), "")

    # -------------------------------------------------------------- metal B
    def _metal_b_group(self) -> None:
        if not self.b_rel or not self.phase_rels:
            return
        ctx = self.ctx
        staged = metalb.PROPS in metalb.pending_new(ctx.pending)
        undo = metalb.PROPS in metalb.pending_deleted(ctx.pending)
        with group(self.b_label, "layers"):
            with ui.row().classes("w-full items-center no-wrap").style("gap:10px"):
                if self.b_on:
                    ui.icon("check_circle" if not staged else "edit_note").classes("st-good" if not staged else "st-warn")
                    ui.label(f"{self.b_label} is on: the solver reads {self.b_rel} and the field {metalb.ALPHA}; "
                             f"where {metalb.ALPHA} is 0 the metal is phase 1 (metal A)." if not staged else
                             f"{self.b_label} will be added when the changes are saved: {self.b_rel} starts with "
                             f"the values of {self.labels[0]}; replace them with the data of metal B.")\
                        .classes("gf-note").style("flex:1;min-width:0")
                    button(f"Remove {self.b_label}...", self.remove_metal_b, icon="layers_clear",
                           tip="Staged files are dropped; saved ones are deleted when you save (backup kept)")
                else:
                    ui.icon("layers").classes("st-run")
                    ui.label(f"Removing {self.b_label} is pending: the files go when the changes are saved."
                             if undo else
                             f"{self.b_label} is off: beamWeldFoam runs one metal. Adding it creates "
                             f"{self.b_rel} and {metalb.ALPHA} (0 everywhere: the plate regions of metal B come "
                             f"from Setup > Geometry & mesh).").classes("gf-note").style("flex:1;min-width:0")
                    button("Undo the removal" if undo else f"Add {self.b_label}...", self.add_metal_b,
                           icon="undo" if undo else "add", primary=not undo,
                           tip="Stage the new files; nothing is written before Review & save")

    def _changed(self) -> None:
        ctx = self.ctx
        if ctx.shell:
            ctx.shell.refresh_pending()
            ctx.shell.show(ctx.view)                       # rebuild: columns and checks change

    async def add_metal_b(self) -> None:
        ctx = self.ctx
        if metalb.PROPS in metalb.pending_deleted(ctx.pending):
            metalb.add(ctx.case, ctx.cfg, ctx.pending)
            self._changed()
            return
        st = metalb.stage_new(ctx.case, ctx.cfg)
        msg = (f"Stage {self.b_label}: the property file starts with the values of {self.labels[0]} (replace them "
               f"with metal B's), and {metalb.ALPHA} is 0 everywhere. Nothing is written before Review & save.")
        if st.notes:
            msg += "\n\n" + "\n".join(st.notes)
        if not await confirm(f"Add {self.b_label}", msg, ok_label="Add", details=sorted(st.files)):
            return
        for n in metalb.add(ctx.case, ctx.cfg, ctx.pending).notes:
            ctx.log("warning", n)
        self._changed()

    async def remove_metal_b(self) -> None:
        ctx = self.ctx
        staged = metalb.PROPS in metalb.pending_new(ctx.pending)
        alphas = [] if staged else metalb.alpha_files(ctx.case)
        with dialog_frame(f"Remove {self.b_label}", "layers_clear", "560px") as (dlg, body, foot):
            with body:
                if staged:
                    ui.label("Drop the staged metal B (its new files and the values typed into them).").classes("gf-note")
                else:
                    ui.label(f"{metalb.PROPS} is deleted when you save (a backup goes to .gpufv-ui/backups/); "
                             f"beamWeldFoam then runs one metal.").classes("gf-note")
                with_alpha = ui.checkbox(f"Also delete {', '.join(alphas)}" if alphas else
                                         f"Also delete {metalb.ALPHA}", value=bool(alphas))
                if not alphas:
                    with_alpha.set_visibility(False)
            with foot:
                button("Cancel", lambda: dlg.submit(None))
                button("Remove", lambda: dlg.submit("ok"), danger=True)
        if await dlg != "ok":
            return
        metalb.remove(ctx.case, ctx.pending, delete_alpha=bool(with_alpha.value))
        self._changed()

    def _phase_group(self) -> None:
        rels = self.phase_rels
        names = ", ".join(r.rsplit("/", 1)[-1] for r in rels)
        with group(f"Phase properties (constant/{names})", "science"):
            missing = [r for r in rels if self.src[r].doc is None]
            if missing:
                ui.label(f"Not found: {', '.join(missing)}").classes("gf-note st-warn")
            cols = ("minmax(190px,1.3fr) " + " ".join("minmax(100px,150px)" for _ in rels)
                    + " minmax(64px,auto) minmax(150px,2fr)")
            with ui.element("div").classes("gf-grid gf-mat").style(f"grid-template-columns:{cols}"):
                for h in ["Property", *self.labels, "Unit", "Description"]:
                    ui.label(h).classes("h")
                for spec in self.pspecs:
                    self._label(spec)
                    for rel in rels:
                        self._cell(rel, spec)
                    ui.label(spec.unit).classes("u")
                    ui.label(self._desc(spec, rels)).classes("desc")

    def _iface_group(self) -> None:
        rel = self.iface_rel
        if not rel:
            return
        with group(f"Interface and vaporisation ({rel})", "bubble_chart"):
            if self.src[rel].doc is None:
                ui.label(f"{rel} not found").classes("gf-note st-warn")
                return
            b = self.b_on and self.src[self.b_rel].doc is not None
            with ui.element("div").classes("gf-grid gf-mat").style(
                    "grid-template-columns:minmax(190px,1.3fr) minmax(100px,150px) "
                    + ("minmax(100px,150px) " if b else "") + "minmax(64px,auto) minmax(150px,2fr)"):
                heads = ("Property", self.labels[0] if b else "Value", *((self.b_label,) if b else ()),
                         "Unit", "Description")
                for h in heads:
                    ui.label(h).classes("h")
                for spec in self.ispecs:
                    self._label(spec)
                    self._cell(rel, spec)
                    if b:
                        if spec.metal_b:                   # absent in metal B's file: metal A's value is used
                            self._cell(self.b_rel, spec, from_a=(rel, spec.key))
                        else:
                            ui.label(DASH).classes("d")
                    ui.label(spec.unit).classes("u")
                    ui.label(self._desc(spec, [rel])).classes("desc")

    def _other_group(self) -> None:
        known = {r: {s.key for s in self.pspecs} for r in self.phase_rels}
        if self.b_on:                                       # metal B's own copies of the interface entries
            known[self.b_rel] |= {s.key for s in self.ispecs if s.metal_b}
        if self.iface_rel:
            known[self.iface_rel] = {s.key for s in self.ispecs}
        rels = list(known)
        keys: list[str] = []
        for r in rels:
            d = self.src[r].doc
            for e in d.entries if d else []:
                if not e.parent and e.keyword != "FoamFile" and e.keyword not in known[r] and e.keyword not in keys:
                    keys.append(e.keyword)
        heads = self.labels + (["Interface (phaseProperties)"] if self.iface_rel else [])
        with group("Other entries (read-only)", "visibility"):
            if all(self.src[r].doc is None for r in rels):
                ui.label("No material files found in this case.").classes("gf-note")
                return
            if not keys:
                ui.label("None: every entry of these files is in the tables above.").classes("gf-note")
                return
            rows = []
            for k in keys:
                vals = []
                for r in rels:
                    v = self.src[r].raw(k) if k not in known[r] else None
                    vals.append(f"<td class='gf-mono'>{esc(v) if v is not None else DASH}</td>")
                desc = next((self.src[r].comments[k] for r in rels if k in self.src[r].comments), "")
                rows.append(f"<tr><td class='gf-mono'>{esc(k)}</td>{''.join(vals)}<td>{esc(desc)}</td></tr>")
            ui.html("<table class='gf-plain'><tr><th>Entry</th>" + "".join(f"<th>{esc(h)}</th>" for h in heads)
                    + "<th>Description</th></tr>" + "".join(rows) + "</table>", sanitize=False)
            ui.label("Read by the solver as they are (e.g. viscosityModel constant, the phase names); edit them in "
                     "a terminal if needed.").classes("gf-muted q-mt-xs").style("font-size:11px")

    def _label(self, spec: MaterialSpec) -> None:
        with ui.element("div").classes("ax"):
            ui.label(spec.label)
            ui.label(spec.key).classes("k")
            if spec.default_from:
                ui.icon("help_outline").tooltip(f"Optional: when {spec.key} is not set, the solver uses "
                                                f"{spec.default_from}.")

    def _cell(self, rel: str, spec: MaterialSpec, from_a: tuple[str, str] | None = None) -> None:
        s = self.src[rel]
        if s.doc is None:
            ui.label(DASH).classes("d")
            return
        key = (rel, spec.key)
        e = s.top(spec.key)
        raw = s.raw(spec.key)
        sv = mat.split_value(raw) if raw is not None else ("", "")
        if sv is None or (e is not None and e.is_block):
            inp = text_input(raw or "")
            inp.disable()
            inp.tooltip(f"{rel}: {spec.key} {raw}\nNot a plain or dimensioned number: shown read-only.")
            return
        if rel == self.b_rel and sv[0]:
            # metal B's numbers are read as plain scalars (dict.lookup<scalar>): no dimension set
            inp = text_input(raw or "")
            inp.disable()
            inp.tooltip(f"{rel}: {spec.key} {raw}\nbeamWeldFoam reads metal B's values as plain numbers: shown "
                        f"read-only. Remove the dimensions in a terminal.")
            return
        prefix, num = sv
        shown = num
        if key in self.ctx.pending and self.ctx.pending[key] is not None:
            psv = mat.split_value(self.ctx.pending[key])
            shown = psv[1] if psv else str(self.ctx.pending[key])
        inp = text_input(shown, placeholder=num or "not set")
        tip = f"{rel}: {spec.key} {raw}" if raw is not None else f"{rel}: {spec.key} is not set; typing a value adds it"
        if prefix:
            tip += f"\nThe dimensions {prefix.strip()} are kept as written; only the number changes."
        inp.tooltip(tip)
        cell = Cell(s, spec, raw, prefix, num, inp, from_a)
        self.cells[key] = cell
        inp.on_value_change(lambda ev, c=cell: self.on_cell(ev, c))

    # -------------------------------------------------------------- events
    def on_cell(self, ev, c: Cell) -> None:
        ctx = self.ctx
        key = (c.src.rel, c.spec.key)
        v = (ev.value or "").strip()
        if not v:
            ctx.pending.pop(key, None)                  # empty: the file's value (or nothing) stays
            self.errors.pop(key, None)
            set_error(c.inp, "")
        elif not mat.is_number(v):
            self.errors[key] = "not a number"
            set_error(c.inp, "not a number")
            self.refresh()
            return
        else:
            self.errors.pop(key, None)
            set_error(c.inp, "")
            if c.num and float(v) == float(c.num):
                ctx.pending.pop(key, None)              # same number: the file's spelling stays
            else:
                ctx.pending[key] = c.prefix + v
        if ctx.shell:
            ctx.shell.refresh_pending()
        redraw = ctx.prefs.get("redraw_pending")
        if redraw:
            redraw()
        self.refresh()

    # -------------------------------------------------------------- derived
    def refresh(self) -> None:
        for key, c in self.cells.items():
            c.inp.classes(add="changed") if key in self.ctx.pending else c.inp.classes(remove="changed")
            if c.raw is None:
                ph = "not set"
                if c.from_a:
                    t = self.num_text(*c.from_a)
                    ph = f"= metal A ({t})" if t is not None else "= metal A"
                elif c.spec.default_from:
                    t = self.num_text(c.src.rel, c.spec.default_from)
                    ph = f"= {c.spec.default_from} ({t})" if t is not None else f"= {c.spec.default_from}"
                if c.inp.props.get("placeholder") != ph:
                    c.inp.props["placeholder"] = ph
        self._checks()

    def _checks(self) -> None:
        metal_rel = self.phase_rels[0] if self.phase_rels else ""
        metal = {s.key: self.value(metal_rel, s.key) for s in self.pspecs} if metal_rel in self.src else {}
        iface = {s.key: self.value(self.iface_rel, s.key) for s in self.ispecs} if self.iface_rel else {}
        out = mat.derived(metal, iface)
        ctx = self.ctx
        if self.b_on:
            bkeys = (*metalb.REQUIRED, *metalb.OPTIONAL_OWN, *metalb.FROM_METAL_A)
            b = {k: self.value(self.b_rel, k) for k in bkeys}
            sigma_given = (self.b_rel, "sigma") in ctx.pending or self.src[self.b_rel].top("sigma") is not None
            ok, start = metalb.start_field_ok(ctx.case, metalb.pending_new(ctx.pending))
            out += metalb.checks(b, iface, sigma_a_number=iface.get("sigma") is not None, sigma_given=sigma_given,
                                 alpha_ok=ok, start=start, rho_a=metal.get("rho"))
        else:
            gone = metalb.pending_deleted(ctx.pending)
            extra = metalb.alpha_without_props(ctx.case, metalb.pending_new(ctx.pending),
                                               props_removed=metalb.PROPS in gone, deleted=gone)
            if extra is not None:
                out.append(extra)
        probs = [d for d in out if d.level in ("crit", "warn")]
        info = [d for d in out if d.level not in ("crit", "warn")]
        self.chk_box.clear()
        with self.chk_box:
            who = f"{self.labels[0]} and {self.b_label}" if self.b_on and self.labels else \
                (self.labels[0] if self.labels else "Phase 1")
            ui.label(f"{who}, pending edits included; recomputed as you type.").classes("gf-muted")\
                .style("font-size:11px;margin-bottom:4px")
            with ui.element("div").classes("gf-checks"):
                if self.errors:
                    self._row("error", "st-crit", f"{len(self.errors)} value(s) marked in the tables are not "
                              f"numbers: they are not staged.")
                for d in probs:
                    icon, cls = LEVEL_ICON[d.level]
                    self._row(icon, cls, f"{d.label}: {d.value}. {d.help}".strip())
                if not probs and not self.errors:
                    self._row("check_circle", "st-good", "No inconsistency found (melting range, vaporisation "
                              "temperature, positive density, specific heat, conductivity and viscosity).")
                for d in info:
                    icon, cls = LEVEL_ICON[""]
                    self._row(icon, cls, f"{d.label}: {d.value}", d.help)

    @staticmethod
    def _row(icon: str, cls: str, text: str, tip: str = "") -> None:
        with ui.element("div").classes("row1") as r:
            ui.icon(icon).classes(cls)
            ui.label(text)
        if tip:
            r.tooltip(tip)
