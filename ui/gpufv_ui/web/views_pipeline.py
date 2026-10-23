"""Results › Filters & pipeline: the case's derived fields (time statistics,
rates of change) and regions, kept in ui/.runtime/pipelines (adapter/derived.py),
plus templates to reuse a pipeline on other runs. Derived fields appear in
Field preview, the 3-D view and Probes & plots like written fields."""

from __future__ import annotations

import threading
from typing import Any

from nicegui import run, ui

from ..adapter import derived as dv
from ..adapter.fields import scalar_fields_in, structured_grid, time_dirs
from ..adapter.selection import metal_temperatures
from .common import banner, button, group, text_input
from .context import Ctx
from .shell import register
from .views_results import UNITS

KIND_LABEL = {"temporal": "Time statistic", "ddt": "Rate of change", "region": "Region"}


def _num(v: Any) -> float | None:
    try:
        return float(str(v).strip())
    except (TypeError, ValueError):
        return None


@register("pipeline", "Results", "Filters & pipeline", "account_tree")
def pipeline_view(ctx: Ctx) -> None:
    if ctx.case is None:
        with ui.element("div").classes("gf-ws"):
            banner("No case selected: pick one in the title bar or in Workspace › Runs & cases.")
        return
    case = ctx.case
    g = structured_grid(case)
    tnames = [n for _, n in time_dirs(case)]
    latest = tnames[-1] if tnames else None
    written = scalar_fields_in(case / latest) if latest else []
    temps = metal_temperatures(case)
    pipe = dv.load(case)
    state: dict[str, Any] = {"edit": None, "auto_name": True, "auto_ddt": True}
    prog: dict[str, Any] = {"busy": False, "done": 0, "total": 0, "name": "", "cancel": threading.Event()}

    def field_options(exclude: str = "") -> list[str]:
        return [f for f in written + [i.name for i in pipe.fields()] if f != exclude]

    def persist(msg: str) -> None:
        dv.save(case, pipe)
        ctx.log("info", f"{case.name}: pipeline: {msg}")
        draw_list()

    with ui.element("div").classes("gf-ws"):
        ui.label("Derived fields and regions of this case. Derived fields appear in Field preview, the 3-D view "
                 "and Probes & plots next to the written fields; regions limit what those views show and integrate. "
                 "The case itself is never modified, so read-only and running cases can be analysed too.")\
            .classes("gf-note")
        if g is None:
            banner("This mesh is not a single structured block: coordinate conditions and some views are not "
                   "available.", "info", "warn")

        # ---------------------------------------------------------------- the pipeline
        with group("Pipeline of this case", "account_tree"):
            list_box = ui.element("div").classes("w-full")
            with ui.row().classes("items-center").style("gap:8px"):
                pbar = ui.element("div").classes("gf-progress").style("width:240px;display:none")
                with pbar:
                    pfill = ui.element("div").style("width:0%")
                plabel = ui.label("").classes("gf-muted")
                pstop = button("Cancel", lambda: prog["cancel"].set(), icon="stop")
                pstop.set_visibility(False)

        def status_of(it: dv.Item) -> str:
            if it.kind == "temporal":
                try:
                    k, n = dv.temporal_status(case, it, pipe)
                except (OSError, ValueError) as e:
                    return f"not available: {e}"
                if n == 0:
                    return "no written time in the range"
                return "computed" if k == n else (f"computed for {k} of {n} times" if k else "not computed yet")
            if it.kind == "ddt":
                return f"available at {len(dv.times_with(case, it.name, pipe))} times"
            return ""

        def draw_list() -> None:
            list_box.clear()
            with list_box:
                if not pipe.items:
                    ui.label("No filters yet: add a time statistic, a rate of change or a region below.")\
                        .classes("gf-muted")
                    return
                with ui.element("div").classes("gf-form").style("grid-template-columns:auto auto 1fr auto auto"):
                    for h in ("Name", "Type", "Definition", "Status", ""):
                        ui.label(h).classes("gf-muted").style("font-weight:600")
                    for it in pipe.items:
                        ui.label(it.name).classes("gf-mono")
                        ui.label(KIND_LABEL.get(it.kind, it.kind))
                        u = dv.unit(it.name, pipe, UNITS) if it.is_field else ""
                        ui.label(it.describe() + (f"  [{u}]" if u else "")).style("white-space:normal")
                        ui.label(status_of(it)).classes("gf-muted")
                        with ui.row().classes("no-wrap").style("gap:2px"):
                            if it.kind == "temporal":
                                button("Compute", lambda it=it: compute(it), icon="play_arrow",
                                       tip="Read the written times now (otherwise on first use)")
                            button("Edit", lambda it=it: edit(it), icon="edit")
                            button("Remove", lambda it=it: remove(it), icon="delete")

        async def compute(it: dv.Item) -> None:
            if prog["busy"]:
                ui.notify("A computation is already running", type="warning")
                return
            prog.update(busy=True, done=0, total=0, name=it.name, cancel=threading.Event())
            pbar.style("display:block")
            pstop.set_visibility(True)

            def cb(k: int, n: int) -> None:
                prog.update(done=k, total=n)
            try:
                await run.io_bound(dv.temporal, case, it, pipe, g.n_cells if g else None, cb, prog["cancel"])
                ui.notify(f"{it.name} computed", type="positive")
            except (OSError, ValueError) as e:
                ui.notify(f"{it.name}: {e}", type="warning" if "cancelled" in str(e) else "negative")
            finally:
                prog["busy"] = False
                pbar.style("display:none")
                pstop.set_visibility(False)
                plabel.text = ""
                draw_list()

        def poll() -> None:
            if prog["busy"]:
                n = prog["total"] or 1
                pfill.style(f"width:{100 * prog['done'] / n:.0f}%")
                plabel.text = f"{prog['name']}: {prog['done']} of {prog['total'] or '?'} times"
        ui.timer(0.5, poll)

        def remove(it: dv.Item) -> None:
            users = [o.name for o in pipe.items if o.is_field and o.params.get("source") == it.name]
            users += [o.name for o in pipe.regions()
                      if any(c.get("field") == it.name for c in o.params.get("conditions") or [])]
            if users:
                ui.notify(f"{it.name} is used by {', '.join(users)}: remove those first", type="warning")
                return
            dv.remove(pipe, it.id)
            persist(f"removed {it.name}")

        def edit(it: dv.Item) -> None:
            state["edit"] = it
            if it.kind == "temporal":
                t_src.set_options(field_options(it.name), value=it.params.get("source"))
                t_op.value = it.params.get("op", "max")
                t_thr.value = "" if it.params.get("threshold") is None else f"{it.params['threshold']:g}"
                t_from.value = it.params.get("t_from_name") or ""
                t_to.value = it.params.get("t_to_name") or ""
                state["auto_name"] = False
                t_name.value = it.name
                t_add.text = "Save changes"
            elif it.kind == "ddt":
                d_src.set_options(field_options(it.name), value=it.params.get("source"))
                d_scheme.value = it.params.get("scheme", "backward")
                state["auto_ddt"] = False
                d_name.value = it.name
                d_add.text = "Save changes"
            else:
                r_name.value = it.name
                r_comb.value = it.params.get("combine", "all")
                conds.clear()
                conds.extend(dict(c) for c in it.params.get("conditions") or [])
                draw_conds()
                r_add.text = "Save changes"
            ui.notify(f"Editing {it.name}: change the values below and save")

        def done_editing() -> None:
            state["edit"] = None
            t_add.text = d_add.text = r_add.text = "Add"

        def add_item(kind: str, name: str, params: dict[str, Any]) -> bool:
            old = state["edit"] if state["edit"] is not None and state["edit"].kind == kind else None
            it = dv.Item(old.id if old else dv.new_id(), kind, name.strip(), params)
            try:
                dv.validate_item(pipe, it, written)
            except dv.DerivedError as e:
                ui.notify(str(e), type="negative")
                return False
            dv.upsert(pipe, it)
            done_editing()
            persist(f"{'updated' if old else 'added'} {it.name}: {it.describe()}")
            return True

        # ---------------------------------------------------------------- time statistic
        with group("Time statistic (integrate over time)", "functions"):
            ui.label("A per-cell statistic of one field over a range of written times, e.g. the peak temperature, "
                     "the time spent above the solidus (liquid lifetime) or when each cell first melted. Uses the "
                     "written times only (trapezoid rule, linear crossings), so changes between writes are not "
                     "seen; gpuFV's own Tmax and fusionZone fields are exact per time step.").classes("gf-note")
            with ui.element("div").classes("gf-form"):
                ui.label("Field").classes("lbl")
                t_src = ui.select(field_options(), value=("Temperature" if "Temperature" in written else
                                                         (written[0] if written else None))).props("dense outlined options-dense").classes("gf-input")
                ui.label("").classes("unit")
                ui.label("").classes("orig")
                ui.label("Statistic").classes("lbl")
                t_op = ui.select(dv.TEMPORAL_OPS, value="max").props("dense outlined options-dense").classes("gf-input")
                ui.label("").classes("unit")
                ui.label("").classes("orig")
                t_thr_lbl = ui.label("Threshold").classes("lbl")
                t_thr = text_input(f"{temps['Tsolidus']:g}" if "Tsolidus" in temps else "")
                t_thr_unit = ui.label("").classes("unit")
                with ui.row().classes("orig items-center no-wrap").style("gap:2px") as t_thr_btns:
                    for k, lbl in (("Tsolidus", "Solidus"), ("Tliquidus", "Liquidus")):
                        if k in temps:
                            button(f"{lbl} {temps[k]:g} K", lambda v=temps[k]: set_thr(v))
                ui.label("From").classes("lbl")
                t_from = ui.select({"": "First written time", **{n: f"{n} s" for n in tnames}}, value="")\
                    .props("dense outlined options-dense").classes("gf-input")
                ui.label("").classes("unit")
                ui.label("").classes("orig")
                ui.label("To").classes("lbl")
                t_to = ui.select({"": "Latest written time (follows a running case)",
                                  **{n: f"{n} s" for n in tnames}}, value="").props("dense outlined options-dense").classes("gf-input")
                ui.label("").classes("unit")
                ui.label("").classes("orig")
                ui.label("Name").classes("lbl")
                t_name = text_input("")
                ui.label("").classes("unit")
                ui.label("").classes("orig")
            with ui.row().style("gap:8px"):
                t_add = button("Add", lambda: add_temporal(), icon="add", primary=True)
                button("Cancel edit", lambda: (done_editing(), refresh_temporal()), icon="close")

        def set_thr(v: float) -> None:
            t_thr.value = f"{v:g}"
            refresh_temporal()

        def temporal_default() -> str:
            op, src = t_op.value, t_src.value or "field"
            thr = _num(t_thr.value)
            base = f"{src}_{op}" + (f"_{thr:g}" if op in dv.THRESHOLD_OPS and thr is not None else "")
            if t_from.value or t_to.value:
                base += f"_{t_from.value or 'start'}-{t_to.value or 'latest'}"
            return base[:64]

        def refresh_temporal(_=None) -> None:
            needs = t_op.value in dv.THRESHOLD_OPS
            for el in (t_thr_lbl, t_thr, t_thr_unit, t_thr_btns):
                el.set_visibility(needs)
            t_thr_unit.text = dv.unit(t_src.value or "", pipe, UNITS)
            if state["auto_name"]:
                t_name.value = temporal_default()

        def on_name(_=None) -> None:
            state["auto_name"] = (t_name.value or "") in ("", temporal_default())

        for el in (t_src, t_op, t_from, t_to, t_thr):
            el.on_value_change(refresh_temporal)
        t_name.on("blur", on_name)
        refresh_temporal()

        def add_temporal() -> None:
            params: dict[str, Any] = {"source": t_src.value, "op": t_op.value,
                                      "t_from": float(t_from.value) if t_from.value else None,
                                      "t_to": float(t_to.value) if t_to.value else None,
                                      "t_from_name": t_from.value or None, "t_to_name": t_to.value or None}
            if t_op.value in dv.THRESHOLD_OPS:
                params["threshold"] = _num(t_thr.value)
            if add_item("temporal", t_name.value or temporal_default(), params):
                state["auto_name"] = True
                refresh_temporal()

        # ---------------------------------------------------------------- rate of change
        with group("Rate of change", "trending_up"):
            ui.label("∂f/∂t between written times, e.g. the heating and cooling rate dT/dt per cell. Backward: "
                     "(f(tₙ) − f(tₙ₋₁)) / Δt, available from the second write; central: between the neighbouring "
                     "writes.").classes("gf-note")
            with ui.element("div").classes("gf-form"):
                ui.label("Field").classes("lbl")
                d_src = ui.select(field_options(), value=("Temperature" if "Temperature" in written else
                                                         (written[0] if written else None))).props("dense outlined options-dense").classes("gf-input")
                ui.label("").classes("unit")
                ui.label("").classes("orig")
                ui.label("Difference").classes("lbl")
                d_scheme = ui.toggle({"backward": "Backward", "central": "Central"}, value="backward")\
                    .props("dense no-caps unelevated size=sm toggle-color=primary").style("font-size:11px")
                ui.label("").classes("unit")
                ui.label("").classes("orig")
                ui.label("Name").classes("lbl")
                d_name = text_input("")
                ui.label("").classes("unit")
                ui.label("").classes("orig")
            with ui.row().style("gap:8px"):
                d_add = button("Add", lambda: add_ddt(), icon="add", primary=True)
                button("Cancel edit", lambda: (done_editing(), refresh_ddt()), icon="close")

        def ddt_default() -> str:
            return f"ddt({d_src.value or 'field'})" + ("_central" if d_scheme.value == "central" else "")

        def refresh_ddt(_=None) -> None:
            if state["auto_ddt"]:
                d_name.value = ddt_default()

        d_src.on_value_change(refresh_ddt)
        d_scheme.on_value_change(refresh_ddt)
        d_name.on("blur", lambda _=None: state.__setitem__("auto_ddt", (d_name.value or "") in ("", ddt_default())))
        refresh_ddt()

        def add_ddt() -> None:
            if add_item("ddt", d_name.value or ddt_default(), {"source": d_src.value, "scheme": d_scheme.value}):
                state["auto_ddt"] = True
                refresh_ddt()

        # ---------------------------------------------------------------- regions
        conds: list[dict[str, Any]] = []
        with group("Region (threshold on fields and coordinates)", "filter_alt"):
            ui.label("Cells meeting conditions on any written or derived field and on the cell-centre coordinates "
                     "x, y, z (mm). Built-in regions: " + ", ".join(dv.BUILTIN_REGIONS) + ". Regions are evaluated "
                     "at each time (a region on Temperature follows the melt pool).").classes("gf-note")
            with ui.element("div").classes("gf-form"):
                ui.label("Name").classes("lbl")
                r_name = text_input("", placeholder="e.g. Hot metal")
                ui.label("").classes("unit")
                ui.label("").classes("orig")
                ui.label("Combine").classes("lbl")
                r_comb = ui.toggle({"all": "All (and)", "any": "Any (or)"}, value="all")\
                    .props("dense no-caps unelevated size=sm toggle-color=primary").style("font-size:11px")
                ui.label("").classes("unit")
                ui.label("").classes("orig")
            cond_box = ui.element("div").classes("w-full")
            with ui.row().style("gap:8px"):
                button("Add condition", lambda: (conds.append({"field": "alpha.phase1", "op": ">", "value": 0.5}),
                                                 draw_conds()), icon="add")
                r_add = button("Add", lambda: add_region(), icon="save", primary=True)
                button("Cancel edit", lambda: (done_editing(), conds.clear(), draw_conds()), icon="close")

        def draw_conds() -> None:
            cond_box.clear()
            opts = field_options() + list(dv.COORDS)
            with cond_box:
                if not conds:
                    ui.label("No condition: the region is all cells.").classes("gf-muted")
                for k, c in enumerate(conds):
                    with ui.row().classes("items-center no-wrap").style("gap:6px"):
                        f = ui.select(opts if c.get("field") in opts else opts + [c.get("field")],
                                      value=c.get("field")).props("dense outlined options-dense").classes("gf-input").style("min-width:180px")
                        op = ui.select(list(dv.COND_OPS), value=c.get("op", ">")).props("dense outlined options-dense").classes("gf-input")\
                            .style("width:100px")
                        v1 = text_input("" if c.get("value") is None else f"{c['value']:g}", width="110px")
                        v2 = text_input("" if c.get("value2") is None else f"{c['value2']:g}", width="110px")
                        v2.set_visibility(c.get("op") == "between")
                        unit = ui.label(" mm" if c.get("field") in dv.COORDS
                                        else dv.unit(c.get("field", ""), pipe, UNITS)).classes("gf-muted")

                        def upd(_=None, c=c, f=f, op=op, v1=v1, v2=v2, unit=unit) -> None:
                            c.update(field=f.value, op=op.value, value=_num(v1.value), value2=_num(v2.value))
                            v2.set_visibility(op.value == "between")
                            unit.text = " mm" if f.value in dv.COORDS else dv.unit(f.value or "", pipe, UNITS)
                        for el in (f, op, v1, v2):
                            el.on_value_change(upd)
                        button("", lambda k=k: (conds.pop(k), draw_conds()), icon="close", tip="Remove this condition")

        def add_region() -> None:
            clean = [{k: v for k, v in c.items() if v is not None} for c in conds]
            if add_item("region", r_name.value or "", {"conditions": clean, "combine": r_comb.value}):
                conds.clear()
                r_name.value = ""
                draw_conds()

        draw_conds()

        # ---------------------------------------------------------------- templates
        with group("Templates (reuse on other runs)", "bookmarks"):
            ui.label("Save this pipeline under a name and apply it to other cases; items whose source field is "
                     "not written in the other case are skipped.").classes("gf-note")
            with ui.row().classes("items-center").style("gap:8px"):
                tpl_name = text_input("", placeholder="Template name", width="220px")
                button("Save as template", lambda: save_tpl(), icon="bookmark_add")
                ui.label("Template").classes("gf-muted")
                tpl_sel = ui.select(dv.templates(), value=None).props("dense outlined options-dense")\
                    .classes("gf-input").style("min-width:220px")
                button("Apply to this case", lambda: apply_tpl(), icon="playlist_add")

        def save_tpl() -> None:
            if not pipe.items:
                ui.notify("The pipeline is empty", type="warning")
                return
            try:
                dv.save_template((tpl_name.value or "").strip(), pipe)
            except dv.DerivedError as e:
                ui.notify(str(e), type="negative")
                return
            tpl_sel.set_options(dv.templates(), value=(tpl_name.value or "").strip())
            ui.notify(f"Template {tpl_name.value} saved", type="positive")

        def apply_tpl() -> None:
            if not tpl_sel.value:
                ui.notify("Choose a template", type="warning")
                return
            try:
                added, notes = dv.apply_template(tpl_sel.value, pipe, written)
            except dv.DerivedError as e:
                ui.notify(str(e), type="negative")
                return
            persist(f"applied template {tpl_sel.value}: {added} item(s) added")
            ui.notify(f"{added} item(s) added" + (": " + "; ".join(notes) if notes else ""),
                      type="positive" if added else "warning", multi_line=True)
            t_src.set_options(field_options(), value=t_src.value)
            d_src.set_options(field_options(), value=d_src.value)

        draw_list()
