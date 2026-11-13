"""Setup views: case overview and the safe settings editor.

Edits are staged as "pending" (file, dictionary path, value text; None
removes the entry) and only written after a diff review, line by line, into
a writable case; for the reference case or a running case they can only go
into a new run copy. pending_bar and _no_case are shared with the
Materials (views_materials.py) and Boundary conditions (views_boundary.py)
pages.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from nicegui import ui

from ..adapter import heat_model as hm
from ..adapter import metalb
from ..adapter import power_curve as pc
from ..adapter import speed_options as so
from ..adapter.cases import controldict_summary, disk_usage, readonly_reason
from ..adapter.foamdict import DictEditError, FoamDict
from ..adapter.launcher import env_from_run_sh, render_run_sh
from ..config import SettingSpec
from . import actions, charts, cooling_ui
from .common import (DASH, banner, button, code_block, esc, fage, fbytes, group, kv, set_error, status_html, text_input,
                     win_path)
from .context import Ctx
from .shell import register


def _no_case(ctx: Ctx) -> bool:
    if ctx.case is None:
        with ui.element("div").classes("gf-ws"):
            banner("No case selected. Pick one in the title bar or in Workspace › Runs & cases.")
        return True
    return False


def _load(ctx: Ctx, rel: str) -> FoamDict | None:
    try:
        return FoamDict.from_file(ctx.case / rel)
    except OSError:
        return None


def _is_number(v: str) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def pending_bar(ctx: Ctx) -> None:
    """Shown at the top of every setup view."""
    box = ui.element("div")

    def draw() -> None:
        box.clear()
        n = len(ctx.pending)
        ro = ctx.readonly_reason()
        with box:
            if ro:
                banner(f"Read-only: this case is {ro}. Changes stay pending; apply them to a copy with "
                       f"Save as new run.", "lock", "warn")
            if n:
                # boundary edits go into initial/ and 0/ alike: listed once
                texts = list(dict.fromkeys(actions.pending_text(f, p, v, short=True)
                                           for (f, p), v in ctx.pending.items()))
                with ui.element("div").classes("gf-banner warn"):
                    ui.icon("edit_note").classes("st-warn")
                    ui.label(f"{n} pending change{'s' if n != 1 else ''}: " + ", ".join(texts[:6])
                             + (" ..." if len(texts) > 6 else "")).style("min-width:0;overflow-wrap:anywhere")\
                        .tooltip("\n".join(actions.pending_text(f, p, v) for (f, p), v in ctx.pending.items()))
                    ui.space()
                    b = button("Review & save...", lambda: actions.review_and_save(ctx), icon="difference", primary=True,
                               tip="Show the line-level diff, then write (backup kept)")
                    if ro:
                        b.disable()
                    button("Save as new run...", lambda: actions.new_run_dialog(ctx), icon="add_circle_outline",
                           tip="Copy the case with these changes applied")
                    button("Discard", discard, icon="undo")

    def discard() -> None:
        ctx.pending.clear()
        if ctx.shell:
            ctx.shell.show(ctx.view)

    draw()
    ctx.prefs["redraw_pending"] = draw


def settings_form(ctx: Ctx, specs: list[SettingSpec], *, on_change=None) -> None:
    docs: dict[str, FoamDict | None] = {}
    with ui.element("div").classes("gf-form"):
        for h in ("Setting", "Value", "Unit", "In the file"):
            ui.label(h).classes("gf-muted").style("font-size:11px;font-weight:600")
        for s in specs:
            if s.file not in docs:
                docs[s.file] = _load(ctx, s.file)
            doc = docs[s.file]
            lk = doc.lookup(s.path) if doc else None
            cur = lk.value if lk else None
            key = (s.file, s.path)
            pend = ctx.pending.get(key)
            removed = key in ctx.pending and pend is None
            with ui.element("div").classes("lbl"):
                ui.label(s.label)
                ui.icon("help_outline").tooltip(f"{s.help}\n{s.file}: {s.path}".strip())
            inp = text_input(pend if pend is not None else ("" if removed else (cur or "")),
                             placeholder="(removed)" if removed else "not set")
            if key in ctx.pending:
                inp.classes("pending")
            ui.label(s.unit or "").classes("unit")
            note = cur if cur is not None else "not set"
            if lk and lk.inherited_from:
                note += f"  (from {lk.inherited_from})"
            if doc is None:
                note = f"{s.file} not found"
            ui.label(note).classes("orig")

            def changed(e, s=s, key=key, cur=cur, inp=inp) -> None:
                v = (e.value or "").strip()
                if v == (cur or "") or v == "":
                    ctx.pending.pop(key, None)
                    inp.classes(remove="pending")
                    set_error(inp, "")
                else:
                    if s.kind == "number" and not _is_number(v):
                        set_error(inp, "not a number")
                        return
                    try:
                        FoamDict.validate_value(v)
                    except DictEditError as err:
                        set_error(inp, str(err)[:60])
                        return
                    set_error(inp, "")
                    ctx.pending[key] = v
                    inp.classes(add="pending")
                if ctx.shell:
                    ctx.shell.refresh_pending()
                redraw = ctx.prefs.get("redraw_pending")
                if redraw:
                    redraw()
                if on_change:
                    on_change()
            inp.on_value_change(changed)


def _specs(ctx: Ctx, group_name: str) -> list[SettingSpec]:
    return [s for s in ctx.cfg.settings if s.group == group_name]


# ---------------------------------------------------------------------- overview
@register("overview", "Case", "Overview", "info")
def overview(ctx: Ctx) -> None:
    if _no_case(ctx):
        return
    info = ctx.info
    with ui.element("div").classes("gf-ws"):
        with ui.row().classes("items-center").style("gap:10px"):
            ui.label(info.name).style("font-size:16px;font-weight:600")
            ui.html(status_html(info.status), sanitize=False)
            ui.label(info.status.detail).classes("gf-muted")
        with ui.row().classes("w-full no-wrap items-start").style("gap:10px"):
            with ui.element("div").style("flex:1;min-width:0"):
                with group("Location", "folder"):
                    kv([("WSL path", str(info.path)), ("Windows path", win_path(info.path, ctx.distro)),
                        ("Root", info.root.label if info.root else DASH),
                        ("Access", "read-only: " + ctx.readonly_reason() if ctx.readonly_reason() else "writable")])
                    with ui.row().classes("q-mt-sm").style("gap:6px"):
                        button("Copy Windows path", lambda: actions.copy_path(ctx, True), icon="content_copy")
                        button("Show in Explorer", lambda: actions.open_explorer(ctx), icon="folder")
                        button("Open in ParaView", lambda: actions.open_paraview(ctx), icon="view_in_ar")
            with ui.element("div").style("flex:1;min-width:0"):
                cd = controldict_summary(info.path)
                with group("Time control (system/controlDict)", "schedule"):
                    kv([("End time", f"{cd.get('endTime') or DASH} s"),
                        ("Write interval", f"{cd.get('writeInterval') or DASH} s ({cd.get('writeControl') or DASH})"),
                        ("Max Courant", f"{cd.get('maxCo') or DASH} (interface {cd.get('maxAlphaCo') or DASH})"),
                        ("Max time step", f"{cd.get('maxDeltaT') or DASH} s"),
                        ("Start from", cd.get("startFrom") or DASH),
                        ("Write format", cd.get("writeFormat") or DASH)])
        with ui.row().classes("w-full no-wrap items-start").style("gap:10px"):
            with ui.element("div").style("flex:1;min-width:0"):
                with group("Written times", "history"):
                    t = info.times
                    kv([("Count", str(len(t))), ("First", f"{t[0][1]} s" if t else DASH),
                        ("Latest", f"{t[-1][1]} s" if t else DASH), ("Last activity", fage(info.last_activity))])
            with ui.element("div").style("flex:1;min-width:0"):
                with group("Disk", "storage"):
                    size_lbl = ui.label("computing...").classes("gf-note")

                    async def size() -> None:
                        from nicegui import run
                        n = await run.io_bound(disk_usage, info.path)
                        size_lbl.text = f"{fbytes(n)} (case folder, all written times included)"
                    ui.timer(0.1, size, once=True)


# ---------------------------------------------------------------------- general
@register("general", "Setup", "General", "schedule")
def general(ctx: Ctx) -> None:
    if _no_case(ctx):
        return
    with ui.element("div").classes("gf-ws"):
        pending_bar(ctx)
        with group("Time control and output (system/controlDict)", "schedule"):
            settings_form(ctx, _specs(ctx, "general"))
        cd = controldict_summary(ctx.case)
        with group("Other controlDict entries (read-only)", "visibility"):
            kv([(k, v or DASH) for k, v in cd.items() if k not in {s.path for s in _specs(ctx, "general")}])


# Setup › Materials and Setup › Boundary conditions: views_materials.py, views_boundary.py


# ---------------------------------------------------------------------- heat source
POWER_MODES = {"const": "Constant, then ramp down at tshift (beamWeldFoam)", "curve": "Power curve (gpuFV)"}


def _curve_state(ctx: Ctx) -> tuple[str, list[tuple[float, float]], str]:
    """(mode 'const' | 'curve' | 'other', points, the entry's text) of MELTING/HS_Q_profile: the pending edit if
    there is one (None: removed), else the file."""
    key = (pc.FILE, pc.PATH)
    if key in ctx.pending:
        text = ctx.pending[key]
    else:
        d = _load(ctx, pc.FILE)
        lk = d.lookup(pc.PATH) if d else None
        text = lk.value if lk else None
    got = pc.parse(text)
    if got is None:
        return "const", [], ""
    kind, pts = got
    return ("curve", pts, text or "") if kind in ("table", "constant") and pts else ("other", [], text or "")


@register("heat_source", "Setup", "Heat source", "flare")
def heat_source(ctx: Ctx) -> None:
    if _no_case(ctx):
        return
    mode0, pts0, other_text = _curve_state(ctx)
    cs: dict = {"mode": mode0, "pts": list(pts0)}
    with ui.element("div").classes("gf-ws"):
        pending_bar(ctx)
        chart_box = ui.element("div")
        with group("Moving Gaussian beam (system/fvSolution, MELTING)", "flare"):
            settings_form(ctx, _specs(ctx, "heat_source"), on_change=lambda: draw())
        with group("Heat-source model (system/fvSolution, MELTING HS_model)", "blur_on"):
            heat_model_form(ctx)
        with group("Beam power over time (MELTING HS_Q_profile)", "show_chart"):
            opts = dict(POWER_MODES)
            if mode0 == "other":
                opts["other"] = "Other Function1 (as in the file)"
            mode_tg = ui.toggle(opts, value=mode0).props("dense no-caps unelevated size=sm toggle-color=primary")\
                .style("font-size:11.5px")
            other_box = ui.element("div")
            with other_box:
                ui.label("The file defines HS_Q_profile as a Function1 this page cannot draw; it stays as it is unless "
                         "you choose another mode:").classes("gf-note")
                ui.label(f"HS_Q_profile {other_text};").classes("gf-mono").style("font-size:11px;"
                                                                                 "overflow-wrap:anywhere")
            const_box = ui.label("Q = HS_Q until tshift, then max(HS_Q - Q_ramp_rate·(t - tshift), 0), as "
                                 "beamWeldFoam does: the fields above. No HS_Q_profile entry.").classes("gf-note")
            curve_box = ui.element("div").style("display:flex;flex-direction:column;gap:6px")
            with curve_box:
                ui.label(pc.CPU_NOTE + " gpuFV still needs HS_Q, Q_ramp_rate and tshift (tshift still starts the "
                         "focus shift).").classes("gf-note")
                with ui.row().classes("items-end").style("gap:8px;flex-wrap:wrap"):
                    ui.label("Shape").style("font-weight:600;font-size:12px")
                    shape_in = {}
                    for k, lbl, tip in (("start", "Ramp start [ms]", "When the power starts rising"),
                                        ("up", "Ramp-up [ms]", "Time to reach the peak; 0 = instant (1 µs)"),
                                        ("peak", "Peak power [W]", "Absorbed power, like HS_Q"),
                                        ("off", "Laser off at [ms]", "When the ramp down starts"),
                                        ("down", "Ramp-down [ms]", "Time from the peak to 0; 0 = instant cut-off "
                                                                   "(1 µs)")):
                        with ui.element("div").style("display:flex;flex-direction:column;gap:1px"):
                            ui.label(lbl).classes("gf-muted").style("font-size:10.5px")
                            shape_in[k] = text_input("", width="96px")
                            shape_in[k].tooltip(tip)
                    custom_lbl = ui.label("custom curve: edit the points").classes("st-warn")\
                        .style("font-size:11px")
                    hsq_btn = button("Set HS_Q = peak", icon="sync_alt",
                                     tip="HS_Q is not used while the curve is on, but gpuFV still needs it: the peak "
                                         "keeps the old field sensible")
                with ui.expansion("Edit points (time [ms], power [W])").props("dense").classes("gf-expand"):
                    # drag-and-drop editor (static/gf_curve.js); the table below is the same points
                    ed_box = ui.element("div").classes("gf-chart-box").style("height:260px;width:100%")
                    ui.label("Drag a point (Shift: power only, Ctrl: time only) · double-click: add a point · "
                             "right-click a point: remove it · wheel: zoom the time axis (Shift+wheel: power) · drag "
                             "the background: pan · Fit: the whole curve. The dashed ends are held: gpuFV keeps the "
                             "first and last values outside the table.").classes("gf-note").style("font-size:10.5px")
                    rows_box = ui.element("div").style("display:flex;flex-direction:column;gap:2px")
                    with ui.row().classes("items-center").style("gap:6px;margin-top:4px"):
                        add_btn = button("Add point", icon="add", tip="A point after the last one")
                    ui.label("Paste rows 'time [ms], power [W]' (commas, semicolons, tabs or spaces; a header is "
                             "skipped), or import a .csv:").classes("gf-note")
                    paste = ui.textarea(placeholder="0, 0\n5, 1500\n170, 1500\n172, 0")\
                        .props("dense outlined autogrow").classes("w-full gf-mono").style("font-size:11px")
                    with ui.row().classes("items-center").style("gap:6px"):
                        use_btn = button("Use these rows", icon="check", tip="Replace the points by the pasted rows")
                        ui.upload(label="Import CSV", auto_upload=True, on_upload=lambda e: on_upload(e))\
                            .props("dense flat accept=.csv,.txt max-files=1").style("max-width:260px")
                msgs = ui.element("div").style("display:flex;flex-direction:column;gap:1px")
        with chart_box:
            with ui.row().classes("w-full no-wrap").style("gap:6px;height:220px"):
                b1 = ui.element("div").classes("gf-chart-box").style("flex:1")
                b2 = ui.element("div").classes("gf-chart-box").style("flex:1")
            facts = ui.label("").classes("gf-note")

    ed_id = f"c{ed_box.id}"

    def push_editor() -> None:
        """The points (ms, W) and endTime into the drag-and-drop editor (loads static/gf_curve.js once)."""
        if cs["mode"] != "curve":
            return
        pts = json.dumps([[round(t * 1e3, 9), q] for t, q in cs["pts"]])
        ui.run_javascript("(async () => { if (!window.gfCurve) { await new Promise((ok, err) => { "
                          "const s = document.createElement('script'); "
                          f"s.src = '/gpufv_vol/gf_curve.js?v={int(time.time() // 60)}'; s.onload = ok; "
                          "s.onerror = err; document.head.append(s); }); } "
                          f"gfCurve.set('{ed_id}', {pts}, {end_time() * 1e3}); }})()")

    def on_drag(e) -> None:
        a = e.args if isinstance(e.args, dict) else {}
        if a.get("id") != ed_id or not isinstance(a.get("pts"), list):
            return
        try:
            cs["pts"] = [(float(t) / 1e3, float(q)) for t, q in a["pts"]]
        except (TypeError, ValueError):
            return
        fill_shape(pc.shape_of(cs["pts"]))
        stage()
        draw_rows()

    ui.on("gf_curve", on_drag)

    def refresh_pending() -> None:
        if ctx.shell:
            ctx.shell.refresh_pending()
        redraw = ctx.prefs.get("redraw_pending")
        if redraw:
            redraw()

    def file_text() -> str | None:
        d = _load(ctx, pc.FILE)
        lk = d.lookup(pc.PATH) if d else None
        return lk.value if lk else None

    def ms(x: float) -> str:
        return pc.fmt_num(round(x * 1e3, 9))

    def defaults() -> pc.Shape:
        q, rate, ts = val("MELTING/HS_Q") or 0.0, val("MELTING/Q_ramp_rate") or 0.0, val("MELTING/tshift")
        return pc.Shape(0.0, 0.0, q, ts if ts is not None else end_time(), q / rate if rate > 0 and q > 0 else 0.0)

    def fill_shape(sh: pc.Shape | None) -> None:
        custom_lbl.set_visibility(sh is None)
        if sh is None:
            return
        cs["sync"] = True
        try:
            for k in ("start", "up", "off", "down"):
                shape_in[k].value = ms(getattr(sh, k))
            shape_in["peak"].value = pc.fmt_num(sh.peak)
        finally:
            cs["sync"] = False

    def from_shape(_=None) -> None:
        if cs.get("sync"):
            return
        try:
            v = {k: float(str(w.value).strip()) for k, w in shape_in.items()}
        except ValueError:
            show_msgs(["the shape needs numbers in all five fields"], [])
            return
        cs["pts"] = pc.Shape(v["start"] * 1e-3, v["up"] * 1e-3, v["peak"], v["off"] * 1e-3,
                             v["down"] * 1e-3).points()
        custom_lbl.set_visibility(False)
        stage()
        draw_rows()

    def draw_rows() -> None:
        rows_box.clear()
        with rows_box:
            for k, (t, q) in enumerate(cs["pts"]):
                with ui.row().classes("no-wrap items-center").style("gap:4px"):
                    ui.label(f"{k + 1}").classes("gf-muted").style("font-size:11px;width:16px")
                    ti = text_input(ms(t), placeholder="time [ms]", width="110px")
                    qi = text_input(pc.fmt_num(q), placeholder="power [W]", width="110px")
                    rm = ui.button(icon="close").props("flat dense round size=xs").tooltip("Remove this point")
                ti.on_value_change(lambda e, k=k: edit(k, 0, e.value))
                qi.on_value_change(lambda e, k=k: edit(k, 1, e.value))
                rm.on_click(lambda k=k: remove(k))

    def edit(k: int, col: int, text: str) -> None:
        try:
            x = float(str(text).strip())
        except ValueError:
            show_msgs([f"point {k + 1}: '{text}' is not a number"], [])
            return
        if k >= len(cs["pts"]):
            return
        t, q = cs["pts"][k]
        cs["pts"][k] = (x * 1e-3, q) if col == 0 else (t, x)
        sh = pc.shape_of(cs["pts"])
        fill_shape(sh)
        stage()

    # in every handler stage() (which pushes the points to the chart editor) runs BEFORE draw_rows(): draw_rows
    # deletes the table's buttons, and NiceGUI refuses JavaScript from the handler of a deleted button (the ✕)
    def remove(k: int) -> None:
        if 0 <= k < len(cs["pts"]):
            del cs["pts"][k]
        fill_shape(pc.shape_of(cs["pts"]))
        stage()
        draw_rows()

    def add_point() -> None:
        t, q = cs["pts"][-1] if cs["pts"] else (0.0, 0.0)
        cs["pts"].append((t + 1e-3 if cs["pts"] else 0.0, 0.0 if cs["pts"] else q))
        fill_shape(pc.shape_of(cs["pts"]))
        stage()
        draw_rows()

    def use_rows(text: str) -> None:
        try:
            cs["pts"] = pc.parse_csv(text)
        except pc.CurveError as e:
            show_msgs([str(e)], [])
            return
        fill_shape(pc.shape_of(cs["pts"]))
        stage()
        draw_rows()

    async def on_upload(e) -> None:
        f = getattr(e, "file", None)
        try:
            data = (await f.read()) if f is not None else e.content.read()
        except Exception as err:          # an unreadable upload only shows its error
            show_msgs([f"import failed: {err}"], [])
            return
        use_rows(data.decode("utf-8", errors="replace") if isinstance(data, bytes) else str(data))

    def show_msgs(errors: list[str], warnings: list[str]) -> None:
        msgs.clear()
        with msgs:
            for m in errors:
                ui.label("✖ " + m).classes("st-crit").style("font-size:11.5px")
            for m in warnings:
                ui.label("⚠ " + m).classes("st-warn").style("font-size:11.5px")

    def start_time() -> float:
        d = _load(ctx, "system/controlDict")
        v = d.get_float("startTime") if d else None
        return v if v is not None else 0.0

    def check() -> pc.Check:
        return pc.validate(cs["pts"], end_time() or None, start_time())

    def stage() -> None:
        """The curve (or its removal) as a pending edit; a curve with errors is not staged."""
        key = (pc.FILE, pc.PATH)
        cur = file_text()
        if cs["mode"] == "const":
            if cur is not None:
                ctx.pending[key] = None
            else:
                ctx.pending.pop(key, None)
            show_msgs([], [])
        elif cs["mode"] == "curve":
            c = check()
            show_msgs(c.errors, c.warnings)
            if not c.errors:
                text = pc.format_table(cs["pts"])
                same = cur is not None and pc.parse(cur) == ("table", [tuple(p) for p in cs["pts"]])
                if same:
                    ctx.pending.pop(key, None)
                else:
                    ctx.pending[key] = text
        else:                                   # other: as in the file
            ctx.pending.pop(key, None)
        hsq_btn.set_visibility(cs["mode"] == "curve" and bool(cs["pts"])
                               and abs(pc.peak(cs["pts"]) - (val("MELTING/HS_Q") or 0.0)) > 1e-9)
        refresh_pending()
        draw()
        push_editor()

    def on_mode(e) -> None:
        cs["mode"] = e.value
        new = e.value == "curve" and not cs["pts"]
        if new:
            cs["pts"] = defaults().points()
            fill_shape(pc.shape_of(cs["pts"]))
        show_mode()
        stage()
        if new:
            draw_rows()

    def show_mode() -> None:
        other_box.set_visibility(cs["mode"] == "other")
        const_box.set_visibility(cs["mode"] == "const")
        curve_box.set_visibility(cs["mode"] == "curve")

    def set_hsq() -> None:
        ctx.pending[("system/fvSolution", "MELTING/HS_Q")] = pc.fmt_num(pc.peak(cs["pts"]))
        refresh_pending()
        if ctx.shell:
            ctx.shell.show(ctx.view)            # the settings form shows the staged HS_Q

    def end_time() -> float:
        cd = controldict_summary(ctx.case)
        try:
            return float((cd.get("endTime") or "0").split()[0])
        except ValueError:
            return 0.0

    def val(path: str) -> float | None:
        key = ("system/fvSolution", path)
        if key in ctx.pending:
            p = ctx.pending[key]
            try:
                return float(p) if p is not None else None     # None: entry removed
            except ValueError:
                return None
        d = _load(ctx, "system/fvSolution")
        return d.get_float(path) if d else None

    def draw() -> None:
        q, v, lg = val("MELTING/HS_Q"), val("MELTING/HS_velocity"), val("MELTING/HS_lg")
        rate, ts = val("MELTING/Q_ramp_rate") or 0.0, val("MELTING/tshift")
        end = end_time()
        curve = cs["mode"] == "curve" and len(cs["pts"]) >= 2 and not check().errors
        if not end or v is None or lg is None or (q is None and not curve):
            facts.text = ""
            return
        n = 200
        tt = [end * k / n for k in range(n + 1)]
        t_end = None
        if curve:
            pts = cs["pts"]
            tt = sorted(set(tt) | {t for t, _ in pts if 0 <= t <= end})      # the corners exact
            qq = [[t * 1e3, pc.q_at(pts, t)] for t in tt]
            t_end = pc.power_end(pts)
            e = pc.energy(pts, end, 0.0)
            facts.text = (f"Power curve: energy delivered {e:.4g} J over 0 … {ms(end)} ms · peak {pc.peak(pts):g} W · "
                          + (f"laser off at {ms(t_end)} ms" if t_end is not None
                             else f"never off: the last point is {pts[-1][1]:g} W"))
        else:
            ts_v = ts if ts is not None else float("inf")
            qq = [[t * 1e3, q if t <= ts_v else max(q - rate * (t - ts_v), 0.0)] for t in tt]
            facts.text = ""
        zz = [[t * 1e3, (v * t + lg) * 1e3] for t in tt]
        for box, name, data, yname, slot in ((b1, "Beam power Q", qq, "Q [W]", 1),
                                             (b2, "Beam centre z", zz, "z [mm]", 0)):
            o = charts.line_options(ctx.dark, [(name, data)], x_name="Simulated time [ms]", y_name=yname,
                                    slots=[slot], zoom=False, legend=False)
            o["series"][0]["showSymbol"] = False
            if curve and box is b1:            # the points themselves
                o["series"].append({"type": "scatter", "name": "points", "symbolSize": 7,
                                    "color": o["series"][0]["color"],
                                    "data": [[t * 1e3, p] for t, p in cs["pts"] if 0 <= t <= end]})
            if curve and box is b2 and t_end is not None and t_end <= end:
                zl = (v * t_end + lg) * 1e3
                o["series"][0]["markLine"] = {
                    "silent": True, "symbol": "none", "lineStyle": {"type": "dashed"},
                    "label": {"formatter": f"power ends: z = {zl:.3g} mm", "fontSize": 10,
                              "position": "insideEndTop"},
                    "data": [{"xAxis": t_end * 1e3}]}
            box.clear()
            with box:
                ui.label(f"{name} over the run (values below, pending changes included)").classes("cap")
                ui.echart(o).classes("gf-chart")

    for w in shape_in.values():
        w.on("keydown.enter", from_shape)
        w.on("blur", from_shape)
    add_btn.on_click(add_point)
    use_btn.on_click(lambda: use_rows(paste.value or ""))
    hsq_btn.on_click(set_hsq)
    mode_tg.on_value_change(on_mode)
    show_mode()
    fill_shape(pc.shape_of(cs["pts"]) if cs["pts"] else defaults())
    if not cs["pts"]:
        custom_lbl.set_visibility(False)
    draw_rows()
    if cs["mode"] == "curve":
        c = check()
        show_msgs(c.errors, c.warnings)
    hsq_btn.set_visibility(cs["mode"] == "curve" and bool(cs["pts"])
                           and abs(pc.peak(cs["pts"]) - (val("MELTING/HS_Q") or 0.0)) > 1e-9)
    draw()
    ui.timer(0.1, push_editor, once=True)


# ---------------------------------------------------------------------- solution controls
@register("controls", "Setup", "Solution controls", "functions")
def controls(ctx: Ctx) -> None:
    if _no_case(ctx):
        return
    with ui.element("div").classes("gf-ws"):
        pending_bar(ctx)
        with group("Linear-solver tolerances (system/fvSolution, solvers)", "rule"):
            with ui.row().classes("items-center q-mb-sm").style("gap:6px"):
                ui.label("Presets:").classes("gf-muted")
                for p in ctx.cfg.presets:
                    button(p.name, lambda p=p: apply_preset(p), icon="bolt", tip=p.description)
            settings_form(ctx, _specs(ctx, "tolerances"))
        with group("Algorithm controls (PIMPLE, MELTING)", "functions"):
            settings_form(ctx, _specs(ctx, "controls"))
        with group("gpuFV speed options (system/fvSolution, MELTING)", "speed"):
            speed_options(ctx)
        d = _load(ctx, "system/fvSolution")
        if d:
            with group("All solvers (read-only summary)", "list"):
                rows = []
                for e in d.entries:
                    if e.is_block and e.parent == ("solvers",):
                        name = e.keyword

                        def g(k: str, name=name) -> str:
                            return d.get(f"solvers/{name}/{k}") or DASH
                        rows.append(f"<tr><td class='gf-mono'>{esc(name)}</td><td>{esc(g('solver'))}</td>"
                                    f"<td>{esc(g('preconditioner') if g('preconditioner') != DASH else g('smoother'))}"
                                    f"</td><td class='num gf-mono'>{esc(g('tolerance'))}</td>"
                                    f"<td class='num gf-mono'>{esc(g('relTol'))}</td></tr>")
                ui.html("<table class='gf-plain'><tr><th>Field</th><th>Solver</th><th>Preconditioner / smoother</th>"
                        "<th class='num'>Tolerance</th><th class='num'>relTol</th></tr>" + "".join(rows) + "</table>",
                        sanitize=False)

    def apply_preset(p) -> None:
        d = _load(ctx, "system/fvSolution")
        n = 0
        for sid, v in p.values.items():
            spec = ctx.cfg.setting(sid)
            if spec is None:
                continue
            cur = d.get(spec.path) if d else None
            key = (spec.file, spec.path)
            if cur == v:
                ctx.pending.pop(key, None)
            else:
                ctx.pending[key] = v
                n += 1
        ui.notify(f"Preset '{p.name}': {n} pending change{'s' if n != 1 else ''}")
        if ctx.shell:
            ctx.shell.show(ctx.view)


def speed_options(ctx: Ctx) -> None:
    """solidSurfaceTension/Marangoni and solidMode (adapter/speed_options.py): switches and the solid-mode values,
    staged as pending edits like the forms above."""
    fv = _load(ctx, so.FILE)
    o = so.read(fv, ctx.pending)
    ui.label(so.CPU_NOTE).classes("gf-note")
    surf = ui.switch("Surface forces only on liquid surfaces (recommended for speed)",
                     value=o.liquid_surface_only).props("dense")\
        .tooltip("solidSurfaceTension no; solidSurfaceMarangoni no; — the surface-tension (+ recoil) and Marangoni "
                 "forces scaled by the surface's liquid share (T between TSolidus and TLiquidus). On solid surfaces "
                 "they drove fast gas currents that limited the time step: 1 ms all solid 4150 -> 2043 steps; with the "
                 "laser on 3377 -> 2785, melt pool within ~1 %.")
    if o.surface_mixed:
        ui.label("The file sets only one of solidSurfaceTension / solidSurfaceMarangoni to no; the switch sets "
                 "both.").classes("st-warn").style("font-size:11px")
    solid = ui.switch("Solid mode: energy equation only once the metal is solid", value=o.solid_mode).props("dense")\
        .tooltip("solidMode yes; — once the beam power is 0 and the metal's peak T is below TSolidus - margin (or "
                 "from solidModeStart), U = 0 and only the temperature is solved, with a large time step, inside "
                 "the running process (log: 'gpuFV: solid mode from t = ...'). 1 ms all solid: 45 steps instead of "
                 "4150, bulk metal T within 0.35 K.")
    box = ui.element("div").classes("gf-form")
    inputs: dict[str, ui.input] = {}
    with box:
        for k, (default, unit, help_) in so.SOLID_PARAMS.items():
            with ui.element("div").classes("lbl"):
                ui.label(k)
                ui.icon("help_outline").tooltip(f"{help_}\n{so.FILE}: MELTING/{k}")
            inputs[k] = text_input(o.params.get(k) or "", placeholder=f"default {default:g}" if default is not None
                                   else "not set")
            ui.label(unit).classes("unit")
            ui.label("").classes("orig")
    box.set_visibility(o.solid_mode)
    err = ui.label("").classes("st-crit").style("font-size:11px")
    note = ui.label("").classes("gf-note")
    try:
        from ..adapter import cooling as co
        lo = co.laser_off_case(ctx.case)
        rec = so.recommendation(lo.t_off, lo.end_time, o)
    except Exception:            # unreadable dictionaries: no hint
        rec = ""
    if rec:
        ui.label("Recommended: " + rec).classes("st-warn").style("font-size:11.5px")
    metal_b = (ctx.case / "constant" / "physicalProperties.metalB").is_file()
    ok, why = so.support(ctx.case, Path(str(ctx.cfg.get("gpufv.root", "~/gpuFV"))).expanduser(), metal_b=metal_b,
                         snapshot_dir=str(ctx.cfg.get("gpufv.snapshot_dir", "gpufv-binaries")))
    if not ok:
        note.text = (f"This case's own binaries cannot run solid mode ({why}): a resume of this case would not use "
                     f"it. A new run (File › New run) gets the current build.")

    def stage(edits: dict[str, str | None]) -> None:
        _stage(ctx, so.FILE, fv, edits)

    def on_surface(e) -> None:          # off: removed where the file has them, a pending 'no' dropped
        stage({k: so.surface_edits(bool(e.value), fv).get(k) for k in so.SURFACE_KEYS})

    def on_solid(_=None) -> None:
        box.set_visibility(bool(solid.value))
        params = {k: w.value for k, w in inputs.items()}
        errs = so.validate_params(params) if solid.value else []
        err.text = "; ".join(errs)
        if errs:
            return
        stage({p: so.solid_edits(bool(solid.value), params, fv).get(p)
               for p in [so.SOLID] + [f"MELTING/{k}" for k in so.SOLID_PARAMS]})

    surf.on_value_change(on_surface)
    solid.on_value_change(on_solid)
    for w in inputs.values():
        w.on("blur", on_solid)
        w.on("keydown.enter", on_solid)


def _stage(ctx: Ctx, file: str, fv: FoamDict | None, edits: dict[str, str | None]) -> None:
    """Pending edits (path -> value; None removes) of one file; an edit equal to the file is dropped."""
    for path, v in edits.items():
        key = (file, path)
        cur = fv.get(path) if fv else None
        if (v is None and cur is None) or (v is not None and cur is not None and v.strip() == cur.strip()):
            ctx.pending.pop(key, None)
        else:
            ctx.pending[key] = v
    if ctx.shell:
        ctx.shell.refresh_pending()
    redraw = ctx.prefs.get("redraw_pending")
    if redraw:
        redraw()


def heat_model_form(ctx: Ctx) -> None:
    """MELTING HS_model column | rayTracing and the ray settings (adapter/heat_model.py), staged as pending edits."""
    fv = _load(ctx, hm.FILE)
    m = hm.read(fv, ctx.pending)
    ui.label(hm.CPU_NOTE).classes("gf-note")
    opts = {"column": "Column (beamWeldFoam)", "rayTracing": "Ray tracing"}
    if m.model not in opts:
        opts[m.model] = f"{m.model} (unknown: gpuFV stops)"
    model_tg = ui.toggle(opts, value=m.model).props("dense no-caps unelevated size=sm toggle-color=primary")\
        .style("font-size:11.5px")
    desc = ui.label("").classes("gf-note")
    rays_box = ui.element("div").style("display:flex;flex-direction:column;gap:6px")
    inputs: dict[str, ui.input] = {}
    rows: dict[str, list] = {}

    def row(k: str, spec: tuple) -> None:
        default, unit, label, help_, _ = spec
        dflt = f"{default:g}" if default is not None else "= Fresnel ε"     # HS_fresnelEpsilonB: metal A's ε
        cells = []
        with ui.element("div").classes("lbl") as lbl:
            ui.label(label)
            ui.icon("help_outline").tooltip(f"{help_}\n{hm.FILE}: MELTING/{k} (default {dflt})")
        cells.append(lbl)
        inputs[k] = text_input(m.params.get(k) or "", placeholder=f"default {dflt}")
        cells.append(inputs[k])
        cells.append(ui.label(unit).classes("unit"))
        cells.append(ui.label((fv.get(f"MELTING/{k}") if fv else None) or "not set").classes("orig"))
        rows[k] = cells

    with rays_box:
        abs_opts = dict(hm.ABSORPTIONS)
        if m.absorption not in abs_opts:
            abs_opts[m.absorption] = f"{m.absorption} (unknown: gpuFV stops)"
        with ui.row().classes("items-center").style("gap:8px"):
            ui.label("Absorption").style("font-weight:600;font-size:12px")
            abs_tg = ui.toggle(abs_opts, value=m.absorption)\
                .props("dense no-caps unelevated size=sm toggle-color=primary").style("font-size:11.5px")
        with ui.element("div").classes("gf-form"):
            for k, spec in hm.PARAMS.items():
                row(k, spec)
        with ui.expansion("Advanced ray settings", icon="tune").classes("w-full").props("dense"):
            with ui.element("div").classes("gf-form"):
                for k, spec in hm.ADVANCED.items():
                    row(k, spec)
    err = ui.label("").classes("st-crit").style("font-size:11px")
    mesh_lbl = ui.label("").classes("st-crit").style("font-size:11.5px")
    build_lbl = ui.label("").classes("st-warn").style("font-size:11.5px")
    mesh_why = hm.mesh_check(ctx.case)
    repo = Path(str(ctx.cfg.get("gpufv.root", "~/gpuFV"))).expanduser()
    snap_dir = str(ctx.cfg.get("gpufv.snapshot_dir", "gpufv-binaries"))
    ok, why = hm.support(ctx.case, repo, snapshot_dir=snap_dir)
    # the recoil pressure's factor (any model)
    with ui.expansion("Advanced: recoil pressure (MELTING pVapFactor)", icon="tune",
                      value=m.pvap_value != hm.PVAP_DEFAULT).classes("w-full").props("dense"):
        with ui.element("div").classes("gf-form"):
            with ui.element("div").classes("lbl"):
                ui.label("Recoil pressure factor")
                ui.icon("help_outline").tooltip(f"{hm.PVAP_HELP}\n{hm.FILE}: {hm.PVAP} (default {hm.PVAP_DEFAULT:g})")
            pv_in = text_input(m.pvap or "", placeholder=f"default {hm.PVAP_DEFAULT:g}")
            ui.label("-").classes("unit")
            ui.label((fv.get(hm.PVAP) if fv else None) or "not set").classes("orig")
        pv_err = ui.label("").classes("st-crit").style("font-size:11px")
        pv_build = ui.label("").classes("st-warn").style("font-size:11.5px")
    pv_ok, pv_why = hm.support(ctx.case, repo, snapshot_dir=snap_dir, commit=hm.PVAP_COMMIT, what="pVapFactor")

    def show_pvap() -> None:
        v = hm.read(fv, ctx.pending).pvap_value
        pv_build.text = (f"pVapFactor has no effect for this case: {pv_why}; gpuFV would use 0.54."
                         if v != hm.PVAP_DEFAULT and not pv_ok else "")

    def on_pvap(_=None) -> None:
        new, e = hm.pvap_edit(pv_in.value, fv)
        pv_err.text = e
        if e:
            return
        if not new:                              # left as in the file
            ctx.pending.pop((hm.FILE, hm.PVAP), None)
        _stage(ctx, hm.FILE, fv, new)
        show_pvap()

    pv_in.on("blur", on_pvap)
    pv_in.on("keydown.enter", on_pvap)
    show_pvap()

    def show() -> None:
        rays = model_tg.value == "rayTracing"
        desc.text = hm.MODELS.get(model_tg.value, "")
        rays_box.set_visibility(rays)
        metal_b = metalb.is_on(ctx.case, ctx.pending)
        for k, show_k in (("HS_fresnelEpsilon", abs_tg.value == "fresnel"),
                          ("HS_absorptivity", abs_tg.value == "constant"),
                          # metal B's own ε: Fresnel with metal B only (a value already written stays visible)
                          (hm.EPS_B, abs_tg.value == "fresnel" and (metal_b or bool(m.params.get(hm.EPS_B))))):
            for w in rows[k]:
                w.set_visibility(show_k)
        mesh_lbl.text = f"gpuFV would stop at start-up: {mesh_why}" if rays and mesh_why else ""
        build_lbl.text = (f"Ray tracing has no effect for this case: {why}; gpuFV would ignore HS_model and run the "
                          f"column model." if rays and not ok else "")

    def on_change(_=None) -> None:
        show()
        params = {k: w.value for k, w in inputs.items()}
        errs = hm.validate(abs_tg.value, params) if model_tg.value == "rayTracing" else []
        err.text = "; ".join(errs)
        if errs:
            return
        new = hm.edits(model_tg.value, abs_tg.value, params, fv)
        for p in [hm.MODEL] + hm.RAY_KEYS:
            if p not in new:                     # left as in the file
                ctx.pending.pop((hm.FILE, p), None)
        _stage(ctx, hm.FILE, fv, new)

    model_tg.on_value_change(on_change)
    abs_tg.on_value_change(on_change)
    for w in inputs.values():
        w.on("blur", on_change)
        w.on("keydown.enter", on_change)
    show()


# ---------------------------------------------------------------------- run settings
@register("run_settings", "Setup", "Run settings", "terminal")
def run_settings(ctx: Ctx) -> None:
    if _no_case(ctx):
        return
    with ui.element("div").classes("gf-ws"):
        current = env_from_run_sh(ctx.case, ctx.cfg)
        with group("Solver options (applied to new runs)", "settings_ethernet"):
            ui.label("Ticked options are written into the run.sh of new runs (File › New run from this case). "
                     "Unticked options keep gpuFV's defaults.").classes("gf-note")
            with ui.element("div").classes("gf-form"):
                for opt in ctx.cfg.env_options:
                    cb = ui.checkbox(opt.name, value=opt.name in ctx.env_overrides).classes("lbl gf-mono")
                    inp = text_input(ctx.env_overrides.get(opt.name, opt.default))
                    ui.label("").classes("unit")
                    ui.label(f"{opt.help}" + (f"  [this case's run.sh: {current[opt.name]}]" if opt.name in current
                                              else "")).classes("orig").style("white-space:normal")

                    def upd(_=None, cb=cb, inp=inp, name=opt.name) -> None:
                        if cb.value and inp.value:
                            ctx.env_overrides[name] = inp.value
                        else:
                            ctx.env_overrides.pop(name, None)
                    cb.on_value_change(upd)
                    inp.on_value_change(upd)
        with group("Cooling mode (accelerated cooling phase)", "ac_unit"):
            # only .gpufv-ui/cooling.json is written: allowed while the case runs
            cooling_ui.cooling_group(ctx.case, ctx.cfg, ctx.proc is not None,
                                     readonly_reason(ctx.case, ctx.cfg), ctx.log)
        run_sh = ctx.case / str(ctx.cfg.get("files.run_script", "run.sh"))
        with group(f"Run script ({run_sh.name})", "description"):
            if run_sh.exists():
                ui.label("The script that Start and Resume run for this case.").classes("gf-note")
                with ui.expansion("Show the script").props("dense").classes("gf-expand"):
                    code_block(run_sh.read_text(errors="replace"))
            else:
                ui.label("This case has no run.sh (it was not created by the UI). New runs created from it get one "
                         "like this:").classes("gf-note")
                with ui.expansion("Show the script").props("dense").classes("gf-expand"):
                    code_block(render_run_sh(ctx.case, ctx.cfg, ctx.env_overrides))
