"""Setup views: case overview and the safe settings editor.

Edits are staged as "pending" (file, dictionary path, value text) and only
written after a diff review, line by line, into a writable case; for the
reference case or a running case they can only go into a new run copy.
"""

from __future__ import annotations

import html as _html
from pathlib import Path

from nicegui import ui

from ..adapter.cases import controldict_summary, disk_usage
from ..adapter.fields import read_boundary_types, time_dirs
from ..adapter.foamdict import DictEditError, FoamDict, entry_comments
from ..adapter.launcher import env_from_run_sh, render_run_sh
from ..config import SettingSpec
from . import actions, charts
from .common import (DASH, banner, button, code_block, esc, fage, fbytes, fnum, group, kv, status_html, text_input,
                     win_path)
from .context import Ctx
from .shell import register


def _no_case(ctx: Ctx) -> bool:
    if ctx.case is None:
        with ui.element("div").classes("gf-ws"):
            banner("No case selected: pick one in the title bar or in Workspace > Runs & cases.")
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
                banner(f"Read-only: this case is {ro}. Changes stay pending and can be applied to a copy with "
                       f"'Save as new run'.", "lock", "warn")
            if n:
                with ui.element("div").classes("gf-banner warn"):
                    ui.icon("edit_note").classes("st-warn")
                    ui.label(f"{n} pending change{'s' if n != 1 else ''}: "
                             + ", ".join(f"{p.split('/')[-1]} = {v}" for (_, p), v in list(ctx.pending.items())[:6])
                             + (" ..." if n > 6 else ""))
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
            ui.label(h).classes("gf-muted").style("font-size:10.5px;text-transform:uppercase;letter-spacing:.4px")
        for s in specs:
            if s.file not in docs:
                docs[s.file] = _load(ctx, s.file)
            doc = docs[s.file]
            lk = doc.lookup(s.path) if doc else None
            cur = lk.value if lk else None
            key = (s.file, s.path)
            pend = ctx.pending.get(key)
            with ui.element("div").classes("lbl"):
                ui.label(s.label)
                ui.icon("help_outline").tooltip(f"{s.help}\n{s.file}: {s.path}".strip())
            inp = text_input(pend if pend is not None else (cur or ""), placeholder="not set")
            if pend is not None:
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
                else:
                    if s.kind == "number" and not _is_number(v):
                        inp.props("error error-message='not a number'")
                        return
                    try:
                        FoamDict.validate_value(v)
                    except DictEditError as err:
                        inp.props(f"error error-message='{_html.escape(str(err))[:60]}'")
                        return
                    inp.props(remove="error error-message")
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
                        ("Writable", "no: " + ctx.readonly_reason() if ctx.readonly_reason() else "yes")])
                    with ui.row().classes("q-mt-sm").style("gap:6px"):
                        button("Copy Windows path", lambda: actions.copy_path(ctx, True), icon="content_copy")
                        button("Explorer", lambda: actions.open_explorer(ctx), icon="folder")
                        button("ParaView", lambda: actions.open_paraview(ctx), icon="view_in_ar")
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
                        size_lbl.text = f"{fbytes(n)} in {info.path}"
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
        with group("Other controlDict entries (read-only here)", "visibility"):
            kv([(k, v or DASH) for k, v in cd.items() if k not in {s.path for s in _specs(ctx, "general")}])


# ---------------------------------------------------------------------- materials
@register("materials", "Setup", "Materials", "science")
def materials(ctx: Ctx) -> None:
    if _no_case(ctx):
        return
    const = ctx.case / "constant"
    with ui.element("div").classes("gf-ws"):
        banner("Material properties are shown read-only (constant/). Edit them in a case copy from a terminal; "
               "an editor is on the roadmap.", "info")
        files = [("phase 1 (metal)", const / "physicalProperties.phase1"),
                 ("phase 2 (gas)", const / "physicalProperties.phase2")]
        docs = []
        for label, p in files:
            try:
                text = p.read_text(errors="replace")
                docs.append((label, FoamDict(text), entry_comments(text)))
            except OSError:
                docs.append((label, None, {}))
        keys: list[str] = []
        for _, d, _ in docs:
            if d:
                for e in d.entries:
                    if not e.parent and not e.is_block and e.keyword != "FoamFile" and e.keyword not in keys:
                        keys.append(e.keyword)
        with group("Phase properties (constant/physicalProperties.*)", "science"):
            rows = []
            for k in keys:
                desc = next((c.get(k) for _, _, c in docs if c.get(k)), "")
                vals = [esc(d.get(k) or DASH) if d else DASH for _, d, _ in docs]
                rows.append(f"<tr><td class='gf-mono'>{esc(k)}</td>"
                            + "".join(f"<td class='num gf-mono'>{v}</td>" for v in vals)
                            + f"<td>{esc(desc)}</td></tr>")
            head = "".join(f"<th class='num'>{esc(lbl)}</th>" for lbl, _, _ in docs)
            ui.html(f"<table class='gf-plain'><tr><th>Entry</th>{head}<th>Description [unit]</th></tr>"
                    + "".join(rows) + "</table>", sanitize=False)
        pp = const / "phaseProperties"
        try:
            text = pp.read_text(errors="replace")
            d = FoamDict(text)
            com = entry_comments(text)
            with group("Interface and vaporisation (constant/phaseProperties)", "bubble_chart"):
                rows = "".join(f"<tr><td class='gf-mono'>{esc(e.keyword)}</td><td class='num gf-mono'>{esc(d.raw(e))}"
                               f"</td><td>{esc(com.get(e.keyword, ''))}</td></tr>"
                               for e in d.entries if not e.parent and not e.is_block and e.keyword != "FoamFile")
                ui.html(f"<table class='gf-plain'><tr><th>Entry</th><th class='num'>Value</th><th>Description [unit]"
                        f"</th></tr>{rows}</table>", sanitize=False)
        except OSError:
            pass


# ---------------------------------------------------------------------- heat source
@register("heat_source", "Setup", "Heat source", "flare")
def heat_source(ctx: Ctx) -> None:
    if _no_case(ctx):
        return
    with ui.element("div").classes("gf-ws"):
        pending_bar(ctx)
        chart_box = ui.element("div")
        with group("Moving Gaussian beam (system/fvSolution, MELTING)", "flare"):
            settings_form(ctx, _specs(ctx, "heat_source"), on_change=lambda: draw())
        with chart_box:
            with ui.row().classes("w-full no-wrap").style("gap:6px;height:220px"):
                b1 = ui.element("div").classes("gf-chart-box").style("flex:1")
                b2 = ui.element("div").classes("gf-chart-box").style("flex:1")

    def val(path: str) -> float | None:
        p = ctx.pending.get(("system/fvSolution", path))
        if p is not None:
            try:
                return float(p)
            except ValueError:
                return None
        d = _load(ctx, "system/fvSolution")
        return d.get_float(path) if d else None

    def draw() -> None:
        q, v, lg = val("MELTING/HS_Q"), val("MELTING/HS_velocity"), val("MELTING/HS_lg")
        rate, ts = val("MELTING/Q_ramp_rate") or 0.0, val("MELTING/tshift")
        cd = controldict_summary(ctx.case)
        try:
            end = float((cd.get("endTime") or "0").split()[0])
        except ValueError:
            end = 0.0
        if not end or q is None or v is None or lg is None:
            return
        n = 120
        ts_v = ts if ts is not None else float("inf")
        tt = [end * k / n for k in range(n + 1)]
        qq = [[t * 1e3, q if t <= ts_v else max(q - rate * (t - ts_v), 0.0)] for t in tt]
        zz = [[t * 1e3, (v * t + lg) * 1e3] for t in tt]
        for box, name, data, yname, slot in ((b1, "Beam power Q", qq, "Q [W]", 1),
                                             (b2, "Beam centre z", zz, "z [mm]", 0)):
            box.clear()
            with box:
                ui.label(f"{name} over the run (from the values below, pending edits included)").classes("cap")
                ui.echart(charts.line_options(ctx.dark, [(name, data)], x_name="Simulated time [ms]", y_name=yname,
                                              slots=[slot], zoom=False, legend=False)).classes("gf-chart")
    draw()


# ---------------------------------------------------------------------- boundaries
@register("boundaries", "Setup", "Boundary conditions", "border_outer")
def boundaries(ctx: Ctx) -> None:
    if _no_case(ctx):
        return
    times = time_dirs(ctx.case)
    with ui.element("div").classes("gf-ws"):
        banner("Boundary conditions are read-only here (from the start-time fields).", "info")
        if not times:
            ui.label("No time directory.").classes("gf-muted")
            return
        tname = times[0][1]
        bnd = ctx.case / "constant" / "polyMesh" / "boundary"
        patches: dict[str, str] = {}
        try:
            d = FoamDict(bnd.read_text(errors="replace"))
            for e in d.entries:
                if e.keyword == "type" and len(e.parent) == 1:
                    patches[e.parent[0]] = d.raw(e)
        except OSError:
            pass
        fields = sorted(p.name for p in (ctx.case / tname).iterdir() if p.is_file()) if (ctx.case / tname).is_dir() else []
        shown = [f for f in ("Temperature", "alpha.phase1", "p_rgh", "U", "gradTSol", "epsilon1") if f in fields]
        table: dict[str, dict[str, str]] = {}
        for f in shown:
            for patch, entry in read_boundary_types(ctx.case / tname / f).items():
                t = entry.get("type", "?")
                # A nonuniform value is the current boundary state, not a
                # setting: left out (the summary only says how many values)
                extra = [f"{k} {v}" for k, v in entry.items()
                         if k != "type" and not (k == "value" and v.startswith("nonuniform"))]
                table.setdefault(patch, {})[f] = t + (f" ({'; '.join(extra)})" if extra else "")
        with group(f"Patches x fields at t = {tname} s", "border_outer"):
            head = "".join(f"<th>{esc(f)}</th>" for f in shown)
            rows = "".join(f"<tr><td class='gf-mono'>{esc(p)}<br><span class='gf-muted'>{esc(patches.get(p, ''))}"
                           f"</span></td>" + "".join(f"<td class='gf-mono'>{esc(table[p].get(f, DASH))}</td>"
                                                     for f in shown) + "</tr>"
                           for p in table)
            ui.html(f"<table class='gf-plain'><tr><th>Patch</th>{head}</tr>{rows}</table>", sanitize=False)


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
                        "<th class='num'>tolerance</th><th class='num'>relTol</th></tr>" + "".join(rows) + "</table>",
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


# ---------------------------------------------------------------------- run settings
@register("run_settings", "Setup", "Run settings", "terminal")
def run_settings(ctx: Ctx) -> None:
    if _no_case(ctx):
        return
    with ui.element("div").classes("gf-ws"):
        current = env_from_run_sh(ctx.case, ctx.cfg)
        with group("gpuFV environment options (optional overrides for new runs)", "settings_ethernet"):
            ui.label("Checked options are exported in the run.sh of runs created from now on (File > New run). "
                     "Unchecked: gpuFV's defaults.").classes("gf-note")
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
        run_sh = ctx.case / str(ctx.cfg.get("files.run_script", "run.sh"))
        with group(f"{run_sh.name} of this case", "description"):
            if run_sh.exists():
                code_block(run_sh.read_text(errors="replace"))
            else:
                ui.label("This case has no run.sh (it was not created by the UI). New runs created from it get one "
                         "like this:").classes("gf-note")
                code_block(render_run_sh(ctx.case, ctx.cfg, ctx.env_overrides))
