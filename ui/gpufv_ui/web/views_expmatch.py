"""Results > Experiment match: the simulated fusion zone's cross-section
against an experimental contour (Jaccard index, as exportmeltg.py), live while
a run writes new times."""

from __future__ import annotations

import re
from pathlib import Path

from nicegui import run, ui

from ..adapter import expmatch as em
from ..adapter.cases import readonly_reason
from ..adapter.fields import structured_grid, time_dirs
from . import charts
from .common import DASH, banner, button, dialog_frame, esc, group, text_input
from .context import Ctx
from .shell import register
from .views_monitor import kpi

BOX = (460, 430)                 # the overlay chart [px]: equal scale on both axes

NOTE = ("Experimental contour: X, Y in mm (the last two numbers of each row, as exportmeltg.py reads them; ImageJ "
        "exports work as they are), its smallest Y taken as the plate surface. Simulated: the x-y cross-section "
        "at z of the cells the zone field marks as fused, below the original metal surface (the top of the metal "
        "in the first written time; reinforcement above it is left out, as in the macrograph contour), full cell "
        "extents. Both are centred on the same axis and rasterised on one pixel grid; IoU = |S ∩ E| / |S ∪ E| "
        "(green ≥ 0.75, amber ≥ 0.5). Results are cached in ui/.runtime (never in the case); the settings are "
        "kept in the case's .gpufv-ui/experiment.json.")


def local_path(text: str) -> Path:
    """A Windows (C:\\..., \\\\wsl.localhost\\<distro>\\...) or WSL path as a path this server can open."""
    t = text.strip().strip('"')
    m = re.match(r"^\\\\wsl(?:\.localhost|\$)\\[^\\]+(\\.*)$", t, re.I)
    if m:
        return Path(m.group(1).replace("\\", "/"))
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", t)
    if m:
        return Path(f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/"))
    return Path(t).expanduser()


def iou_html(iou: float | None) -> str:
    cls = {"good": "st-ok", "fair": "st-warn", "poor": "st-crit"}.get(em.grade(iou), "")
    return f'<b class="{cls}">{iou:.3f}</b>' if iou is not None else DASH


@register("expmatch", "Results", "Experiment match", "join_inner")
def expmatch(ctx: Ctx) -> None:
    ws = ui.element("div").classes("gf-ws")
    if ctx.case is None:
        with ws:
            banner("No case selected.")
        return
    case = ctx.case
    if structured_grid(case) is None:
        with ws:
            banner("The experiment match needs a single-block structured mesh (system/blockMeshDict).", "info", "warn")
        return
    cfg = ctx.cfg
    mp = cfg.get("meltpool", {}) or {}
    writable = readonly_reason(case, cfg) == ""
    s = em.load_settings(case) or em.last_settings() or em.Settings()
    names = [n for _, n in time_dirs(case)]
    st: dict = {"busy": False, "latest": names[-1] if names else None, "result": None}

    with ws:
        with group("Experimental cross-section", "straighten"):
            exp_info = ui.html("", sanitize=False).classes("gf-note")
            with ui.row().classes("items-center no-wrap").style("gap:8px"):
                path_in = text_input(s.name if s.name.startswith(("/", "\\", "C:", "c:")) else "",
                                     placeholder=r"C:\...\AreaZF.csv or /home/...", width="420px")
                button("Load", lambda: load_path(), icon="file_open", tip="Read the contour from this path")
                up = ui.upload(on_upload=lambda e: on_upload(e), auto_upload=True, max_files=1)\
                    .props('accept=".csv,.txt,.tsv"').classes("hidden")
                button("Upload...", lambda: up.run_method("pickFiles"), icon="upload_file",
                       tip="Pick a CSV file on this computer")
                button("Paste...", lambda: paste(), icon="content_paste", tip="Paste X Y columns (e.g. from Excel)")
        with group("Simulated fusion zone", "tune"):
            def sel(label: str, opts: dict, value: str, width: str) -> ui.select:
                with ui.row().classes("items-center no-wrap").style("gap:6px"):
                    ui.label(label).classes("gf-muted")
                    return ui.select(opts, value=value).props("dense outlined options-dense")\
                        .classes("gf-input").style(f"width:{width}")
            with ui.row().classes("items-center").style("gap:6px 16px"):
                t_opts = {"latest": "latest written", **{n: n for n in reversed(names)}}
                t_sel = sel("Time [s]", t_opts, s.time if s.time in t_opts else "latest", "130px")
                src = sel("Zone", em.SOURCES, s.source, "330px")
                al = sel("Centring", em.ALIGNS, s.align, "170px")
                with ui.row().classes("items-center no-wrap").style("gap:6px"):
                    ui.label("Cross-section").classes("gf-muted")
                    zm = ui.select(em.Z_MODES, value=s.z_mode).props("dense outlined options-dense")\
                        .classes("gf-input").style("width:220px")
                    z_in = ui.number(value=s.z_mm, format="%.3f", step=0.05, placeholder="z [mm]")\
                        .props("dense outlined suffix=mm").classes("gf-input").style("width:110px")
            with ui.row().classes("items-center no-wrap q-mt-xs").style("gap:8px"):
                go = button("Compute", lambda: compute(), icon="calculate", primary=True)
                button("Compare runs...", lambda: ctx.go("contours"), icon="stacked_line_chart",
                       tip="Overlay several runs and exportmeltg analyses with this contour (Results > Contour "
                           "compare)")
                status = ui.label("").classes("gf-muted")
            ui.label("Only solidified cross-sections are picked (no molten metal left in them). With "
                     "'latest written' the match is computed again whenever the run writes a new time.")\
                .classes("gf-muted")
        note_box = ui.element("div").classes("w-full")
        kpis = ui.html("", sanitize=False)
        with ui.row().classes("w-full no-wrap").style("gap:6px"):
            sec_box = ui.element("div").classes("gf-chart-box").style(f"width:{BOX[0]}px;height:{BOX[1] + 22}px;"
                                                                       "flex:none")
            prof_box = ui.element("div").classes("gf-chart-box").style(f"flex:1;height:{BOX[1] + 22}px")
        ui.label(NOTE).classes("gf-note")

    def show_exp() -> None:
        if len(s.points) < 3:
            exp_info.content = "No experimental contour yet: load a CSV (X, Y in mm), upload one or paste the columns."
            return
        try:
            import numpy as np
            e = em.normalise(np.asarray(s.points, dtype=float))
            exp_info.content = (f"<b>{esc(Path(s.name).name or 'pasted')}</b>: {len(s.points)} points, area "
                                f"{em.poly_area(e):.3f} mm², width {float(np.ptp(e[:, 0])):.3f} mm, depth "
                                f"{float(e[:, 1].max()):.3f} mm")
        except (ValueError, em.MatchError) as ex:
            exp_info.content = f'<span class="st-crit">{esc(str(ex))}</span>'

    def set_points(text: str, name: str) -> None:
        try:
            pts = em.parse_contour(text)
        except em.MatchError as ex:
            ui.notify(f"Not a contour: {ex}", type="negative")
            return
        s.points, s.name = pts.round(6).tolist(), name
        persist()
        show_exp()
        ui.timer(0.05, compute, once=True)

    def load_path() -> None:
        p = local_path(path_in.value or "")
        try:
            set_points(p.read_text(errors="replace"), str(path_in.value).strip())
        except OSError as ex:
            ui.notify(f"Cannot read {p}: {ex}", type="negative")

    async def on_upload(e) -> None:
        f = getattr(e, "file", None)
        if f is not None:
            name, data = f.name, await f.read()
        else:
            name, data = e.name, e.content.read()
        up.reset()
        set_points(data.decode("utf-8", "replace"), name)

    async def paste() -> None:
        with dialog_frame("Paste the experimental contour", "content_paste", "520px") as (dlg, body, foot):
            with body:
                ui.label("One point per row, X and Y in mm as the last two numbers (copy two columns in Excel or "
                         "ImageJ).").classes("gf-note")
                ta = ui.textarea().props("outlined dense autogrow").classes("w-full gf-mono")\
                    .style("max-height:320px;overflow:auto")
            with foot:
                button("Cancel", lambda: dlg.submit(None))
                button("Use", lambda: dlg.submit("ok"), primary=True)
        if await dlg == "ok":
            set_points(ta.value or "", "pasted")

    def persist() -> None:
        s.time, s.source, s.align, s.z_mode = t_sel.value, src.value, al.value, zm.value
        s.z_mm = float(z_in.value) if z_in.value is not None else None
        try:
            em.save_settings(case, s, writable)
        except OSError as ex:
            ctx.log("warning", f"experiment settings not saved: {ex}")

    def draw(r: em.Result) -> None:
        pct = r.area_diff_pct
        parts = [
            f'<div class="gf-kpi"><div class="k">Jaccard index (IoU)</div><div class="v">{iou_html(r.iou)}</div>'
            f'<div class="s">{esc(em.ALIGNS.get(r.align, r.align))}'
            + (f' · {", ".join(f"{k} {v:.3f}" for k, v in r.scores.items())}' if len(r.scores) > 1 else "")
            + "</div></div>",
            kpi("Depth sim / exp", f"{r.sim_depth:.3f} / {r.exp_depth:.3f} mm",
                f"{(r.sim_depth - r.exp_depth) / r.exp_depth * 100:+.1f} %" if r.exp_depth else ""),
            kpi("Width sim / exp", f"{r.sim_width:.3f} / {r.exp_width:.3f} mm",
                f"{(r.sim_width - r.exp_width) / r.exp_width * 100:+.1f} %" if r.exp_width else ""),
            kpi("Area sim / exp", f"{r.sim_area:.3f} / {r.exp_area:.3f} mm²", f"{pct:+.1f} %" if pct is not None else ""),
            kpi("Sim only / exp only", f"{r.sim_only:.3f} / {r.exp_only:.3f} mm²",
                "over- / under-prediction", "Area inside one contour but not the other, at the chosen centring"),
            kpi("Cross-section", f"z = {r.z_mm:.3f} mm", f"t = {r.time_name} s · {em.Z_MODES.get(r.z_mode, '')}"),
        ]
        kpis.content = '<div class="gf-kpis">' + "".join(parts) + "</div>"
        note_box.clear()
        if r.note:
            with note_box:
                banner(r.note, "warning", "warn")
        sec_box.clear()
        with sec_box:
            ui.label(f"Cross-section at z = {r.z_mm:.3f} mm (solid: simulation, dashed: experiment)").classes("cap")
            ui.echart(charts.section_options(ctx.dark, r.sim_outline, r.exp_outline, box=BOX))\
                .style(f"width:{BOX[0]}px;height:{BOX[1]}px")
        prof_box.clear()
        with prof_box:
            ui.label("Along the weld: IoU and the simulated depth and width per cross-section").classes("cap")
            o = charts.multi_axis_options(ctx.dark, [
                ("IoU", [[p[0], p[1]] for p in r.profile], "-", "iou"),
                ("depth", [[p[0], p[2]] for p in r.profile], "mm", "mm"),
                ("width", [[p[0], p[3]] for p in r.profile], "mm", "mm")], x_name="z [mm]")
            o["series"][0]["markLine"] = {"symbol": "none", "silent": True, "label": {"show": False},
                                          "lineStyle": {"type": "dashed", "width": 1}, "data": [{"xAxis": r.z_mm}]}
            areas, start = [], None                 # the not yet solidified stretches, shaded
            for k, p in enumerate(r.profile):
                if len(p) > 4 and not p[4] and start is None:
                    start = p[0]
                if start is not None and (len(p) > 4 and p[4] or k == len(r.profile) - 1):
                    areas.append([{"xAxis": start}, {"xAxis": p[0]}])
                    start = None
            if areas:
                o["series"][0]["markArea"] = {"silent": True, "itemStyle": {"color": "rgba(128,128,128,0.13)"},
                                              "label": {"show": True, "position": "insideTop", "fontSize": 10,
                                                        "color": "#888", "formatter": "not solidified"},
                                              "data": areas}
            o["series"].append({"type": "line", "name": f"experiment depth {r.exp_depth:.2f} mm", "yAxisIndex": 1,
                                "data": [[r.profile[0][0], r.exp_depth], [r.profile[-1][0], r.exp_depth]],
                                "showSymbol": False, "lineStyle": {"type": "dotted", "width": 1.2},
                                "color": charts.colors(ctx.dark)[3]})
            ui.echart(o).classes("gf-chart").style(f"height:{BOX[1]}px")

    async def compute() -> None:
        z_in.set_visibility(zm.value == "z")
        persist()
        if len(s.points) < 3 or st["busy"]:
            if len(s.points) < 3:
                status.text = "load an experimental contour first"
            return
        st["busy"] = True
        go.disable()
        status.text = "computing..."
        try:
            r = await run.io_bound(em.compute, case, s, mp)
        except (em.MatchError, OSError, ValueError) as ex:
            status.text = ""
            kpis.content = f'<div class="st-crit">{esc(str(ex))}</div>'
            sec_box.clear()
            prof_box.clear()
            return
        finally:
            st["busy"] = False
            go.enable()
        st["result"] = r
        status.text = f"t = {r.time_name} s, {len(r.profile)} cross-sections, pixel {r.px_mm * 1e3:.1f} µm"
        draw(r)

    for w in (t_sel, src, al, zm):
        w.on_value_change(lambda _: compute())
    z_in.on("keydown.enter", lambda _: compute())
    z_in.on("blur", lambda _: compute() if zm.value == "z" else None)
    z_in.set_visibility(zm.value == "z")
    show_exp()
    cached = em.cached(case, s, mp) if len(s.points) >= 3 else None
    if cached is not None:
        st["result"] = cached
        draw(cached)
        status.text = f"t = {cached.time_name} s (cached)"
    elif len(s.points) >= 3:
        ui.timer(0.05, compute, once=True)

    async def tick() -> None:
        if t_sel.value != "latest" or st["busy"]:
            return
        t = time_dirs(case)
        latest = t[-1][1] if t else None
        if latest != st["latest"]:
            st["latest"] = latest
            t_sel.set_options({"latest": "latest written", **{n: n for _, n in reversed(t)}}, value="latest")
            await compute()
    ctx.on_tick(tick)
