"""Results > Contour compare: the fusion-zone cross-sections of several gpuFV runs and exportmeltg analyses
(Simufact screenshots) overlaid in mm with one experimental contour, with a metrics table relative to a
reference run (like exportmeltg_gui's "Compare selected")."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from nicegui import run, ui

from ..adapter import contours as cn
from ..adapter import expmatch as em
from ..adapter.fields import field_exists
from . import charts
from .common import DASH, banner, button, esc, group
from .context import Ctx
from .shell import register
from .views_expmatch import local_path

BOX = (720, 520)
PREF = "contour_compare"


def _store() -> dict:
    try:
        from nicegui import app
        d = app.storage.user.get(PREF)
        return dict(d) if isinstance(d, dict) else {}
    except Exception:
        return {}


def _save(d: dict) -> None:
    try:
        from nicegui import app
        app.storage.user[PREF] = d
    except Exception:
        pass


def runs_root(cfg) -> Path | None:
    v = str(cfg.get("experiment.exportmeltg_runs", "") or "")
    return local_path(v) if v else None


def gpufv_rows(ctx: Ctx, mp: dict) -> list[dict]:
    """Cheap checks only (this runs while the page is built): a blockMeshDict and a zone field at the latest
    time. The mesh itself is read when a run is scored (in a worker thread; ASCII points can take minutes)."""
    rows = []
    for c in ctx.state.cases:
        if not c.times or not (c.path / "system" / "blockMeshDict").is_file():
            continue
        last = c.path / c.times[-1][1]
        if not (field_exists(last / str(mp.get("fusion_zone_field", "fusionZone")))
                or field_exists(last / str(mp.get("tmax_field", "Tmax")))):
            continue
        iou = em.cached_iou(c.path, mp)
        rows.append({"key": f"gpufv:{c.path}", "source": "gpuFV", "name": c.display_name,
                     "when": f"t = {c.times[-1][1]} s", "notes": c.status.label,
                     "iou": f"{iou:.3f}" if iou is not None else ""})
    return rows


@register("contours", "Results", "Contour compare", "stacked_line_chart")
def contours(ctx: Ctx) -> None:
    cfg = ctx.cfg
    mp = cfg.get("meltpool", {}) or {}
    root = runs_root(cfg)
    analyses = cn.analyses(root)
    by_dir = {f"emg:{a.dir}": a for a in analyses}
    rows = gpufv_rows(ctx, mp) + [
        {"key": k, "source": "exportmeltg", "name": a.label, "when": a.timestamp, "notes": a.notes,
         "iou": f"{a.iou:.3f}" if a.iou is not None else ""} for k, a in by_dir.items()]
    keys = {r["key"] for r in rows}
    p = _store()
    default_sel = [f"gpufv:{ctx.case}"] if ctx.case else []
    chosen = [k for k in (p.get("sel") or default_sel) if k in keys]
    exps = cn.exp_contours(em.load_settings(ctx.case) if ctx.case else None, em.last_settings(), analyses)
    exp_opts = {cn.OWN: "Each run against its own (exp.csv / its Experiment match)", **{e.key: e.label for e in exps}}
    st: dict = {"items": [], "exp": None}

    with ui.element("div").classes("gf-ws"):
        with group("Runs to compare", "checklist"):
            with ui.row().classes("items-center no-wrap").style("gap:8px"):
                flt = ui.input(placeholder="Filter...").props("dense outlined clearable hide-bottom-space")\
                    .classes("gf-input").style("width:240px")
                ui.label("gpuFV runs with a fusionZone (or Tmax) field, and exportmeltg analyses from "
                         + (str(root) if root else "(set experiment.exportmeltg_runs in config.toml)")
                         + ". Tick several; the stored IoU is each one's own (gpuFV: its Experiment match, "
                           "exportmeltg: its run.json).").classes("gf-muted")
            cols = [{"name": "source", "label": "Source", "field": "source", "align": "left", "sortable": True},
                    {"name": "name", "label": "Run", "field": "name", "align": "left", "sortable": True},
                    {"name": "when", "label": "Time / date", "field": "when", "align": "left", "sortable": True},
                    {"name": "notes", "label": "Notes / status", "field": "notes", "align": "left"},
                    {"name": "iou", "label": "Stored IoU", "field": "iou", "align": "right", "sortable": True}]
            table = ui.table(columns=cols, rows=rows, row_key="key", selection="multiple",
                             pagination={"rowsPerPage": 0})\
                .props("dense flat bordered virtual-scroll").classes("gf-table w-full").style("max-height:280px")
            table.selected = [r for r in rows if r["key"] in chosen]
            table.bind_filter_from(flt, "value")
        with group("Comparison", "tune"):
            with ui.row().classes("items-center").style("gap:6px 16px"):
                with ui.row().classes("items-center no-wrap").style("gap:6px"):
                    ui.label("Experimental contour").classes("gf-muted")
                    exp_sel = ui.select(exp_opts, value=p.get("exp") if p.get("exp") in exp_opts else
                                        (exps[0].key if exps else cn.OWN)).props("dense outlined options-dense")\
                        .classes("gf-input").style("width:380px")
                with ui.row().classes("items-center no-wrap").style("gap:6px"):
                    ui.label("Centring").classes("gf-muted")
                    al = ui.select(em.ALIGNS, value=p.get("align", "auto")).props("dense outlined options-dense")\
                        .classes("gf-input").style("width:170px")
                with ui.row().classes("items-center no-wrap").style("gap:6px"):
                    ui.label("gpuFV cross-section").classes("gf-muted")
                    zm = ui.select({k: v for k, v in em.Z_MODES.items() if k != "z"},
                                   value=p.get("z_mode", "middle") if p.get("z_mode") in ("middle", "best")
                                   else "middle").props("dense outlined options-dense").classes("gf-input")\
                        .style("width:220px")
                with ui.row().classes("items-center no-wrap").style("gap:6px"):
                    ui.label("gpuFV zone").classes("gf-muted")
                    src = ui.select(em.SOURCES, value=p.get("source", "fusionZone"))\
                        .props("dense outlined options-dense").classes("gf-input").style("width:330px")
            with ui.row().classes("items-center no-wrap q-mt-xs").style("gap:10px"):
                go = button("Compare", lambda: compare(), icon="stacked_line_chart", primary=True)
                show_exp = ui.switch("Show experimental", value=bool(p.get("show_exp", True))).props("dense")
                with ui.row().classes("items-center no-wrap").style("gap:6px"):
                    ui.label("Δ relative to").classes("gf-muted")
                    ref = ui.select({}, value=None).props("dense outlined options-dense").classes("gf-input")\
                        .style("width:300px")
                button("Copy table", lambda: copy(), icon="content_copy", tip="Tab-separated: pastes into Excel")
                status = ui.label("").classes("gf-muted")
            if not exps:
                banner("No common experimental contour yet: load one in Results > Experiment match (or compare each "
                       "run against its own).", "info", "warn")
        out = ui.element("div").classes("w-full column").style("gap:8px")
        ui.label("Every run is scored here against the same contour with the same centring and raster as the "
                 "Experiment match, so the IoU values are comparable (exportmeltg's stored IoU used its own "
                 "exp.csv and settings). gpuFV runs: the solidified cross-section chosen above, full cell extents; "
                 "exportmeltg: its melted_zone_contour.csv. Δ = value - the reference's.").classes("gf-note")

    def exp_points() -> np.ndarray | None:
        e = next((e for e in exps if e.key == exp_sel.value), None)
        return np.asarray(e.points, dtype=float) if e else None

    def persist() -> None:
        _save({"sel": [r["key"] for r in table.selected], "exp": exp_sel.value, "align": al.value,
               "z_mode": zm.value, "source": src.value, "show_exp": bool(show_exp.value)})

    def score_all(sel: list[str], pts: np.ndarray | None, align: str, z_mode: str, source: str) -> list[cn.Item]:
        items = []
        for k in sel:
            if k.startswith("gpufv:"):
                items.append(cn.score_case(Path(k[6:]), pts, align, z_mode, source, mp))
            elif k in by_dir:
                items.append(cn.score_analysis(by_dir[k], pts, align))
        return items

    async def compare() -> None:
        persist()
        pts = exp_points()
        picked = {x.get("key") for x in table.selected}
        sel = [r["key"] for r in rows if r["key"] in picked]           # table order
        if (pts is None and exp_sel.value != cn.OWN) or not sel:
            ui.notify("Choose an experimental contour and tick at least one run", type="warning")
            return
        go.disable()
        status.text = f"scoring {len(sel)} run(s)..."
        try:
            items = await run.io_bound(score_all, sel, pts, al.value, zm.value, src.value)
        finally:
            go.enable()
        st["items"], st["exp"] = items, pts
        good = [i for i in items if not i.error]
        ref.set_options({i.key: i.label for i in good},
                        value=ref.value if ref.value in {i.key for i in good} else (good[0].key if good else None))
        status.text = f"{len(good)} of {len(items)} scored"
        draw()

    def draw() -> None:
        persist()
        items = st["items"]
        out.clear()
        if not items:
            return
        pal = charts.colors(ctx.dark)
        good = [i for i in items if not i.error]
        colour = {i.key: pal[k % len(pal)] for k, i in enumerate(good)}
        own = st["exp"] is None
        exp_area = 0.0 if own else em.poly_area(em.normalise(st["exp"]))
        refi = next((i for i in good if i.key == ref.value), good[0] if good else None)
        with out:
            for i in items:
                if i.error:
                    banner(f"{i.label}: {i.error}", "warning", "warn")
            if not good:
                return
            series = [(i.label, i.outline, colour[i.key], False) for i in good]
            if show_exp.value and own:           # each run's own contour, dashed in its colour
                series += [(f"exp. of {i.label}", i.exp_outline, colour[i.key], True) for i in good if i.exp_outline]
            elif show_exp.value and refi is not None and refi.exp_outline:
                series.append(("experimental", refi.exp_outline, "#6b6b6b" if not ctx.dark else "#bdbdbd", True))
            with ui.element("div").classes("gf-chart-box").style(f"width:{BOX[0]}px;height:{BOX[1] + 22}px"):
                ui.label("Fusion-zone cross-sections (mm, equal scale)").classes("cap")
                ui.echart(charts.sections_options(ctx.dark, series, box=BOX))\
                    .style(f"width:{BOX[0]}px;height:{BOX[1]}px")
            ui.html(_table(good, colour, exp_area, refi), sanitize=False).classes("w-full").style("overflow-x:auto")

    def copy() -> None:
        if not st["items"]:
            ui.notify("Compare first")
            return
        area = 0.0 if st["exp"] is None else em.poly_area(em.normalise(st["exp"]))
        ui.clipboard.write(cn.table_tsv(st["items"], area, ref.value))
        ui.notify("Table copied: paste it into Excel")

    for w in (exp_sel, al, zm, src):
        w.on_value_change(lambda _: compare() if st["items"] else persist())
    show_exp.on_value_change(lambda _: draw())
    ref.on_value_change(lambda _: draw())
    table.on("selection", lambda _: persist())
    if chosen and exp_opts:
        ui.timer(0.05, compare, once=True)


def _table(items: list[cn.Item], colour: dict[str, str], exp_area: float, refi: cn.Item | None) -> str:
    base = cn.values(refi, exp_area) if refi else None
    head = "".join(f"<th class='num'>{esc(h)}</th>" for _, h, _ in cn.COLUMNS)
    rows = []
    for it in items:
        v = cn.values(it, exp_area)
        cells = []
        for k, _, d in cn.COLUMNS:
            x = v[k]
            if x is None:
                cells.append(f"<td class='num'>{DASH}</td>")
                continue
            txt = f"{x:.{d}f}"
            if k == "iou":
                cls = {"good": "st-ok", "fair": "st-warn", "poor": "st-crit"}.get(em.grade(x), "")
                txt = f"<b class='{cls}'>{txt}</b>"
            if base is not None and it is not refi and base[k] is not None:
                txt += f" <span class='gf-muted'>({x - base[k]:+.{d}f})</span>"
            cells.append(f"<td class='num'>{txt}</td>")
        stored = f"{it.stored_iou:.3f}" if it.stored_iou is not None else DASH
        mark = " <span class='gf-muted'>(reference)</span>" if it is refi else ""
        rows.append(f"<tr><td style='white-space:nowrap'><span style='display:inline-block;width:12px;height:3px;"
                    f"background:{colour[it.key]};vertical-align:middle;margin-right:6px'></span>{esc(it.label)}"
                    f"{mark}</td><td>{esc(it.kind)}</td>{''.join(cells)}<td class='num'>{stored}</td>"
                    f"<td class='gf-muted'>{esc(em.ALIGNS.get(it.align, it.align))}"
                    f"{(' · ' + esc(it.detail)) if it.detail else ''}"
                    f"{(' · exp: ' + esc(it.exp_label) + f' ({it.exp_area:.3f} mm²)') if it.exp_label != 'common' else ''}"
                    f"</td></tr>")
    area = f"Experimental area {exp_area:.3f} mm². " if exp_area else "Each run against its own contour. "
    return (f"<table class='gf-plain'><tr><th>Run</th><th>Source</th>{head}<th class='num'>Stored IoU</th>"
            f"<th>Centring · detail</th></tr>{''.join(rows)}</table>"
            f"<div class='gf-muted q-mt-xs'>{area}Values in brackets: Δ to the reference.</div>")
