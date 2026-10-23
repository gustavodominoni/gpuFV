"""Plot over time (ParaView's "Plot Over Time") under the Field preview: the clicked cell, or the selection box,
for several fields on one time axis, with a CSV export. The numbers come from adapter.timeplot (which reuses
selection.time_series); the option builder here is pure (tested without a browser)."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from nicegui import run, ui

from ..adapter import timeplot as tp
from ..adapter.fields import StructuredGrid, time_dirs
from ..adapter.meltpool import MeltMetrics
from ..adapter.selection import Box, box_mask
from . import charts
from .common import banner, button, group, plural
from .context import Ctx

DEFAULT_FIELDS = ("Temperature", "T", "alpha.phase1", "metalBFraction")
SOURCES = {tp.SOURCE_POINT: "Clicked cell", tp.SOURCE_BOX: "Selection box"}


def time_chart_options(dark: bool, series: Sequence[tp.Series], units_of: dict[str, str], *, normalised: bool) -> dict[str, Any]:
    """The chart of several series over time (x = ms): one y axis per field (melt-pool dimensions share one),
    or one 0..1 axis when normalised."""
    rows = []
    for s in series:
        melt = s.field in tp.MELT_LABELS
        name = tp.MELT_LABELS[s.field] if melt else s.field
        unit = "mm" if s.field in ("width", "depth", "length") else ("" if melt else units_of.get(s.field, ""))
        vals = tp.normalise(s.values) if normalised else s.values
        data = [[t * 1e3, charts.clean(v)] for t, v in zip(s.times, vals)]
        key = "melt-pool dimensions" if s.field in ("width", "depth", "length") else name
        label = name if not melt else name.split(" [")[0]
        rows.append((label if s.stat == "value" else f"{label} ({s.stat})", data, unit, key))
    return charts.multi_axis_options(dark, rows, x_name="Simulated time [ms]", normalised=normalised)


def plot_time_panel(ctx: Ctx, *, case: Path, grid: StructuredGrid, fields_for: Callable[[str], list[str]],
                    units_of: dict[str, str], get_point: Callable[[], tuple[int, int, int] | None],
                    get_box: Callable[[], Box | None], melt_cached: Callable[[list[str]], dict[str, MeltMetrics]],
                    get_region: Callable[[], str | None] = lambda: None) -> Callable[[], None]:
    """Renders into the current container; returns refresh() (call it when the clicked cell, the box or the
    region filter changed). get_region: the preview's region filter (only its cells, per time), or None."""
    p = ctx.prefs
    names = [n for _, n in time_dirs(case)]
    avail = fields_for(names[-1]) if names else []
    default = [f for f in DEFAULT_FIELDS if f in avail][:3] or avail[:1]
    chosen = [f for f in p.get("pt_fields", default) if f in avail] or default
    vols = grid.cell_volumes().reshape(-1)
    state: dict[str, Any] = {"series": [], "running": None, "note": "", "src": None}

    with group("Plot over time", "show_chart", classes="w-full"):
        with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
            ui.label("Source").classes("gf-muted")
            src_tg = ui.toggle(SOURCES, value=p.get("pt_source", tp.SOURCE_POINT)
                               if p.get("pt_source") in SOURCES else tp.SOURCE_POINT)\
                .props("dense no-caps unelevated size=sm toggle-color=primary").style("font-size:11px")\
                .tooltip("Clicked cell: click a cell in the slice (Pan / zoom mode). Selection box: min, max or mean "
                         "of its cells.")
            stat_lbl = ui.label("Statistic").classes("gf-muted")
            stat_sel = ui.select(tp.STATS, value=p.get("pt_stat", "max") if p.get("pt_stat") in tp.STATS else "max")\
                .props("dense outlined options-dense").classes("gf-input").style("width:190px")
        src_lbl = ui.label("").classes("gf-mono")
        with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
            ui.label("Fields").classes("gf-muted")
            fld_sel = ui.select(avail, value=chosen, multiple=True).props("dense outlined options-dense use-chips")\
                .classes("gf-input").style("min-width:300px;max-width:560px")
            norm_sw = ui.switch("Normalise", value=bool(p.get("pt_norm"))).props("dense")\
                .tooltip("Scale each series to 0..1 (its own min and max) on one axis; off: one y axis per field")
            melt_sw = ui.switch("Melt-pool metrics", value=bool(p.get("pt_melt"))).props("dense")\
                .tooltip("Add width, depth and length of the melt pool where Results › Melt pool has computed them "
                         "(cached values only; nothing is read here)")
        with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
            go = button("Compute over all times", icon="calculate", primary=True,
                        tip="Reads the chosen fields of every written time (binary: about 13 ms per field and time)")
            stop = button("Cancel", icon="stop", tip="Stop after the current time (keeps the times done)")
            exp = button("Export CSV", icon="download", tip="time [s], time [ms] and one column per series")
            status = ui.label("").classes("gf-muted")
        bar = ui.element("div").classes("gf-progress w-full").style("display:none")
        with bar:
            fill = ui.element("div")
        out = ui.element("div").classes("w-full")

    def source_text() -> tuple[str, bool]:
        """(description, available) of the current source, with the region filter."""
        rg = get_region()
        tail = (f" · region {rg} (its cells at each time; a time where none is left is a gap)" if rg else "")
        if src_tg.value == tp.SOURCE_POINT:
            pt = get_point()
            if pt is None:
                return "No cell picked: click a cell in the slice (Pan / zoom mode).", False
            try:
                return tp.point_label(grid, *pt) + tail, True
            except IndexError as e:
                return str(e), False
        b = get_box()
        if b is None:
            return "No selection box: choose 'Select box' and drag a rectangle on the slice.", False
        lunit, sc = ("mm", 1e3) if grid.source != "indices" else ("cell", 1.0)
        desc = ", ".join(f"{a} {b.lo[k] * sc:.4g} … {b.hi[k] * sc:.4g}" for k, a in enumerate("xyz"))
        return f"box: {desc} {lunit}" + tail, True

    def refresh() -> None:
        txt, ok = source_text()
        src_lbl.text = txt
        stat_lbl.set_visibility(src_tg.value == tp.SOURCE_BOX)
        stat_sel.set_visibility(src_tg.value == tp.SOURCE_BOX)
        go.set_enabled(ok and state["running"] is None)
        key = (src_tg.value, txt)
        if state["src"] is not None and state["src"] != key and state["series"]:
            status.text = "The source changed: press Compute to update the plot."
        state["src_now"] = key

    def draw_chart() -> None:
        out.clear()
        series = list(state["series"])
        if melt_sw.value and names:
            melt = tp.melt_series(melt_cached(names), names)
            series += melt
            if not melt:
                with out:
                    banner("No cached melt-pool metrics: open Results › Melt pool and press Compute.", "info", "warn")
        exp.set_enabled(bool(series))
        if not series:
            return
        with out:
            if state["note"]:
                ui.label(state["note"]).classes("gf-note")
            with ui.element("div").classes("gf-chart-box w-full q-mt-xs").style("height:340px"):
                ui.label(f"{txt_title()} · {len(series)} series").classes("cap")
                ui.echart(time_chart_options(ctx.dark, series, units_of, normalised=bool(norm_sw.value)))\
                    .classes("gf-chart")

    def txt_title() -> str:
        return "clicked cell" if state["kind"] == tp.SOURCE_POINT else f"selection box ({tp.STATS[state['stat']]})"

    def poll() -> None:
        r = state["running"]
        if r is None:
            return
        done, total = r["progress"][0], r["total"]
        status.text = f"reading {done} / {total}..."
        fill.style(f"width:{100 * done / max(total, 1):.0f}%")

    async def compute() -> None:
        if state["running"] is not None:
            return
        txt, ok = source_text()
        if not ok:
            ui.notify(txt, type="warning")
            return
        fields = list(fld_sel.value or [])
        if not fields and not melt_sw.value:
            ui.notify("Choose at least one field", type="warning")
            return
        kind, stat = src_tg.value, stat_sel.value
        p.update(pt_source=kind, pt_stat=stat, pt_fields=fields, pt_norm=bool(norm_sw.value),
                 pt_melt=bool(melt_sw.value))
        if kind == tp.SOURCE_POINT:
            mask = tp.point_mask(grid, *get_point())
        else:
            mask = box_mask(grid, get_box())
        gas = [f for f in fields if charts.is_ratio_field(f)]
        run_state = {"cancel": threading.Event(), "progress": [0], "total": len(names) * len(fields)}
        state["running"] = run_state
        go.disable()
        stop.enable()
        bar.style("display:block")
        poll()
        try:
            series = await run.io_bound(tp.plot_over_time, case, fields, names, mask, vols, ctx.cfg, stat=stat,
                                        grid=grid, gas_fields=gas, cancel=run_state["cancel"],
                                        progress=run_state["progress"], single_cell=kind == tp.SOURCE_POINT,
                                        region=get_region())
        except Exception as e:      # a failure while reading must not break the preview
            state["running"] = None
            bar.style("display:none")
            status.text = f"failed: {type(e).__name__}: {e}"
            refresh()
            return
        cancelled = run_state["cancel"].is_set()
        state.update(series=series, running=None, kind=kind, stat=stat, src=(kind, txt))
        bad = sum(s.errors for s in series)
        nt = max((len(s.times) for s in series), default=0)
        state["note"] = (f"{bad} of {nt * len(series)} readings failed (field not written at that time): left as gaps."
                         if bad else "")
        status.text = (f"{plural(len(series), 'field')} x {plural(nt, 'time')}"
                       + (f" (cancelled after {nt} of {len(names)} times)" if cancelled else ""))
        bar.style("display:none")
        stop.disable()
        draw_chart()
        refresh()

    def cancel() -> None:
        r = state["running"]
        if r is not None:
            r["cancel"].set()

    def export() -> None:
        series = list(state["series"])
        if melt_sw.value and names:
            series += tp.melt_series(melt_cached(names), names)
        if not series:
            return
        txt, _ = source_text()
        stat = "" if state["kind"] == tp.SOURCE_POINT else f" ({state['stat']})"
        ui.download.content(tp.series_csv(series, units_of, comment=f"{case.name}: {txt}{stat}"),
                            f"{case.name}_plot_over_time.csv".replace("/", "_"), "text/csv")

    state.update(kind=tp.SOURCE_POINT, stat="max")
    src_tg.on_value_change(lambda _: refresh())
    norm_sw.on_value_change(lambda _: draw_chart())
    melt_sw.on_value_change(lambda _: draw_chart())
    go.on_click(compute)
    stop.on_click(cancel)
    exp.on_click(export)
    stop.disable()
    exp.disable()
    ui.timer(0.4, poll)
    refresh()
    return refresh
