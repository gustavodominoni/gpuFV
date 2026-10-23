"""Panel for a box of selected cells (Results › Field preview): size, stats,
volume above a threshold, histogram, profile and time history, each chart
with a CSV export for calibration. The numbers come from adapter.selection;
the option and CSV builders here are pure (tested without a browser)."""

from __future__ import annotations

import csv
import io
import math
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from nicegui import run, ui

from ..adapter.derived import region_signature
from ..adapter.fields import StructuredGrid, time_dirs
from ..adapter.selection import (Box, Histogram, Stats, TimePoint, above, box_cells, box_mask, histogram,
                                 metal_temperatures, profile, stats, time_series, units)
from . import charts
from .common import DASH, banner, button, esc, fnum, group, plural, text_input
from .context import Ctx
from .theme import FONT, MONO

TABS = ("Histogram", "Profile", "Time history")
METRICS = {"max": "Max", "wmean": "Mean (volume-weighted)", "min": "Min", "above_vol": "Volume above threshold",
           "above_cells": "Cells above threshold"}
HOWS = ("mean", "max", "min")

# time histories survive the panel being rebuilt (the preview redraws it): key -> (thresholds, points, note)
_TS: dict[tuple, tuple[tuple[float, ...], list[TimePoint], str]] = {}
_RUN: dict[tuple, tuple[threading.Event, list[int], int]] = {}       # key -> (cancel, progress, total)


# -- pure helpers ------------------------------------------------------------------

def _num(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return ""
    return f"{v:.10g}" if isinstance(v, (float, np.floating)) else str(v)


def csv_text(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    """CSV with a header; numbers with 10 significant digits, None/NaN empty."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow([_num(x) for x in r])
    return buf.getvalue()


def histogram_csv(h: Histogram, field: str, unit: str, vol_unit: str) -> str:
    e = h.edges
    return csv_text([f"{field} bin low [{unit}]", f"{field} bin high [{unit}]", f"volume [{vol_unit}]", "cells"],
                    ((float(e[k]), float(e[k + 1]), float(h.volume_mm3[k]), int(h.counts[k]))
                     for k in range(len(h.counts))))


def profile_csv(axis: str, lunit: str, centres: np.ndarray, prof: dict[str, np.ndarray], field: str,
                unit: str) -> str:
    hows = [k for k in HOWS if k in prof]
    return csv_text([f"{axis} [{lunit}]"] + [f"{field} {k}{' (volume-weighted)' if k == 'mean' else ''} [{unit}]"
                                             for k in hows],
                    ([float(c)] + [float(prof[k][i]) for k in hows] for i, c in enumerate(centres)))


def series_csv(points: list[TimePoint], field: str, unit: str, vol_unit: str) -> str:
    thr = [a.threshold for a in next((p.above for p in points if not p.error), [])]
    head = ["time [s]", "cells", f"volume [{vol_unit}]", f"min [{unit}]", f"max [{unit}]", f"mean [{unit}]",
            f"mean volume-weighted [{unit}]", f"std [{unit}]"]
    for t in thr:
        head += [f"cells above {t:g} {unit}", f"volume above {t:g} {unit} [{vol_unit}]"]
    rows = []
    for p in points:
        if p.error or p.stats is None:
            continue
        s = p.stats
        r: list[Any] = [p.time, s.cells, s.volume_mm3, s.min, s.max, s.mean, s.wmean, s.std]
        for a in p.above:
            r += [a.cells, a.volume_mm3]
        rows.append(r)
    return f"# {field}\n" + csv_text(head, rows)


def metric_value(p: TimePoint, metric: str, threshold: float | None) -> float | None:
    if p.error or p.stats is None:
        return None
    if metric in ("max", "min", "wmean"):
        return getattr(p.stats, metric)
    a = next((a for a in p.above if threshold is not None and math.isclose(a.threshold, threshold)), None)
    if a is None:
        return None
    return a.volume_mm3 if metric == "above_vol" else float(a.cells)


def hist_options(dark: bool, h: Histogram, *, field: str, unit: str, vol_unit: str) -> dict[str, Any]:
    """Volume-weighted histogram as bars (one per bin, labelled by the bin centre)."""
    c, pal = charts.chrome(dark), charts.colors(dark)
    e = h.edges
    labels = [f"{(e[k] + e[k + 1]) / 2:.4g}" for k in range(len(h.counts))]
    data = [{"value": float(f"{h.volume_mm3[k]:.6g}"), "range": f"{e[k]:.5g} … {e[k + 1]:.5g}",
             "cells": int(h.counts[k])} for k in range(len(h.counts))]
    axis = {"axisLine": {"lineStyle": {"color": c["axis"]}}, "axisTick": {"lineStyle": {"color": c["axis"]}},
            "axisLabel": {"color": c["muted"], "fontSize": 10.5, "fontFamily": FONT},
            "nameTextStyle": {"color": c["ink2"], "fontSize": 11, "fontFamily": FONT}}
    return {
        "animation": False, "backgroundColor": "transparent",
        "textStyle": {"fontFamily": FONT, "fontSize": 11, "color": c["ink2"]},
        "grid": {"left": 66, "right": 16, "top": 12, "bottom": 40},
        "tooltip": {"trigger": "axis", "confine": True, "axisPointer": {"type": "shadow"},
                    "backgroundColor": c["tooltip_bg"], "borderColor": c["tooltip_border"], "borderWidth": 1,
                    "textStyle": {"color": c["ink"], "fontSize": 11, "fontFamily": MONO},
                    ":formatter": (f"p => p[0].data.range + ' {unit}<br>' + (" + charts.NUM_FMT
                                   + f")(p[0].data.value) + ' {vol_unit} · ' + p[0].data.cells + ' cells'")},
        "xAxis": {"type": "category", "data": labels, "name": f"{field} [{unit}]", "nameLocation": "middle",
                  "nameGap": 24, **axis, "axisLabel": {**axis["axisLabel"], "hideOverlap": True}},
        "yAxis": {"type": "value", "name": f"Volume [{vol_unit}]", "nameLocation": "middle", "nameGap": 50, **axis,
                  "axisLabel": {**axis["axisLabel"], ":formatter": charts.NUM_FMT},
                  "splitLine": {"show": True, "lineStyle": {"color": c["grid"], "width": 1}}},
        "series": [{"type": "bar", "data": data, "barCategoryGap": "6%", "color": pal[0]}],
    }


def profile_options(dark: bool, centres: np.ndarray, prof: dict[str, np.ndarray], shown: Sequence[str], *,
                    axis: str, lunit: str, field: str, unit: str) -> dict[str, Any]:
    names = {"mean": "mean (volume-weighted)", "max": "max", "min": "min"}
    ks = [k for k in HOWS if k in shown and k in prof]
    series = [(names[k], [[float(x), charts.clean(float(y))] for x, y in zip(centres, prof[k])]) for k in ks]
    return charts.line_options(dark, series, x_name=f"{axis} [{lunit}]", y_name=f"{field} [{unit}]", zoom=False,
                               legend=len(series) > 1, slots=[HOWS.index(k) for k in ks])


def series_options(dark: bool, points: list[TimePoint], metric: str, threshold: float | None, *, unit: str,
                   vol_unit: str) -> dict[str, Any]:
    y = {"above_vol": f"[{vol_unit}]", "above_cells": "[cells]"}.get(metric, f"[{unit}]")
    data = [[p.time * 1e3, charts.clean(metric_value(p, metric, threshold))] for p in points if not p.error]
    return charts.line_options(dark, [(METRICS[metric], data)], x_name="Simulated time [ms]",
                               y_name=f"{METRICS[metric]} {y}", zoom=False, legend=False)


def stats_html(s: Stats, unit: str, lunit: str) -> str:
    def at(p: tuple[float, float, float] | None) -> str:
        return f"({p[0]:.4g}, {p[1]:.4g}, {p[2]:.4g})" if p else DASH
    u = f" [{esc(unit)}]" if unit else ""
    head = (f"<tr><th class='num'>Min{u}</th><th class='num'>Max{u}</th><th class='num'>Mean{u}</th>"
            f"<th class='num' title='Each cell weighted by its volume (graded meshes)'>Mean, volume-weighted{u}</th>"
            f"<th class='num' title='Volume-weighted: {fnum(s.wstd, 4)}'>Std{u}</th>"
            f"<th class='num'>Min at x, y, z [{lunit}]</th><th class='num'>Max at x, y, z [{lunit}]</th></tr>")
    row = (f"<tr><td class='num'>{fnum(s.min, 6)}</td><td class='num'>{fnum(s.max, 6)}</td>"
           f"<td class='num'>{fnum(s.mean, 6)}</td><td class='num'>{fnum(s.wmean, 6)}</td>"
           f"<td class='num'>{fnum(s.std, 4)}</td><td class='num'>{at(s.min_at)}</td>"
           f"<td class='num'>{at(s.max_at)}</td></tr>")
    return "<table class='gf-plain'>" + head + row + "</table>"


def header_text(grid: StructuredGrid, box: Box, s: Stats) -> str:
    lunit, sc, vunit, _ = units(grid)
    nx, ny, nz = box_cells(grid, box)
    b = ", ".join(f"{a} {box.lo[k] * sc:.4g} … {box.hi[k] * sc:.4g}" for k, a in enumerate("xyz"))
    out = f"{plural(s.cells, 'cell')} ({nx} × {ny} × {nz}) · {fnum(s.volume_mm3, 5)} {vunit} · {b} {lunit}"
    if s.excluded:
        out += f" · {s.excluded} gas cells excluded"
    if s.valid < s.cells:
        out += f" · {s.cells - s.valid} without a finite value ignored"
    return out


def _key(case: Path, field: str, box: Box, gas: bool, region: str | None = None) -> tuple:
    return (str(case), field, box, gas, region_signature(case, region))


def _run_series(key: tuple, total: int, *args: Any, **kw: Any) -> None:
    """Worker (thread): the results go to _TS, so a rebuilt panel finds them."""
    ev, prog, _ = _RUN[key]
    try:
        pts = time_series(*args, cancel=ev, progress=prog, **kw)
        note = f"cancelled after {len(pts)} of {total} times" if ev.is_set() else ""
        _TS[key] = (tuple(kw.get("thresholds", ())), pts, note)
        while len(_TS) > 8:
            _TS.pop(next(iter(_TS)))
    finally:
        _RUN.pop(key, None)


# -- the panel ---------------------------------------------------------------------------

def selection_panel(ctx: Ctx, *, case: Path, grid: StructuredGrid, box: Box, field: str, time_name: str,
                    values: np.ndarray, unit: str, gas_mask: np.ndarray | None, region: str | None = None) -> None:
    """Renders into the current container. values: (n_cells,) of `field` at time_name; gas_mask: True where
    the cell is gas and the field means nothing (excluded; per time in the time history), or None. region: a
    pipeline region filter (values are NaN outside it at time_name; the time history applies it per time)."""
    p = ctx.prefs
    lunit, _, vunit, vs = units(grid)
    sel = box_mask(grid, box)
    vols = grid.cell_volumes().reshape(-1)
    s = stats(values, sel, vols, gas_mask, grid=grid)
    presets = metal_temperatures(case) if unit == "K" else {}
    thr_by_field: dict[str, float | None] = p.setdefault("sel_thr", {})
    if field not in thr_by_field:
        thr_by_field[field] = presets.get("Tsolidus")
    with group(f"Selection · {field} at t = {time_name} s" + (f" · region {region}" if region else ""),
               "select_all", classes="w-full"):
        ui.label(header_text(grid, box, s)).classes("gf-mono")
        if s.cells == 0 or s.valid == 0:
            banner("No cell centre inside the box." if s.cells == 0 else
                   "No selected cell has a finite value (all excluded or NaN).", "info", "warn")
            return
        ui.html(stats_html(s, unit, lunit), sanitize=False).classes("q-mt-xs")
        with ui.row().classes("items-center no-wrap q-mt-xs").style("gap:6px;flex-wrap:wrap"):
            ui.label(f"Threshold [{unit or '-'}]").classes("gf-muted")
            thr_in = text_input("" if thr_by_field[field] is None else f"{thr_by_field[field]:.6g}",
                                placeholder="none", width="110px")
            thr_in.tooltip("Enter to apply: cells and volume of the selection above this value")
            for k, v in presets.items():
                button(f"{k} {v:.6g} K", lambda v=v: set_thr(v), tip=f"{k} of the metal "
                       "(constant/physicalProperties.phase1)")
            above_lbl = ui.label("").classes("gf-mono")
        with ui.tabs(value=p.get("sel_tab", TABS[0]) if p.get("sel_tab") in TABS else TABS[0],
                     on_change=lambda e: (p.__setitem__("sel_tab", e.value), render())) \
                .props("dense no-caps inline-label align=left").classes("gf-tabs q-mt-sm") as tabs:
            for t in TABS:
                ui.tab(t)
        body = ui.element("div").classes("w-full")

    def threshold() -> float | None:
        return thr_by_field.get(field)

    def show_above() -> None:
        t = threshold()
        if t is None:
            above_lbl.text = ""
            return
        a = above(values, sel, vols, t, gas_mask, vol_scale=vs)
        above_lbl.text = (f"above {t:.6g} {unit}: {plural(a.cells, 'cell')}, {fnum(a.volume_mm3, 5)} {vunit}"
                          + (f" ({a.fraction:.1%} of the selection)" if a.fraction is not None else ""))

    def set_thr(v: float | None) -> None:
        same = v == thr_by_field.get(field)
        thr_by_field[field] = v
        thr_in.value = "" if v is None else f"{v:.6g}"
        show_above()
        if not same and tabs.value == "Time history":
            render()

    def on_thr(_=None) -> None:
        txt = (thr_in.value or "").strip()
        try:
            v = float(txt) if txt else None
        except ValueError:
            ui.notify("Threshold: enter a number", type="warning")
            return
        if v is not None and not math.isfinite(v):
            ui.notify("Threshold: enter a finite number", type="warning")
            return
        set_thr(v)

    thr_in.on("keydown.enter", on_thr)
    thr_in.on("blur", on_thr)

    def chart_box(cap: str, opts: dict[str, Any]) -> None:
        with ui.element("div").classes("gf-chart-box w-full q-mt-xs").style("height:250px"):
            ui.label(cap).classes("cap")
            ui.echart(opts).classes("gf-chart")

    def export(text: str, name: str) -> None:
        ui.download.content(text, name, "text/csv")

    def fname(kind: str) -> str:
        return f"{case.name}_{field}_{kind}.csv".replace("/", "_")

    def render_hist() -> None:
        bins = int(p.get("sel_bins", 30))
        h = histogram(values, sel, vols, bins, gas_mask, vol_scale=vs)
        with ui.row().classes("items-center").style("gap:6px"):
            ui.label("Bins").classes("gf-muted")
            ui.select([10, 20, 30, 50, 100], value=bins if bins in (10, 20, 30, 50, 100) else 30,
                      on_change=lambda e: (p.__setitem__("sel_bins", int(e.value)), render()))\
                .props("dense outlined options-dense").classes("gf-input").style("width:80px")
            button("Export CSV", lambda: export(histogram_csv(h, field, unit, vunit), fname(f"histogram_{time_name}")),
                   icon="download", tip="Bin edges, volume and cells per bin")
        chart_box(f"Volume-weighted histogram of {field} [{unit}] in the selection, t = {time_name} s",
                  hist_options(ctx.dark, h, field=field, unit=unit, vol_unit=vunit))

    def render_profile() -> None:
        ax = p.get("sel_axis", "z") if p.get("sel_axis") in ("x", "y", "z") else "z"
        how = p.get("sel_how", "mean") if p.get("sel_how") in HOWS + ("all",) else "mean"
        prof = {}
        cs = np.zeros(0)
        for k in HOWS:
            cs, prof[k] = profile(grid, values, sel, ax, k, gas_mask, vols)
        with ui.row().classes("items-center").style("gap:6px"):
            ui.label("Along").classes("gf-muted")
            ui.toggle(["x", "y", "z"], value=ax, on_change=lambda e: (p.__setitem__("sel_axis", e.value), render()))\
                .props("dense no-caps unelevated size=sm toggle-color=primary")
            ui.toggle({"mean": "Mean", "max": "Max", "min": "Min", "all": "All"}, value=how,
                      on_change=lambda e: (p.__setitem__("sel_how", e.value), render()))\
                .props("dense no-caps unelevated size=sm toggle-color=primary")
            button("Export CSV", lambda: export(profile_csv(ax, lunit, cs, prof, field, unit),
                                                fname(f"profile_{ax}_{time_name}")),
                   icon="download", tip="Mean (volume-weighted), max and min per cell row")
        shown = HOWS if how == "all" else (how,)
        chart_box(f"{field} [{unit}] along {ax}: per cell row of the selection, t = {time_name} s",
                  profile_options(ctx.dark, cs, prof, shown, axis=ax, lunit=lunit, field=field, unit=unit))

    gas = gas_mask is not None
    key = _key(case, field, box, gas, region)

    def render_series() -> None:
        metric = p.get("sel_metric", "max") if p.get("sel_metric") in METRICS else "max"
        with ui.row().classes("items-center").style("gap:6px;flex-wrap:wrap"):
            go = button("Compute over all times", icon="calculate", primary=True,
                        tip=f"Reads {field}" + (" and the metal fraction" if gas else "") + " of every written time")
            stop = button("Cancel", icon="stop", tip="Stop after the current time (keeps the times done)")
            ui.label("Metric").classes("gf-muted")
            ui.select(METRICS, value=metric, on_change=lambda e: (p.__setitem__("sel_metric", e.value), render()))\
                .props("dense outlined options-dense").classes("gf-input").style("width:200px")
            exp = button("Export CSV", icon="download", tip="All metrics of every time")
            status = ui.label("").classes("gf-muted")
        out = ui.element("div").classes("w-full")
        shown = {"v": None}

        def draw() -> None:
            got = _TS.get(key)
            running = _RUN.get(key)
            go.set_enabled(running is None)
            stop.set_enabled(running is not None)
            if running is not None:
                status.text = f"reading {running[1][0]} / {running[2]} times..."
            if got is None:
                exp.set_enabled(False)
                if running is None:
                    status.text = "Not computed yet."
                return
            exp.set_enabled(True)
            if shown["v"] is got:
                return
            shown["v"] = got
            thrs, pts, note = got
            bad = sum(1 for q in pts if q.error)
            if running is None:
                status.text = (plural(len(pts) - bad, "time") + (f", {bad} not readable" if bad else "")
                               + (f" ({note})" if note else ""))
            out.clear()
            with out:
                t = threshold()
                if metric.startswith("above") and (t is None or not any(math.isclose(t, x) for x in thrs)):
                    banner("Volume above threshold: set a threshold, then compute again (the history was computed "
                           f"for {', '.join(f'{x:.6g}' for x in thrs) or 'no threshold'}).", "info", "warn")
                chart_box(f"{METRICS[metric]} of {field} in the selection over time"
                          + (" (gas cells of each time excluded)" if gas else "")
                          + (f" (region {region} of each time)" if region else ""),
                          series_options(ctx.dark, pts, metric, t, unit=unit, vol_unit=vunit))

        async def compute() -> None:
            if key in _RUN:
                return
            names = [n for _, n in time_dirs(case)]
            thrs = sorted({x for x in [threshold(), *presets.values()] if x is not None})
            _RUN[key] = (threading.Event(), [0], len(names))
            draw()
            await run.io_bound(_run_series, key, len(names), case, field, names, sel, vols, ctx.cfg,
                               thresholds=thrs, exclude_gas=gas, grid=grid, region=region)

        def cancel() -> None:
            r = _RUN.get(key)
            if r is not None:
                r[0].set()

        def do_export() -> None:
            got = _TS.get(key)
            if got:
                export(series_csv(got[1], field, unit, vunit), fname("history"))

        go.on_click(compute)
        stop.on_click(cancel)
        exp.on_click(do_export)
        ui.timer(0.5, draw)          # progress, and the result when the worker is done
        draw()

    def render() -> None:
        body.clear()
        with body:
            {"Histogram": render_hist, "Profile": render_profile, "Time history": render_series}[tabs.value]()

    show_above()
    render()
