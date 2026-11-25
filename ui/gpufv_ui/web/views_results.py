"""Results views: melt-pool metrics, comparison with a reference case, 2-D
field preview and ParaView."""

from __future__ import annotations

import inspect
import json
import threading
from pathlib import Path

import numpy as np
from nicegui import run, ui

from ..adapter.fields import (FieldFormatError, field_exists, nearest_index, read_field, scalar_fields_in,
                              slice_plane, structured_grid, time_dirs)
from ..adapter import derived, timeplot, vectors
from ..adapter import volume as vo
from ..adapter.foamdict import FoamDict
from ..adapter.meltpool import MeltCache, MeltMetrics
from ..config import expand
from . import actions, charts
from .common import (DASH, banner, button, code_block, esc, fnum, group, kv, measure_list, plural,
                     refresh_times_button, text_input, win_path)
from .context import Ctx
from ..adapter.views_store import ViewStore
from .playback import Playback, views_bar
from .plot_time import plot_time_panel
from .shell import register
from .theme import COLORMAPS, colormap_name

_CACHE = MeltCache()
_CACHE_LOCK = threading.Lock()


def metrics_for(case: Path, names: list[str], cfg, cancel: threading.Event | None = None,
                progress: list[int] | None = None) -> list[MeltMetrics]:
    out = []
    for n in names:
        if cancel is not None and cancel.is_set():
            break
        with _CACHE_LOCK:
            m = _CACHE.get_or_compute(case, n, cfg)
        out.append(m)
        if progress is not None:
            progress[0] += 1
    return out


def cached_only(case: Path, names: list[str], cfg) -> dict[str, MeltMetrics]:
    out = {}
    with _CACHE_LOCK:
        for n in names:
            k = _CACHE._key(case, n, cfg)
            if k in _CACHE.data:
                try:
                    out[n] = MeltMetrics.from_json(_CACHE.data[k])
                except (KeyError, TypeError):
                    pass
    return out


def _f(v: float | None, d: int = 4) -> str:
    return fnum(v, d) if v is not None else DASH


def metrics_rows(ms: list[MeltMetrics]) -> str:
    rows = []
    two = any(m.metal_b_cells is not None for m in ms)        # beamWeldFoam's second metal written
    for m in ms:
        e, t, fz = m.molten_eps, m.molten_T, m.fusion_zone
        if m.error:
            rows.append(f"<tr><td class='num'>{m.time * 1e3:.3f}</td><td colspan='{12 if two else 9}' "
                        f"class='st-warn'>{esc(m.error)}</td></tr>")
            continue
        b_cols = ""
        if two:
            share = f"{m.pool_b_share:.1%}" if m.pool_b_share is not None else DASH
            b_cols = (f"<td class='num'>{m.metal_b_cells if m.metal_b_cells is not None else DASH}</td>"
                      f"<td class='num'>{m.molten_b_cells if m.molten_b_cells is not None else DASH}</td>"
                      f"<td class='num'>{share}</td>")
        rows.append(
            f"<tr><td class='num'>{m.time * 1e3:.3f}</td><td class='num'>{_f(m.peak_T, 5)}</td>"
            f"<td class='num'>{e.cells if e else 0}</td><td class='num'>{_f(e.width_mm if e else None)}</td>"
            f"<td class='num'>{_f(e.depth_mm if e else None)}</td><td class='num'>{_f(e.length_mm if e else None)}</td>"
            f"<td class='num'>{_f(e.volume_mm3 if e else None)}</td>"
            f"<td class='num'>{t.cells if t else 0}</td>"
            f"<td class='num'>{(_f(t.width_mm) + ' / ' + _f(t.depth_mm) + ' / ' + _f(t.length_mm)) if t else DASH}</td>"
            f"<td class='num'>{(_f(fz.width_mm) + ' / ' + _f(fz.depth_mm) + ' / ' + _f(fz.length_mm)) if fz else DASH}"
            f"</td>{b_cols}</tr>")
    head = ("<tr><th class='num'>Time [ms]</th><th class='num'>Peak T [K]</th><th class='num'>Molten cells</th>"
            "<th class='num'>Width [mm]</th><th class='num'>Depth [mm]</th><th class='num'>Length [mm]</th>"
            "<th class='num'>Volume [mm³]</th><th class='num'>Cells T&gt;Ts</th>"
            "<th class='num'>W / D / L, T&gt;Ts [mm]</th><th class='num'>Fusion zone W / D / L [mm]</th>"
            + ("<th class='num'>Metal-B cells</th><th class='num'>Molten metal-B cells</th>"
               "<th class='num'>Metal B in the pool</th>" if two else "") + "</tr>")
    return "<table class='gf-plain'>" + head + "".join(rows) + "</table>"


DEFINITION = ("Molten cells: metal (alpha.phase1 > 0.5) with liquid fraction epsilon1 > 0.5; the T > Ts columns use "
              "T > Tsolidus instead. Width, depth and length are the x, y and z extents between molten cell centres "
              "(add one cell size for the full extent); peak T is over all cells. With a second metal, 'Metal B in "
              "the pool' is metal B's share of the molten metal.")


# ---------------------------------------------------------------------- melt pool
@register("meltpool", "Results", "Melt pool", "water_drop")
def meltpool(ctx: Ctx) -> None:
    if ctx.case is None:
        with ui.element("div").classes("gf-ws"):
            banner("No case selected.")
        return
    case = ctx.case
    names = [n for t, n in time_dirs(case) if t > 0]
    with ui.element("div").classes("gf-ws"):
        if structured_grid(case) is None:
            banner("Melt-pool metrics need a single-block structured mesh (system/blockMeshDict): not available "
                   "for this case.", "info", "warn")
            return
        if not names:
            banner("No written time directory after t = 0 yet.", "info")
            return
        with ui.row().classes("items-center").style("gap:8px"):
            btn = button(f"Compute {plural(len(names), 'written time')}", icon="calculate", primary=True,
                         tip="Reads Temperature, alpha.phase1 and epsilon1 of each time (cached)")
            status = ui.label("").classes("gf-muted")
        ui.label(DEFINITION).classes("gf-note")
        charts_row = ui.row().classes("w-full no-wrap").style("gap:6px;height:260px")
        table = ui.html("", sanitize=False)

    def draw(ms: list[MeltMetrics]) -> None:
        ms = sorted([m for m in ms if not m.error], key=lambda m: m.time) + [m for m in ms if m.error]
        table.content = metrics_rows(ms) if ms else "<div class='gf-muted'>No metrics yet: press Compute.</div>"
        good = [m for m in ms if not m.error]
        charts_row.clear()
        if not good:
            return
        with charts_row:
            with ui.element("div").classes("gf-chart-box").style("flex:1"):
                ui.label("Melt-pool dimensions (epsilon1 > 0.5) [mm]").classes("cap")
                ui.echart(charts.line_options(ctx.dark, [
                    ("width (x)", [[m.time * 1e3, m.molten_eps.width_mm if m.molten_eps else 0] for m in good]),
                    ("depth (y)", [[m.time * 1e3, m.molten_eps.depth_mm if m.molten_eps else 0] for m in good]),
                    ("length (z)", [[m.time * 1e3, m.molten_eps.length_mm if m.molten_eps else 0] for m in good])],
                    x_name="Simulated time [ms]", y_name="[mm]", zoom=False)).classes("gf-chart")
            with ui.element("div").classes("gf-chart-box").style("flex:1"):
                ui.label("Peak temperature [K]").classes("cap")
                ui.echart(charts.line_options(ctx.dark, [("peak T", [[m.time * 1e3, m.peak_T] for m in good])],
                                              x_name="Simulated time [ms]", y_name="[K]", zoom=False, legend=False,
                                              slots=[1])).classes("gf-chart")

    draw(list(cached_only(case, names, ctx.cfg).values()))

    async def compute() -> None:
        btn.disable()
        prog = [0]
        status.text = f"computing 0 / {len(names)}..."
        t = ui.timer(0.5, lambda: setattr(status, "text", f"computing {prog[0]} / {len(names)}..."))
        try:
            ms = await run.io_bound(metrics_for, case, names, ctx.cfg, None, prog)
        finally:
            t.cancel()
            btn.enable()
        status.text = plural(len(ms), "time")
        draw(ms)
    btn.on_click(compute)


# ---------------------------------------------------------------------- compare
@register("compare_ref", "Results", "Compare to reference", "compare_arrows")
def compare_ref(ctx: Ctx) -> None:
    if ctx.case is None:
        with ui.element("div").classes("gf-ws"):
            banner("No case selected.")
        return
    case = ctx.case
    ref_default = str(expand(ctx.cfg.get("reference.case", ""))) if ctx.cfg.get("reference.case") else None
    opts = {str(c.path): f"{c.display_name} ({c.root.label if c.root else 'other'})" for c in ctx.state.cases
            if c.path != case}
    if ref_default and ref_default not in opts and Path(ref_default).is_dir():
        opts[ref_default] = Path(ref_default).name
    ref = ctx.prefs.get("ref_case", ref_default if ref_default in opts else (next(iter(opts), None)))
    with ui.element("div").classes("gf-ws"):
        with ui.row().classes("items-center").style("gap:8px"):
            ui.label("Reference case:")
            sel = ui.select(opts, value=ref, with_input=True).props("dense outlined options-dense")\
                .classes("gf-input").style("min-width:380px")
            btn = button("Compare at matching times", icon="compare_arrows", primary=True)
            status = ui.label("").classes("gf-muted")
        ui.label(DEFINITION).classes("gf-note")
        from ..adapter import cooling as co, power_curve as pc
        if co.melting_profile(case) is not None:
            banner(pc.CPU_NOTE + " A CPU (beamWeldFoam) reference run of the same case had a different beam power.",
                   "warning", "warn")
        out = ui.element("div").classes("w-full")

    def matching(a: Path, b: Path) -> list[tuple[str, str]]:
        ta, tb = time_dirs(a), time_dirs(b)
        pairs = []
        for t, n in ta:
            if t <= 0:
                continue
            m = next((nb for tt, nb in tb if abs(tt - t) <= 1e-9 * max(1.0, abs(t))), None)
            if m:
                pairs.append((n, m))
        return pairs

    async def compare() -> None:
        if not sel.value:
            ui.notify("Choose a reference case", type="warning")
            return
        ctx.prefs["ref_case"] = sel.value
        rp = Path(sel.value)
        pairs = matching(case, rp)
        out.clear()
        if not pairs:
            with out:
                banner(f"No common written times between {case.name} and {rp.name}.", "info", "warn")
            return
        btn.disable()
        status.text = f"computing {len(pairs)} matching times (both cases)..."
        try:
            ma = await run.io_bound(metrics_for, case, [a for a, _ in pairs], ctx.cfg)
            mb = await run.io_bound(metrics_for, rp, [b for _, b in pairs], ctx.cfg)
        finally:
            btn.enable()
        status.text = plural(len(pairs), "matching time")
        with out:
            def dim(m: MeltMetrics, k: str) -> float | None:
                return getattr(m.molten_eps, k) if m.molten_eps else (0.0 if not m.error else None)

            def pct(a: float | None, b: float | None) -> str:
                if a is None or b is None or b == 0:
                    return DASH
                return f"{(a - b) / b * 100:+.1f} %"
            rows = []
            for a, b in zip(ma, mb):
                cells = [f"<td class='num'>{a.time * 1e3:.3f}</td>"]
                for k in ("width_mm", "depth_mm", "length_mm"):
                    cells.append(f"<td class='num'>{_f(dim(a, k))}</td><td class='num'>{_f(dim(b, k))}</td>"
                                 f"<td class='num'>{pct(dim(a, k), dim(b, k))}</td>")
                cells.append(f"<td class='num'>{_f(a.peak_T, 5)}</td><td class='num'>{_f(b.peak_T, 5)}</td>"
                             f"<td class='num'>{pct(a.peak_T, b.peak_T)}</td>")
                rows.append("<tr>" + "".join(cells) + "</tr>")
            hdr = ("<tr><th rowspan=2 class='num'>Time [ms]</th><th colspan=3>Width [mm]</th><th colspan=3>Depth [mm]"
                   "</th><th colspan=3>Length [mm]</th><th colspan=3>Peak T [K]</th></tr><tr>"
                   + "<th class='num'>run</th><th class='num'>ref</th><th class='num'>Δ</th>" * 4 + "</tr>")
            with ui.row().classes("w-full no-wrap").style("gap:6px;height:240px"):
                for k, label, slot in (("width_mm", "Width (x)", 0), ("depth_mm", "Depth (y)", 2),
                                       ("length_mm", "Length (z)", 3)):
                    with ui.element("div").classes("gf-chart-box").style("flex:1"):
                        ui.label(f"{label} [mm]: run vs reference").classes("cap")
                        ui.echart(charts.line_options(ctx.dark, [
                            ("this run", [[m.time * 1e3, dim(m, k)] for m in ma]),
                            ("reference", [[m.time * 1e3, dim(m, k)] for m in mb])],
                            x_name="Simulated time [ms]", y_name="[mm]", zoom=False, slots=[slot, 1]))\
                            .classes("gf-chart")
            ui.html("<table class='gf-plain'>" + hdr + "".join(rows) + "</table>", sanitize=False)\
                .classes("q-mt-sm")
    btn.on_click(compare)


# ---------------------------------------------------------------------- field preview
PLANES = {"xy": "Cross-section x-y at z (beam position)", "zy": "Longitudinal z-y at x", "zx": "Plan view z-x at y"}
UNITS = {"Temperature": "K", "T": "K", "alpha.phase1": "-", "epsilon1": "-", "p_rgh": "Pa", "p": "Pa",
         "Tmax": "K", "fusionZone": "-", "dsigmadT": "N/(m·K)"}
MODES = {"pan": "Pan / zoom", "select": "Select box"}
DEPTHS = {"layer": "Slice layer", "range": "Range"}
HINTS = {"pan": "Wheel: zoom at the cursor · drag: pan · hover: cell value",
         "select": "Drag a rectangle on the slice: the cells whose centres are inside are selected · wheel: zoom"}
RULER_KINDS = {"dist": "Distance", "radius": "Radius", "arc": "Arc (3 points)"}
RULER_HINTS = {"dist": "click two points", "radius": "press on the centre and drag to the edge",
               "arc": "click three points on an edge or arc"}
RULER_MAX = 20                        # measurements kept (all planes)


def _take_brush_js(el_id: int) -> str:
    """Gives the chart's mouse to the rect brush once the chart exists (it initialises asynchronously)."""
    return ("(() => { let n = 0; const go = () => { const e = getElement(%d); const c = e && e.chart; "
            "if (c) c.dispatchAction({type: 'takeGlobalCursor', key: 'brush', brushOption: {brushType: 'rect', "
            "brushMode: 'single'}}); else if (n++ < 100) setTimeout(go, 30); }; go(); })()" % el_id)


def _ruler_js(el_id: int, drag: bool = False) -> str:
    """Reports clicks inside the plot area of the chart (data coordinates of both axes) as the 'gfp_ruler' event;
    drag (the Radius ruler): a press on the centre, a drag drawing the circle live (a round div over the chart: the
    axes have equal scales) and the release as 'gfp_ruler_drag' {x0, y0 (the centre), x1, y1 (the edge)}."""
    return ("(() => { let n = 0; const go = () => { const e = getElement(%d); const c = e && e.chart; if (!c) { "
            "if (n++ < 100) setTimeout(go, 30); return; } const zr = c.getZr(), drag = %s; "
            "const data = q => { const d = c.convertFromPixel({xAxisIndex: 0, yAxisIndex: 0}, q); "
            "return d && isFinite(d[0]) && isFinite(d[1]) ? d : null; }; "
            "const send = (k, a) => { if (typeof emitEvent === 'function') emitEvent(k, Object.assign({el: %d}, a)); }; "
            "if (!drag) { zr.on('click', ev => { const q = [ev.offsetX, ev.offsetY]; if (!c.containPixel('grid', q)) "
            "return; const d = data(q); if (d) send('gfp_ruler', {x: d[0], y: d[1]}); }); return; } "
            "const dom = c.getDom(); if (getComputedStyle(dom).position === 'static') dom.style.position = 'relative'; "
            "let s = null; "
            "zr.on('mousedown', ev => { const q = [ev.offsetX, ev.offsetY]; const d = data(q); "
            "if (!c.containPixel('grid', q) || !d) return; const ring = document.createElement('div'); "
            "ring.style.cssText = 'position:absolute;pointer-events:none;border:2px solid #fff;border-radius:50%%;"
            "box-shadow:0 0 0 1.5px rgba(0,0,0,.65), inset 0 0 0 1.5px rgba(0,0,0,.65);z-index:5'; "
            "const lab = document.createElement('div'); lab.style.cssText = 'position:absolute;pointer-events:none;"
            "font:11px monospace;padding:1px 5px;background:rgba(0,0,0,.7);color:#fff;border-radius:2px;z-index:6'; "
            "dom.append(ring, lab); s = {q, d, ring, lab}; }); "
            "zr.on('mousemove', ev => { if (!s) return; const r = Math.hypot(ev.offsetX - s.q[0], ev.offsetY - s.q[1]); "
            "Object.assign(s.ring.style, {left: (s.q[0] - r) + 'px', top: (s.q[1] - r) + 'px', width: 2 * r + 'px', "
            "height: 2 * r + 'px'}); const d = data([ev.offsetX, ev.offsetY]); if (d) { s.lab.textContent = 'R ' + "
            "Math.hypot(d[0] - s.d[0], d[1] - s.d[1]).toPrecision(4); Object.assign(s.lab.style, {left: (s.q[0] + 6) "
            "+ 'px', top: (s.q[1] - r - 20) + 'px'}); } }); "
            "const end = ev => { if (!s) return; const t = s; s = null; t.ring.remove(); t.lab.remove(); "
            "const d = data([ev.offsetX, ev.offsetY]); if (d && Math.hypot(ev.offsetX - t.q[0], ev.offsetY - t.q[1]) > 3) "
            "send('gfp_ruler_drag', {x0: t.d[0], y0: t.d[1], x1: d[0], y1: d[1]}); }; "
            "zr.on('mouseup', end); zr.on('globalout', ev => { if (s) { s.ring.remove(); s.lab.remove(); s = null; } }); "
            "}; go(); })()" % (el_id, "true" if drag else "false", el_id))


def _depth_bar(dom: tuple[float, float], rng: tuple[float, float], pos: float) -> str:
    """HTML: the domain along the slice normal, the selection's depth range (bar) and the slice (red tick)."""
    lo, hi = min(dom), max(dom)
    span = (hi - lo) or 1.0

    def pct(v: float) -> float:
        return min(100.0, max(0.0, (v - lo) / span * 100))
    a, b = pct(min(rng)), pct(max(rng))
    return (f"<div class='gf-depthbar'><div class='rng' style='left:{a:.2f}%;width:{max(b - a, 0.6):.2f}%'></div>"
            f"<div class='pos' style='left:{pct(pos):.2f}%'></div></div>")


def _n_in(centres: np.ndarray, rng: list[float]) -> int:
    lo, hi = min(rng), max(rng)
    tol = 1e-9 * max(1.0, abs(hi - lo))
    return int(np.count_nonzero((centres >= lo - tol) & (centres <= hi + tol)))


@register("preview", "Results", "Field preview", "grid_view")
def preview(ctx: Ctx) -> None:
    if ctx.case is None:
        with ui.element("div").classes("gf-ws"):
            banner("No case selected.")
        return
    case = ctx.case
    g = structured_grid(case)
    times = time_dirs(case)
    with ui.element("div").classes("gf-ws-fill").style("height:auto;min-height:100%"):
        if g is None:
            banner("The field preview needs a single-block structured mesh: not available for this case.", "info")
            return
        if not times:
            banner("No written time directory.", "info")
            return
        p = ctx.prefs
        tnames = [n for _, n in times]
        if p.get("pv_case") != str(case):
            p.update(pv_case=str(case), pv_time=tnames[-1], pv_field=None, pv_plane="xy", pv_index=None,
                     pv_sel=None, pv_zoom=None, pv_point=None, pv_ruler=None, pv_rulers=None)
            if not p.get("pv_lock"):
                p["pv_range"] = None
        p["pv_cmap"] = colormap_name(p.get("pv_cmap"))          # old names ("Blue (sequential)") still work
        unit = "mm" if g.source != "indices" else "cell"
        scale = 1e3 if g.source != "indices" else 1.0
        with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
            ui.label("Time [s]")
            t_sel = ui.select(tnames, value=p.get("pv_time") if p.get("pv_time") in tnames else tnames[-1])\
                .props("dense outlined options-dense").classes("gf-input").style("width:120px")
            refresh_times_button(case, tnames, [t_sel])
            ui.label("Field")
            f_sel = ui.select([], value=None).props("dense outlined options-dense").classes("gf-input")\
                .style("width:150px")
            ui.label("Plane")
            pl_sel = ui.select(PLANES, value=p.get("pv_plane", "xy")).props("dense outlined options-dense")\
                .classes("gf-input").style("width:235px")
            ui.label("Colours")
            cm_sel = ui.select(list(COLORMAPS), value=p["pv_cmap"]).props("dense outlined options-dense")\
                .classes("gf-input").style("width:120px")
            ui.label("Region")
            rg_names = derived.load(case).region_names()
            rg_sel = ui.select(rg_names, value=p.get("pv_region") if p.get("pv_region") in rg_names else "All cells")\
                .props("dense outlined options-dense").classes("gf-input").style("width:140px")\
                .tooltip("Show only the cells of a region (built-in, or your own from Results › Filters & pipeline); "
                         "the others are left empty. The selection, Plot over time and Playback use it too, each "
                         "time with its own cells (the region's conditions read at that time)")
        with ui.row().classes("items-center no-wrap w-full").style("gap:8px"):
            pos_lbl = ui.label("").classes("gf-mono").style("min-width:170px")
            slider = ui.slider(min=0, max=1, step=1, value=0).props("dense label-always=false").style("flex:1")
            beam_btn = button("At beam", icon="my_location", tip="Move the plane to the beam centre at this time")
        with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
            mode_tg = ui.toggle(MODES, value=p.get("pv_mode", "pan") if p.get("pv_mode") in MODES else "pan")\
                .props("dense no-caps unelevated size=sm toggle-color=primary").style("font-size:11px")\
                .tooltip("Pan / zoom: drag moves the image. Select box: drag draws the selection.")
            zoom_btn = button("Reset zoom", icon="zoom_out_map", tip="Show the whole plane again")
            clear_btn = button("Clear selection", icon="deselect", tip="Remove the selection box")
            hint = ui.label(HINTS[mode_tg.value]).classes("gf-muted").style("font-size:11px")
            ruler_sw = ui.switch("Ruler", value=bool(p.get("pv_ruler_on"))).props("dense")\
                .tooltip("Measure on the slice. Distance: click two points. Radius: press on the centre and drag "
                         "to the edge (the drag measures instead of panning). Arc: click three points on an edge or "
                         "arc, for the circle through them")
            ruler_kind = ui.toggle(RULER_KINDS, value=p.get("pv_ruler_kind") if p.get("pv_ruler_kind") in RULER_KINDS
                                   else "dist")\
                .props("dense no-caps unelevated size=sm toggle-color=primary").style("font-size:11px")
            ruler_clear = button("Clear all", icon="straighten", tip="Remove all measurements on this plane")
        with ui.row().classes("items-center").style("gap:4px;flex-wrap:wrap") as ruler_row:
            ruler_box = ui.row().classes("items-center").style("gap:4px;flex-wrap:wrap")
            ruler_lbl = ui.label("").classes("gf-muted").style("font-size:11px")
        with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
            gl_sw = ui.switch("Arrows", value=bool(p.get("pv_gl"))).props("dense")\
                .tooltip("Velocity arrows (in-plane components of a vector field) on the slice")
            gl_vec = ui.select([], value=None).props("dense outlined options-dense").classes("gf-input")\
                .style("width:110px").tooltip("Vector field")
            gl_phase = ui.select({"all": "all phases", "gas": "gas only", "metal": "metal only"},
                                 value=p.get("pv_gl_phase", "all")).props("dense outlined options-dense")\
                .classes("gf-input").style("width:130px").tooltip("Phase filter (alpha.phase1 < 0.5 is gas)")
            ui.label("every").classes("gf-muted")
            gl_stride = ui.number(value=p.get("pv_gl_stride"), min=1, step=1, format="%d", placeholder="auto")\
                .props("dense outlined").classes("gf-input").style("width:80px")\
                .tooltip("Every n-th cell (empty: about 32 arrows along the longer axis)")
            ui.label("length").classes("gf-muted")
            # the value is shown beside the slider: an always-on bubble covers the row above
            gl_scale = ui.slider(min=0.25, max=4, step=0.25, value=float(p.get("pv_gl_scale", 1.0)))\
                .props("dense label").style("width:140px")\
                .tooltip("Length scale: x1 = a typical arrow (95th percentile of the speeds) fills its spacing; "
                         "faster ones are capped")
            ui.label().classes("gf-mono").style("font-size:11px;min-width:34px")\
                .bind_text_from(gl_scale, "value", backward=lambda v: f"× {v:g}")
            gl_note = ui.label("").classes("gf-muted").style("font-size:11px")
        vb_out = ui.element("div").classes("w-full")
        info = ui.label("").classes("gf-muted")
        with ui.row().classes("w-full no-wrap items-stretch").style("gap:6px;min-height:300px"):
            box = ui.element("div").classes("gf-chart-box").style("flex:1;min-width:0;overflow:auto")
            with ui.element("div").style("width:204px;flex-shrink:0;align-self:flex-start;display:flex;"
                                         "flex-direction:column;gap:6px"):
                with ui.element("div").classes("gf-group"):
                    with ui.element("div").classes("gf-group-title"):
                        ui.icon("palette").style("font-size:14px")
                        ui.label("Colour range")
                    with ui.element("div").classes("gf-group-body").style("display:flex;flex-direction:column;gap:5px"):
                        ui.label("Max").classes("gf-muted")
                        vmax_in = text_input("", placeholder="data max")
                        ui.label("Min").classes("gf-muted")
                        vmin_in = text_input("", placeholder="data min")
                        for w in (vmin_in, vmax_in):
                            w.tooltip("Enter to apply. Values outside the range take the end colours.")
                        apply_btn = button("Apply range", icon="check", tip="Stretch the colours over [min, max]")
                        reset_btn = button("Reset to data range", icon="restart_alt",
                                           tip="Use the slice's own min/max (also: Enter on empty inputs)")
                        lock_sw = ui.switch("Lock range", value=bool(p.get("pv_lock"))).props("dense")\
                            .tooltip("Keep this range when the time, field or plane changes (to compare times)")
                        range_note = ui.label("").classes("gf-note").style("white-space:pre-line")
                        ui.label("Drag the colour-bar handles to rescale: the palette is stretched over the new "
                                 "range on release.").classes("gf-muted").style("font-size:10.5px")
                with ui.element("div").classes("gf-group"):
                    with ui.element("div").classes("gf-group-title"):
                        ui.icon("highlight_alt").style("font-size:14px")
                        ui.label("Selection")
                    with ui.element("div").classes("gf-group-body").style("display:flex;flex-direction:column;gap:5px"):
                        sel_note = ui.label("").classes("gf-note")
                        ui.label(f"Bounds [{unit}]").classes("gf-muted")
                        lbl, lo_in, hi_in = {}, {}, {}
                        with ui.element("div").classes("gf-selgrid"):
                            ui.label("")
                            ui.label("from").classes("gf-muted")
                            ui.label("to").classes("gf-muted")
                            for a in "xyz":
                                lbl[a] = ui.label(a).classes("ax")
                                lo_in[a] = text_input("", placeholder="–")
                                hi_in[a] = text_input("", placeholder="–")
                        apply_sel_btn = button("Apply bounds", icon="check",
                                               tip="Set the box from these bounds (also: Enter in a bound)")
                        ui.label("Depth (along the slice normal)").classes("gf-muted")
                        depth_tg = ui.toggle(DEPTHS, value=p.get("pv_depth", "layer"))\
                            .props("dense no-caps unelevated size=sm toggle-color=primary").style("font-size:11px")\
                            .tooltip("Slice layer: the box is the shown cell layer and follows the slider. "
                                     "Range: from/to along the normal (the 'depth' row).")
                        whole_btn = button("Whole domain", icon="height",
                                           tip="Depth range = the whole domain along the slice normal")
                        depth_html = ui.html("", sanitize=False)
                        depth_note = ui.label("").classes("gf-muted").style("font-size:10.5px;line-height:1.35")
        pb_out = ui.element("div").classes("w-full")
        sel_out = ui.element("div").classes("w-full")
        pt_out = ui.element("div").classes("w-full")

    axis_of = {"xy": ("z", g.zc), "zy": ("x", g.xc), "zx": ("y", g.yc)}
    centres = {"x": np.asarray(g.xc, float), "y": np.asarray(g.yc, float), "z": np.asarray(g.zc, float)}
    cache: dict[str, tuple[float, object]] = {}
    syncing = [False]
    panel_key: list[object] = [None]
    pt_refresh: list = [None]                    # Plot over time's refresh(), set once the panel is built
    pb: list = [None]                            # the Playback panel
    quiet = [False]                              # widgets are being set from code (a saved view / a paused frame)
    last: dict = {}                              # el_id and geometry of the chart on screen

    def read_cached(path: Path):
        """read_field with a small cache (colour, zoom and selection redraws don't re-read the time)."""
        if not field_exists(path):           # a derived field of the case's pipeline (cached there)
            return derived.read_field_any(path, n_cells=g.n_cells)
        try:
            mt = (path if path.exists() else path.with_name(path.name + ".gz")).stat().st_mtime
        except OSError:
            mt = None
        hit = cache.get(str(path))
        if hit is not None and mt is not None and hit[0] == mt:
            return hit[1]
        fd = read_field(path)
        if len(cache) >= 6:
            cache.pop(next(iter(cache)))
        cache[str(path)] = (mt, fd)
        return fd

    def region() -> str | None:
        """The region filter, or None (All cells)."""
        return rg_sel.value if derived.is_filter(rg_sel.value) else None

    def fields_for(tname: str) -> list[str]:
        fl = scalar_fields_in(case / tname)
        pref = [f for f in ctx.cfg.get("preview.fields", []) if f in fl]
        # plus the derived fields of the case's pipeline (Results › Filters & pipeline) available at this time
        return derived.field_names(case, tname, pref + [f for f in fl if f not in pref])

    def beam_position(tname: str) -> dict[str, float | None]:
        d = None
        try:
            d = FoamDict.from_file(case / "system" / "fvSolution")
        except OSError:
            pass
        t = float(tname)
        v = d.get_float(ctx.cfg.get("preview.beam_velocity_key")) if d else None
        lg = d.get_float(ctx.cfg.get("preview.beam_offset_key")) if d else None
        bx = d.get_float(ctx.cfg.get("preview.beam_x_key")) if d else None
        return {"z": (v * t + lg) if v is not None and lg is not None else None, "x": bx}

    def set_axis() -> None:
        name, coords = axis_of[pl_sel.value]
        slider.props(f"max={len(coords) - 1}")
        if p.get("pv_index") is None or p["pv_index"] >= len(coords):
            to_beam(update=False)

    def to_beam(update: bool = True) -> None:
        name, coords = axis_of[pl_sel.value]
        bp = beam_position(t_sel.value)
        target = bp.get(name)
        if target is None:
            target = float(np.mean(coords)) if name != "y" else float(coords[len(coords) // 3])
        p["pv_index"] = nearest_index(coords, target)
        slider.value = p["pv_index"]
        if update:
            ui.timer(0.01, draw, once=True)

    def refresh_fields() -> None:
        fl = fields_for(t_sel.value)
        f_sel.set_options(fl, value=p.get("pv_field") if p.get("pv_field") in fl else (fl[0] if fl else None))
        vl = vectors.vector_choices(case / t_sel.value)
        gl_vec.set_options(vl, value=p.get("pv_gl_vec") if p.get("pv_gl_vec") in vl else
                           ("U" if "U" in vl else (vl[0] if vl else None)))
        gl_vec.set_visibility(bool(vl))
        gl_sw.set_visibility(bool(vl))

    gen = [0]

    def fmt_v(v: float) -> str:
        return f"{v:.6g}"

    def redraw() -> None:
        ui.timer(0.01, draw, once=True)

    def set_range(rng: list[float] | None) -> None:
        p["pv_range"] = rng
        redraw()

    def apply_inputs(_=None) -> None:
        a, b = (vmin_in.value or "").strip(), (vmax_in.value or "").strip()
        if not a and not b:
            set_range(None)
            return
        try:
            lo = float(a) if a else float(p.get("pv_shown", [0, 1])[0])
            hi = float(b) if b else float(p.get("pv_shown", [0, 1])[1])
        except ValueError:
            ui.notify("Colour range: enter numbers", type="warning")
            return
        if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
            ui.notify("Colour range: max must be larger than min", type="warning")
            return
        set_range([lo, hi])

    def on_drag(e) -> None:
        sel = (e.args or {}).get("selected") if isinstance(e.args, dict) else None
        try:
            lo, hi = float(sel[0]), float(sel[1])
        except (TypeError, ValueError, IndexError):
            return
        if hi > lo:
            set_range([float(f"{lo:.6g}"), float(f"{hi:.6g}")])

    def on_lock(e) -> None:
        p["pv_lock"] = bool(e.value)
        if e.value and not p.get("pv_range") and p.get("pv_shown"):
            p["pv_range"] = list(p["pv_shown"])     # lock what is on screen
            redraw()

    # -- zoom and selection (selection in metres, {x, y, z: [lo, hi], layer, plane}: see charts.sel_with_rect)
    def on_zoom(e) -> None:
        z = p.get("pv_zoom") if (p.get("pv_zoom") or {}).get("plane") == pl_sel.value else None
        p["pv_zoom"] = {**charts.zoom_from_event(e.args if isinstance(e.args, dict) else {}, z),
                        "plane": pl_sel.value}

    def on_brush(e) -> None:
        rect = charts.brush_rect((e.args or {}).get("areas") if isinstance(e.args, dict) else None)
        if rect is None:
            return                      # the brush was cleared (a click)
        h, v, n = charts.PLANE_AXES[pl_sel.value]
        hr = charts.snap_to_cells(g.edges(h), rect[0][0] / scale, rect[0][1] / scale)
        vr = charts.snap_to_cells(g.edges(v), rect[1][0] / scale, rect[1][1] / scale)
        if hr is None or vr is None:
            ui.notify("No cell centre inside that box: drag a larger one", type="warning")
            return
        new = not p.get("pv_sel")
        sel = charts.sel_with_rect(p.get("pv_sel"), pl_sel.value, (hr, vr),
                                   charts.layer_range(g.edges(n), int(slider.value or 0)))
        if new and depth_tg.value == "range":
            sel["layer"] = False
        p["pv_sel"] = sel
        redraw()

    def show_sel() -> None:
        """Bounds inputs, depth control and the slice-vs-depth bar from the stored selection."""
        sel = p.get("pv_sel")
        pl = pl_sel.value
        h, v, n = charts.PLANE_AXES[pl]
        name, coords = axis_of[pl]
        idx = min(max(int(slider.value or 0), 0), len(coords) - 1)
        for a in "xyz":
            lbl[a].text = a + (" (depth)" if a == n else "")
        syncing[0] = True
        try:
            depth_tg.value = ("layer" if sel.get("layer") else "range") if sel else p.get("pv_depth", "layer")
        finally:
            syncing[0] = False
        layer_mode = depth_tg.value == "layer"
        for a in "xyz":
            for k, w in ((0, lo_in[a]), (1, hi_in[a])):
                w.value = fmt_v(sel[a][k] * scale) if sel and a in sel else ""
                (w.disable if (a == n and layer_mode) else w.enable)()
        if not sel:
            sel_note.text = ("No selection. Choose 'Select box' above and drag a rectangle on the slice, or type "
                             "the bounds and press Apply.")
            depth_html.content, depth_note.text = "", ""
            return
        nc = [_n_in(centres[a], sel[a]) for a in "xyz"]
        sel_note.text = f"{nc[0]} x {nc[1]} x {nc[2]} cells (x, y, z) = {nc[0] * nc[1] * nc[2]} cells"
        pos = float(coords[idx]) * scale
        rng = [sel[n][0] * scale, sel[n][1] * scale]
        ne = g.edges(n) * scale
        depth_html.content = _depth_bar((float(ne[0]), float(ne[-1])), (rng[0], rng[1]), pos)
        where = charts.depth_where(rng, pos)
        txt = {"inside": "inside the depth range", "before": "before the depth range (outline dashed)",
               "after": "after the depth range (outline dashed)"}[where]
        depth_note.text = (f"{n}: {rng[0]:.5g} … {rng[1]:.5g} {unit} ({nc['xyz'.index(n)]} cell layer"
                           f"{'s' if nc['xyz'.index(n)] != 1 else ''}"
                           f"{', follows the slice' if layer_mode else ''}). Slice {n} = {pos:.5g} {unit}: {txt}.")

    def apply_bounds(_=None) -> None:
        pl = pl_sel.value
        h, v, n = charts.PLANE_AXES[pl]
        old = p.get("pv_sel")
        sel = dict(old) if old else {"layer": depth_tg.value == "layer", "plane": pl}
        for a in "xyz":
            if a == n and sel.get("layer"):
                continue
            s0, s1 = (lo_in[a].value or "").strip(), (hi_in[a].value or "").strip()
            if not s0 or not s1:
                if a in sel:
                    continue
                if a == n:
                    sel.update(layer=True, plane=pl)
                    continue
                ui.notify(f"Selection: enter both bounds of {a}", type="warning")
                return
            try:
                lo, hi = float(s0) / scale, float(s1) / scale
            except ValueError:
                ui.notify(f"Selection: the bounds of {a} must be numbers", type="warning")
                return
            if not (np.isfinite(lo) and np.isfinite(hi)):
                ui.notify(f"Selection: the bounds of {a} must be finite", type="warning")
                return
            sel[a] = sorted([lo, hi])
        if sel.get("layer"):
            sel[n] = list(charts.layer_range(g.edges(n), int(slider.value or 0)))
        if not all(_n_in(centres[a], sel[a]) for a in "xyz"):
            ui.notify("Selection: no cell centre inside these bounds", type="warning")
        p["pv_sel"] = sel
        redraw()

    def on_depth(e) -> None:
        if syncing[0]:
            return
        p["pv_depth"] = e.value
        sel = p.get("pv_sel")
        if sel:
            if e.value == "layer":
                sel.update(layer=True, plane=pl_sel.value)
            else:
                sel["layer"] = False            # the current layer becomes the editable range
            redraw()
        else:
            show_sel()

    def whole_depth() -> None:
        sel = p.get("pv_sel")
        if not sel:
            ui.notify("Draw or type a selection box first", type="info")
            return
        n = charts.PLANE_AXES[pl_sel.value][2]
        ne = g.edges(n)
        sel.update(layer=False, **{n: sorted([float(ne[0]), float(ne[-1])])})
        p["pv_depth"] = "range"
        redraw()

    def clear_sel() -> None:
        p["pv_sel"] = None
        panel_key[0] = None
        sel_out.clear()
        redraw()

    def plane_rulers(pl: str) -> list[tuple[int, dict]]:
        """(index in pv_rulers, measurement) of the finished measurements on plane pl."""
        out = []
        for i, r in enumerate(p.get("pv_rulers") or []):
            try:
                m = vo.make_measure(r["kind"], r["pts"]) if r.get("plane") == pl else None
            except (AttributeError, KeyError, TypeError, ValueError):
                m = None
            if m is not None:
                out.append((i, m))
        return out

    def on_ruler_click(e) -> None:
        """A click on the slice while the ruler is on (from _ruler_js): a point of the measurement being picked;
        its last point (the 2nd of a distance, the 3rd of a radius) adds it to the list."""
        a = e.args if isinstance(e.args, dict) else {}
        if not p.get("pv_ruler_on") or a.get("el") != last.get("el_id"):
            return
        try:
            pt = [float(a["x"]), float(a["y"])]
        except (KeyError, TypeError, ValueError):
            return
        kind, cur = ruler_kind.value, p.get("pv_ruler") or {}
        if kind == "radius":
            return                      # a drag (on_ruler_drag)
        pts = list(cur["pts"]) if cur.get("plane") == pl_sel.value and cur.get("kind") == kind else []
        pts.append(pt)
        p["pv_ruler"] = {"plane": pl_sel.value, "kind": kind, "pts": pts}
        if len(pts) >= vo.RULER_POINTS[kind]:
            p["pv_ruler"] = None
            add_ruler(kind, pts)
        redraw()

    def on_ruler_drag(e) -> None:
        """The Radius ruler's drag on the slice (from _ruler_js): the centre and the point released on."""
        a = e.args if isinstance(e.args, dict) else {}
        if not p.get("pv_ruler_on") or a.get("el") != last.get("el_id") or ruler_kind.value != "radius":
            return
        try:
            pts = [[float(a["x0"]), float(a["y0"])], [float(a["x1"]), float(a["y1"])]]
        except (KeyError, TypeError, ValueError):
            return
        add_ruler("radius", pts)
        redraw()

    def add_ruler(kind: str, pts: list[list[float]]) -> None:
        if vo.make_measure(kind, pts) is None:
            ui.notify("The three points are on one line: no circle goes through them. Pick them along the arc.",
                      type="warning")
            return
        p["pv_rulers"] = (list(p.get("pv_rulers") or []) + [{"plane": pl_sel.value, "kind": kind,
                                                              "pts": pts}])[-RULER_MAX:]

    def on_ruler_switch(e) -> None:
        p["pv_ruler_on"] = bool(e.value)
        redraw()

    def on_ruler_kind(e) -> None:
        p["pv_ruler_kind"], p["pv_ruler"] = e.value, None
        redraw()

    def remove_ruler(i: int) -> None:
        rl = list(p.get("pv_rulers") or [])
        if 0 <= i < len(rl):
            del rl[i]
        p["pv_rulers"] = rl
        redraw()

    def clear_ruler() -> None:
        p["pv_ruler"] = None
        p["pv_rulers"] = [r for r in p.get("pv_rulers") or [] if not isinstance(r, dict)
                          or r.get("plane") != pl_sel.value]
        redraw()

    def reset_zoom() -> None:
        p["pv_zoom"] = None
        redraw()

    def on_mode(e) -> None:
        p["pv_mode"] = e.value
        hint.text = HINTS.get(e.value, "")
        redraw()

    def current_box():
        """The selection as an adapter Box (metres), or None."""
        from ..adapter.selection import box_from_plane
        sel = p.get("pv_sel")
        if not sel:
            return None
        pl = pl_sel.value
        n = charts.PLANE_AXES[pl][2]
        return box_from_plane(g, pl, charts.sel_rect(sel, pl), None if sel.get("layer") else tuple(sel[n]),
                              int(slider.value or 0))

    def on_click(e) -> None:
        """A click on a cell of the slice picks it for Plot over time (ring marker on the slice)."""
        a = e.args if isinstance(e.args, dict) else {}
        v = a.get("value")
        if p.get("pv_ruler_on"):
            return                      # the ruler is measuring: a click is not a pick
        if a.get("seriesIndex") != 0 or not isinstance(v, list) or len(v) < 2:
            return
        try:
            i, j = int(v[0]), int(v[1])
        except (TypeError, ValueError):
            return
        p["pv_point"] = list(timeplot.point_from_plane(pl_sel.value, i, j, int(slider.value or 0)))
        redraw()

    async def refresh_panel(vals: np.ndarray, gas: np.ndarray | None, u: str) -> None:
        """The other module's statistics panel for the box (re-rendered when the box, field or time changes)."""
        sel = p.get("pv_sel")
        if not sel:
            if panel_key[0] is not None:
                sel_out.clear()
                panel_key[0] = None
            return
        try:
            from ..adapter.selection import box_from_plane
            from .selection_panel import selection_panel
        except (ImportError, SyntaxError) as e:
            if panel_key[0] != "missing":
                panel_key[0] = "missing"
                sel_out.clear()
                with sel_out:
                    banner(f"Selection statistics are not available in this build ({type(e).__name__}: {e}).",
                           "info", "warn")
            return
        pl = pl_sel.value
        n = charts.PLANE_AXES[pl][2]
        sbox = box_from_plane(g, pl, charts.sel_rect(sel, pl), None if sel.get("layer") else tuple(sel[n]),
                              int(slider.value or 0))
        key = (sbox.lo, sbox.hi, f_sel.value, t_sel.value, region())
        if key == panel_key[0]:
            return
        panel_key[0] = key
        sel_out.clear()
        with sel_out:
            try:
                r = selection_panel(ctx, case=case, grid=g, box=sbox, field=f_sel.value, time_name=t_sel.value,
                                    values=vals, unit=u, gas_mask=gas, region=region())
                if inspect.isawaitable(r):
                    await r
            except Exception as e:       # another module: a failure there must not break the preview
                banner(f"Selection panel failed: {type(e).__name__}: {e}", "error", "warn")

    async def draw() -> None:
        gen[0] += 1
        mine = gen[0]
        p.update(pv_time=t_sel.value, pv_field=f_sel.value, pv_plane=pl_sel.value, pv_cmap=cm_sel.value,
                 pv_index=int(slider.value or 0), pv_region=rg_sel.value)
        pl = pl_sel.value
        hname, vname, nname = charts.PLANE_AXES[pl]
        name, coords = axis_of[pl]
        idx = int(slider.value or 0)
        pos_lbl.text = f"{name} = {coords[idx] * scale:.4f} {unit} (cell {idx})"
        if not f_sel.value:
            box.clear()
            with box:
                ui.label("No scalar field in this time directory.").classes("gf-muted q-pa-sm")
            return
        field = f_sel.value
        path = case / t_sel.value / field
        try:
            fd = await run.io_bound(read_cached, path)
        except (OSError, FieldFormatError, ValueError) as e:
            box.clear()
            with box:
                ui.label(f"Not available: {e}").classes("st-warn q-pa-sm")
            return
        ratio = charts.is_ratio_field(field)
        alpha, alpha_err = None, ""
        if ratio or p.get("pv_sel"):           # gas masking, and the gas cells for the selection panel
            try:
                alpha = (await run.io_bound(read_cached, case / t_sel.value / "alpha.phase1")).scalar(g.n_cells)
                if alpha.size != g.n_cells:
                    alpha, alpha_err = None, "size differs from the mesh"
            except (OSError, FieldFormatError, ValueError) as e:
                alpha_err = str(e) or type(e).__name__
        rg, keep, rg_txt = region(), None, ""
        if rg:                                 # the region filter: its conditions read at this time
            try:
                keep = await run.io_bound(derived.region_mask, case, t_sel.value, rg, None, g.n_cells)
                rg_txt = (f" Region {rg}: {int(keep.sum()):,} of {g.n_cells:,} cells at this time; the others are "
                          f"left empty.")
            except (OSError, FieldFormatError, ValueError) as e:
                rg_txt = f" Region {rg} not available at this time ({e}): not filtered."
        if mine != gen[0]:
            return          # a newer draw started while this one was reading
        # let the previous chart finish mounting before it is removed (NiceGUI's echart throws "reading 'dispose'"
        # when it is deleted first); the same round trip measures the box
        bw, bh = 820 + 64 + 110, 340 / 0.7
        try:
            dims = await ui.run_javascript(
                "const old = %s; for (let n = 0; old != null && n < 80; n++) { const e = getElement(old); "
                "if (!e || e.chart) break; await new Promise(r => setTimeout(r, 25)); } "
                "const b = document.getElementById('c%d'); return b ? [b.clientWidth, window.innerHeight] : null;"
                % (json.dumps(last.get("el_id")), box.id), timeout=5)
            if dims and dims[0] > 300:
                bw, bh = float(dims[0]), float(dims[1])
        except (TimeoutError, RuntimeError):
            pass
        if mine != gen[0]:
            return
        box.clear()
        raw = fd.scalar(g.n_cells)
        if raw.size != g.n_cells:
            with box:
                ui.label(f"Field size {raw.size} differs from the mesh ({g.n_cells} cells)").classes("st-warn q-pa-sm")
            return
        vals = charts.mask_gas(raw, alpha, field)          # ratio fields: NaN (empty) in the gas
        if keep is not None:
            vals = np.where(keep, vals, np.nan)             # outside the region: empty
        gas = charts.gas_cells(alpha)
        sl = slice_plane(g, vals, pl, idx)
        hx = {"xy": g.xc, "zy": g.zc, "zx": g.zc}[pl] * scale
        vy = {"xy": g.yc, "zy": g.yc, "zx": g.xc}[pl] * scale
        # true cell edges: graded cells are drawn with their own sizes (the mesh points; indices: unit cells)
        he, ve = g.edges(hname) * scale, g.edges(vname) * scale
        invert = vname == ctx.cfg.get("preview.depth_axis", "y")
        dmin, dmax = charts.data_range(sl)
        rng = p.get("pv_range")
        custom = bool(rng)
        vmin, vmax = (float(rng[0]), float(rng[1])) if custom else charts.shown_range(field, dmin, dmax)
        cl = charts.clamp_range(sl, vmin, vmax)
        vmin, vmax = cl.lo, cl.hi
        p["pv_shown"] = [vmin, vmax]
        vmin_in.value, vmax_in.value = fmt_v(vmin), fmt_v(vmax)
        notes = [("Custom range" + (" (locked)" if p.get("pv_lock") else "")) if custom else
                 "Data range of the slice" + (", centred on 0" if (vmin, vmax) != (dmin, dmax) else "")]
        if cl.above:
            notes.append(f"▲ above max: {cl.above} cell{'s' if cl.above != 1 else ''} (up to {dmax:.5g})")
        if cl.below:
            notes.append(f"▼ below min: {cl.below} cell{'s' if cl.below != 1 else ''} (down to {dmin:.5g})")
        if cl.above or cl.below:
            notes.append("clamped to the end colours")
        range_note.text = "\n".join(notes)
        # selection outline: its projection on this plane, dashed when the slice is outside its depth
        sel = p.get("pv_sel")
        outline, solid = None, True
        if sel:
            if sel.get("layer"):
                sel.update(plane=pl, **{nname: list(charts.layer_range(g.edges(nname), idx))})
            (h0, h1), (v0, v1) = charts.sel_rect(sel, pl)
            outline = ((h0 * scale, h1 * scale), (v0 * scale, v1 * scale))
            solid = charts.depth_where(sel[nname], float(coords[idx])) == "inside"
        zoom = p.get("pv_zoom") if (p.get("pv_zoom") or {}).get("plane") == pl else None
        select = mode_tg.value == "select"
        marker, marker_solid = None, True               # the picked cell (Plot over time), projected on this slice
        if p.get("pv_point"):
            try:
                pi, pj, pk = (int(q) for q in p["pv_point"])
                hi_, vi_, ni_ = {"xy": (pi, pj, pk), "zy": (pk, pj, pi), "zx": (pk, pi, pj)}[pl]
                marker, marker_solid = (float(hx[hi_]), float(vy[vi_])), ni_ == idx
            except (IndexError, TypeError, ValueError):
                p["pv_point"] = None
        lh =abs(he[-1] - he[0]) or 1.0
        lv = abs(ve[-1] - ve[0]) or 1.0
        # fill the box (true aspect, equal scale): up to the box width and ~55 % of the window height
        # (what is visible above the console); dims were measured before the box was cleared
        s = min(max(bw - 64 - 110 - 24, 200) / lh, max(0.55 * bh, 340) / lv)
        gw, gh = max(160, int(lh * s)), max(120, int(lv * s))
        u = derived.unit(field, derived.load(case), UNITS)
        opts = charts.heatmap_options(ctx.dark, list(hx), list(vy), sl.tolist(), x_name=f"{hname} [{unit}]",
                                      y_name=f"{vname} [{unit}]", vmin=vmin, vmax=vmax,
                                      cmap=COLORMAPS[colormap_name(cm_sel.value)], invert_y=invert, unit=u,
                                      field=field, grid_px=(gw, gh), x_edges=list(he), y_edges=list(ve), zoom=zoom,
                                      select=select, outline=outline, outline_solid=solid, marker=marker,
                                      marker_solid=marker_solid, beam=pl != "xy")
        shown = plane_rulers(pl)
        rows = []
        for k, (_, m) in enumerate(shown):
            opts["series"].extend(charts.measure_series(m, "", ctx.dark))
            rows.append((f"{k + 1}: {vo.measure_label(m, unit)}", vo.measure_label(m, unit, (hname, vname))))
        opts["series"].extend(charts.measure_labels([(m["at"], rows[k][0]) for k, (_, m) in enumerate(shown)],
                                                    ctx.dark, gw / lh, invert))
        measure_list(ruler_box, rows, lambda k: remove_ruler(shown[k][0]))
        cur = p.get("pv_ruler") or {}
        pend = (cur.get("pts") or []) if cur.get("plane") == pl and cur.get("kind") == ruler_kind.value else []
        if pend:
            opts["series"].extend(charts.measure_series({"marks": pend}, "", ctx.dark))
        need = vo.RULER_POINTS.get(ruler_kind.value, 2) - len(pend)
        ruler_lbl.text = ("" if not p.get("pv_ruler_on") else
                          f"{need} more point{'s' if need != 1 else ''}" if pend else
                          RULER_HINTS.get(ruler_kind.value, ""))
        drag = bool(p.get("pv_ruler_on")) and ruler_kind.value == "radius"
        if drag:                        # the drag measures: no panning (or brushing) meanwhile
            for dz in opts.get("dataZoom") or []:
                if dz.get("type") == "inside":
                    dz["moveOnMouseMove"] = False
        ruler_row.set_visibility(bool(rows) or bool(p.get("pv_ruler_on")))
        gl_note.text = ""
        p.update(pv_gl=bool(gl_sw.value), pv_gl_vec=gl_vec.value, pv_gl_phase=gl_phase.value,
                 pv_gl_stride=int(gl_stride.value) if gl_stride.value else None, pv_gl_scale=float(gl_scale.value))
        if gl_sw.value and gl_vec.value:
            try:
                vv = await run.io_bound(vectors.read_vector, case / t_sel.value, gl_vec.value, g.n_cells, read_cached)
                ca, cb = charts.glyph_components(pl)
                ga = None
                if gl_phase.value != "all":
                    ga = (await run.io_bound(read_cached, case / t_sel.value / "alpha.phase1")).scalar(g.n_cells)
                gs = charts.glyph_series(hx, vy, slice_plane(g, vv[:, ca], pl, idx), slice_plane(g, vv[:, cb], pl, idx),
                                         alpha=None if ga is None else slice_plane(g, ga, pl, idx),
                                         phase=gl_phase.value, stride=p["pv_gl_stride"], scale=p["pv_gl_scale"],
                                         color="#ffffff" if ctx.dark else "#111111",
                                         outline="rgba(0,0,0,0.75)" if ctx.dark else "rgba(255,255,255,0.85)")
                opts["series"].extend(gs.series)
                vu = vectors.unit(gl_vec.value) or "unit"
                gl_note.text = (f"{gs.n} arrows, every {gs.stride} cells; max {gs.vmax:.4g} {vu}; "
                                f"1 {vu} = {gs.length:.3g} {unit}, capped at 1.6 spacings "
                                f"(in-plane {gl_vec.value})."
                                + (" gradT points towards hotter metal; the heat flows the other way."
                                   if gl_vec.value == "gradT" else ""))
            except (OSError, FieldFormatError, ValueError, IndexError) as e:
                gl_note.text = f"Arrows not available: {e}"
        last.update(geo={"xs": [float(x) for x in hx], "ys": [float(y) for y in vy], "xe": [float(x) for x in he],
                         "ye": [float(y) for y in ve]})
        wlo, whi = charts.data_range(vals)
        mask_txt = ""
        if ratio:
            mask_txt = (f" Gas cells (alpha.phase1 < {charts.GAS_ALPHA:g}) are left empty: {field} is a share of "
                        f"the metal." if alpha is not None else
                        f" alpha.phase1 not readable ({alpha_err}): gas cells are not masked.")
        info.text = (f"{field} at t = {t_sel.value} s ({fd.fmt}{', uniform' if fd.uniform else ''}): slice "
                     f"{sl.shape[1]} x {sl.shape[0]} cells, min {dmin:.5g} / max {dmax:.5g} {u}; whole field min "
                     f"{wlo:.5g}, max {whi:.5g} {u}. Depth (y) is drawn downwards: the beam enters from y = 0."
                     + mask_txt + rg_txt)
        with box:
            ui.label(f"{field} [{u}] · {PLANES[pl]}, {name} = {coords[idx] * scale:.4f} {unit}"
                     + (f" · region {rg}" if keep is not None else "")
                     + (f"  ·  colours {vmin:.5g} … {vmax:.5g} {u}"
                        + (" (▲ above max)" if cl.above else "") + (" (▼ below min)" if cl.below else "")
                        if custom or cl.above or cl.below else "")).classes("cap")
            ec = ui.echart(opts).style(f"width:{gw + 64 + 110}px;height:{gh + 18 + 52}px;flex-shrink:0")
            ec.on("chart:datarangeselected", on_drag)
            ec.on("chart:datazoom", on_zoom, ["batch", "start", "end", "dataZoomId"], throttle=0.2)
            ec.on("chart:brushEnd", on_brush, ["areas"])
            ec.on("chart:click", on_click, ["value", "seriesIndex"])
        if select and not drag:
            ec.client.run_javascript(_take_brush_js(ec.id))
        if p.get("pv_ruler_on"):
            ec.client.run_javascript(_ruler_js(ec.id, drag))
        last["el_id"] = ec.id
        if pb[0] is not None:
            pb[0].on_chart(view_state())
        show_sel()
        if pt_refresh[0] is not None:
            pt_refresh[0]()
        await refresh_panel(vals, gas, u)

    def unlocked_reset() -> None:
        if not p.get("pv_lock"):
            p["pv_range"] = None

    def view_state() -> dict:
        """What the playback needs to know about the slice on screen."""
        return {"field": f_sel.value, "plane": pl_sel.value, "index": int(slider.value or 0), "time": t_sel.value,
                "range": p.get("pv_range"), "geo": last.get("geo"), "el_id": last.get("el_id"), "region": region()}

    def capture_view() -> dict:
        """The current state as a saved view (adapter.views_store describes the keys)."""
        return {"kind": "2d", "field": f_sel.value, "plane": pl_sel.value, "index": int(slider.value or 0),
                "time": t_sel.value, "cmap": cm_sel.value, "range": p.get("pv_range"), "lock": bool(p.get("pv_lock")),
                "zoom": p.get("pv_zoom"), "sel": p.get("pv_sel"), "point": p.get("pv_point"),
                "mode": mode_tg.value, "depth": p.get("pv_depth", "layer"), "region": rg_sel.value,
                "play": pb[0].settings() if pb[0] is not None else None}

    def restore_view(v: dict) -> None:
        """Sets the widgets from a saved view without a redraw per widget, then draws once."""
        quiet[0] = True
        try:
            if v.get("time") in tnames:
                t_sel.value = v["time"]
            p["pv_field"] = v.get("field")
            refresh_fields()
            if v.get("plane") in PLANES:
                pl_sel.value = v["plane"]
            name, coords = axis_of[pl_sel.value]
            slider.props(f"max={len(coords) - 1}")
            idx = min(max(int(v.get("index") or 0), 0), len(coords) - 1)
            p["pv_index"] = idx
            slider.value = idx
            cm_sel.value = colormap_name(v.get("cmap"))
            rg_sel.value = v.get("region") if v.get("region") in rg_names else "All cells"   # older views: none
            p["pv_range"] = v.get("range")
            p["pv_lock"] = bool(v.get("lock"))
            lock_sw.value = p["pv_lock"]
            p["pv_zoom"] = v.get("zoom")
            p["pv_sel"] = v.get("sel")
            p["pv_point"] = v.get("point")
            p["pv_depth"] = v.get("depth", "layer")
            panel_key[0] = None
            if v.get("mode") in MODES:
                mode_tg.value = v["mode"]
                hint.text = HINTS[v["mode"]]
            if pb[0] is not None:
                pb[0].apply(v.get("play"))
        finally:
            quiet[0] = False
        redraw()

    def on_frame(name: str) -> None:
        """Playback paused on a frame: the Time box follows (no redraw: the chart already shows it)."""
        if name in tnames and name != t_sel.value:
            quiet[0] = True
            try:
                t_sel.value = name
                p["pv_time"] = name
            finally:
                quiet[0] = False

    def on_time(_=None) -> None:
        if quiet[0]:
            return
        unlocked_reset()
        refresh_fields()
        redraw()

    def on_field(_=None) -> None:
        if quiet[0]:
            return
        unlocked_reset()
        redraw()

    def on_plane(_=None) -> None:
        if quiet[0]:
            return
        unlocked_reset()
        p["pv_sel"] = charts.sel_for_plane(p.get("pv_sel"), pl_sel.value)   # a layer box becomes a fixed 3-D box
        p["pv_ruler"] = None
        p["pv_index"] = None
        set_axis()
        redraw()

    t_sel.on_value_change(on_time)
    f_sel.on_value_change(on_field)
    pl_sel.on_value_change(on_plane)
    cm_sel.on_value_change(lambda _: None if quiet[0] else redraw())
    rg_sel.on_value_change(lambda _: None if quiet[0] else redraw())     # the panels follow from draw()
    for _w in (gl_sw, gl_vec, gl_phase, gl_stride):
        _w.on_value_change(lambda _: None if quiet[0] else redraw())
    gl_scale.on("change", lambda _: None if quiet[0] else redraw())           # on release, not while dragging
    slider.on("change", lambda _: redraw())
    vmin_in.on("keydown.enter", apply_inputs)
    vmax_in.on("keydown.enter", apply_inputs)
    apply_btn.on_click(apply_inputs)
    reset_btn.on_click(lambda: set_range(None))
    lock_sw.on_value_change(on_lock)
    beam_btn.on_click(lambda: to_beam(True))
    mode_tg.on_value_change(on_mode)
    zoom_btn.on_click(reset_zoom)
    clear_btn.on_click(clear_sel)
    ruler_sw.on_value_change(on_ruler_switch)
    ruler_kind.on_value_change(on_ruler_kind)
    ruler_clear.on_click(clear_ruler)
    ui.on("gfp_ruler", on_ruler_click)
    ui.on("gfp_ruler_drag", on_ruler_drag)
    apply_sel_btn.on_click(apply_bounds)
    for a in "xyz":
        lo_in[a].on("keydown.enter", apply_bounds)
        hi_in[a].on("keydown.enter", apply_bounds)
    depth_tg.on_value_change(on_depth)
    whole_btn.on_click(whole_depth)
    refresh_fields()
    set_axis()
    if p.get("pv_index") is not None:
        slider.value = p["pv_index"]
    show_sel()
    with pt_out:
        pt_refresh[0] = plot_time_panel(
            ctx, case=case, grid=g, fields_for=fields_for, units_of=UNITS,
            get_point=lambda: tuple(p["pv_point"]) if p.get("pv_point") else None, get_box=current_box,
            melt_cached=lambda names: cached_only(case, names, ctx.cfg), get_region=region)
    with pb_out:
        pb[0] = Playback(ctx, case=case, grid=g, tnames=tnames, scale=scale, get_view=view_state,
                         beam_of=lambda n: beam_position(n).get("z"), on_frame=on_frame)
    store = ViewStore(case, readonly=bool(ctx.readonly_reason()))
    try:
        wanted = ui.context.client.request.query_params.get("v")      # deep link: &v=<name>
    except Exception:
        wanted = None
    initial = wanted if wanted and store.get(wanted) else None
    with vb_out:
        views_bar(ctx, store, capture=capture_view, restore=restore_view, initial=initial)
    if initial:
        restore_view(store.get(initial))
    else:
        ui.timer(0.05, draw, once=True)


# ---------------------------------------------------------------------- ParaView
@register("paraview", "Results", "ParaView", "view_in_ar")
def paraview(ctx: Ctx) -> None:
    if ctx.case is None:
        with ui.element("div").classes("gf-ws"):
            banner("No case selected.")
        return
    f, why = actions.foam_file(ctx)
    with ui.element("div").classes("gf-ws"):
        with group("Open the case in ParaView (Windows)", "view_in_ar"):
            pv = ctx.cfg.get("windows.paraview") or "(file association of .foam)"
            rows = [("Case (Windows)", win_path(ctx.case, ctx.distro)), ("ParaView", str(pv))]
            if f is not None:
                rows.append(("Reader file", win_path(f, ctx.distro) + ("" if f.exists() else "  (created on open)")))
            else:
                rows.append(("Reader file", f"not available: {why}"))
            kv(rows)
            with ui.row().classes("q-mt-sm").style("gap:6px"):
                b = button("Open in ParaView", lambda: actions.open_paraview(ctx), icon="view_in_ar", primary=True)
                if f is None:
                    b.disable()
                button("Copy Windows path", lambda: actions.copy_path(ctx, True), icon="content_copy")
                button("Show in Explorer", lambda: actions.open_explorer(ctx), icon="folder")
        with group("By hand", "terminal"):
            ui.label("In ParaView: File › Open, paste the Windows path of the .foam file (OpenFOAM reader; set Case "
                     "Type to Reconstructed). From PowerShell:").classes("gf-note")
            target = f if f is not None else ctx.case
            code_block([f"& '{ctx.cfg.get('windows.paraview') or 'paraview.exe'}' '{win_path(target, ctx.distro)}'"])
