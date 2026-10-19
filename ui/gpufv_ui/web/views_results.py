"""Results views: melt-pool metrics, comparison with a reference case, 2-D
field preview and ParaView."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from nicegui import run, ui

from ..adapter.fields import (FieldFormatError, nearest_index, read_field, scalar_fields_in, slice_plane,
                              structured_grid, time_dirs)
from ..adapter.foamdict import FoamDict
from ..adapter.meltpool import MeltCache, MeltMetrics
from ..config import expand
from . import actions, charts
from .common import DASH, banner, button, code_block, esc, fnum, group, kv, plural, text_input, win_path
from .context import Ctx
from .shell import register
from .theme import COLORMAPS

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


DEFINITION = ("Molten = metal (alpha.phase1 > 0.5) and epsilon1 > 0.5; second definition T > Tsolidus. Width, depth "
              "and length are the x, y and z extents between the centres of the molten cells (add one cell for the "
              "full extent), as in gpuFV's tools/meltpool.py. Peak T over all cells. With a second metal "
              "(alpha.metalB written): metal-B cells are metal cells where metal B is most of the metal, and 'metal B "
              "in the pool' is metal B's share of the molten metal (sum of alpha.metalB / sum of alpha.phase1 over "
              "the molten cells). Results are cached in ui/.runtime/cache (never in the case).")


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
         "Tmax": "K", "fusionZone": "-"}


@register("preview", "Results", "Field preview", "grid_view")
def preview(ctx: Ctx) -> None:
    if ctx.case is None:
        with ui.element("div").classes("gf-ws"):
            banner("No case selected.")
        return
    case = ctx.case
    g = structured_grid(case)
    times = time_dirs(case)
    with ui.element("div").classes("gf-ws-fill"):
        if g is None:
            banner("The field preview needs a single-block structured mesh: not available for this case.", "info")
            return
        if not times:
            banner("No written time directory.", "info")
            return
        p = ctx.prefs
        tnames = [n for _, n in times]
        if p.get("pv_case") != str(case):
            p.update(pv_case=str(case), pv_time=tnames[-1], pv_field=None, pv_plane="xy", pv_index=None)
            if not p.get("pv_lock"):
                p["pv_range"] = None
        with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
            ui.label("Time [s]")
            t_sel = ui.select(tnames, value=p.get("pv_time") if p.get("pv_time") in tnames else tnames[-1])\
                .props("dense outlined options-dense").classes("gf-input").style("width:120px")
            ui.label("Field")
            f_sel = ui.select([], value=None).props("dense outlined options-dense").classes("gf-input")\
                .style("width:150px")
            ui.label("Plane")
            pl_sel = ui.select(PLANES, value=p.get("pv_plane", "xy")).props("dense outlined options-dense")\
                .classes("gf-input").style("width:235px")
            ui.label("Colours")
            cm_sel = ui.select(list(COLORMAPS), value=p.get("pv_cmap", list(COLORMAPS)[0]))\
                .props("dense outlined options-dense").classes("gf-input").style("width:150px")
        with ui.row().classes("items-center no-wrap w-full").style("gap:8px"):
            pos_lbl = ui.label("").classes("gf-mono").style("min-width:170px")
            slider = ui.slider(min=0, max=1, step=1, value=0).props("dense label-always=false").style("flex:1")
            beam_btn = button("At beam", icon="my_location", tip="Move the plane to the beam centre at this time")
        info = ui.label("").classes("gf-muted")
        with ui.row().classes("w-full no-wrap items-stretch").style("gap:6px;flex:1;min-height:300px"):
            box = ui.element("div").classes("gf-chart-box").style("flex:1;min-width:0;overflow:auto")
            with ui.element("div").classes("gf-group").style("width:172px;flex-shrink:0;align-self:flex-start"):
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
                    ui.label("Drag the colour-bar handles to rescale: the palette is stretched over the new range "
                             "on release.").classes("gf-muted").style("font-size:10.5px")

    axis_of = {"xy": ("z", g.zc), "zy": ("x", g.xc), "zx": ("y", g.yc)}

    def fields_for(tname: str) -> list[str]:
        fl = scalar_fields_in(case / tname)
        pref = [f for f in ctx.cfg.get("preview.fields", []) if f in fl]
        return pref + [f for f in fl if f not in pref]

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

    async def draw() -> None:
        gen[0] += 1
        mine = gen[0]
        p.update(pv_time=t_sel.value, pv_field=f_sel.value, pv_plane=pl_sel.value, pv_cmap=cm_sel.value,
                 pv_index=int(slider.value or 0))
        name, coords = axis_of[pl_sel.value]
        idx = int(slider.value or 0)
        unit = "mm" if g.source != "indices" else "cell"
        scale = 1e3 if g.source != "indices" else 1.0
        pos_lbl.text = f"{name} = {coords[idx] * scale:.4f} {unit} (cell {idx})"
        if not f_sel.value:
            box.clear()
            with box:
                ui.label("No scalar field in this time directory.").classes("gf-muted q-pa-sm")
            return
        path = case / t_sel.value / f_sel.value
        try:
            fd = await run.io_bound(read_field, path)
        except (OSError, FieldFormatError, ValueError) as e:
            box.clear()
            with box:
                ui.label(f"Not available: {e}").classes("st-warn q-pa-sm")
            return
        if mine != gen[0]:
            return          # a newer draw started while this one was reading
        box.clear()
        vals = fd.scalar(g.n_cells)
        if vals.size != g.n_cells:
            with box:
                ui.label(f"Field size {vals.size} differs from the mesh ({g.n_cells} cells)").classes("st-warn q-pa-sm")
            return
        sl = slice_plane(g, vals, pl_sel.value, idx)
        hx = {"xy": g.xc, "zy": g.zc, "zx": g.zc}[pl_sel.value] * scale
        vy = {"xy": g.yc, "zy": g.yc, "zx": g.xc}[pl_sel.value] * scale
        hname = {"xy": "x", "zy": "z", "zx": "z"}[pl_sel.value]
        vname = {"xy": "y", "zy": "y", "zx": "x"}[pl_sel.value]
        # true cell edges: graded cells are drawn with their own sizes (the mesh points; indices: unit cells)
        he, ve = g.edges(hname) * scale, g.edges(vname) * scale
        invert = vname == ctx.cfg.get("preview.depth_axis", "y")
        dmin, dmax = charts.data_range(sl)
        rng = p.get("pv_range")
        custom = bool(rng)
        vmin, vmax = (float(rng[0]), float(rng[1])) if custom else (dmin, dmax)
        cl = charts.clamp_range(sl, vmin, vmax)
        vmin, vmax = cl.lo, cl.hi
        p["pv_shown"] = [vmin, vmax]
        vmin_in.value, vmax_in.value = fmt_v(vmin), fmt_v(vmax)
        notes = [("Custom range" + (" (locked)" if p.get("pv_lock") else "")) if custom else "Data range of the slice"]
        if cl.above:
            notes.append(f"▲ above max: {cl.above} cell{'s' if cl.above != 1 else ''} (up to {dmax:.5g})")
        if cl.below:
            notes.append(f"▼ below min: {cl.below} cell{'s' if cl.below != 1 else ''} (down to {dmin:.5g})")
        if cl.above or cl.below:
            notes.append("clamped to the end colours")
        range_note.text = "\n".join(notes)
        lh = abs(he[-1] - he[0]) or 1.0
        lv = abs(ve[-1] - ve[0]) or 1.0
        s = min(820 / lh, 340 / lv)
        gw, gh = max(160, int(lh * s)), max(120, int(lv * s))
        u = UNITS.get(f_sel.value, "")
        opts = charts.heatmap_options(ctx.dark, list(hx), list(vy), sl.tolist(), x_name=f"{hname} [{unit}]",
                                      y_name=f"{vname} [{unit}]", vmin=vmin, vmax=vmax, cmap=COLORMAPS[cm_sel.value],
                                      invert_y=invert, unit=u, field=f_sel.value, grid_px=(gw, gh),
                                      x_edges=list(he), y_edges=list(ve))
        whole = vals
        info.text = (f"{f_sel.value} at t = {t_sel.value} s ({fd.fmt}{', uniform' if fd.uniform else ''}): slice "
                     f"{sl.shape[1]} x {sl.shape[0]} cells, min {dmin:.5g} / max {dmax:.5g} {u}; whole field min "
                     f"{float(whole.min()):.5g}, max {float(whole.max()):.5g} {u}. Depth (y) is drawn downwards: the "
                     f"beam enters from y = 0.")
        with box:
            ui.label(f"{f_sel.value} [{u}] · {PLANES[pl_sel.value]}, {name} = {coords[idx] * scale:.4f} {unit}"
                     + (f"  ·  colours {vmin:.5g} … {vmax:.5g} {u}"
                        + (" (▲ above max)" if cl.above else "") + (" (▼ below min)" if cl.below else "")
                        if custom or cl.above or cl.below else "")).classes("cap")
            ui.echart(opts).style(f"width:{gw + 64 + 110}px;height:{gh + 18 + 52}px;flex-shrink:0")\
                .on("chart:datarangeselected", on_drag)

    def unlocked_reset() -> None:
        if not p.get("pv_lock"):
            p["pv_range"] = None

    def on_time(_=None) -> None:
        unlocked_reset()
        refresh_fields()
        redraw()

    def on_field(_=None) -> None:
        unlocked_reset()
        redraw()

    def on_plane(_=None) -> None:
        unlocked_reset()
        p["pv_index"] = None
        set_axis()
        redraw()

    t_sel.on_value_change(on_time)
    f_sel.on_value_change(on_field)
    pl_sel.on_value_change(on_plane)
    cm_sel.on_value_change(lambda _: redraw())
    slider.on("change", lambda _: redraw())
    vmin_in.on("keydown.enter", apply_inputs)
    vmax_in.on("keydown.enter", apply_inputs)
    apply_btn.on_click(apply_inputs)
    reset_btn.on_click(lambda: set_range(None))
    lock_sw.on_value_change(on_lock)
    beam_btn.on_click(lambda: to_beam(True))
    refresh_fields()
    set_axis()
    if p.get("pv_index") is not None:
        slider.value = p["pv_index"]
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
            ui.label("In ParaView: File > Open, paste the Windows path of the .foam file (OpenFOAM reader; set Case "
                     "Type to Reconstructed). From PowerShell:").classes("gf-note")
            target = f if f is not None else ctx.case
            code_block([f"& '{ctx.cfg.get('windows.paraview') or 'paraview.exe'}' '{win_path(target, ctx.distro)}'"])
