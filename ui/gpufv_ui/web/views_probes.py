"""Results > Probes & plots: point probes over time (ParaView's Probe Location + Plot Data Over Time), plot over a
line (Plot Over Line) and domain integrals over time (Integrate Variables + Plot Data Over Time).

The numbers come from adapter.probes (pure, unit-tested; every field is read through adapter.derived, so derived
fields work too, one read per time and field, in a worker thread). This module holds the three panels and the pure
chart / table builders."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from nicegui import run, ui

from ..adapter import derived, vectors
from ..adapter import probes as pr
from ..adapter import timeplot as tp
from ..adapter.fields import scalar_fields_in, structured_grid, time_dirs
from ..adapter.foamdict import FoamDict
from ..adapter.selection import metal_temperatures
from . import charts
from .common import DASH, banner, button, esc, fnum, group, plural, text_input
from .context import Ctx
from .shell import register
from .views_results import UNITS

TABS = {"probes": "Point probes", "line": "Plot over line", "integrals": "Domain integrals"}
PRESETS = {"depth": "Vertical: from the surface down under the beam", "transverse": "Transverse: across the weld at the beam",
           "axis": "Along the weld: on the beam centreline at the surface"}
MODE_LABELS = {"linear": "Trilinear", "nearest": "Nearest cell"}


# -- pure builders (unit-tested without a browser) ---------------------------------------------------------

def chart_options(dark: bool, traces: Sequence[pr.Trace], *, x_name: str, x_scale: float = 1.0,
                  normalised: bool = False, key_of: Callable[[pr.Trace], str] | None = None) -> dict[str, Any]:
    """Several traces on one x axis; traces with the same key share a y axis (default: the trace's own key)."""
    rows = []
    for t in traces:
        if not any(v is not None for v in t.values):
            continue
        vals = tp.normalise(t.values) if normalised else t.values
        data = [[x * x_scale, charts.clean(v)] for x, v in zip(t.x, vals)]
        rows.append((t.name, data, t.unit, key_of(t) if key_of else t.key))
    return charts.multi_axis_options(dark, rows, x_name=x_name, normalised=normalised)


def integral_axis_key(t: pr.Trace, separate: bool) -> str:
    """Y-axis group of an integral trace: its own axis, or shared by the same quantity (and field)."""
    if separate:
        return t.name
    q, f = t.meta.get("quantity"), t.meta.get("field")
    return {"volume": "Region volume", "integral": f"∫{f} dV"}.get(q, f or "value")


def thermal_table(traces: Sequence[pr.Trace], solidus: float | None) -> str:
    """HTML table of peak T, time above the solidus and t8/5 for the temperature traces ('' when there are none)."""
    rows = []
    for t in traces:
        if t.meta.get("field") not in pr.TEMPERATURE_FIELDS:
            continue
        m = pr.thermal_metrics(t.x, t.values, solidus)
        rows.append(f"<tr><td>{esc(t.name)}</td><td class='num'>{fnum(m.peak, 5)}</td>"
                    f"<td class='num'>{fnum(m.t_peak * 1e3, 5) if m.t_peak is not None else DASH}</td>"
                    f"<td class='num'>{fnum(m.time_above * 1e3, 4) if m.time_above is not None else DASH}</td>"
                    f"<td class='num'>{fnum(m.t85, 4) if m.t85 is not None else DASH}</td></tr>")
    if not rows:
        return ""
    head = ("<tr><th>Series</th><th class='num'>Peak T [K]</th><th class='num'>Time of the peak [ms]</th>"
            f"<th class='num'>Time above the solidus{f' ({solidus:g} K)' if solidus else ''} [ms]</th>"
            f"<th class='num'>t8/5, {pr.T_COOL_HIGH:g} → {pr.T_COOL_LOW:g} K after the peak [s]</th></tr>")
    return "<table class='gf-plain'>" + head + "".join(rows) + "</table>"


def summary_table(traces: Sequence[pr.Trace]) -> str:
    """HTML table: first, last, minimum and maximum of every trace."""
    rows = []
    for t in traces:
        fin = [v for v in t.values if v is not None]
        if not fin:
            continue
        rows.append(f"<tr><td>{esc(t.name)}</td><td>{esc(t.unit or DASH)}</td><td class='num'>{fnum(fin[0], 5)}</td>"
                    f"<td class='num'>{fnum(fin[-1], 5)}</td><td class='num'>{fnum(min(fin), 5)}</td>"
                    f"<td class='num'>{fnum(max(fin), 5)}</td></tr>")
    if not rows:
        return ""
    return ("<table class='gf-plain'><tr><th>Series</th><th>Unit</th><th class='num'>First</th><th class='num'>Last</th>"
            "<th class='num'>Minimum</th><th class='num'>Maximum</th></tr>" + "".join(rows) + "</table>")


def parse_floats(texts: Sequence[str]) -> list[float] | None:
    """The numbers in the texts (a decimal comma is accepted), or None when one is empty or not finite."""
    out = []
    for s in texts:
        try:
            v = float((s or "").strip().replace(",", "."))
        except ValueError:
            return None
        if v != v or v in (float("inf"), float("-inf")):
            return None
        out.append(v)
    return out


def outside_mesh(g, point: Sequence[float]) -> bool:
    """True when a point (display unit) lies outside the mesh box (its value is then that of the nearest cell)."""
    sc = pr.length_scale(g)
    return any(not (float(g.edges(a)[0]) * sc - 1e-9 <= v <= float(g.edges(a)[-1]) * sc + 1e-9)
               for a, v in zip("xyz", point))


def beam_xz(ctx: Ctx, case: Path, tname: str) -> tuple[float | None, float | None]:
    """(beam x, beam z) in metres at a time from the case's fvSolution keys (as the Field preview does)."""
    try:
        d = FoamDict.from_file(case / "system" / "fvSolution")
    except OSError:
        return None, None
    v = d.get_float(ctx.cfg.get("preview.beam_velocity_key"))
    lg = d.get_float(ctx.cfg.get("preview.beam_offset_key"))
    bx = d.get_float(ctx.cfg.get("preview.beam_x_key"))
    return bx, ((v * float(tname) + lg) if v is not None and lg is not None else None)


# -- shared widgets --------------------------------------------------------------------------------------

class Job:
    """Compute / Cancel / Export buttons, status line and progress bar of one panel; runs one worker job at a time."""

    def __init__(self, go_label: str, go_tip: str) -> None:
        with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
            self.go = button(go_label, icon="calculate", primary=True, tip=go_tip)
            self.stop = button("Cancel", icon="stop", tip="Stop after the current time (keeps the times done)")
            self.exp = button("Export CSV", icon="download", tip="Download the plotted numbers as a CSV file")
            self.status = ui.label("").classes("gf-muted")
        self.bar = ui.element("div").classes("gf-progress w-full").style("display:none")
        with self.bar:
            self.fill = ui.element("div")
        self.out = ui.element("div").classes("w-full")
        self.cancel = threading.Event()
        self.prog = [0]
        self.total = 1
        self.running = False
        self.stop.disable()
        self.exp.disable()
        ui.timer(0.3, self._poll)

    def _poll(self) -> None:
        if self.running:
            self.status.text = f"reading {self.prog[0]} / {self.total}..."
            self.fill.style(f"width:{100 * self.prog[0] / max(self.total, 1):.0f}%")

    async def run(self, total: int, fn: Callable, *args: Any, **kw: Any) -> Any:
        """fn(*args, cancel=, progress=, **kw) in a worker thread; None when busy or failed (status shows why)."""
        if self.running:
            return None
        self.cancel = threading.Event()
        self.prog = [0]
        self.total = max(1, total)
        self.running = True
        self.go.disable()
        self.stop.enable()
        self.bar.style("display:block")
        self._poll()
        res = None
        try:
            res = await run.io_bound(fn, *args, cancel=self.cancel, progress=self.prog, **kw)
        except Exception as e:                 # a failure while reading must not break the page
            self.status.text = f"failed: {type(e).__name__}: {e}"
        finally:
            self.running = False
            self.bar.style("display:none")
            self.go.enable()
            self.stop.disable()
        return res

    def cancel_now(self) -> None:
        if self.running:
            self.cancel.set()

    @property
    def cancelled(self) -> bool:
        return self.cancel.is_set()


def _chart(ctx: Ctx, caption: str, opts: dict[str, Any], height: int = 360) -> None:
    with ui.element("div").classes("gf-chart-box w-full q-mt-xs").style(f"height:{height}px"):
        ui.label(caption).classes("cap")
        ui.echart(opts).classes("gf-chart")


def _sel(options: Any, value: Any, width: str = "120px", **props: Any) -> ui.select:
    return ui.select(options, value=value).props("dense outlined options-dense").classes("gf-input").style(f"width:{width}")


def _multi(options: Any, value: Any, minw: str = "300px", maxw: str = "620px") -> ui.select:
    return ui.select(options, value=value, multiple=True).props("dense outlined options-dense use-chips")\
        .classes("gf-input").style(f"min-width:{minw};max-width:{maxw}")


def _time_range(p: dict, prefix: str, tnames: list[str]) -> tuple[ui.select, ui.select, ui.number]:
    ui.label("Times from").classes("gf-muted")
    a = _sel(tnames, p.get(prefix + "from") if p.get(prefix + "from") in tnames else tnames[0], "110px")
    ui.label("to").classes("gf-muted")
    b = _sel(tnames, p.get(prefix + "to") if p.get(prefix + "to") in tnames else tnames[-1], "110px")
    ui.label("s, every").classes("gf-muted")
    n = ui.number(value=int(p.get(prefix + "stride") or 1), min=1, step=1, format="%d").props("dense outlined")\
        .classes("gf-input").style("width:70px").tooltip("Use every n-th written time (the last one is always used)")
    ui.label("th").classes("gf-muted")
    return a, b, n


# -- the view ------------------------------------------------------------------------------------------------

@register("probes", "Results", "Probes & plots", "query_stats")
def probes(ctx: Ctx) -> None:
    if ctx.case is None:
        with ui.element("div").classes("gf-ws"):
            banner("No case selected.")
        return
    case = ctx.case
    g = structured_grid(case)
    times = time_dirs(case)
    if g is None or not times:
        with ui.element("div").classes("gf-ws"):
            banner("Probes and plots need a single-block structured mesh (system/blockMeshDict) and at least one "
                   "written time directory." if g is None else "No written time directory.", "info", "warn")
        return
    p = ctx.prefs
    tnames = [n for _, n in times]
    pipe0 = derived.load(case)
    if p.get("pb_case") != str(case):
        p.update(pb_case=str(case), pb_points=[], pb_n=0)
    lunit = "mm" if g.source != "indices" else "cell"
    all_units = {**UNITS, **vectors.UNITS}

    def units_of(f: str) -> str:
        return derived.unit(f, derived.load(case), all_units)

    def field_choices() -> list[str]:
        """Scalar fields written in the latest two times, vector fields (magnitude) and the derived fields."""
        out: list[str] = []
        for tn in reversed(tnames[-2:]):
            written = scalar_fields_in(case / tn)
            pref = [f for f in ctx.cfg.get("preview.fields", []) if f in written]
            for f in derived.field_names(case, tn, pref + [f for f in written if f not in pref]):
                if f not in out:
                    out.append(f)
            for f in vectors.vector_files(case / tn):
                if f not in out:
                    out.append(f)
        return out

    avail = field_choices()
    temp_default = [f for f in ("Temperature", "T") if f in avail][:1] or avail[:1]

    def saved_fields(key: str, default: list[str]) -> list[str]:
        return [f for f in p.get(key, default) if f in avail] or default

    with ui.element("div").classes("gf-ws"):
        tab_names = list(TABS)
        with ui.tabs(value=p.get("pb_tab") if p.get("pb_tab") in tab_names else "probes",
                     on_change=lambda e: p.__setitem__("pb_tab", e.value))\
                .props("dense no-caps inline-label align=left").classes("gf-tabs") as tabs:
            for k in tab_names:
                ui.tab(k, label=TABS[k])
        with ui.tab_panels(tabs, value=tabs.value, animated=False).classes("w-full"):
            with ui.tab_panel("probes"):
                _probe_panel(ctx, case, g, tnames, avail, temp_default, saved_fields, units_of, lunit)
            with ui.tab_panel("line"):
                _line_panel(ctx, case, g, tnames, avail, temp_default, saved_fields, units_of, lunit)
            with ui.tab_panel("integrals"):
                _integral_panel(ctx, case, g, tnames, avail, saved_fields, units_of, pipe0.region_names())


# -- point probes -----------------------------------------------------------------------------------------

def _probe_panel(ctx: Ctx, case: Path, g, tnames: list[str], avail: list[str], temp_default: list[str],
                 saved_fields: Callable, units_of: Callable[[str], str], lunit: str) -> None:
    p = ctx.prefs
    state: dict[str, Any] = {"traces": [], "bad": 0}
    ts = metal_temperatures(case)
    solidus = ts.get("Tsolidus")
    with group("Point probes over time", "my_location", classes="w-full"):
        ui.label("Fixed points in space. The value at a point is interpolated from the surrounding cell centres at every "
                 "written time; a point on the weld path sees the beam pass.").classes("gf-note")
        pts_box = ui.element("div").classes("w-full")
        with ui.row().classes("items-center no-wrap").style("gap:6px;flex-wrap:wrap"):
            ui.label(f"Add a point [{lunit}]").classes("gf-muted")
            xi, yi, zi = (text_input("", placeholder=a, width="84px") for a in "xyz")
            add_btn = button("Add", icon="add", tip="Add the typed point (x, y, z)")
            ui.label("or").classes("gf-muted")
            bt_sel = _sel(tnames, p.get("pv_time") if p.get("pv_time") in tnames else tnames[-1], "110px")
            bt_sel.tooltip("Time at which the beam position is taken")
            beam_btn = button("Beam centre at the surface", icon="adjust",
                              tip="The beam centre on the surface at the chosen time (from fvSolution)")
            pick_btn = button("Picked cell", icon="touch_app",
                              tip="The cell clicked in Results > Field preview")
            clear_btn = button("Clear all", icon="delete_sweep", tip="Remove every point")
        with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
            ui.label("Fields").classes("gf-muted")
            fld = _multi(avail, saved_fields("pb_fields", temp_default))
            ui.label("Value").classes("gf-muted")
            mode_tg = ui.toggle(MODE_LABELS, value=p.get("pb_mode") if p.get("pb_mode") in MODE_LABELS else "linear")\
                .props("dense no-caps unelevated size=sm toggle-color=primary").style("font-size:11px")\
                .tooltip("Trilinear: interpolated between the 8 cell centres around the point (clamped at the "
                         "boundary). Nearest cell: the value of the cell that contains the point.")
            norm_sw = ui.switch("Normalise", value=bool(p.get("pb_norm"))).props("dense")\
                .tooltip("Scale each series to 0..1 on one axis; off: one y axis per field")
        with ui.row().classes("items-center no-wrap").style("gap:6px;flex-wrap:wrap"):
            f_sel, t_sel, n_in = _time_range(p, "pb_", tnames)
        job = Job("Compute over time", "Reads each chosen field once per written time in the range (binary: about "
                                       "13 ms per field and time at 150 000 cells)")

    def save_points() -> None:
        p["pb_points"] = list(p.get("pb_points") or [])

    def render_points() -> None:
        pts_box.clear()
        with pts_box:
            plist = p.get("pb_points") or []
            if not plist:
                ui.label("No points yet: type x, y, z, or use the beam centre or the cell picked in the Field preview.")\
                    .classes("gf-muted")
            for k, q in enumerate(plist):
                with ui.row().classes("items-center no-wrap").style("gap:8px;min-height:24px"):
                    ui.label(q["label"]).classes("gf-mono").style("min-width:44px;font-weight:600")
                    ui.label(f"x = {q['x']:.4g}, y = {q['y']:.4g}, z = {q['z']:.4g} {lunit}"
                             + (f"  ({q['note']})" if q.get("note") else "")).classes("gf-mono")
                    ui.button(icon="close", on_click=lambda k=k: remove(k)).props("flat dense size=xs")\
                        .tooltip("Remove this point")
        job.go.set_enabled(bool(p.get("pb_points")) and not job.running)

    def add_point(x: float, y: float, z: float, note: str = "") -> None:
        plist = list(p.get("pb_points") or [])
        if len(plist) >= 12:
            ui.notify("At most 12 points", type="warning")
            return
        if outside_mesh(g, (x, y, z)):
            ui.notify("The point is outside the mesh: its value is that of the nearest boundary cell", type="info")
        p["pb_n"] = int(p.get("pb_n") or 0) + 1
        plist.append({"label": f"P{p['pb_n']}", "x": float(x), "y": float(y), "z": float(z), "note": note})
        p["pb_points"] = plist
        render_points()

    def remove(k: int) -> None:
        plist = list(p.get("pb_points") or [])
        if 0 <= k < len(plist):
            plist.pop(k)
        p["pb_points"] = plist
        render_points()

    def add_typed(_=None) -> None:
        v = parse_floats([xi.value, yi.value, zi.value])
        if v is None:
            ui.notify("Point: enter x, y and z as numbers", type="warning")
            return
        add_point(*v)

    def add_beam() -> None:
        bx, bz = beam_xz(ctx, case, bt_sel.value)
        if bx is None and bz is None:
            ui.notify("The beam position keys were not found in system/fvSolution: using the middle of the domain",
                      type="warning")
        x, y, z = pr.beam_point(g, bx, bz)
        add_point(x, y, z, f"beam at t = {bt_sel.value} s")

    def add_pick() -> None:
        pt = p.get("pv_point") if p.get("pv_case") == str(case) else None
        if not pt:
            ui.notify("No cell picked: click a cell in Results > Field preview (Pan / zoom mode)", type="info")
            return
        try:
            i, j, k = (int(q) for q in pt)
            x, y, z = pr.cell_centre(g, i, j, k)
        except (IndexError, TypeError, ValueError) as e:
            ui.notify(f"Picked cell not usable: {e}", type="warning")
            return
        add_point(x, y, z, f"cell {i}, {j}, {k}")

    def clear_all() -> None:
        p["pb_points"] = []
        render_points()

    def draw() -> None:
        job.out.clear()
        traces = state["traces"]
        job.exp.set_enabled(bool(traces))
        if not traces:
            return
        with job.out:
            if state["bad"]:
                ui.label(f"{plural(state['bad'], 'reading')} failed and left out (field unreadable at that time).")\
                    .classes("gf-note")
            if not any(v is not None for t in traces for v in t.values):
                banner("No values: the chosen fields are not written in this time range.", "info", "warn")
                return
            _chart(ctx, f"{plural(len(state['points']), 'point')} · {len(traces)} series · "
                        f"{MODE_LABELS[state['mode']].lower()}",
                   chart_options(ctx.dark, traces, x_name="Simulated time [ms]", x_scale=1e3,
                                 normalised=bool(norm_sw.value)))
            tbl = thermal_table(traces, solidus)
            if tbl:
                ui.label("Temperature history per point").classes("gf-muted q-mt-sm")
                ui.html(tbl, sanitize=False)
                ui.label("Times are resolved to the written time step (crossings are interpolated linearly between "
                         "written times). t8/5 is shown as – when the point does not reach 1073 K, or does not cool "
                         "to 773 K within the chosen times."
                         + ("" if solidus else " No solidus found in constant/physicalProperties.phase1."))\
                    .classes("gf-note")

    async def compute() -> None:
        plist = list(p.get("pb_points") or [])
        fields = list(fld.value or [])
        if not plist:
            ui.notify("Add at least one point", type="warning")
            return
        if not fields:
            ui.notify("Choose at least one field", type="warning")
            return
        names = pr.select_times(tnames, f_sel.value, t_sel.value, int(n_in.value or 1))
        p.update(pb_fields=fields, pb_mode=mode_tg.value, pb_norm=bool(norm_sw.value), pb_from=f_sel.value,
                 pb_to=t_sel.value, pb_stride=int(n_in.value or 1))
        res = await job.run(len(names) * len(fields), pr.probe_traces, case, g,
                            [[q["x"], q["y"], q["z"]] for q in plist], fields, names, mode=mode_tg.value,
                            units_of=units_of, labels=[q["label"] for q in plist])
        if res is None:
            return
        traces, bad = res
        nt = max((len(t.x) for t in traces), default=0)
        state.update(traces=traces, bad=bad, points=plist, mode=mode_tg.value)
        job.status.text = (f"{len(traces)} series x {plural(nt, 'time')}"
                           + (f" (cancelled after {job.prog[0] // max(len(fields), 1)} of {len(names)} times)"
                              if job.cancelled else ""))
        draw()

    def export() -> None:
        if state["traces"]:
            pts = "; ".join(f"{q['label']} = ({q['x']:.5g}, {q['y']:.5g}, {q['z']:.5g}) {lunit}"
                            for q in state["points"])
            ui.download.content(pr.traces_csv(state["traces"], comment=f"{case.name}: {MODE_LABELS[state['mode']]} "
                                                                       f"at {pts}"),
                                f"{case.name}_probes.csv".replace("/", "_"), "text/csv")

    add_btn.on_click(add_typed)
    for w in (xi, yi, zi):
        w.on("keydown.enter", add_typed)
    beam_btn.on_click(add_beam)
    pick_btn.on_click(add_pick)
    clear_btn.on_click(clear_all)
    norm_sw.on_value_change(lambda _: draw())
    job.go.on_click(compute)
    job.stop.on_click(job.cancel_now)
    job.exp.on_click(export)
    render_points()


# -- plot over line -----------------------------------------------------------------------------------------

def _line_panel(ctx: Ctx, case: Path, g, tnames: list[str], avail: list[str], temp_default: list[str],
                saved_fields: Callable, units_of: Callable[[str], str], lunit: str) -> None:
    p = ctx.prefs
    state: dict[str, Any] = {"traces": []}
    with group("Plot over line", "show_chart", classes="w-full"):
        ui.label("Values along a straight line between two points, by interpolation from the cell centres; one curve "
                 "per field and time.").classes("gf-note")
        with ui.row().classes("items-center no-wrap").style("gap:6px;flex-wrap:wrap"):
            ui.label(f"Point A [{lunit}]").classes("gf-muted").style("min-width:80px")
            a_in = [text_input(str(v), width="84px") for v in (p.get("pl_a") or ["", "", ""])]
            ui.label(f"Point B [{lunit}]").classes("gf-muted").style("min-width:80px;margin-left:12px")
            b_in = [text_input(str(v), width="84px") for v in (p.get("pl_b") or ["", "", ""])]
            ui.label("Samples").classes("gf-muted").style("margin-left:12px")
            n_in = text_input(str(p.get("pl_n") or ""), placeholder="auto", width="80px")\
                .tooltip("Empty: about twice the number of cells the line crosses")
            auto_lbl = ui.label("").classes("gf-muted")
        with ui.row().classes("items-center no-wrap").style("gap:6px;flex-wrap:wrap"):
            ui.label("Preset").classes("gf-muted")
            pre_sel = _sel(PRESETS, p.get("pl_preset") if p.get("pl_preset") in PRESETS else "depth", "400px")
            ui.label("at the beam position of t =").classes("gf-muted")
            bt_sel = _sel(tnames, p.get("pl_btime") if p.get("pl_btime") in tnames else
                          (p.get("pv_time") if p.get("pv_time") in tnames else tnames[-1]), "110px")
            ui.label("s").classes("gf-muted")
            pre_btn = button("Set the line", icon="straighten", tip="Fill points A and B from the preset")
        with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
            ui.label("Fields").classes("gf-muted")
            fld = _multi(avail, saved_fields("pl_fields", temp_default))
            ui.label("Times").classes("gf-muted")
            tms = _multi(tnames, [t for t in (p.get("pl_times") or []) if t in tnames] or [tnames[-1]], "200px", "420px")
            late_btn = button("Latest", icon="last_page", tip="Only the latest written time")
            ui.label("Value").classes("gf-muted")
            mode_tg = ui.toggle(MODE_LABELS, value=p.get("pl_mode") if p.get("pl_mode") in MODE_LABELS else "linear")\
                .props("dense no-caps unelevated size=sm toggle-color=primary").style("font-size:11px")
        job = Job("Plot", "Reads each chosen field once per chosen time")

    def endpoints() -> tuple[list[float], list[float]] | None:
        a, b = parse_floats([w.value for w in a_in]), parse_floats([w.value for w in b_in])
        if a is None or b is None:
            ui.notify("Line: enter x, y and z of both points as numbers", type="warning")
            return None
        if a == b:
            ui.notify("Line: the two points are the same", type="warning")
            return None
        return a, b

    def set_auto(_=None) -> None:
        a, b = parse_floats([w.value for w in a_in]), parse_floats([w.value for w in b_in])
        auto_lbl.text = f"auto = {pr.default_samples(g, a, b)}" if a and b else ""

    def apply_preset() -> None:
        bx, bz = beam_xz(ctx, case, bt_sel.value)
        if bx is None and bz is None:
            ui.notify("The beam position keys were not found in system/fvSolution: using the middle of the domain",
                      type="warning")
        pa, pb = pr.preset_line(pre_sel.value, g, bx, bz)
        for w, v in zip(a_in + b_in, list(pa) + list(pb)):
            w.value = f"{v:.5g}"
        p.update(pl_preset=pre_sel.value, pl_btime=bt_sel.value)
        set_auto()

    def draw() -> None:
        job.out.clear()
        traces = state["traces"]
        job.exp.set_enabled(bool(traces))
        if not traces:
            return
        with job.out:
            if not any(v is not None for t in traces for v in t.values):
                banner("No values: the chosen fields are not written at the chosen times.", "info", "warn")
                return
            _chart(ctx, f"{plural(len(traces), 'curve')} · {len(traces[0].x)} samples from A to B · "
                        f"{MODE_LABELS[state['mode']].lower()}",
                   chart_options(ctx.dark, traces, x_name=f"Distance along the line [{lunit}]"))
            ui.label(f"A = ({', '.join(f'{v:.4g}' for v in state['a'])}), B = ({', '.join(f'{v:.4g}' for v in state['b'])}) "
                     f"{lunit}; length {state['length']:.5g} {lunit}."
                     + (" A point outside the mesh takes the value of the nearest boundary cell."
                        if outside_mesh(g, state["a"]) or outside_mesh(g, state["b"]) else "")).classes("gf-note")

    async def compute() -> None:
        ends = endpoints()
        if ends is None:
            return
        a, b = ends
        fields, tn = list(fld.value or []), sorted(tms.value or [], key=float)
        if not fields or not tn:
            ui.notify("Choose at least one field and one time", type="warning")
            return
        txt = (n_in.value or "").strip()
        try:
            n = int(txt) if txt else pr.default_samples(g, a, b)
        except ValueError:
            ui.notify("Samples: enter a whole number or leave it empty", type="warning")
            return
        if not 2 <= n <= 20000:
            ui.notify("Samples: between 2 and 20000", type="warning")
            return
        p.update(pl_a=[w.value for w in a_in], pl_b=[w.value for w in b_in], pl_n=txt, pl_fields=fields, pl_times=tn,
                 pl_mode=mode_tg.value, pl_preset=pre_sel.value, pl_btime=bt_sel.value)
        res = await job.run(len(fields) * len(tn), pr.line_traces, case, g, a, b, n, fields, tn, mode=mode_tg.value,
                            units_of=units_of)
        if res is None:
            return
        traces, bad = res
        length = pr.line_points(a, b, 2)[1][-1]
        state.update(traces=traces, a=a, b=b, n=n, mode=mode_tg.value, length=float(length))
        job.status.text = (f"{plural(len(traces), 'curve')}, {n} samples"
                           + (f"; {plural(bad, 'reading')} failed" if bad else "")
                           + (" (cancelled)" if job.cancelled else ""))
        draw()

    def export() -> None:
        if state["traces"]:
            ui.download.content(pr.line_csv(state["traces"], state["a"], state["b"], length_unit=lunit,
                                            comment=f"{case.name}: line A to B, {MODE_LABELS[state['mode']]}"),
                                f"{case.name}_line.csv".replace("/", "_"), "text/csv")

    pre_btn.on_click(apply_preset)
    late_btn.on_click(lambda: setattr(tms, "value", [tnames[-1]]))
    for w in a_in + b_in:
        w.on("blur", set_auto)
    job.go.on_click(compute)
    job.stop.on_click(job.cancel_now)
    job.exp.on_click(export)
    if not p.get("pl_a"):
        apply_preset()
    else:
        set_auto()


# -- domain integrals -----------------------------------------------------------------------------------------

def _integral_panel(ctx: Ctx, case: Path, g, tnames: list[str], avail: list[str], saved_fields: Callable,
                    units_of: Callable[[str], str], regions: list[str]) -> None:
    p = ctx.prefs
    state: dict[str, Any] = {"traces": []}
    vol_unit = "mm³" if g.source != "indices" else "cells"
    with group("Domain integrals over time", "functions", classes="w-full"):
        ui.label(f"Over a region (Results > Filters & pipeline defines more): volume [{vol_unit}], the integral of a "
                 f"field ∫f dV [field unit·{vol_unit}], its volume-weighted mean, minimum and maximum.")\
            .classes("gf-note")
        with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
            ui.label("Regions").classes("gf-muted")
            reg = _multi(regions, [r for r in (p.get("pi_regions") or ["Molten metal"]) if r in regions]
                         or regions[:1], "220px", "520px")
            ui.label("Quantities").classes("gf-muted")
            qty = _multi({k: v for k, v in pr.QUANTITIES.items()},
                         [q for q in (p.get("pi_qty") or ["volume"]) if q in pr.QUANTITIES] or ["volume"], "260px", "620px")
        with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
            ui.label("Field").classes("gf-muted")
            fld = _multi(avail, saved_fields("pi_fields", avail[:1]))
            fld.tooltip("Used by the integral, mean, minimum and maximum (not by the volume)")
            sep_sw = ui.switch("One axis per series", value=bool(p.get("pi_sep"))).props("dense")\
                .tooltip("Off: series of the same quantity share an axis")
            norm_sw = ui.switch("Normalise", value=bool(p.get("pi_norm"))).props("dense")\
                .tooltip("Scale each series to 0..1 on one axis")
        with ui.row().classes("items-center no-wrap").style("gap:6px;flex-wrap:wrap"):
            f_sel, t_sel, n_in = _time_range(p, "pi_", tnames)
        job = Job("Compute over time", "Reads the region's fields and the chosen field once per written time; results "
                                       "are cached, so revisiting a plot is instant")

    def draw() -> None:
        job.out.clear()
        traces = state["traces"]
        job.exp.set_enabled(bool(traces))
        if not traces:
            return
        with job.out:
            if not any(v is not None for t in traces for v in t.values):
                banner("No values: the fields are not written in this time range.", "info", "warn")
                return
            if state["bad"]:
                ui.label(f"{plural(state['bad'], 'reading')} failed and left out.").classes("gf-note")
            sep = bool(sep_sw.value)
            _chart(ctx, f"{len(traces)} series",
                   chart_options(ctx.dark, traces, x_name="Simulated time [ms]", x_scale=1e3,
                                 normalised=bool(norm_sw.value), key_of=lambda t: integral_axis_key(t, sep)))
            ui.html(summary_table(traces), sanitize=False).classes("q-mt-sm")

    async def compute() -> None:
        rs, qs, fields = list(reg.value or []), list(qty.value or []), list(fld.value or [])
        if not rs or not qs:
            ui.notify("Choose at least one region and one quantity", type="warning")
            return
        if any(q != "volume" for q in qs) and not fields:
            ui.notify("Choose a field for the integral, mean, minimum or maximum", type="warning")
            return
        names = pr.select_times(tnames, f_sel.value, t_sel.value, int(n_in.value or 1))
        p.update(pi_regions=rs, pi_qty=qs, pi_fields=fields, pi_sep=bool(sep_sw.value), pi_norm=bool(norm_sw.value),
                 pi_from=f_sel.value, pi_to=t_sel.value, pi_stride=int(n_in.value or 1))
        per = len(fields) if any(q != "volume" for q in qs) else 1
        res = await job.run(len(names) * len(rs) * per, pr.integral_traces, case, g, rs, fields, qs, names,
                            units_of=units_of)
        if res is None:
            return
        traces, bad = res
        nt = max((len(t.x) for t in traces), default=0)
        state.update(traces=traces, bad=bad)
        job.status.text = f"{len(traces)} series x {plural(nt, 'time')}" + (" (cancelled)" if job.cancelled
                                                                                      else "")
        draw()

    def export() -> None:
        if state["traces"]:
            ui.download.content(pr.traces_csv(state["traces"], comment=f"{case.name}: domain integrals over time"),
                                f"{case.name}_integrals.csv".replace("/", "_"), "text/csv")

    sep_sw.on_value_change(lambda _: draw())
    norm_sw.on_value_change(lambda _: draw())
    job.go.on_click(compute)
    job.stop.on_click(job.cancel_now)
    job.exp.on_click(export)
