"""Monitor views: run progress, scaled residuals, solver statistics, GPU."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from nicegui import ui

from ..adapter import heat_model as hm
from ..adapter.logparse import StepRecord
from ..services.monitor import RunMonitor, RunStats
from . import charts
from .common import DASH, banner, esc, fage, fbytes, fclock, fdur, fnum, fpct, fsci, fsim
from .context import Ctx
from .shell import register

Series = list[tuple[str, list[list[float | None]]]]


class LiveChart:
    """An ECharts line chart whose data is rebuilt from a function on refresh."""

    def __init__(self, ctx: Ctx, build: Callable[[], Series], *,
                 slots_fn: Callable[[], list[int]] | None = None, **kw: Any) -> None:
        self.ctx, self.build, self.kw, self.slots_fn = ctx, build, kw, slots_fn
        data = build()
        self.names = [n for n, _ in data]
        if slots_fn:
            kw["slots"] = slots_fn()
        self.chart = ui.echart(charts.line_options(ctx.dark, data, **kw)).classes("gf-chart")

    def refresh(self) -> None:
        data = self.build()
        names = [n for n, _ in data]
        if names != self.names:
            self.names = names
            if self.slots_fn:
                self.kw["slots"] = self.slots_fn()
            self.chart.options.clear()
            self.chart.options.update(charts.line_options(self.ctx.dark, data, **self.kw))
        else:
            for s, (_, d) in zip(self.chart.options["series"], data):
                s["data"] = d
        self.chart.update()


def chart_box(caption: str, *, style: str = "") -> ui.element:
    box = ui.element("div").classes("gf-chart-box").style(style)
    with box:
        ui.label(caption).classes("cap")
    return box


def first_poll(mon: RunMonitor, update: Callable[[], Any]) -> None:
    """Fill a view at once when its monitor was just created (the background
    poller would otherwise take one refresh period)."""
    if mon.last_poll != 0:
        update()          # data already there: render it with the page
        return

    async def go() -> None:
        from nicegui import run
        await run.io_bound(mon.poll)
        update()
    ui.timer(0.05, go, once=True)


def _need_monitor(ctx: Ctx) -> RunMonitor | None:
    if ctx.case is None:
        with ui.element("div").classes("gf-ws"):
            banner("No case selected.")
        return None
    info = ctx.info
    if info is not None and not info.has_log:
        _wait_for_log(ctx)
        return None
    return ctx.monitor()


def _wait_for_log(ctx: Ctx) -> None:
    """The banner of a case without a solver log, and a check on every refresh: once the log appears (an
    active-window run's first segment writes it only after the driver has prepared that segment) the case list
    is rescanned and the view opens by itself, instead of at the next scan and a click."""
    from nicegui import run

    from ..adapter import active_window as aw
    from ..adapter.cases import has_solver_log

    case, view = ctx.case, ctx.view
    log = str(ctx.cfg.get("files.log", "log.gpuFVRun"))
    with ui.element("div").classes("gf-ws"):
        if aw.is_active(case):
            banner(f"{case.name} is an active-window run whose first segment has not written its solver log "
                   f"(activeWindow/w_<t>/{log}) yet: the driver prepares the segment first (activeWindow/"
                   f"{aw.LOG}). This view opens by itself when the log appears.", "info")
        else:
            banner(f"{case.name} has no solver log ({log}) yet: nothing to monitor. This view opens by itself "
                   f"when the log appears.", "info")
    busy = [False]

    async def check() -> None:
        if busy[0] or ctx.case != case or ctx.view != view:
            return
        busy[0] = True
        try:
            if await run.io_bound(has_solver_log, case, log):
                await run.io_bound(ctx.state.refresh_cases)
                if ctx.case == case and ctx.view == view and ctx.info is not None and ctx.info.has_log:
                    ctx.go(view)
        finally:
            busy[0] = False
    ctx.on_tick(check)


# -- series extraction ------------------------------------------------------------------

def _x(ctx: Ctx, mon: RunMonitor, s: StepRecord) -> float | None:
    if ctx.prefs.get("xmode", "step") == "time":
        return s.time * 1e3
    return mon.abs_index(s)


def _x_name(ctx: Ctx, mon: RunMonitor) -> str:
    if ctx.prefs.get("xmode", "step") == "time":
        return "Simulated time [ms]"
    return "Time step" + ("" if mon.index_base is not None else " (counted from the log tail)")


def _window(ctx: Ctx, steps: list[StepRecord]) -> list[StepRecord]:
    n = int(ctx.prefs.get("window", 1000))
    return steps[-n:] if n > 0 else steps


RES_KNOWN = [("p_rgh", "first", "p_rgh (corrector 1)", 0), ("Temperature", "first", "Temperature", 1),
             ("alpha.phase1", "first", "alpha.phase1", 2), ("p_rgh", "last", "p_rgh (final corrector)", 3)]


def residual_series(ctx: Ctx, mon: RunMonitor, steps: list[StepRecord]) -> tuple[Series, list[int]]:
    steps = charts.decimate(_window(ctx, steps), 2000)
    out: Series = []
    slots: list[int] = []
    fields_seen: list[str] = []
    for s in steps:
        for f in s.solves:
            if f not in fields_seen:
                fields_seen.append(f)
    for field, which, label, slot in RES_KNOWN:
        if field not in fields_seen:
            continue
        data = []
        for s in steps:
            sv = s.solves.get(field)
            v = (sv[0] if which == "first" else sv[-1]).initial if sv else None
            data.append([_x(ctx, mon, s), charts.clean(v, log=True)])
        out.append((label, data))
        slots.append(slot)
    if any(s.eps_max is not None for s in steps):
        out.append(("epsilon1 (max residual)", [[_x(ctx, mon, s), charts.clean(s.eps_max, log=True)] for s in steps]))
        slots.append(4)
    extra = [f for f in fields_seen if f not in {k[0] for k in RES_KNOWN} and f != "pcorr"]
    for k, f in enumerate(extra[:3]):
        out.append((f, [[_x(ctx, mon, s), charts.clean(s.first_initial(f), log=True)] for s in steps]))
        slots.append(5 + k)
    return out, slots


def overview_residual_series(mon: RunMonitor) -> tuple[Series, list[int]]:
    """Residuals over the whole run, against simulated time [ms]: gpuFV's
    step events sampled over events.jsonl (gpuFV from 2026-10-16), then the
    recent steps of the log."""
    pts = mon.overview_points()
    out: Series = []
    slots: list[int] = []
    for field, which, label, slot in RES_KNOWN:
        data = [[p.time * 1e3, charts.clean((p.initial if which == "first" else p.final_initial).get(field), log=True)]
                for p in pts]
        if any(v[1] is not None for v in data):
            out.append((label, data))
            slots.append(slot)
    if any(p.eps_max is not None for p in pts):
        out.append(("epsilon1 (max residual)", [[p.time * 1e3, charts.clean(p.eps_max, log=True)] for p in pts]))
        slots.append(4)
    return out, slots


def kpi(label: str, value: str, sub: str = "", tip: str = "") -> str:
    t = f' title="{esc(tip)}"' if tip else ""
    return (f'<div class="gf-kpi"{t}><div class="k">{esc(label)}</div><div class="v">{esc(value)}</div>'
            f'<div class="s">{esc(sub) or "&nbsp;"}</div></div>')


def kpi_html(ctx: Ctx, st: RunStats) -> str:
    info = ctx.info
    running = info is not None and info.status.state in ("running", "replay")
    rate_h = st.sim_rate * 3600 * 1e3 if st.sim_rate else None
    parts = [
        kpi("Simulated time", fsim(st.time), f"of {fsim(st.end_time)}"),
        kpi("Progress", fpct(st.progress), f"remaining {fsim((st.end_time or 0) - (st.time or 0)) if st.time else DASH}"),
        kpi("Time step", str(st.step) if st.step is not None else DASH,
            "exact" if st.step_exact else "counting...", "Step number since the start of the run"),
        kpi("Δt", f"{fsci(st.delta_t)} s", f"Co {fnum(st.co_max, 3)} · interface Co {fnum(st.ico_max, 3)}"),
        kpi("Recent rate", f"{fnum(st.recent_s_per_step, 4)} s/step", f"over the last {st.recent_window} steps",
            "Wall time per step over the recent window (from ExecutionTime)"),
        kpi("Average rate", f"{fnum(st.avg_s_per_step, 4)} s/step", st.avg_source or "not available yet",
            "Wall time per step over the whole current process"),
        kpi("Simulation speed", f"{fnum(rate_h, 4)} ms/h" if rate_h else DASH,
            f"avg {fnum(st.avg_sim_rate * 3.6e6, 4)} ms/h" if st.avg_sim_rate else "simulated ms per wall hour"),
        kpi("ETA", fdur(st.eta_s) if running else DASH,
            (f"finish {fclock(st.finish_at)}" + (f" · ❄ without cooling {fdur(st.eta_plain_s)}" if st.eta_note else ""))
            if running else (info.status.label if info else ""),
            st.aw_note or ((st.eta_note + " (writes not counted)") if st.eta_note else
                           "Remaining simulated time / recent simulated-time rate")),
        kpi("Wall time", fdur(st.exec_time), "ExecutionTime of the current process"),
        kpi("Log", fbytes(st.log_size), f"updated {fage(st.log_mtime)}"),
    ]
    if st.aw_window:
        head, _, rest = st.aw_window.partition(": ")
        parts.insert(1, kpi("Active window", head, rest or "the whole plate is computed",
                            "Active-window run (tools/active_window.py): each segment computes the plate up to the "
                            "window's end; its writes are grown back to the full plate"))
    return '<div class="gf-kpis">' + "".join(parts) + "</div>"


def window_html(st: RunStats) -> str:
    """The parts of an active-window run so far (from activeWindow/log.activeWindow)."""
    if not st.aw_parts:
        return ""
    rows = []
    for g in st.aw_parts:
        ran = (f"{g.steps:,} steps in {fdur(g.wall_s)}" if g.steps is not None else
               ("running" if g is st.aw_parts[-1] else DASH))
        rows.append(f"<tr><td>{esc(g.label)}</td><td class='num gf-mono'>{g.t0:.6g} → {g.t1:.6g} s</td>"
                    f"<td class='num gf-mono'>{g.nw} / {g.nz} ({100 * g.share:.0f} %)</td>"
                    f"<td class='num gf-mono'>{'' if g.z_end_mm is None else f'{g.z_end_mm:.3f} mm'}</td>"
                    f"<td>{esc(ran)}</td><td class='gf-muted'>{esc(g.grown or '')}</td></tr>")
    return ("<details class='gf-note' style='margin:2px 0 6px'><summary>Active-window parts so far "
            f"({len(st.aw_parts)}) · now: {esc(st.aw_window)}</summary><table class='gf-plain'><tr><th>Part</th>"
            "<th class='num'>Simulated time</th><th class='num'>Slabs computed</th><th class='num'>Window to z</th>"
            "<th>Ran</th><th>Latest write grown</th></tr>" + "".join(rows) + "</table></details>")


def progress_html(st: RunStats) -> str:
    p = max(0.0, min(1.0, st.progress or 0.0))
    return f'<div class="gf-progress" title="{fpct(st.progress)}"><div style="width:{p * 100:.3f}%"></div></div>'


def x_controls(ctx: Ctx, rebuild: Callable[[], None]) -> None:
    tools = ctx.shell.tools() if ctx.shell else None
    if tools is None:
        return
    with tools:
        ui.label("X axis").classes("gf-muted")
        ui.toggle({"step": "Step", "time": "Simulated time"}, value=ctx.prefs.get("xmode", "step"),
                  on_change=lambda e: (ctx.prefs.__setitem__("xmode", e.value), rebuild()))\
            .props("dense no-caps unelevated size=sm toggle-color=primary").style("font-size:11px")
        ui.label("Window").classes("gf-muted q-ml-sm")
        ui.select({200: "200 steps", 1000: "1000 steps", 2000: "2000 steps", 0: "all kept"},
                  value=int(ctx.prefs.get("window", 1000)),
                  on_change=lambda e: (ctx.prefs.__setitem__("window", int(e.value)), rebuild()))\
            .props("dense options-dense borderless").classes("gf-input").style("width:110px")


# ---------------------------------------------------------------------- dashboard
@register("dashboard", "Monitors", "Run progress", "speed")
def dashboard(ctx: Ctx) -> None:
    mon = _need_monitor(ctx)
    if mon is None:
        return
    with ui.element("div").classes("gf-ws-fill"):
        head = ui.html("", sanitize=False)
        prog = ui.html("", sanitize=False)
        kpis = ui.html("", sanitize=False)
        notes = ui.html("", sanitize=False)
        with ui.element("div").classes("gf-grid2"):
            with chart_box("Scaled residuals (initial, per step)"):
                res = LiveChart(ctx, lambda: residual_series(ctx, mon, mon.snapshot())[0], x_name=_x_name(ctx, mon),
                                y_name="Residual", y_log=True, zoom=False,
                                slots_fn=lambda: residual_series(ctx, mon, mon.snapshot())[1])
            with chart_box("Wall time per step [s] (from ExecutionTime)"):
                wall = LiveChart(ctx, lambda: [("s/step", [[_x(ctx, mon, s), charts.clean(s.wall_step)]
                                                           for s in charts.decimate(_window(ctx, mon.snapshot()), 2000)])],
                                 x_name=_x_name(ctx, mon), y_name="s/step", zoom=False, legend=False)
            with chart_box("Time step Δt over the whole run [s]"):
                dt = LiveChart(ctx, lambda: [("Δt", [[p.time * 1e3, charts.clean(p.delta_t, log=True)]
                                                          for p in mon.overview_points()])],
                               x_name="Simulated time [ms]", y_name="Δt [s]", y_log=True, zoom=False, legend=False)
            with chart_box("Courant numbers (max)"):
                co = LiveChart(ctx, lambda: [
                    ("Courant", [[_x(ctx, mon, s), charts.clean(s.co_max)] for s in charts.decimate(
                        _window(ctx, mon.snapshot()), 2000)]),
                    ("Interface Courant", [[_x(ctx, mon, s), charts.clean(s.ico_max)] for s in charts.decimate(
                        _window(ctx, mon.snapshot()), 2000)])], x_name=_x_name(ctx, mon), y_name="Co", zoom=False)

    state = {"last": None}

    def update() -> None:
        st = mon.stats()
        info = ctx.info
        head.content = (f'<div class="row items-center" style="gap:10px"><span style="font-size:15px;font-weight:600">'
                        f'{esc(ctx.case.name)}</span><span class="gf-muted">{esc(info.status.detail if info else "")}'
                        f'</span></div>')
        prog.content = progress_html(st)
        kpis.content = kpi_html(ctx, st)
        notes.content = window_html(st) + "".join(f'<div class="gf-banner warn">{esc(n)}</div>' for n in st.notes)
        snap = mon.snapshot()
        key = (snap[-1].time if snap else None, len(mon.overview), ctx.prefs.get("xmode"), ctx.prefs.get("window"))
        if key != state["last"]:
            state["last"] = key
            for c in (res, wall, dt, co):
                c.refresh()

    first_poll(mon, update)
    ctx.on_tick(update)
    x_controls(ctx, lambda: ctx.shell.show("dashboard") if ctx.shell else None)


# ---------------------------------------------------------------------- residuals
@register("residuals", "Monitors", "Residuals", "show_chart")
def residuals(ctx: Ctx) -> None:
    mon = _need_monitor(ctx)
    if mon is None:
        return
    with ui.element("div").classes("gf-ws-fill"):
        with chart_box("Scaled residuals: initial residual of each solve per time step (click a legend entry to "
                       "hide it; drag or scroll to zoom)", style="flex:1"):
            chart = LiveChart(ctx, lambda: residual_series(ctx, mon, mon.snapshot())[0], x_name=_x_name(ctx, mon),
                              y_name="Initial residual", y_log=True,
                              slots_fn=lambda: residual_series(ctx, mon, mon.snapshot())[1])
        with chart_box("Residuals over the whole run (sampled from gpuFV's step events, plus the log's recent "
                       "steps; runs made before 2026-10-16 show the recent steps only)", style="flex:1"):
            whole = LiveChart(ctx, lambda: overview_residual_series(mon)[0], x_name="Simulated time [ms]",
                              y_name="Initial residual", y_log=True, slots_fn=lambda: overview_residual_series(mon)[1])
    last = {"t": None}

    def update() -> None:
        snap = mon.snapshot()
        t = (snap[-1].time if snap else None, len(mon.overview))
        if t != last["t"]:
            last["t"] = t
            chart.refresh()
            whole.refresh()
    first_poll(mon, update)
    ctx.on_tick(update)
    x_controls(ctx, lambda: ctx.shell.show("residuals") if ctx.shell else None)


# ---------------------------------------------------------------------- reports
REPORTS = ["Time step", "Courant", "Epsilon loop", "Iterations", "Volume fraction", "Wall time", "Continuity"]


@register("reports", "Monitors", "Solver statistics", "insights")
def reports(ctx: Ctx) -> None:
    mon = _need_monitor(ctx)
    if mon is None:
        return

    def W() -> list[StepRecord]:
        return charts.decimate(_window(ctx, mon.snapshot()), 2000)

    def xs(f: Callable[[StepRecord], float | None], log: bool = False) -> list[list[float | None]]:
        return [[_x(ctx, mon, s), charts.clean(f(s), log)] for s in W()]

    xn = _x_name(ctx, mon)
    cur = ctx.prefs.get("report_tab", REPORTS[0])
    live: list[LiveChart] = []
    with ui.element("div").classes("gf-ws-fill"):
        with ui.tabs(value=cur, on_change=lambda e: (ctx.prefs.__setitem__("report_tab", e.value),
                                                     ctx.shell.show("reports") if ctx.shell else None))\
                .props("dense no-caps inline-label align=left").classes("gf-tabs"):
            for r in REPORTS:
                ui.tab(r)
        with ui.element("div").classes("gf-grid2").style("grid-template-columns:1fr 1fr"):
            def box(cap: str, build: Callable[[], Series], **kw: Any) -> None:
                with chart_box(cap):
                    live.append(LiveChart(ctx, build, **kw))
            if cur == "Time step":
                box("Δt over the whole run (sampled) [s]", lambda: [("Δt", [
                    [p.time * 1e3, charts.clean(p.delta_t, True)] for p in mon.overview_points()])],
                    x_name="Simulated time [ms]", y_name="Δt [s]", y_log=True, legend=False)
                box("Δt, recent steps [s]", lambda: [("Δt", xs(lambda s: s.delta_t))], x_name=xn,
                    y_name="Δt [s]", legend=False)
            elif cur == "Courant":
                box("Maximum Courant numbers", lambda: [("Courant", xs(lambda s: s.co_max)),
                                                        ("Interface Courant", xs(lambda s: s.ico_max))],
                    x_name=xn, y_name="Co [-]")
                box("Mean Courant numbers", lambda: [("Courant (mean)", xs(lambda s: s.co_mean)),
                                                     ("Interface Courant (mean)", xs(lambda s: s.ico_mean))],
                    x_name=xn, y_name="Co [-]")
            elif cur == "Epsilon loop":
                box("Epsilon (liquid fraction) loop iterations per step", lambda: [
                    ("epsilon1 iterations", xs(lambda s: s.eps_iterations))], x_name=xn, y_name="Iterations",
                    step=True, legend=False)
                box("Epsilon loop residuals", lambda: [("max residual", xs(lambda s: s.eps_max, True)),
                                                       ("mean residual", xs(lambda s: s.eps_mean, True))],
                    x_name=xn, y_name="Residual", y_log=True)
            elif cur == "Iterations":
                def pc(k: int) -> Callable[[StepRecord], float | None]:
                    def f(s: StepRecord) -> float | None:
                        v = s.solves.get("p_rgh")
                        return v[k].iterations if v and len(v) > k else None
                    return f
                box("p_rgh iterations per corrector", lambda: [(f"corrector {k + 1}", xs(pc(k))) for k in range(3)],
                    x_name=xn, y_name="Iterations", step=True)
                box("Iterations per step (sum over solves)", lambda: [
                    ("Temperature", xs(lambda s: s.iterations("Temperature"))),
                    ("alpha.phase1", xs(lambda s: s.iterations("alpha.phase1")))],
                    x_name=xn, y_name="Iterations", step=True, slots=[1, 2])
            elif cur == "Volume fraction":
                box("Phase-1 (metal) volume fraction", lambda: [("volume fraction", xs(lambda s: s.vol_fraction))],
                    x_name=xn, y_name="Fraction [-]", legend=False)
                box("alpha.phase1 bounds (minimum)", lambda: [("min alpha", xs(lambda s: s.alpha_min))],
                    x_name=xn, y_name="alpha [-]", legend=False, slots=[1])
            elif cur == "Wall time":
                def rolling() -> list[list[float | None]]:
                    w = W()
                    out, acc = [], []
                    for s in w:
                        if s.wall_step is not None:
                            acc.append(s.wall_step)
                            acc = acc[-50:]
                        out.append([_x(ctx, mon, s), sum(acc) / len(acc) if acc else None])
                    return out
                box("Wall time per step [s] (ExecutionTime differences)", lambda: [
                    ("per step", xs(lambda s: s.wall_step)), ("50-step mean", rolling())], x_name=xn, y_name="s/step")
                box("Average s/step over the whole run (between samples)", lambda: [
                    ("s/step", [[p.time * 1e3, charts.clean(p.s_per_step)] for p in mon.overview_points()])],
                    x_name="Simulated time [ms]", y_name="s/step", legend=False)
            elif cur == "Continuity":
                box("Time-step continuity error: sum local", lambda: [("sum local", xs(lambda s: s.cont_local, True))],
                    x_name=xn, y_name="[-]", y_log=True, legend=False)
                box("Cumulative continuity error", lambda: [("cumulative", xs(lambda s: s.cont_cumulative))],
                    x_name=xn, y_name="[-]", legend=False)
    last = {"t": None}

    def update() -> None:
        snap = mon.snapshot()
        t = (snap[-1].time if snap else None, len(mon.overview))
        if t != last["t"]:
            last["t"] = t
            for c in live:
                c.refresh()
    first_poll(mon, update)
    ctx.on_tick(update)
    x_controls(ctx, lambda: ctx.shell.show("reports") if ctx.shell else None)


# ---------------------------------------------------------------------- GPU
@register("absorption", "Monitors", "Beam absorption", "flare")
def absorption(ctx: Ctx) -> None:
    """The ray-tracing heat source's power balance (gpuFV laser-rays), from the text log lines 'gpuFV: beam rays at
    t = ...' of the case and of each active-window segment (plain or gzipped)."""
    if ctx.case is None:
        with ui.element("div").classes("gf-ws"):
            banner("No case selected. Pick one in the title bar or in Workspace › Runs & cases.")
        return
    case = ctx.case
    data: dict[str, Any] = {"reps": [], "start": None, "eps": None, "logs": 0, "scanned": False, "sig": None}

    def split_reps() -> list:
        return charts.decimate([r for r in data["reps"] if r.split is not None], 2000)

    def exits() -> Series:
        """The escaped power by exit (gpuFV from e2fc2d2)."""
        reps = split_reps()
        out: Series = [("Launch side", [[r.t * 1e3, r.split.launch_side] for r in reps]),
                       ("Far direct", [[r.t * 1e3, r.split.far_direct] for r in reps]),
                       ("Far reflected", [[r.t * 1e3, r.split.far_reflected] for r in reps]),
                       ("Sides", [[r.t * 1e3, r.split.sides] for r in reps])]
        if any(r.split.far_direct_band is not None for r in reps):
            out.append(("Far direct, band", [[r.t * 1e3, r.split.far_direct_band] for r in reps]))
        return out

    def share() -> Series:
        reps = charts.decimate(data["reps"], 2000)
        return [("Absorbed", [[r.t * 1e3, charts.clean(100 * r.absorbed_share if r.absorbed_share is not None
                                                       else None)] for r in reps]),
                ("Escaped", [[r.t * 1e3, charts.clean(100 * r.escaped_share if r.escaped_share is not None
                                                      else None)] for r in reps])]

    def watts() -> Series:
        reps = charts.decimate(data["reps"], 2000)
        out: Series = [("Launched Q", [[r.t * 1e3, r.q] for r in reps]),
                       ("Absorbed", [[r.t * 1e3, r.absorbed] for r in reps]),
                       ("Escaped", [[r.t * 1e3, r.escaped] for r in reps]),
                       ("Lost", [[r.t * 1e3, r.lost] for r in reps])]
        if any(r.split is not None and r.split.absorbed_b is not None for r in reps):
            out.append(("Absorbed in metal B", [[r.t * 1e3, r.split.absorbed_b if r.split else None] for r in reps]))
        return out

    with ui.element("div").classes("gf-ws-fill"):
        head = ui.html("", sanitize=False)
        with ui.element("div").classes("gf-grid2"):
            with chart_box("Share of the beam power [%]: absorbed in the metal, escaped from the domain"):
                c_share = LiveChart(ctx, share, x_name="Simulated time [ms]", y_name="% of Q", zoom=True, y_min=0)
            with chart_box("Beam power [W]"):
                c_watts = LiveChart(ctx, watts, x_name="Simulated time [ms]", y_name="W", zoom=True, y_min=0)
            with chart_box("Escaped power by exit [W]: launch side, far side (direct = through without touching "
                           "metal; band = within HS_rayReportBand of x = HS_bg), sides") as box_exits:
                c_exits = LiveChart(ctx, exits, x_name="Simulated time [ms]", y_name="W", zoom=True, y_min=0)
        box_exits.set_visibility(False)
        ui.label("From gpuFV's log lines 'gpuFV: beam rays at t = …: Q W in n rays: absorbed A W, escaped E W, lost "
                 "L W' (every HS_rayReportInterval steps and at writes; ray tracing only, gpuFV from a01a838) and, "
                 "from e2fc2d2, 'gpuFV: beam rays escaped: …' (where the escaped power left; the band with "
                 "HS_rayReportBand, metal B's share in cases with metal B). "
                 "Active-window runs: all segments' logs, a later segment replacing what an earlier one reported "
                 "after its start. The absorbed share grows as the keyhole deepens and drops once a through-hole "
                 "lets power escape.").classes("gf-muted")

    def draw_head() -> None:
        reps = data["reps"]
        model = hm.case_summary(case) or DASH
        parts = [f'<div class="row items-center" style="gap:10px"><span style="font-size:15px;font-weight:600">'
                 f'{esc(case.name)}</span><span class="gf-muted">heat source: {esc(model)}</span></div>']
        if data["start"]:
            parts.append(f'<div class="gf-note">Ray tracing {esc(data["start"])}</div>')
        if data["eps"]:
            parts.append(f'<div class="gf-note">{esc(data["eps"])}</div>')
        if reps:
            r = reps[-1]
            a, e = r.absorbed_share, r.escaped_share
            sp = r.split
            kp = [kpi("Latest report", f"{r.t * 1e3:.3f} ms", f"{len(reps)} reports in {data['logs']} "
                                                              f"log{'s' if data['logs'] != 1 else ''}"),
                  kpi("Absorbed", fpct(a, 1), f"{r.absorbed:.0f} of {r.q:.0f} W")]
            if sp is not None and sp.absorbed_b is not None:
                kp.append(kpi("Absorbed in metal B", fpct(sp.absorbed_b / r.absorbed if r.absorbed > 0 else None, 1),
                              f"{sp.absorbed_b:.0f} W of the absorbed"))
            kp.append(kpi("Escaped", fpct(e, 1), f"{r.escaped:.0f} W",
                          tip="" if sp is None else
                          f"launch side {sp.launch_side:.0f} W, far side direct {sp.far_direct:.0f} W, far side "
                          f"reflected {sp.far_reflected:.0f} W, sides {sp.sides:.0f} W"))
            if sp is not None:
                q = r.q if r.q > 0 else None
                kp.append(kpi("Through the far side", fpct((sp.far_direct + sp.far_reflected) / q if q else None, 1),
                              f"direct {sp.far_direct:.0f} W, reflected {sp.far_reflected:.0f} W",
                              tip="Escaped through the far side (the bottom): direct = rays that went through "
                                  "without touching metal; reflected = after at least one hit"))
                if sp.far_direct_band is not None:
                    kp.append(kpi("Far side direct, in the band", f"{sp.far_direct_band:.0f} W",
                                  f"within {sp.band_width * 1e3:g} mm about x = {sp.band_x * 1e3:g} mm"
                                  if sp.band_width is not None and sp.band_x is not None else "",
                                  tip="Far-side direct power that left within HS_rayReportBand about x = HS_bg "
                                      "(the joint's gap)"))
            kp.append(kpi("Lost", f"{r.lost:.3g} W", f"{r.rays} rays",
                          tip="Power of rays stopped by the reflection or minimum-power limits"))
            parts.append('<div class="gf-kpis">' + "".join(kp) + "</div>")
        elif data["scanned"]:
            parts.append('<div class="gf-banner">No ray reports in this case\'s logs: the case runs the column '
                         'model (HS_model column), its gpuFV predates ray tracing (a01a838), or no report was '
                         'written yet.</div>')
        else:
            parts.append('<div class="gf-note">Reading the logs...</div>')
        head.content = "".join(parts)

    async def scan() -> None:
        from nicegui import run
        got = await run.io_bound(hm.case_reports, case)
        reps = got.reports
        sig = (len(reps), reps[-1].split is not None if reps else False)   # a split line can arrive a read later
        changed = sig != data["sig"]
        data.update(reps=reps, start=got.start, eps=got.eps, logs=got.logs, scanned=True, sig=sig)
        draw_head()
        if changed:
            c_share.refresh()
            c_watts.refresh()
            box_exits.set_visibility(got.has_split)
            if got.has_split:
                c_exits.refresh()

    async def poll() -> None:
        if ctx.info and ctx.info.status.state == "running":
            await scan()

    draw_head()
    ui.timer(0.05, scan, once=True)
    ui.timer(15.0, poll)


@register("gpu", "Monitors", "GPU", "memory")
def gpu(ctx: Ctx) -> None:
    samples = ctx.state.gpu

    def S(f: Callable[[Any], float | None]) -> list[list[float | None]]:
        now = time.time()
        return [[round((g.t - now) / 60, 3), charts.clean(f(g))] for g in list(samples) if g.ok]

    with ui.element("div").classes("gf-ws-fill"):
        head = ui.html("", sanitize=False)
        live: list[LiveChart] = []
        with ui.element("div").classes("gf-grid2"):
            for cap, name, f, unit, slot in (
                    ("GPU utilisation [%]", "utilisation", lambda g: g.util, "%", 0),
                    ("GPU temperature [°C]", "temperature", lambda g: g.temp, "°C", 1),
                    ("Board power [W]", "power", lambda g: g.power, "W", 3),
                    ("Memory used [GiB]", "memory", lambda g: (g.mem_used or 0) / 1024 if g.mem_used else None, "GiB",
                     2)):
                with chart_box(cap):
                    live.append(LiveChart(ctx, lambda f=f, name=name: [(name, S(f))],
                                          x_name="Minutes (0 = now)", y_name=unit, legend=False, zoom=False,
                                          slots=[slot], area=True))

    def update() -> None:
        g = samples[-1] if samples else None
        if ctx.state.gpu_period() <= 0:
            head.content = ('<div class="gf-banner">nvidia-smi polling is off (GPUFV_UI_GPU_POLL=0 or '
                            'server.gpu_poll_seconds = 0).</div>')
        elif g is None:
            head.content = '<div class="gf-banner">Waiting for the first nvidia-smi sample...</div>'
        elif not g.ok:
            head.content = f'<div class="gf-banner crit">nvidia-smi: {esc(g.error)}</div>'
        else:
            procs = ctx.state.procs
            busy = (f"in use by gpuFV (PID {next(iter(procs.values())).pid})" if procs else "no gpuFV run")
            head.content = '<div class="gf-kpis">' + "".join([
                kpi("GPU", (g.name or DASH).removeprefix("NVIDIA ").replace(" Generation", ""),
                    f"driver {g.driver} · {g.pstate}", g.name or ""),
                kpi("Utilisation", f"{fnum(g.util, 3)} %", busy),
                kpi("Memory", f"{(g.mem_used or 0) / 1024:.2f} GiB", f"of {(g.mem_total or 0) / 1024:.2f} GiB"),
                kpi("Power", f"{fnum(g.power, 3)} W", ""),
                kpi("Temperature", f"{fnum(g.temp, 3)} °C", ""),
                kpi("Clocks", f"{fnum(g.sm_clock, 4)} MHz", f"memory {fnum(g.mem_clock, 4)} MHz"),
            ]) + "</div>"
        for c in live:
            c.refresh()
    update()
    ctx.on_tick(update)
