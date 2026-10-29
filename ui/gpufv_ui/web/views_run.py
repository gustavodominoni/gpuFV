"""Solution views: run calculation (start/stop/resume with terminal
equivalents), the one-GPU queue and the parameter-sweep builder."""

from __future__ import annotations

import shlex
from pathlib import Path

from nicegui import run, ui

from ..adapter import active_window as aw
from ..adapter import launcher as la
from ..adapter.fields import time_dirs
from ..adapter.foamdict import FoamDict
from ..services.sweep import SweepAxis, case_names, create_sweep, grid, parse_values
from . import actions, active_window_ui
from .common import DASH, banner, button, code_block, confirm, esc, fage, fclock, fdur, group, kv, text_input
from .context import Ctx
from .shell import register


@register("run", "Solution", "Run control", "play_arrow")
def run_view(ctx: Ctx) -> None:
    if ctx.case is None:
        with ui.element("div").classes("gf-ws"):
            banner("No case selected.")
        return
    case = ctx.case
    info = ctx.info
    proc = ctx.proc
    run_sh = case / str(ctx.cfg.get("files.run_script", "run.sh"))
    with ui.element("div").classes("gf-ws"):
        if ctx.cfg.dry_run:
            banner("Dry-run mode: Start, Resume, Stop, Write and the queue only print their commands (console › "
                   "Messages). Click the DRY-RUN chip in the title bar to switch to live.", "science", "warn")
        with group("Status", "monitor_heart"):
            rows = [("Case", str(case)), ("Status", info.status.label + (f": {info.status.detail}"
                                                                          if info.status.detail else ""))]
            if proc:
                rows += [("Process", f"PID {proc.pid}, running {fdur(proc.elapsed)} (since {fclock(proc.started)})"),
                         ("Command", " ".join(proc.cmdline))]
            others = [p for k, p in ctx.state.procs.items() if proc is None or p.pid != proc.pid]
            rows.append(("GPU", "busy: " + ", ".join(f"PID {p.pid} ({p.case})" for p in others) if others
                         else ("used by this case" if proc else "free")))
            rows.append(("Run script", str(run_sh) if run_sh.exists() else "none (create the case with File › New run)"))
            ro = ctx.readonly_reason()
            rows.append(("Access", "read-only: " + ro if ro else "writable"))
            kv(rows)
        with group("Actions", "play_circle_outline"):
            with ui.row().style("gap:6px"):
                b1 = button("Start", lambda: actions.start(ctx), icon="play_arrow", primary=True,
                            tip="Start in the background (keeps running if the UI closes), from the latest written time")
                b2 = button("Resume", lambda: actions.start(ctx, resume=True), icon="redo",
                            tip="Start again from the latest written time (startFrom latestTime)")
                b3 = button("Stop...", lambda: actions.stop(ctx), icon="stop", danger=True,
                            tip="gpuFV finishes the current step, writes the fields and exits")
                b4 = button("Write fields now", lambda: actions.command(ctx, "write", "Write fields now"), icon="save",
                            tip="gpuFV writes the fields at the next step; the run continues")
                b5 = button("Add to queue", lambda: actions.queue_add(ctx), icon="queue")
                button("New run from this case...", lambda: actions.new_run_dialog(ctx), icon="add_circle_outline")
            aw_why = la.aw_check(case, ctx.cfg, ctx.state.procs)
            can = not ctx.readonly_reason() and not ctx.state.procs and (run_sh.exists() or not aw_why)
            for b in (b1, b2):
                b.disable() if not can else None
            for b in (b3, b4):
                b.disable() if proc is None else None
            if proc is not None and (proc.is_driver or proc.window):
                b4.disable()          # a segment's writes reach the case only when the driver grows them back
            if not run_sh.exists():
                b5.disable()
            ui.label("Start and Resume also offer an active-window run (faster, approximate)" if not aw_why else
                     f"Active window not available: {aw_why}.").classes("gf-muted").style("font-size:11px")
        if aw.is_active(case):
            with group("Active window (tools/active_window.py)", "view_week"):
                active_window_ui.run_group(case, ctx.cfg, proc is not None,
                                           on_stop_after=lambda: actions.stop_window(ctx, after_segment=True))
        if not aw.requirements(case) and aw.full_case_of(case) is None:
            # the plan of an active-window run of this case, at any time: a dry run, no GPU, nothing written
            with group("Active window: plan the segments", "view_timeline"), \
                    ui.expansion("Preview the segments of an active-window run").props("dense")\
                    .classes("gf-expand w-full"):
                active_window_ui.preview_box(case, ctx.cfg, auto=False)
        with group("Terminal commands", "terminal"), ui.expansion("Show the equivalent terminal commands")\
                .props("dense").classes("gf-expand w-full"):
            argv, human = la.launch_commands(case, ctx.cfg)
            lines = ["# start or resume (startFrom latestTime): ", *human]
            if proc:
                lines += ["", "# stop gracefully (writes the fields):", f"kill -INT {proc.pid}",
                          "", "# write now / stop through gpuFV's command file:",
                          f"echo '{{\"command\":\"write\"}}' >> {shlex.quote(str(case / str(ctx.cfg.get('files.command_file'))))}"]
            lines += ["", "# status:", f"tail -n 40 {shlex.quote(str(case / str(ctx.cfg.get('files.log'))))}",
                      f"cat {shlex.quote(str(case / str(ctx.cfg.get('files.launcher_log'))))}"]
            code_block(lines)


# ---------------------------------------------------------------------- queue
@register("queue", "Solution", "Queue", "queue")
def queue_view(ctx: Ctx) -> None:
    q = ctx.state.queue
    with ui.element("div").classes("gf-ws"):
        banner("Runs one case at a time on the GPU. The next queued case starts when the GPU is free, while "
               "auto-start is on and this UI server is running." + (" Dry-run mode: the queue only reports what it "
                                                                    "would start."
                                                        if ctx.cfg.dry_run else ""), "info")
        with ui.row().classes("items-center").style("gap:8px"):
            sw = ui.switch("Auto-start the next queued run when the GPU is free", value=q.auto_start).props("dense")
            button("Clear finished", lambda: (q.clear_finished(), draw()), icon="clear_all")
            button("Add current case", lambda: (actions.queue_add(ctx), ui.timer(0.2, draw, once=True)), icon="add")
        box = ui.element("div").classes("w-full")

    async def toggle(e) -> None:
        if e.value and not q.auto_start:
            ok = await confirm("Enable auto-start", "Queued runs will start automatically, one at a time, "
                                       "whenever no gpuFVRun is running." + (" (DRY-RUN: only reported.)"
                                                                            if ctx.cfg.dry_run else ""),
                                       ok_label="Enable")
            if not ok:
                sw.value = False
                return
        q.set_auto_start(bool(e.value))
        ctx.log("info", f"queue auto-start {'on' if e.value else 'off'}")
    sw.on_value_change(toggle)

    def draw() -> None:
        box.clear()
        with box:
            if not q.items:
                ui.label("The queue is empty. Add cases with Run › Add to queue, or create them with a parameter "
                         "sweep.").classes("gf-muted")
                return
            with ui.element("div").classes("gf-group"):
                with ui.row().classes("items-center no-wrap w-full").style(
                        "gap:8px;padding:3px 8px;background:var(--gf-head2);font-weight:600;color:var(--gf-text2)"):
                    for h, w in (("#", "20px"), ("Case", ""), ("Status", "70px"), ("Added", "90px"),
                                 ("Note", "240px"), ("", "118px")):
                        ui.label(h).style(f"width:{w}" if w else "flex:1")
                for k, it in enumerate(q.items):
                    with ui.row().classes("items-center no-wrap w-full").style(
                            "gap:8px;padding:3px 8px;border-bottom:1px solid var(--gf-border-soft)"):
                        ui.label(str(k + 1)).classes("gf-muted").style("width:20px")
                        ui.label(Path(it.case).name).classes("gf-mono").style("flex:1").tooltip(it.case)
                        ui.label(it.status).style("width:70px")
                        ui.label(fage(it.added)).classes("gf-muted").style("width:90px")
                        ui.label(it.note[:60]).classes("gf-muted").style("width:240px")
                        ui.button(icon="arrow_upward", on_click=lambda i=it: (q.move(i.id, -1), draw()))\
                            .props("flat dense size=sm").classes("gf-tb").tooltip("Move up")
                        ui.button(icon="arrow_downward", on_click=lambda i=it: (q.move(i.id, 1), draw()))\
                            .props("flat dense size=sm").classes("gf-tb").tooltip("Move down")
                        ui.button(icon="open_in_new", on_click=lambda i=it: ctx.set_case(Path(i.case)))\
                            .props("flat dense size=sm").classes("gf-tb").tooltip("Open this case")
                        ui.button(icon="delete", on_click=lambda i=it: (q.remove(i.id), draw()))\
                            .props("flat dense size=sm").classes("gf-tb danger").tooltip("Remove from the queue")
    draw()


# ---------------------------------------------------------------------- sweep
@register("sweep", "Solution", "Parameter sweep", "grid_on")
def sweep_view(ctx: Ctx) -> None:
    if ctx.case is None:
        with ui.element("div").classes("gf-ws"):
            banner("Select the source case first.")
        return
    src = ctx.case
    numeric = [s for s in ctx.cfg.settings if s.kind == "number"]
    times = [n for _, n in time_dirs(src)]
    try:
        fv = {s.file: FoamDict.from_file(src / s.file) for s in numeric}
    except OSError:
        fv = {}
    with ui.element("div").classes("gf-ws"):
        banner("Creates one copy of this case per combination of the values below, each with its own run.sh. The "
               "copies are created (and queued, if ticked) but not started. Values are written exactly as typed.",
               "info")
        with group("Source", "source"):
            with ui.element("div").classes("gf-form"):
                ui.label("Source case").classes("lbl")
                ui.label(str(src)).classes("gf-mono").style("grid-column: span 3")
                ui.label("Start from time").classes("lbl")
                t_sel = ui.select({"latest": f"latest ({times[-1] if times else DASH})", **{t: t for t in times}},
                                  value="latest").props("dense outlined options-dense").classes("gf-input")
                ui.label("s").classes("unit")
                ui.label("").classes("orig")
                ui.label("Sweep name").classes("lbl")
                name_in = text_input(f"sweep_{src.name.removeprefix('replay_')}")
                ui.label("").classes("unit")
                ui.label(f"created in {ctx.cfg.path_of('roots.new_runs_dir')}/<name>/").classes("orig")
        axes_box = ui.element("div").classes("w-full")
        with group("Grid preview", "table_view"):
            preview = ui.html("", sanitize=False)
        with ui.row().style("gap:6px"):
            queue_cb = ui.checkbox("Add the cases to the queue", value=True).props("dense")
            create_btn = button("Create cases", icon="library_add", primary=True)

    axes: list[dict] = ctx.prefs.setdefault("sweep_axes", [{"id": "HS_Q", "values": ""},
                                                           {"id": "HS_velocity", "values": ""}])

    def current(sid: str) -> str:
        s = ctx.cfg.setting(sid)
        if s is None or s.file not in fv:
            return DASH
        return fv[s.file].get(s.path) or "not set"

    def build_axes() -> list[SweepAxis]:
        out = []
        for a in axes:
            s = ctx.cfg.setting(a["id"])
            if s is None or not a["values"].strip():
                continue
            out.append(SweepAxis(s, parse_values(a["values"])))
        return out

    def draw_axes() -> None:
        axes_box.clear()
        with axes_box:
            with ui.element("div").classes("gf-group"):
                with ui.element("div").classes("gf-group-title"):
                    ui.icon("tune").style("font-size:15px")
                    ui.label("Parameters")
                    ui.label("values separated by commas or spaces").classes("src")
                with ui.element("div").classes("gf-group-body"):
                    for k, a in enumerate(axes):
                        with ui.row().classes("items-center no-wrap").style("gap:8px;margin-bottom:4px"):
                            sel = ui.select({s.id: f"{s.label} ({s.id})" for s in numeric}, value=a["id"],
                                            with_input=True).props("dense outlined options-dense").classes("gf-input")\
                                .style("width:300px")
                            vals = text_input(a["values"], placeholder="e.g. 600, 700, 800", width="320px")
                            spec = ctx.cfg.setting(a["id"])
                            ui.label(f"[{spec.unit}]" if spec and spec.unit else "").classes("gf-muted")
                            ui.label(f"current: {current(a['id'])}").classes("gf-muted gf-mono")
                            ui.button(icon="delete", on_click=lambda k=k: (axes.pop(k), draw_axes(), draw_preview()))\
                                .props("flat dense size=sm").classes("gf-tb danger").tooltip("Remove parameter")

                            def on_sel(e, a=a) -> None:
                                a["id"] = e.value
                                draw_axes()
                                draw_preview()

                            def on_vals(e, a=a) -> None:
                                a["values"] = e.value or ""
                                draw_preview()
                            sel.on_value_change(on_sel)
                            vals.on_value_change(on_vals)
                    button("Add parameter", lambda: (axes.append({"id": numeric[0].id, "values": ""}), draw_axes()),
                           icon="add")

    def draw_preview() -> None:
        try:
            ax = build_axes()
            pts = grid(ax)
            names = case_names(name_in.value or "sweep", ax, pts) if pts else []
        except (ValueError, la.LaunchError) as e:
            preview.content = f"<div class='st-warn'>{esc(str(e))}</div>"
            create_btn.disable()
            return
        if not pts:
            preview.content = "<div class='gf-muted'>Enter values for at least one parameter.</div>"
            create_btn.disable()
            return
        create_btn.enable()
        head = "".join(f"<th class='num'>{esc(a.setting.label)} [{esc(a.setting.unit)}]</th>" for a in ax)
        rows = "".join(f"<tr><td class='gf-mono'>{esc(n)}</td>" + "".join(
            f"<td class='num gf-mono'>{esc(p[a.setting.id])}</td>" for a in ax) + "</tr>"
                       for n, p in list(zip(names, pts))[:60])
        more = f"<div class='gf-muted'>... and {len(pts) - 60} more</div>" if len(pts) > 60 else ""
        preview.content = (f"<div class='gf-note' style='margin-bottom:4px'>{len(pts)} case"
                           f"{'s' if len(pts) != 1 else ''}</div>"
                           f"<table class='gf-plain'><tr><th>Case</th>{head}</tr>{rows}</table>{more}")

    async def create() -> None:
        try:
            ax = build_axes()
            pts = grid(ax)
        except ValueError as e:
            ui.notify(str(e), type="negative")
            return
        dest_root = ctx.cfg.path_of("roots.new_runs_dir")
        if not await confirm("Create sweep", f"Create {len(pts)} case copies of {src.name} in "
                                     f"{dest_root / (name_in.value or 'sweep')}?" +
                                     (" They will be added to the queue (auto-start stays as it is)."
                                      if queue_cb.value else ""), ok_label="Create"):
            return
        create_btn.disable()
        try:
            sweep_dir, created = await run.io_bound(create_sweep, src, t_sel.value, name_in.value or "sweep", ax,
                                                    ctx.cfg, dest_root, ctx.env_overrides or None,
                                                    actions.pending_edits(ctx) or None)
        except (la.LaunchError, OSError, ValueError) as e:
            ui.notify(f"Sweep failed: {e}", type="negative", multi_line=True)
            create_btn.enable()
            return
        if queue_cb.value:
            for c in created:
                ctx.state.queue.add(c, note=f"sweep {sweep_dir.name}")
        ctx.log("info", f"sweep {sweep_dir}: created {len(created)} cases" + (", queued" if queue_cb.value else ""))
        ui.notify(f"Created {len(created)} cases in {sweep_dir}", type="positive")
        await run.io_bound(ctx.state.refresh_cases)
        create_btn.enable()

    name_in.on_value_change(lambda _: draw_preview())
    create_btn.on_click(create)
    draw_axes()
    draw_preview()
