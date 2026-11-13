"""Active-window runs in the UI (tools/active_window.py): the Start/Resume dialog's choice with its options and the
segment preview, and the Run page's group. The pure parts are adapter/active_window.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from nicegui import run, ui

from ..adapter import active_window as aw
from ..config import Config
from .common import DASH, esc, fdur, kv, text_input

INTRO = ("Faster, approximate: the plate ahead of the beam is not computed until the heat can reach it. Each segment "
         "runs a copy of the plate cut at the beam + margin + chunk; its writes are grown back to the full plate "
         "(the uncomputed slabs keep their starting values); once the window would reach the plate's end the full "
         "case runs on. Measured on a 16 mm plate (0–4 ms): molten cells within 1.7 %, mean metal T within 0.3 K. "
         "Grown writes have no phi (gpuFV recomputes it at a restart). The driver runs the case's binaries snapshot "
         "(gpufv-binaries/, made from the current gpuFV build on the first start, as run.sh).")


def plan_table(plan: aw.Plan, *, now: float | None = None) -> str:
    """The planned parts: time span, slabs computed (window %), z end."""
    if not plan.segments:
        return "<div class='gf-muted'>No part planned (the case is at its end time).</div>"
    rows = []
    for g in plan.segments:
        cur = now is not None and g.t0 - 1e-12 <= now <= g.t1 + 1e-12
        rows.append(f"<tr{' class=diff' if cur else ''}><td>{esc(g.label)}</td>"
                    f"<td class='num gf-mono'>{g.t0:.6g} → {g.t1:.6g} s</td>"
                    f"<td class='num gf-mono'>{g.nw} / {g.nz} ({100 * g.share:.0f} %)</td>"
                    f"<td class='num gf-mono'>{'' if g.z_end_mm is None else f'{g.z_end_mm:.3f} mm'}</td>"
                    f"<td>{esc(f'{g.steps:,} steps in {fdur(g.wall_s)}' if g.steps is not None else '')}</td></tr>")
    # the work in cell-time, as a share of the full plate over the same span
    span = sum(g.t1 - g.t0 for g in plan.segments)
    work = sum((g.t1 - g.t0) * g.share for g in plan.segments)
    head = (f"<div class='gf-note' style='margin:4px 0'>{len(plan.segments)} part"
            f"{'s' if len(plan.segments) != 1 else ''}; cells × simulated time = {100 * work / span:.0f} % of the "
            f"full plate's over the same span (s/step scales with the cells).</div>" if span > 0 else "")
    return (head + "<table class='gf-plain'><tr><th>Part</th><th class='num'>Simulated time</th>"
            "<th class='num'>Slabs computed</th><th class='num'>Window to z</th><th></th></tr>" + "".join(rows)
            + "</table>")


def options_inputs(opts: aw.Options) -> dict[str, Any]:
    """margin / chunk [mm], cooling write interval / after [s]; returns the inputs by key."""
    ins: dict[str, Any] = {}
    with ui.row().classes("items-end").style("gap:8px;flex-wrap:wrap"):
        for k, label, val, tip in (
                ("margin", "Margin [mm]", opts.margin * 1e3, "The window ends at least this far ahead of the beam "
                                                             "centre (a new segment starts when the beam gets this "
                                                             "close to the window's end)"),
                ("chunk", "Chunk [mm]", opts.chunk * 1e3, "Added to the margin: a longer window means fewer "
                                                          "segments (each start costs a minute or so)"),
                ("cool_write", "Cooling writeInterval [s]", opts.cool_write,
                 "writeInterval once the full plate runs past laser off + the delay (0: unchanged)"),
                ("cool_after", "after laser off + [s]", opts.cool_after, "When the coarse writes start")):
            with ui.element("div").style("display:flex;flex-direction:column;gap:1px"):
                ui.label(label).classes("gf-muted").style("font-size:10.5px")
                ins[k] = text_input(f"{val:g}", width="110px")
                ins[k].tooltip(tip)
    return ins


def read_options(ins: dict[str, Any]) -> aw.Options:
    """The options typed (ValueError on a bad number)."""
    v = {k: float(str(w.value).strip()) for k, w in ins.items()}
    if v["margin"] <= 0 or v["chunk"] < 0 or v["cool_write"] < 0 or v["cool_after"] < 0:
        raise ValueError("margin > 0; chunk, cooling writeInterval and delay ≥ 0")
    return aw.Options(v["margin"] * 1e-3, v["chunk"] * 1e-3, v["cool_write"], v["cool_after"])


def default_options(case: Path) -> aw.Options:
    """The options this case last ran with (the UI's record, else the driver's log), else the defaults."""
    o = aw.load_options(case)
    if o is None and aw.is_active(case):
        o = aw.options_from_plan(aw.parse(aw.read_log(case)))
    return o or aw.Options()


def start_panel(case: Path, cfg: Config, holder: dict, *, normal_why: str, aw_why: str) -> None:
    """The Start/Resume dialog's choice: holder['on'] (active window) and holder['opts'] (a function: the
    options, ValueError when invalid) are read after OK."""
    holder["on"] = bool(normal_why) or (aw.is_active(case) and not aw_why)
    with ui.element("div").classes("gf-group").style("margin-top:8px"):
        with ui.element("div").classes("gf-group-title"):
            ui.icon("view_week").style("font-size:14px")
            ui.label("Active window (faster, approximate)")
        with ui.element("div").classes("gf-group-body").style("display:flex;flex-direction:column;gap:4px"):
            sw = ui.switch("Run with an active window (tools/active_window.py) instead of run.sh",
                           value=holder["on"] and not aw_why).props("dense")
            sw.on_value_change(lambda e: (holder.__setitem__("on", bool(e.value)), body.set_visibility(bool(e.value))))
            if aw_why:
                sw.value = False
                sw.disable()
                holder["on"] = False
                ui.label(f"Not available: {aw_why}.").classes("gf-note")
                return
            if normal_why:
                sw.disable()
                ui.label(f"run.sh cannot start this case ({normal_why}): only the active window can.")\
                    .classes("gf-note")
            body = ui.element("div").style("display:flex;flex-direction:column;gap:4px")
            body.set_visibility(sw.value)
            with body:
                holder["opts"] = preview_box(case, cfg)
                ui.label("Cooling mode (above) is not used with an active window: the driver makes the coarse "
                         "writes itself.").classes("gf-muted").style("font-size:10.5px")


def preview_box(case: Path, cfg: Config, *, auto: bool = True):
    """The options and the segment preview (the driver's --dry-run on a temporary copy of system/: nothing is
    written, no GPU). Returns a function giving the options typed (ValueError when invalid)."""
    ui.label(INTRO).classes("gf-note").style("font-size:10.5px")
    ins = options_inputs(default_options(case))
    with ui.row().classes("items-center").style("gap:6px"):
        prev = ui.button("Preview segments", icon="view_timeline").props("dense flat no-caps")\
            .classes("gf-btn flat").tooltip("The driver's --dry-run plan from the latest written time "
                                            "(run on a temporary copy of system/: nothing is written)")
        msg = ui.label("").classes("gf-muted")
    out = ui.html("", sanitize=False)

    async def preview() -> None:
        try:
            opts = read_options(ins)
        except ValueError as e:
            msg.text = f"Options: {e}"
            return
        msg.text = "planning..."
        try:
            plan, _ = await run.io_bound(aw.plan_case, case, aw.driver_path(cfg.gpufv_root), opts)
        except (RuntimeError, OSError) as e:
            msg.text, out.content = f"{e}", ""
            return
        msg.text = (f"{plan.nz} slabs of {plan.dz_um:g} µm, laser off {plan.t_off:.6g} s, endTime "
                    f"{plan.end_time:.6g} s" if plan.nz and plan.dz_um and plan.t_off is not None
                    and plan.end_time is not None else "")
        out.content = plan_table(plan)
    prev.on_click(preview)
    if auto:
        ui.timer(0.05, preview, once=True)
    return lambda: read_options(ins)


def run_group(case: Path, cfg: Config, running: bool, on_stop_after=None) -> None:
    """Run page: the active-window run of this case (its parts so far, the options, the stop in progress).
    on_stop_after: the action of "Stop after this segment" (a driver from da1d1b7 running a segment)."""
    plan = aw.parse(aw.read_log(case))
    stop = aw.load_stop(case)
    pid = aw.driver_pid(case)
    asked = aw.stop_request(case) if pid is not None else None
    if plan.end_reached:
        state = "end time reached"
    elif running:
        state = "running" + ({"now": ": stopping (the running part writes, then the driver exits)",
                              "segment": ": stops after the running segment"}.get(asked or "", ""))
    elif plan.last_kind == "stopped" and plan.stopped_at is not None:
        state = f"stopped on request at t = {plan.stopped_at:.6g} s: Resume continues from the latest written time"
    elif plan.last_kind == "failed":
        state = f"failed: solver failed: {plan.why} (see the part's log.gpuFVRun); Resume runs it again"
    elif plan.last_kind == "early" and plan.early_at is not None:
        state = (f"ended early at t = {plan.early_at:.6g} s, no stop requested ({plan.why}); Resume continues from "
                 "the latest written time")
    elif (rc := aw.out_exit(case))[0] and rc[0] < 128:
        state = f"failed: the driver exited with {rc[0]}" + (f": {rc[1]}" if rc[1] else "") + \
            f" (see {case / aw.OUT})"
    else:
        state = "stopped: Resume continues from the latest written time"
    rows = [("Driver log", str(case / aw.WORK_DIR / aw.LOG)),
            ("Plate", f"{plan.nz} slabs of {plan.dz_um:g} µm to z {plan.z_max_mm:g} mm" if plan.nz and plan.dz_um
             else DASH),
            ("Margin / chunk", f"{plan.margin_mm:g} / {plan.chunk_mm:g} mm" if plan.margin_mm is not None
             and plan.chunk_mm is not None else DASH),
            ("Laser off / endTime", f"{plan.t_off:.6g} / {plan.end_time:.6g} s" if plan.t_off is not None
             and plan.end_time is not None else DASH),
            ("Driver", f"PID {pid}, runs in {aw.current_dir(case) or DASH}" if pid is not None else
             ("an older version (no activeWindow/driver.pid): it runs the current gpuFV build; Stop takes the "
              "step-by-step path"
              if running else DASH)),
            ("State", state)]
    if stop and not stop.get("done"):
        rows.append(("Stop in progress", str(stop.get("note") or "requested")))
    kv(rows)
    cur = plan.current()
    if (on_stop_after is not None and running and pid is not None and asked is None and cur is not None
            and not cur.full):
        cdir = aw.current_dir(case)
        where = f" ({cdir.name})" if cdir is not None and cdir != case else ""
        ui.button(f"Stop after the running segment{where}, at t = {cur.t1:.6g} s", icon="stop_circle",
                  on_click=on_stop_after)\
            .props("dense flat no-caps").classes("gf-btn flat")\
            .tooltip("The running segment reaches its planned end; the driver grows its writes back and exits "
                     "instead of starting the next segment (active_window.py --stop --after-segment)")
    ui.html(plan_table(plan), sanitize=False)
