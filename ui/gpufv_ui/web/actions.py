"""User actions shared by menus, toolbar and views. Each one confirms first
when it stops runs or writes files, shows the equivalent terminal command,
and respects dry-run mode."""

from __future__ import annotations

import shlex
import shutil
import subprocess
import time
from pathlib import Path

from nicegui import run, ui

from ..adapter import active_window as aw
from ..adapter import launcher as la
from ..adapter import timeclean as tc
from ..adapter.cases import unsupported_files
from ..adapter.fields import time_dirs
from ..adapter.foamdict import DELETE_FILE, NEW_FILE, DictEditError
from ..adapter.processes import driver_for
from . import active_window_ui, cooling_ui
from .common import (banner, button, code_block, confirm, dialog_frame, diff_html, esc, fbytes, text_input,
                     win_path)
from .context import Ctx


def _report(ctx: Ctx, res: la.ActionResult) -> None:
    ctx.state.record(res)
    kind = "positive" if res.ok and res.executed else ("info" if res.ok else "negative")
    ui.notify(res.message, type=kind, multi_line=True, close_button=not res.ok)


def _dry_tag(ctx: Ctx) -> str:
    return "\n\nDRY-RUN mode is on: the command is only printed (Messages tab)." if ctx.cfg.dry_run else ""


async def start(ctx: Ctx, resume: bool = False) -> None:
    if ctx.case is None:
        return
    _, human = la.launch_commands(ctx.case, ctx.cfg)
    why = la.check_can_start(ctx.case, ctx.cfg, ctx.state.procs)
    held = sorted(ctx.state.cooling.held - {str(ctx.case)})
    if held:
        busy = f"cooling mode is restarting {Path(held[0]).name} (stopped, about to resume): wait a minute"
        why = why or busy
    # an active-window run needs no run.sh: it can start when only run.sh is missing
    aw_why = la.aw_check(ctx.case, ctx.cfg, ctx.state.procs) or (busy if held else "")
    if why and aw_why:
        ui.notify(f"Cannot {'resume' if resume else 'start'}: {why}", type="warning", multi_line=True)
        return
    verb = "Resume" if resume else "Start"
    warn = "".join(f"\n\nWarning: {w}" for w in unsupported_files(ctx.case, ctx.cfg))
    cool: dict = {}
    awin: dict = {}
    case = ctx.case

    def extra() -> None:
        if not why:
            cooling_ui.start_panel(case, ctx.cfg, cool)
        active_window_ui.start_panel(case, ctx.cfg, awin, normal_why=why, aw_why=aw_why)
    if not await confirm(f"{verb} run", f"{verb} {ctx.case.name} on the GPU, detached (it keeps running when the UI "
                         f"closes). It continues from the latest written time.{warn}{_dry_tag(ctx)}",
                         ok_label=verb, details=human, extra=extra):
        return
    if awin.get("on"):
        try:
            opts = awin["opts"]()
        except (KeyError, ValueError) as e:
            ui.notify(f"Active window: {e}", type="warning")
            return
        res = await run.io_bound(la.aw_start, case, ctx.cfg, opts, dry_run=ctx.cfg.dry_run, resume=resume)
        _report(ctx, res)
        return
    if not ctx.cfg.dry_run:
        try:
            line = cooling_ui.apply_start_choice(case, cool)
        except OSError as e:
            line = ""
            ui.notify(f"Cooling mode not saved: {e}", type="warning")
        if line:
            ctx.log("info", line)
    res = await run.io_bound(la.start, ctx.case, ctx.cfg, dry_run=ctx.cfg.dry_run, resume=resume)
    _report(ctx, res)


async def stop(ctx: Ctx) -> None:
    proc = ctx.proc
    if ctx.case is None or proc is None:
        ui.notify("No solver process for this case", type="warning")
        return
    if proc.is_driver or proc.window or (aw.is_active(ctx.case) and driver_for(ctx.case) is not None):
        await stop_window(ctx)
        return
    method = ctx.cfg.get("launch.stop_method", "signal")
    human = [f"kill -INT {proc.pid}"] if method == "signal" else [
        "echo '{\"command\":\"stop\",\"args\":{\"write\":true}}' >> " + shlex.quote(
            str(ctx.case / str(ctx.cfg.get("files.command_file"))))]
    if not await confirm("Stop run", f"Stop {ctx.case.name} (PID {proc.pid})? gpuFVRun finishes the current step, "
                         f"writes the fields and exits. Resume later with Run › Resume.{_dry_tag(ctx)}",
                         ok_label="Stop run", danger=True, details=human):
        return
    res = await run.io_bound(la.stop, ctx.case, ctx.cfg, proc, dry_run=ctx.cfg.dry_run)
    _report(ctx, res)


async def stop_window(ctx: Ctx, after_segment: bool = False) -> None:
    """Stop an active-window run: the running part writes (or, after_segment, reaches its planned end), its writes
    are grown back to the case, then the driver exits. A driver from da1d1b7 does this itself (--stop); for an
    older one the background loop takes these steps (see adapter/active_window.stop_step)."""
    case = ctx.case
    if case is None:
        return
    human = await run.io_bound(la.aw_stop_commands, case, ctx.cfg, after_segment=after_segment)
    if after_segment:
        text = (f"Stop {case.name} after the running segment? The segment runs on to its planned end; the driver "
                f"grows its writes back to the case and exits instead of starting the next segment.")
    else:
        text = (f"Stop {case.name}? The running segment (or the full plate) finishes its step, writes and exits; "
                f"the driver grows the writes back to the case and exits before it starts the next segment. This "
                f"takes a minute or two (Messages tab).")
    if not await confirm("Stop active-window run",
                         f"{text} Resume later with Run › Resume: the driver continues from the latest written "
                         f"time.{_dry_tag(ctx)}", ok_label="Stop run", danger=True, details=human):
        return
    res = await run.io_bound(la.aw_stop, case, ctx.cfg, dry_run=ctx.cfg.dry_run, after_segment=after_segment)
    _report(ctx, res)


async def command(ctx: Ctx, cmd: str, label: str, args: dict | None = None) -> None:
    if ctx.case is None:
        return
    if ctx.proc is None:
        ui.notify("The case has no running solver", type="warning")
        return
    path = ctx.case / str(ctx.cfg.get("files.command_file"))
    if not await confirm(label, f"Send '{cmd}' through gpuFV's command file; gpuFV applies it at the next step "
                         f"boundary.{_dry_tag(ctx)}",
                         ok_label=label, details=[f"echo '{{\"command\":\"{cmd}\"}}' >> {shlex.quote(str(path))}"]):
        return
    res = await run.io_bound(la.send_command, ctx.case, ctx.cfg, cmd, args, dry_run=ctx.cfg.dry_run)
    _report(ctx, res)


async def queue_add(ctx: Ctx) -> None:
    if ctx.case is None:
        return
    why = ctx.readonly_reason()
    if why and "running" not in why:
        ui.notify(f"Cannot queue: the case is {why}", type="warning")
        return
    if not (ctx.case / str(ctx.cfg.get("files.run_script", "run.sh"))).exists():
        ui.notify("The case has no run.sh: create it with File › New run from this case", type="warning")
        return
    ctx.state.queue.add(ctx.case)
    ctx.log("info", f"queued {ctx.case}")
    ui.notify(f"Queued {ctx.case.name}" + ("" if ctx.state.queue.auto_start else " (auto-start is off: Solution › Queue)"))


async def toggle_dry_run(ctx: Ctx) -> None:
    if ctx.cfg.dry_run:
        if not await confirm("Switch to live mode", "Live mode: Start, Stop, Resume, queue and command-file actions "
                             "will really be executed (each still asks for confirmation). This lasts until the UI "
                             "restarts; set launch.dry_run = false in config.toml to make it permanent.",
                             ok_label="Go live", danger=True):
            return
        ctx.cfg.dry_run = False
    else:
        ctx.cfg.dry_run = True
    ctx.log("warning", f"launch mode: {'DRY RUN' if ctx.cfg.dry_run else 'LIVE'}")
    if ctx.shell:
        ctx.shell.refresh_header()


def _windows_exe(name: str) -> str | None:
    return shutil.which(name) or (f"/mnt/c/WINDOWS/{name}" if Path(f"/mnt/c/WINDOWS/{name}").exists() else None)


def foam_file(ctx: Ctx) -> tuple[Path | None, str]:
    """An existing *.foam in the case, or the one the UI may create."""
    if ctx.case is None:
        return None, "no case"
    existing = sorted(ctx.case.glob("*.foam"))
    if existing:
        return existing[0], ""
    target = ctx.case / f"{ctx.case.name}{ctx.cfg.get('files.foam_file_suffix', '.foam')}"
    why = ctx.readonly_reason()
    return (None, f"no .foam file and the case is {why}") if why else (target, "")


async def open_paraview(ctx: Ctx) -> None:
    f, why = foam_file(ctx)
    if f is None:
        ui.notify(f"Cannot open in ParaView: {why}", type="warning", multi_line=True)
        return
    if not f.exists():
        f.touch()
        ctx.log("info", f"created {f}")
    wp = win_path(f, ctx.distro)
    pv = str(ctx.cfg.get("windows.paraview") or "")
    ps = _windows_exe("WindowsPowerShell/v1.0/powershell.exe") or shutil.which("powershell.exe")
    if pv and ps:
        cmd = [ps, "-NoProfile", "-NonInteractive", "-Command",
               f"Start-Process -FilePath '{pv}' -ArgumentList '\"{wp}\"'"]
        human = f"& '{pv}' '{wp}'"
    else:
        exe = _windows_exe("explorer.exe")
        if exe is None:
            ui.notify("Windows interop is not available: copy the path instead", type="warning")
            return
        cmd = [exe, wp]
        human = f"explorer.exe '{wp}'"
    try:
        subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
        ctx.log("command", f"PS> {human}")
        ui.notify("Opening in ParaView...")
    except OSError as e:
        ui.notify(f"Could not start ParaView: {e}", type="negative")


async def open_explorer(ctx: Ctx) -> None:
    if ctx.case is None:
        return
    exe = _windows_exe("explorer.exe")
    if exe is None:
        ui.notify("Windows interop is not available", type="warning")
        return
    wp = win_path(ctx.case, ctx.distro)
    subprocess.Popen([exe, wp], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
    ctx.log("command", f"PS> explorer.exe '{wp}'")


def _names(names: list[str], n: int = 4) -> str:
    return ", ".join(names) if len(names) <= 2 * n else f"{', '.join(names[:n])} … {', '.join(names[-n:])}"


async def clear_times(ctx: Ctx) -> None:
    """Run › Clear time steps: deletes written time directories after a warning."""
    case = ctx.case
    if case is None:
        return
    why = ctx.readonly_reason()
    if why:
        ui.notify(f"Cannot clear time steps: the case is {why}", type="warning", multi_line=True)
        return
    names = [n for _, n in time_dirs(case)]
    if len(names) < 2:
        ui.notify("Only the initial time is written: nothing to clear")
        return
    cfg = ctx.cfg
    cur: dict = {"plan": None, "seq": 0}
    with dialog_frame("Clear time steps", "delete_sweep", "700px") as (dlg, body, foot):
        with body:
            ui.label(f"{case.name} has {len(names)} written times, {names[0]} .. {names[-1]} s. The initial time "
                     f"{names[0]} is always kept.").classes("gf-note")
            mode = ui.radio(tc.MODES, value="after").props("dense")
            with ui.row().classes("items-center no-wrap q-ml-lg").style("gap:8px") as row_after:
                ui.label("Keep the times up to")
                after = ui.select({n: n for n in names[:-1]}, value=names[-2])\
                    .props("dense outlined options-dense").classes("gf-input").style("width:140px")
                ui.label("s (the later ones go)").classes("gf-muted")
            with ui.row().classes("items-center no-wrap q-ml-lg").style("gap:8px") as row_thin:
                ui.label("Keep every")
                every = ui.number(value=2, min=2, max=1000, step=1, format="%d")\
                    .props("dense outlined").classes("gf-input").style("width:90px")
                ui.label("-th time").classes("gf-muted")
            history = ui.checkbox("Also clear the run history: solver log, gpuFV run records and status (Run "
                                  "progress and Residuals start empty; boundary conditions become editable again)")\
                .props("dense")
            summary = ui.html("", sanitize=False).classes("gf-note")
            banner("Deleted files cannot be recovered. To keep them, copy the case first (File › New run from this "
                   "case, which copies one chosen time).", "warning", "crit")
            ui.label("Equivalent terminal command:").classes("gf-muted")
            cmd_box = ui.element("div")
        with foot:
            button("Cancel", lambda: dlg.submit(None))
            go = button("Delete", lambda: dlg.submit("ok"), danger=True, icon="delete_sweep")

    async def refresh() -> None:
        row_after.set_visibility(mode.value == "after")
        row_thin.set_visibility(mode.value == "thin")
        history.set_visibility(mode.value == "results")
        cur["seq"] += 1
        seq = cur["seq"]
        try:
            pl = await run.io_bound(tc.plan, case, cfg, mode.value, after=after.value, every=int(every.value or 2),
                                    history=bool(history.value))
        except (tc.ClearError, ValueError, OSError) as e:
            summary.content = f'<span class="st-crit">{esc(str(e))}</span>'
            go.disable()
            return
        if seq != cur["seq"]:          # a newer choice is being computed
            return
        cur["plan"] = pl
        parts = []
        if pl.remove:
            parts.append(f"<b>Deletes {len(pl.remove)} of {len(names)} time directories</b> "
                         f"({esc(_names(pl.remove))})" + (f" with {pl.proc_dirs} processor copies" if pl.proc_dirs
                                                         else "") + f", <b>{fbytes(pl.nbytes)}</b>.")
            parts.append(f"Keeps {len(pl.keep)}: {esc(_names(pl.keep))}; a resume continues from "
                         f"<b>{esc(pl.keep_latest or '')} s</b>.")
        else:
            parts.append("Nothing to delete with this choice.")
        if pl.history:
            parts.append("Run history deleted too: " + esc(", ".join(str(p.relative_to(case)) for p in pl.history[:5]))
                         + (f" and {len(pl.history) - 5} more" if len(pl.history) > 5 else "") + ".")
        if pl.stale:
            acts = "; ".join(f"t = {a.sim_time:.6g} s ({' + '.join(a.kinds)}, {a.step})" for a in pl.stale)
            parts.append(f"Cooling mode acted after the kept latest time ({esc(acts)}): it forgets "
                         f"{'that' if len(pl.stale) == 1 else 'those'} and decides again when the run gets there.")
        for r in pl.reverts:
            if r.ok:
                parts.append(f"controlDict <b>{esc(r.path)}</b> goes back from {esc(r.now or '')} to "
                             f"{esc(r.to) if r.to is not None else '(entry removed)'} (set by cooling mode at "
                             f"{esc(r.why)}).")
            else:
                parts.append(f'<span class="st-warn">controlDict {esc(r.path)} is {esc(r.now or "missing")}, not '
                             f'the value cooling mode set: left as is.</span>')
        if pl.refuse:
            parts.append(f'<span class="st-crit">{esc(pl.refuse)}</span>')
        summary.content = "<br>".join(parts)
        go.set_text(f"Delete {len(pl.remove)} time director{'y' if len(pl.remove) == 1 else 'ies'}" if pl.remove
                    else "Delete")
        go.enable() if pl.remove and not pl.refuse else go.disable()
        cmd_box.clear()
        with cmd_box:
            rm = [shlex.quote(n) for n in pl.remove] + [f"processor*/{shlex.quote(n)}" for n in pl.remove
                                                         if pl.proc_dirs]
            rm += [shlex.quote(str(p.relative_to(case))) for p in pl.history]
            code_block([f"cd {shlex.quote(str(case))}", "rm -rf -- " + " ".join(rm)] if rm else ["# nothing"])

    for w in (mode, after, every, history):
        w.on_value_change(lambda _: refresh())
    await refresh()
    if await dlg != "ok" or cur["plan"] is None:
        return
    pl = cur["plan"]
    if ctx.proc is not None:
        ui.notify("The run was started meanwhile: nothing deleted", type="warning")
        return
    if cfg.dry_run:
        ctx.log("command", f"cd {case} && rm -rf -- {' '.join(pl.remove)}")
        ui.notify(f"DRY-RUN: would delete {len(pl.remove)} time directories (command in the Messages tab)",
                  type="info")
        return
    try:
        log = await run.io_bound(tc.execute, pl, cfg)
    except (tc.ClearError, OSError) as e:
        ui.notify(f"Clearing failed: {e}", type="negative", multi_line=True)
        await run.io_bound(ctx.state.refresh_cases)
        return
    for line in log:
        ctx.log("info", f"{case.name}: {line}")
    ui.notify(f"Deleted {len(pl.remove)} time directories ({fbytes(pl.nbytes)}); latest is now {pl.keep_latest} s",
              type="positive")
    await run.io_bound(ctx.state.refresh_cases)
    if ctx.shell:
        ctx.shell.refresh_props()
        ctx.shell.show(ctx.view)


def _report_url(case: Path, name: str) -> str:
    import urllib.parse
    return "/api/report?" + urllib.parse.urlencode({"case": str(case), "name": name})


async def run_report(ctx: Ctx) -> None:
    """File › Run report: one HTML page (printable to PDF) with the case's settings, timing, melt pool,
    experiment match and cross-sections."""
    from ..adapter import expmatch as em
    from . import report
    from .views_results import cached_only
    case = ctx.case
    if case is None:
        return
    later = [n for t, n in time_dirs(case) if t > 0]
    missing = len(later) - len(cached_only(case, later, ctx.cfg))
    s = em.load_settings(case)
    has_exp = s is not None and len(s.points) >= 3
    rdir = report.report_dir(case, ctx.cfg)
    try:
        old = sorted((p.name for p in rdir.iterdir() if report.NAME_RX.match(p.name)), reverse=True)[:6]
    except OSError:
        old = []
    with dialog_frame("Run report", "summarize", "560px") as (dlg, body, foot):
        with body:
            ui.label(f"One page for {case.name}: settings, mesh, run and timing, cooling mode, melt pool over time, "
                     "experiment match and cross-sections of the latest time. It opens in a new tab; its Print "
                     "button saves it as PDF.").classes("gf-note")
            all_cb = ui.checkbox(f"Melt pool at every written time ({missing} of {len(later)} not computed yet"
                                 + (", about 0.2 s each)" if missing else ")"), value=missing <= 60).props("dense")
            exp_cb = ui.checkbox("Experiment match" + ("" if has_exp else " (no contour: Results › Experiment match)"),
                                 value=has_exp).props("dense")
            if not has_exp:
                exp_cb.disable()
            img_cb = ui.checkbox("Temperature and fusion-zone cross-sections of the latest time", value=True)\
                .props("dense")
            ui.label(f"Saved in {rdir}").classes("gf-muted gf-mono")
            if old:
                ui.label("Earlier reports:").classes("gf-muted")
                for n in old:
                    ui.link(n, _report_url(case, n), new_tab=True).classes("gf-mono").style("font-size:12px")
        with foot:
            button("Cancel", lambda: dlg.submit(None))
            button("Create report", lambda: dlg.submit("ok"), primary=True, icon="summarize")
    if await dlg != "ok":
        return
    note = ui.notification("Creating the report...", spinner=True, timeout=None)
    try:
        path = await run.io_bound(report.build, ctx, case, all_times=bool(all_cb.value),
                                  with_exp=bool(exp_cb.value), with_images=bool(img_cb.value))
    except Exception as e:          # a report must never take the page down
        note.dismiss()
        ui.notify(f"Report failed: {type(e).__name__}: {e}", type="negative", multi_line=True)
        return
    note.dismiss()
    ctx.log("info", f"report: {path}")
    ui.navigate.to(_report_url(case, path.name), new_tab=True)
    ui.notify(f"Report saved: {path}", type="positive", multi_line=True)


def copy_path(ctx: Ctx, windows: bool = True) -> None:
    if ctx.case is None:
        return
    text = win_path(ctx.case, ctx.distro) if windows else str(ctx.case)
    ui.clipboard.write(text)
    ui.notify(f"Copied {text}")


# -- settings: save pending edits ----------------------------------------------------

def pending_edits(ctx: Ctx) -> list[la.Edit]:
    """The pending changes as edits (value None removes the entry)."""
    return [la.Edit(f, p, v) for (f, p), v in ctx.pending.items()]


def pending_text(file: str, path: str, value: str | None, *, short: bool = False) -> str:
    """One pending change for display: 'system/controlDict: endTime = 0.1',
    or short 'endTime = 0.1'; boundary entries as 'U atmosphere/value = ...';
    removals as '... (removed)'; new files as 'physicalProperties.metalB (new file)'."""
    if path in (NEW_FILE, DELETE_FILE):
        what = "new file" if path == NEW_FILE else "delete file"
        return f"{file.rsplit('/', 1)[-1] if short else file} ({what})"
    if short:
        base = file.rsplit("/", 1)[-1]
        if path.startswith("boundaryField/"):
            name = f"{base} {path[len('boundaryField/'):]}"
        elif file.startswith("constant/") and "." in base:      # physicalProperties.phase2: "phase2 cp"
            name = f"{base.rsplit('.', 1)[-1]} {path.split('/')[-1]}"
        else:
            name = path.split("/")[-1]
    else:
        name = f"{file}: {path}"
    return f"{name} (removed)" if value is None else f"{name} = {value}"


async def review_and_save(ctx: Ctx) -> None:
    if ctx.case is None or not ctx.pending:
        return
    why = ctx.readonly_reason()
    if why:
        ui.notify(f"This case is {why}: use 'Save as new run' to apply the changes to a copy", type="warning",
                  multi_line=True)
        return
    try:
        docs = la.apply_edits(ctx.case, pending_edits(ctx), save=False)
    except (DictEditError, OSError) as e:
        ui.notify(f"Cannot apply: {e}", type="negative", multi_line=True)
        return
    diffs = "".join(d.diff(f) for f, d in docs.items() if d.changed)
    if not diffs:
        ui.notify("No change: the files already have these values")
        ctx.pending.clear()
        return
    if not await confirm("Save settings", f"Write these line-level changes into {ctx.case.name}? Every other byte of "
                         f"the files is kept; a backup goes to .gpufv-ui/backups/.", ok_label="Save",
                         html_body=diff_html(diffs)):
        return
    stamp = time.strftime("%Y%m%d-%H%M%S")
    bdir = ctx.case / ".gpufv-ui" / "backups"
    try:
        bdir.mkdir(parents=True, exist_ok=True)
        for f, d in docs.items():
            if d.changed:
                if (ctx.case / f).exists():          # a new file has nothing to back up
                    shutil.copy2(ctx.case / f, bdir / f"{f.replace('/', '_')}.{stamp}")
                d.save()
    except OSError as e:
        ui.notify(f"Save failed: {e}", type="negative")
        return
    ctx.log("info", f"saved {len(ctx.pending)} setting(s) in {ctx.case}")
    for line in diffs.splitlines():
        ctx.log("command", line)
    ctx.pending.clear()
    ui.notify("Settings saved", type="positive")
    if ctx.shell:
        ctx.shell.show(ctx.view)


# -- new run ---------------------------------------------------------------------------

async def new_run_dialog(ctx: Ctx) -> None:
    src = ctx.case
    if src is None:
        ui.notify("Select a source case first", type="warning")
        return
    times = [n for _, n in time_dirs(src)]
    if not times:
        ui.notify("The source case has no time directory", type="warning")
        return
    dest_root = ctx.cfg.path_of("roots.new_runs_dir")
    base = src.name.removeprefix("replay_")
    default_name = f"{base}_{time.strftime('%Y%m%d-%H%M')}"
    edits = pending_edits(ctx)
    env_defaults = {e.name: e.default for e in ctx.cfg.env_options}
    with dialog_frame("New run from case", "add_circle", "760px") as (dlg, body, foot):
        with body:
            ui.label(f"Source: {src}").classes("gf-note gf-mono")
            with ui.element("div").classes("gf-form"):
                ui.label("Name").classes("lbl")
                name = text_input(default_name)
                ui.label("").classes("unit")
                ui.label(f"in {dest_root}").classes("orig")
                ui.label("Start from time").classes("lbl")
                start_sel = ui.select({"latest": f"latest ({times[-1]})", **{t: t for t in times}}, value="latest")\
                    .props("dense outlined options-dense").classes("gf-input")
                ui.label("s").classes("unit")
                ui.label("copies system/, constant/ and this time directory").classes("orig")
            ui.label("Settings changes applied to the copy" if edits else
                     "No pending settings changes (edit them in Setup first, or later in the new case).")\
                .classes("gf-note")
            if edits:
                code_block([pending_text(e.file, e.path, e.value) for e in edits], copy=False)
            ui.label("gpuFV environment overrides written into run.sh (unchecked: gpuFV defaults)").classes("gf-note")
            env_inputs: dict[str, tuple[ui.checkbox, ui.input]] = {}
            with ui.element("div").classes("gf-form"):
                for opt in ctx.cfg.env_options:
                    cb = ui.checkbox(opt.name, value=opt.name in ctx.env_overrides).classes("lbl gf-mono")
                    inp = text_input(ctx.env_overrides.get(opt.name, env_defaults.get(opt.name, "")))
                    ui.label("").classes("unit")
                    ui.label(opt.help).classes("orig").style("white-space:normal")
                    env_inputs[opt.name] = (cb, inp)
            after = ui.radio({"create": "Only create the case", "queue": "Create and add to the queue",
                              "start": "Create and start now (if the GPU is free)"}, value="create")\
                .props("dense")
            ui.label("Terminal equivalent (after creation):").classes("gf-muted")
            cmds = ui.element("div")

            def refresh_cmds() -> None:
                cmds.clear()
                with cmds:
                    dest = dest_root / (name.value or default_name)
                    code_block([f"# the UI copies the case and edits dictionaries line by line, then:",
                                f"bash {shlex.quote(str(dest / 'run.sh'))}"])
            name.on_value_change(lambda _: refresh_cmds())
            refresh_cmds()
        with foot:
            button("Cancel", lambda: dlg.submit(None))
            button("Create", lambda: dlg.submit("ok"), primary=True)
    if await dlg != "ok":
        return
    try:
        nm = la.validate_new_name(name.value or "")
    except la.LaunchError as e:
        ui.notify(str(e), type="negative")
        return
    env = {k: inp.value for k, (cb, inp) in env_inputs.items() if cb.value and inp.value}
    ctx.env_overrides = dict(env)
    dest = dest_root / nm
    try:
        log = await run.io_bound(la.create_run, src, dest, ctx.cfg, start_time=start_sel.value, edits=edits, env=env)
    except (la.LaunchError, OSError) as e:
        ui.notify(f"Could not create the run: {e}", type="negative", multi_line=True)
        return
    for line in log:
        ctx.log("info", line)
    ctx.pending.clear()
    ui.notify(f"Created {dest}", type="positive")
    await run.io_bound(ctx.state.refresh_cases)
    ctx.set_case(dest)
    if after.value == "queue":
        ctx.state.queue.add(dest)
        ui.notify(f"Queued {nm}")
    elif after.value == "start":
        await start(ctx)
