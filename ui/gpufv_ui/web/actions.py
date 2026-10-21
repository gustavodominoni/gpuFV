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

from ..adapter import launcher as la
from ..adapter.cases import unsupported_files
from ..adapter.fields import time_dirs
from ..adapter.foamdict import DELETE_FILE, NEW_FILE, DictEditError
from . import cooling_ui
from .common import button, code_block, confirm, dialog_frame, diff_html, text_input, win_path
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
    if not why and held:
        why = f"cooling mode is restarting {Path(held[0]).name} (stopped, about to resume): wait a minute"
    if why:
        ui.notify(f"Cannot {'resume' if resume else 'start'}: {why}", type="warning", multi_line=True)
        return
    verb = "Resume" if resume else "Start"
    warn = "".join(f"\n\nWarning: {w}" for w in unsupported_files(ctx.case, ctx.cfg))
    cool: dict = {}
    case = ctx.case
    if not await confirm(f"{verb} run", f"{verb} {ctx.case.name} on the GPU, detached (it keeps running when the UI "
                         f"closes). It continues from the latest written time.{warn}{_dry_tag(ctx)}",
                         ok_label=verb, details=human, extra=lambda: cooling_ui.start_panel(case, ctx.cfg, cool)):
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
    method = ctx.cfg.get("launch.stop_method", "signal")
    human = [f"kill -INT {proc.pid}"] if method == "signal" else [
        "echo '{\"command\":\"stop\",\"args\":{\"write\":true}}' >> " + shlex.quote(
            str(ctx.case / str(ctx.cfg.get("files.command_file"))))]
    if not await confirm("Stop run", f"Stop {ctx.case.name} (PID {proc.pid})? gpuFVRun finishes the current step, "
                         f"writes the fields and exits. Resume later with Run > Resume.{_dry_tag(ctx)}",
                         ok_label="Stop run", danger=True, details=human):
        return
    res = await run.io_bound(la.stop, ctx.case, ctx.cfg, proc, dry_run=ctx.cfg.dry_run)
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
        ui.notify("The case has no run.sh: create it with File > New run from this case", type="warning")
        return
    ctx.state.queue.add(ctx.case)
    ctx.log("info", f"queued {ctx.case}")
    ui.notify(f"Queued {ctx.case.name}" + ("" if ctx.state.queue.auto_start else " (auto-start is off: Solution > Queue)"))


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
