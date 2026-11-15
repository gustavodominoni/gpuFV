"""Creating, starting, stopping and resuming runs.

Every case the UI creates gets a run.sh that does exactly what the UI does,
so the terminal workflow stays first-class:

    bash <case>/run.sh                  # start or resume (startFrom latestTime)
    bash <case>/run.sh --snapshot-only  # only copy the gpuFV binaries into the case

run.sh snapshots the binaries into <case>/gpufv-binaries on first use (as
build/full_r05t9.sh does), so later builds cannot affect the run.

Every action returns an ActionResult with the equivalent terminal commands;
in dry-run mode nothing is executed.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Config
from . import active_window as aw
from . import heat_model
from .cases import is_case, readonly_reason
from .fields import is_time_name, time_dirs
from .foamdict import DELETE_FILE, NEW_FILE, DeletedFile, DictEditError, FoamDict
from .processes import SolverProcess, driver_for, processes_by_case


class LaunchError(RuntimeError):
    pass


@dataclass
class ActionResult:
    action: str
    commands: list[str]                 # equivalent commands (WSL bash unless prefixed "PS>")
    executed: bool
    message: str
    ok: bool = True
    details: list[str] = field(default_factory=list)


# -- run.sh -----------------------------------------------------------------------

RUN_SH = """#!/bin/bash
# gpuFV run script, written by the gpuFV UI on {date}.
#
#   bash {run_sh_q}                  # start, or resume from the latest written time
#   bash {run_sh_q} --snapshot-only  # only snapshot the gpuFV binaries
#
# The run uses its own copy of the gpuFV binaries ({snapshot}/), made on first
# use, so later builds can't touch it. Ctrl+C (SIGINT) stops gpuFVRun at the
# next step and writes the fields.
set -u
source {env_script}
case_dir="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
snap="$case_dir/{snapshot}"
if [ ! -x "$snap/bin/{exe}" ]; then
    mkdir -p "$snap/bin" "$snap/lib"
    cp -a "${appbin}/{exe}" "$snap/bin/"
    cp -a "${libbin}/." "$snap/lib/"
    git -C "$GPUFV_ROOT" log -1 --format='%h %s' > "$snap/commit.txt"
fi
[ "${{1:-}}" = "--snapshot-only" ] && exit 0

# The snapshot's libraries before the binaries' RUNPATH
export LD_LIBRARY_PATH="$snap/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
{env_lines}
cd "$case_dir"
{{
    echo "start $(date '+%F %T'), latest time $(ls -d [0-9]* 2>/dev/null | sort -g | tail -1), binaries $(cat "$snap/commit.txt")"
{env_echo}}} >> {launcher_log}
# GPU state at the start, in the background: under WSL nvidia-smi can hang in the driver, and the run must not wait
( nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,pstate --format=csv,noheader \
    >> {launcher_log} 2>/dev/null & )
"$snap/bin/{exe}" {run_args} >> {log} 2>&1
rc=$?
echo "exit $rc $(date '+%F %T'), latest time $(ls -d [0-9]* 2>/dev/null | sort -g | tail -1)" >> {launcher_log}
exit $rc
"""


def render_run_sh(case: Path, cfg: Config, env: dict[str, str] | None = None) -> str:
    env = {k: v for k, v in (env or {}).items() if k and v != ""}
    for k in env:
        if not k.replace("_", "").isalnum():
            raise LaunchError(f"bad environment variable name {k!r}")
    env_lines = "\n".join(f"export {k}={shlex.quote(v)}" for k, v in sorted(env.items()))
    env_echo = "".join(f'    echo "env {k}=${k}"\n' for k in sorted(env))
    run_sh = case / str(cfg.get("files.run_script", "run.sh"))
    return RUN_SH.format(
        date=time.strftime("%Y-%m-%d %H:%M:%S"),
        run_sh_q=shlex.quote(str(run_sh)),
        env_script=shlex.quote(str(cfg.path_of("gpufv.env_script"))),
        snapshot=str(cfg.get("gpufv.snapshot_dir", "gpufv-binaries")),
        exe=str(cfg.get("gpufv.executable", "gpuFVRun")),
        appbin=str(cfg.get("gpufv.appbin_var", "GPUFV_APPBIN")),
        libbin=str(cfg.get("gpufv.libbin_var", "GPUFV_LIBBIN")),
        env_lines=env_lines or "# (no gpuFV environment overrides)",
        env_echo=env_echo,
        launcher_log=str(cfg.get("files.launcher_log", "log.run")),
        log=str(cfg.get("files.log", "log.gpuFVRun")),
        run_args=str(cfg.get("gpufv.run_args", "-case . -solver {solver}")).format(
            solver=cfg.get("gpufv.solver", "beamWeldFoam")),
    )


def env_from_run_sh(case: Path, cfg: Config) -> dict[str, str]:
    """The export lines of a case's run.sh (for comparisons)."""
    out: dict[str, str] = {}
    try:
        text = (case / str(cfg.get("files.run_script", "run.sh"))).read_text(errors="replace")
    except OSError:
        return out
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("export ") and "=" in s and not s.startswith("export LD_LIBRARY_PATH"):
            k, v = s[len("export "):].split("=", 1)
            try:
                parts = shlex.split(v)
                out[k.strip()] = parts[0] if parts else ""
            except ValueError:
                out[k.strip()] = v
    return out


# -- creating a run -----------------------------------------------------------

@dataclass
class Edit:
    file: str            # relative to the case, e.g. system/fvSolution
    path: str            # dictionary path, e.g. MELTING/HS_Q
    value: str | None    # None removes the entry (boundary-condition type changes)


def is_field_file(rel: str) -> bool:
    """initial/<field> or <time>/<field>: edited in boundaryField only."""
    first = rel.split("/", 1)[0]
    return first == "initial" or is_time_name(first)


def open_dict(case: Path, rel: str) -> FoamDict:
    p = case / rel
    return FoamDict.for_field(p) if is_field_file(rel) else FoamDict.from_file(p)


def _inside(case: Path, p: Path) -> bool:
    try:
        p.parent.resolve().relative_to(case.resolve())
        return True
    except ValueError:
        return False


def apply_edits(case: Path, edits: list[Edit], *, save: bool = True, skip_missing: bool = False
                ) -> dict[str, FoamDict]:
    """Line-level edits grouped per file; returns the edited dictionaries
    (unsaved when save=False, for previews/diffs). An edit with path
    NEW_FILE creates its file (value = the whole text; refused when the file
    exists); it is applied before the other edits of that file. An edit with
    path DELETE_FILE deletes its file (DeletedFile; refused when the file is
    missing or has other edits); the backup is the caller's. skip_missing
    (a copy of a case that has only some time directories) skips a NEW_FILE
    whose folder or a DELETE_FILE whose file is not there."""
    docs: dict[str, FoamDict] = {}
    deleting = {e.file for e in edits if e.path == DELETE_FILE}
    for e in sorted(edits, key=lambda e: e.path != NEW_FILE):
        if e.file in deleting and e.path != DELETE_FILE:
            if e.path == NEW_FILE:
                raise DictEditError(f"{e.file}: cannot be created and deleted at once")
            if skip_missing and not (case / e.file).exists():
                continue
            raise DictEditError(f"{e.file}: is deleted, so it takes no other edit")
        if e.path == DELETE_FILE:
            p = case / e.file
            if not _inside(case, p):
                raise DictEditError(f"{e.file}: outside the case, not deleted")
            if not p.is_file() and not p.is_symlink():
                if skip_missing:
                    continue
                raise DictEditError(f"{e.file} does not exist: nothing to delete")
            docs[e.file] = DeletedFile(p)
            continue
        if e.path == NEW_FILE:
            p = case / e.file
            if p.exists() or e.file in docs:
                raise DictEditError(f"{e.file} already exists: not created again")
            if not p.parent.is_dir():
                if skip_missing:
                    continue
                raise DictEditError(f"{e.file}: the folder {p.parent.name}/ does not exist")
            if not _inside(case, p):
                raise DictEditError(f"{e.file}: outside the case, not created")
            d = FoamDict("", p)
            d.text = e.value or ""
            d.entries = d._parse()
            docs[e.file] = d
            continue
        if e.file not in docs:
            if skip_missing and not (case / e.file).exists() and \
                    any(x.file == e.file and x.path == NEW_FILE for x in edits):
                continue                      # the new file was skipped: so are its line edits
            docs[e.file] = open_dict(case, e.file)
        if e.value is None:
            docs[e.file].remove(e.path)
        else:
            docs[e.file].set(e.path, e.value)
    if save:
        for d in docs.values():
            if d.changed:
                d.save()
    return docs


def finish_new_case(dest: Path, cfg: Config, *, source: Path, start_time: str, edits: list[Edit] | None,
                    env: dict[str, str] | None, note: str = "", extra: dict | None = None) -> list[str]:
    """The common end of every case the UI creates: startFrom latestTime,
    a .foam stub, run.sh and .gpufv-ui/origin.json."""
    log: list[str] = []
    cd = FoamDict.from_file(dest / "system" / "controlDict")
    if (cd.get("startFrom") or "") != "latestTime":
        cd.set("startFrom", "latestTime")
        cd.save()
        log.append("controlDict: startFrom latestTime")
    (dest / f"{dest.name}{cfg.get('files.foam_file_suffix', '.foam')}").touch()
    run_sh = dest / str(cfg.get("files.run_script", "run.sh"))
    run_sh.write_text(render_run_sh(dest, cfg, env))
    run_sh.chmod(0o755)
    meta = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": str(source), "start_time": start_time,
            "edits": [e.__dict__ for e in edits or []], "env": env or {}, "note": note, **(extra or {})}
    ui_dir = dest / ".gpufv-ui"
    ui_dir.mkdir(exist_ok=True)
    (ui_dir / "origin.json").write_text(json.dumps(meta, indent=2))
    log.append(f"wrote {run_sh.name} and .gpufv-ui/origin.json")
    return log


def create_run(source: Path, dest: Path, cfg: Config, *, start_time: str = "latest",
               edits: list[Edit] | None = None, env: dict[str, str] | None = None,
               note: str = "") -> list[str]:
    """Copies a case (system, constant, one time directory) to dest, applies
    edits line by line and writes run.sh. Returns a log of what was done."""
    if not is_case(source):
        raise LaunchError(f"{source} is not a case (no system/controlDict)")
    if dest.exists():
        raise LaunchError(f"{dest} already exists")
    why = readonly_reason(dest, cfg)
    if why:
        raise LaunchError(f"cannot create {dest}: {why}")
    times = time_dirs(source)
    if not times:
        raise LaunchError(f"{source} has no time directory to start from")
    names = [n for _, n in times]
    if start_time in ("latest", "latestTime"):
        tname = names[-1]
    elif start_time in ("first", "0", "startTime"):
        tname = names[0]
    elif start_time in names:
        tname = start_time
    else:
        raise LaunchError(f"time {start_time} not found in {source}")
    log: list[str] = []
    dest.mkdir(parents=True)
    try:
        for d in ("system", "constant"):
            shutil.copytree(source / d, dest / d, symlinks=True)
        shutil.copytree(source / tname, dest / tname, symlinks=True)
        log.append(f"copied system, constant and {tname} from {source}")
        for extra in ("initial",):
            if (source / extra).is_dir():
                shutil.copytree(source / extra, dest / extra, symlinks=True)
        if edits:
            docs = apply_edits(dest, edits, skip_missing=True)
            for f, d in docs.items():
                log.append(f"edited {f}:\n{d.diff(f)}")
        # Fresh run: always resume from the copied time
        log += finish_new_case(dest, cfg, source=source, start_time=tname, edits=edits, env=env, note=note)
    except DictEditError as e:
        shutil.rmtree(dest, ignore_errors=True)
        raise LaunchError(f"edit refused: {e}") from e
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    return log


# -- commands -------------------------------------------------------------------

def _run_sh(case: Path, cfg: Config) -> Path:
    return case / str(cfg.get("files.run_script", "run.sh"))


def launch_commands(case: Path, cfg: Config, script: Path | None = None) -> tuple[list[str], list[str]]:
    """(argv to execute from WSL, human-readable equivalents) of the case's run.sh (or another start script)."""
    run_sh = script or _run_sh(case, cfg)
    q = shlex.quote(str(run_sh))
    mode = str(cfg.get("launch.mode", "windows_hidden"))
    wsl_detached = f"setsid nohup bash {q} > /dev/null 2>&1 < /dev/null &"
    distro = cfg.distro
    # Start-Process joins -ArgumentList with spaces without quoting, and
    # wsl.exe hands the rest of the line after -- to the Linux shell: the
    # script goes in as one shell-quoted element ('-lc','bash <q>' became
    # "bash -lc bash <q>", an idle shell that never ran the script)
    ps_q = q.replace("'", "''")
    ps = (f"Start-Process -FilePath wsl.exe -ArgumentList '-d','{distro}','--','bash','-l','{ps_q}' "
          f"-WindowStyle Hidden")
    human = [f"# WSL terminal (foreground):  bash {q}", f"# WSL terminal (detached):    {wsl_detached}",
             f"# Windows PowerShell (detached, keeps WSL alive): {ps}"]
    if mode == "setsid":
        argv = ["setsid", "nohup", "bash", str(run_sh)]
    else:
        argv = ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps]
    return argv, human


def check_can_start(case: Path, cfg: Config, procs: dict[Path, SolverProcess] | None = None) -> str:
    """'' when a run may start now, else the reason."""
    procs = processes_by_case(cfg) if procs is None else procs
    if procs:
        p = next(iter(procs.values()))
        return f"another {cfg.get('gpufv.executable')} is running (PID {p.pid}, {p.case}); one GPU: queue it"
    why = readonly_reason(case, cfg)
    if why:
        return f"the case is {why}"
    if not _run_sh(case, cfg).exists():
        return f"no {_run_sh(case, cfg).name} in the case (create it from the Run panel)"
    return heat_model.start_check(case)


def start(case: Path, cfg: Config, *, dry_run: bool, resume: bool = False) -> ActionResult:
    action = "resume" if resume else "start"
    argv, human = launch_commands(case, cfg)
    if resume:
        try:
            cd = FoamDict.from_file(case / "system" / "controlDict")
            sf = cd.get("startFrom")
            if sf != "latestTime":
                human.insert(0, f"# note: controlDict startFrom is {sf!r}; resume needs latestTime")
        except OSError:
            pass
    why = check_can_start(case, cfg)
    if why:
        return ActionResult(action, human, False, f"cannot {action}: {why}", ok=False)
    if dry_run:
        return ActionResult(action, human, False, f"dry run: would {action} {case.name} with: {' '.join(argv[:4])} ...")
    env = dict(os.environ)
    try:
        subprocess.Popen(argv, cwd=str(case), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True, env=env)
    except OSError as e:
        return ActionResult(action, human, False, f"{action} failed: {e}", ok=False)
    return ActionResult(action, human, True, f"{action}ed {case.name}; waiting for {cfg.get('gpufv.executable')}")


def stop(case: Path, cfg: Config, proc: SolverProcess | None, *, dry_run: bool) -> ActionResult:
    method = str(cfg.get("launch.stop_method", "signal"))
    if method == "command_file":
        return send_command(case, cfg, "stop", {"write": True}, dry_run=dry_run)
    if proc is None:
        return ActionResult("stop", [], False, "no solver process for this case", ok=False)
    human = [f"kill -INT {proc.pid}    # gpuFVRun stops at the next step and writes the fields"]
    if dry_run:
        return ActionResult("stop", human, False, f"dry run: would send SIGINT to PID {proc.pid}")
    try:
        os.kill(proc.pid, signal.SIGINT)
    except OSError as e:
        return ActionResult("stop", human, False, f"stop failed: {e}", ok=False)
    return ActionResult("stop", human, True, f"SIGINT sent to PID {proc.pid}; it stops after the current step")


def send_command(case: Path, cfg: Config, command: str, args: dict | None = None, *,
                 dry_run: bool, cid: str | None = None) -> ActionResult:
    """Appends one JSON command (schemas/commands.json) to the case's command
    file; cid: the command's id (default ui-<ms>)."""
    rel = str(cfg.get("files.command_file", "gpuFV/commands.jsonl"))
    path = case / rel
    obj: dict = {"id": cid or f"ui-{int(time.time() * 1000)}", "command": command}
    if args:
        obj["args"] = args
    line = json.dumps(obj, separators=(",", ":"))
    human = [f"echo {shlex.quote(line)} >> {shlex.quote(str(path))}"]
    if not path.parent.is_dir():
        return ActionResult(command, human, False, f"{rel} not available (no gpuFV session dir)", ok=False)
    if dry_run:
        return ActionResult(command, human, False, f"dry run: would append {line} to {rel}")
    try:
        with open(path, "a") as f:
            f.write(line + "\n")
    except OSError as e:
        return ActionResult(command, human, False, f"{command} failed: {e}", ok=False)
    return ActionResult(command, human, True, f"{command} sent (applied at the next step boundary)")


# -- active-window runs (tools/active_window.py) ---------------------------------------------
#
# Start writes <case>/run_window.sh (the driver's command line, like run.sh) and launches it detached the same way
# as run.sh; Resume starts it again (the driver continues from the case's latest time). Stop: a driver from
# da1d1b7 (activeWindow/driver.pid) stops by itself (`active_window.py <case> --stop`); an older one: see
# active_window.stop_step: the UI records the stop in activeWindow/ui_stop.json and aw_stop_tick (the state's
# background loop) takes its steps, so no segment's work is lost.

def aw_check(case: Path, cfg: Config, procs: dict[Path, SolverProcess] | None = None) -> str:
    """'' when an active-window run may start now, else the reason."""
    why = aw.requirements(case) or heat_model.start_check(case)
    if why:
        return why
    driver = aw.driver_path(cfg.gpufv_root)
    if not driver.is_file():
        return f"the driver {driver} is not there (gpuFV main from 3c5b53e)"
    procs = processes_by_case(cfg) if procs is None else procs
    if procs:
        p = next(iter(procs.values()))
        return f"another run is going (PID {p.pid}, {p.case}); one GPU: wait for it"
    why = readonly_reason(case, cfg)
    return f"the case is {why}" if why else ""


def aw_start(case: Path, cfg: Config, opts: aw.Options, *, dry_run: bool, resume: bool = False) -> ActionResult:
    action = "resume" if resume else "start"
    script = case / aw.SCRIPT
    driver, env_script = aw.driver_path(cfg.gpufv_root), cfg.path_of("gpufv.env_script")
    argv, human = launch_commands(case, cfg, script)
    cmd = " ".join(shlex.quote(a) for a in aw.driver_argv(driver, case, opts, env_script))
    human = [f"# {script.name} runs: {cmd} >> {aw.OUT} 2>&1", *human]
    why = aw_check(case, cfg)
    if why:
        return ActionResult(action, human, False, f"cannot {action} with an active window: {why}", ok=False)
    if dry_run:
        return ActionResult(action, human, False, f"dry run: would write {script.name} and {action} {case.name} "
                            f"with an active window (margin {opts.margin * 1e3:g} mm, chunk {opts.chunk * 1e3:g} mm)")
    try:
        script.write_text(aw.render_script(case, driver, opts, env_script, time.strftime("%Y-%m-%d %H:%M:%S")))
        script.chmod(0o755)
        aw.save_options(case, opts)
        aw.clear_stop(case)
        if aw.driver_pid(case) is None:
            # a stop flag left by a driver that was killed: the new driver would exit at once
            (case / aw.WORK_DIR / aw.STOP_FLAG).unlink(missing_ok=True)
        subprocess.Popen(argv, cwd=str(case), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True, env=dict(os.environ))
    except OSError as e:
        return ActionResult(action, human, False, f"{action} failed: {e}", ok=False)
    return ActionResult(action, human, True, f"{action}ed {case.name} with an active window; the driver plans the "
                        f"first segment (activeWindow/log.activeWindow)")


def _aw_solver(case: Path, cfg: Config) -> SolverProcess | None:
    try:
        key = case.resolve()
    except OSError:
        key = case
    return processes_by_case(cfg, drivers=False).get(key)


def aw_stop_commands(case: Path, cfg: Config, *, after_segment: bool = False) -> list[str]:
    if aw.driver_pid(case) is not None:
        return [" ".join(shlex.quote(a) for a in aw.stop_argv(aw.driver_path(cfg.gpufv_root), case,
                                                              after_segment=after_segment))]
    rel = str(cfg.get("files.command_file", "gpuFV/commands.jsonl"))
    p, d = _aw_solver(case, cfg), driver_for(case)
    out = []
    if d is not None:
        out.append(f"kill -TERM {d.pid}    # the active-window driver (after the segment's last write is grown "
                   f"back)")
    if p is not None and p.case is not None:
        out.append(f"echo '{{\"command\":\"stop\",\"args\":{{\"write\":true}}}}' >> "
                   f"{shlex.quote(str(p.case / rel))}    # gpuFVRun writes and exits")
    return out


def aw_stop(case: Path, cfg: Config, *, dry_run: bool, after_segment: bool = False) -> ActionResult:
    """Stops an active-window run: through the driver's own --stop (from da1d1b7), else by steps (aw_stop_tick
    finishes it from the background loop). after_segment: the running segment reaches its planned end first (the
    newer driver only)."""
    human = aw_stop_commands(case, cfg, after_segment=after_segment)
    if aw.driver_pid(case) is not None:
        if dry_run:
            return ActionResult("stop", human, False, "dry run: would ask the driver to stop "
                                + ("after the running segment" if after_segment else "now (the running part writes)"))
        argv = aw.stop_argv(aw.driver_path(cfg.gpufv_root), case, after_segment=after_segment)
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired) as e:
            return ActionResult("stop", human, False, f"stop failed: {e}", ok=False)
        out = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
        if r.returncode != 0:
            return ActionResult("stop", human, False, "stop failed: " + (out[-1] if out else f"exit {r.returncode}"),
                                ok=False)
        return ActionResult("stop", human, True, (out[-1] if out else "stop requested") + ": the driver grows the "
                            "writes back to the case and exits (activeWindow/log.activeWindow)")
    if after_segment:
        return ActionResult("stop", human, False, "this run's driver predates --after-segment (no "
                            "activeWindow/driver.pid): use Stop", ok=False)
    if not human:
        return ActionResult("stop", [], False, "no active-window driver or segment running for this case", ok=False)
    if dry_run:
        return ActionResult("stop", human, False, "dry run: would stop the running part (it writes), wait for its "
                            "last write to be grown back, then stop the driver")
    try:
        aw.save_stop(case, {"requested": time.time(), "sent_to": None, "steps": []})
    except OSError as e:
        return ActionResult("stop", human, False, f"stop failed: {e}", ok=False)
    res = aw_stop_tick(case, cfg)
    return ActionResult("stop", human, True, "stopping the active-window run: " + (res.message if res else "started"))


def _kill_driver(d: SolverProcess) -> list[str]:
    """SIGTERM to the driver, and to its bash -lc wrapper (not to run_window.sh, which then just logs the exit)."""
    done = []
    for pid in (d.pid, d.ppid):
        if pid <= 1:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read()
        except OSError:
            continue
        if pid == d.pid or (aw.DRIVER.encode() in cmd and b"python" in cmd):
            try:
                os.kill(pid, signal.SIGTERM)
                done.append(str(pid))
            except OSError:
                pass
    return done


def aw_stop_tick(case: Path, cfg: Config) -> ActionResult | None:
    """The next step of a stop in progress (activeWindow/ui_stop.json), or None when there is none."""
    rec = aw.load_stop(case)
    if rec is None or rec.get("done"):
        return None
    drv, p = driver_for(case), _aw_solver(case, cfg)
    kind = None if p is None else ("window" if p.window else "full")
    step = aw.stop_step(driver_alive=drv is not None, solver=kind, solver_dir=str(p.case) if p else None,
                        sent_to=rec.get("sent_to"), last_kind=aw.parse(aw.read_log(case)).last_kind)
    msg = ""
    if step in ("kill_driver", "kill_driver_command") and drv is not None:
        pids = _kill_driver(drv)
        msg = f"driver stopped (SIGTERM to PID {', '.join(pids)})"
    if step in ("command", "kill_driver_command") and p is not None and p.case is not None:
        r = send_command(p.case, cfg, "stop", {"write": True}, dry_run=False)
        rec["sent_to"] = str(p.case)
        msg = (msg + "; " if msg else "") + (f"stop sent to {p.case.name} (it writes, then the driver grows the write "
                                             f"back)" if r.ok else r.message)
    if step == "done":
        rec["done"] = time.time()
        msg = "stopped: Resume continues from the latest written time"
    elif step == "wait":
        msg = ("waiting for the segment's last write to be grown back" if kind is None
               else f"waiting for {p.case.name if p and p.case else 'gpuFVRun'} to write and exit")
    rec["steps"] = (rec.get("steps") or [])[-20:] + [[time.time(), step]]
    rec["note"] = msg
    try:
        aw.save_stop(case, rec)
    except OSError:
        pass
    return ActionResult("stop", [], step != "wait", msg)


def snapshot_commands(case: Path, cfg: Config) -> list[str]:
    return [f"bash {shlex.quote(str(_run_sh(case, cfg)))} --snapshot-only"]


def validate_new_name(name: str) -> str:
    n = name.strip()
    if not n or "/" in n or n.startswith(".") or any(c.isspace() for c in n) or len(n) > 120:
        raise LaunchError("name: no spaces, slashes or leading dots, at most 120 characters")
    return n


__all__ = ["ActionResult", "Edit", "LaunchError", "DictEditError", "apply_edits", "create_run", "finish_new_case",
           "is_field_file", "open_dict", "render_run_sh",
           "launch_commands", "start", "stop", "send_command", "check_can_start", "env_from_run_sh",
           "snapshot_commands", "validate_new_name", "aw_check", "aw_start", "aw_stop", "aw_stop_tick",
           "aw_stop_commands"]
