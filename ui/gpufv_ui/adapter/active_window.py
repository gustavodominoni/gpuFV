"""Active-window runs (gpuFV tools/active_window.py, plan S3): the pure parts, no NiceGUI.

The driver runs a beamWeldFoam case in segments: each one on a copy of the plate cut at the beam + margin + chunk
(<case>/activeWindow/w_<start time>/, its own log.gpuFVRun, gpuFV/ records and command file); its writes are grown
back to <case>/<time>; once the window would reach the plate's end the full case runs on in <case> itself. It logs
to <case>/activeWindow/log.activeWindow (each line with a HH:MM:SS prefix; --dry-run prints the same plan lines):

    case <dir>: 450 slabs of 66.7 um to z 30.000 mm; beam z = 2.500 mm + 0.0667 m/s * t, laser off 0.375 s, ...
    segment 1: t 0 -> 0.045 s, window 143 of 450 slabs (32%, z to 9.533 mm), beam at 2.500 mm
    segment 1: 4150 steps in 812 s
    segment 1: latest write 0.045 grown to <case>; 44 more in the background     (drivers before da1d1b7)
    w_0: latest write 0.045 grown to <case>; 44 more in the background           (from da1d1b7)
    t = 0.3: the window would reach the plate's end: the full case runs to 0.425 s
    endTime reached (0.8)            or: stopped on request at t = 0.12
    ended early at t = 0.06: ...     or: solver failed: failed (5): ...          (from b87864f, the driver's end)

From da1d1b7 the driver also keeps activeWindow/driver.pid, current (the folder gpuFVRun runs in) and stop (a stop
request) while it runs, runs the case's binaries snapshot (gpufv-binaries/, as run.sh) and stops cleanly by itself
(`active_window.py <case> --stop [--after-segment]`).

This module parses that, checks a case's requirements, plans a run (the driver's own --dry-run on a temporary copy
of system/, so nothing is written into the case), sums the ETA over the planned segments (s/step in proportion to
the window's cells, as measured) and, for the older driver, decides the steps of a stop that loses no work."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .fields import time_dirs
from .foamdict import FoamDict

DRIVER = "active_window.py"
WORK_DIR = "activeWindow"
LOG = "log.activeWindow"
OUT = "activeWindow.out"              # the driver's stdout/stderr when the UI starts it
SCRIPT = "run_window.sh"              # the UI's start script (like run.sh)
ARGS_FILE = "ui_args.json"            # <case>/activeWindow/: the options the UI started it with
STOP_FILE = "ui_stop.json"            # <case>/activeWindow/: a stop in progress (see stop_step; older driver)
PID_FILE = "driver.pid"               # <case>/activeWindow/, while the driver runs (from da1d1b7)
CURRENT = "current"                   # ... the folder gpuFVRun runs in now
STOP_FLAG = "stop"                    # ... a stop request: "now" | "segment"

_T = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_STAMP = re.compile(r"^\d\d:\d\d:\d\d ")
_HEAD = re.compile(rf"^case (.+?): (\d+) slabs of ({_T}) um to z ({_T}) mm; beam z = ({_T}) mm \+ ({_T}) m/s \* t, "
                   rf"laser off ({_T}) s, endTime ({_T}) s; margin ({_T}) mm, chunk ({_T}) mm")
_SEG = re.compile(rf"^segment (\d+): t ({_T}) -> ({_T}) s, window (\d+) of (\d+) slabs \((\d+)%, z to ({_T}) mm\), "
                  rf"beam at ({_T}) mm")
_FULL = re.compile(rf"^t = ({_T}): the window would reach the plate's end: the full case runs to ({_T}) s")
_STEPS = re.compile(r"^segment (\d+): (\d+) steps in (\d+) s")
_GROWN = re.compile(r"^(?:segment (\d+)|w_(\S+)): latest write (\S+) grown")
_ALL = re.compile(r"^(?:segment (\d+)|w_(\S+)): all (\d+) writes grown")
_END = re.compile(r"^endTime reached")
_STOPPED = re.compile(rf"^stopped on request at t = ({_T})")
_EARLY = re.compile(rf"^ended early at t = ({_T}): (.*)")
_FAILED = re.compile(r"^solver failed: (.*)")
_EXIT = re.compile(r"^exit (\d+)")


@dataclass
class Options:
    margin: float = 0.004        # [m] the window ends this far ahead of the beam, at least
    chunk: float = 0.003         # [m] ... plus this (a longer window: fewer segments)
    cool_write: float = 0.05     # [s] writeInterval once the full plate runs past laser off + cool_after (0: unchanged)
    cool_after: float = 0.05     # [s]

    def args(self) -> list[str]:
        return ["--margin", f"{self.margin:g}", "--chunk", f"{self.chunk:g}", "--cool-write", f"{self.cool_write:g}",
                "--cool-after", f"{self.cool_after:g}"]

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: object) -> "Options":
        o = cls()
        if isinstance(d, dict):
            for k in ("margin", "chunk", "cool_write", "cool_after"):
                v = d.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0:
                    setattr(o, k, float(v))
        return o

    @classmethod
    def from_argv(cls, argv: list[str] | tuple[str, ...]) -> "Options":
        """The options of a driver's command line (the driver's defaults where absent)."""
        o = cls(cool_write=0.0)                  # the driver's own default for --cool-write
        names = {"--margin": "margin", "--chunk": "chunk", "--cool-write": "cool_write", "--cool-after": "cool_after"}
        for k, a in enumerate(argv):
            key, _, val = a.partition("=")
            if key in names:
                val = val or (argv[k + 1] if k + 1 < len(argv) else "")
                try:
                    setattr(o, names[key], float(val))
                except ValueError:
                    pass
        return o


@dataclass
class Segment:
    """One planned (or run) part: a window segment, or the full plate (full=True)."""
    n: int                       # segment number (0 for the full plate)
    t0: float
    t1: float
    nw: int                      # slabs computed (nz for the full plate)
    nz: int
    z_end_mm: float | None = None
    beam_mm: float | None = None
    full: bool = False
    steps: int | None = None     # once it ran
    wall_s: float | None = None
    grown: str | None = None     # the latest write grown back to the case

    @property
    def share(self) -> float:
        return self.nw / self.nz if self.nz else 1.0

    @property
    def label(self) -> str:
        return "full plate" if self.full else f"segment {self.n}"


@dataclass
class Plan:
    nz: int | None = None
    dz_um: float | None = None
    z_max_mm: float | None = None
    t_off: float | None = None
    end_time: float | None = None
    margin_mm: float | None = None
    chunk_mm: float | None = None
    segments: list[Segment] = field(default_factory=list)
    end_reached: bool = False
    stopped_at: float | None = None   # "stopped on request at t = ..." (the driver exited on a stop)
    early_at: float | None = None     # "ended early at t = ...: why" (a part ended before its planned end, no stop)
    failed: str | None = None         # "solver failed: why" (gpuFVRun exited non-zero; the driver exited)
    why: str = ""                     # the reason of an early end or a failure
    last_kind: str = ""          # the last line kind: head | segment | full | steps | grown | end | stopped | early
    #                              | failed

    lines: int = 0               # lines of the current run (after its header)

    def current(self) -> Segment | None:
        return self.segments[-1] if self.segments else None


def parse(lines: list[str] | str) -> Plan:
    """The plan or the log of the LAST driver run in these lines (a restarted driver logs its header again; the
    window_grow lines in between are skipped)."""
    if isinstance(lines, str):
        lines = lines.splitlines()
    plan = Plan()
    for raw in lines:
        s = _STAMP.sub("", raw.strip())
        m = _HEAD.match(s)
        if m:
            plan = Plan(nz=int(m.group(2)), dz_um=float(m.group(3)), z_max_mm=float(m.group(4)),
                        t_off=float(m.group(7)), end_time=float(m.group(8)), margin_mm=float(m.group(9)),
                        chunk_mm=float(m.group(10)), last_kind="head")
            continue
        plan.lines += 1
        if m := _SEG.match(s):
            n, nz = int(m.group(1)), int(m.group(5))
            plan.segments.append(Segment(n, float(m.group(2)), float(m.group(3)), int(m.group(4)), nz,
                                         float(m.group(7)), float(m.group(8))))
            plan.nz = plan.nz or nz
            plan.last_kind = "segment"
        elif m := _FULL.match(s):
            nz = plan.nz or 0
            plan.segments.append(Segment(0, float(m.group(1)), float(m.group(2)), nz, nz,
                                         plan.z_max_mm, None, full=True))
            plan.last_kind = "full"
        elif m := _STEPS.match(s):
            seg = _find(plan, int(m.group(1)))
            if seg is not None:
                seg.steps, seg.wall_s = int(m.group(2)), float(m.group(3))
            plan.last_kind = "steps"
        elif m := _GROWN.match(s):
            seg = _find(plan, int(m.group(1))) if m.group(1) else _find_t0(plan, m.group(2))
            if seg is not None:
                seg.grown = m.group(3)
            plan.last_kind = "grown"
        elif _END.match(s):
            plan.end_reached = True
            plan.last_kind = "end"
        elif m := _STOPPED.match(s):
            plan.stopped_at = float(m.group(1))
            plan.last_kind = "stopped"
        elif m := _EARLY.match(s):
            plan.early_at, plan.why = float(m.group(1)), m.group(2).strip()
            plan.last_kind = "early"
        elif m := _FAILED.match(s):
            plan.failed = plan.why = m.group(1).strip()
            plan.last_kind = "failed"
    return plan


def out_exit(case: Path, max_bytes: int = 16 << 10) -> tuple[int | None, str]:
    """The exit code of the UI's start script's last run (activeWindow.out: "start ..." ... "exit <rc> <date>")
    and the driver's last line before it; (None, '') while it runs or without the file. The driver writes some
    failures (a segment that wrote nothing, a failed blockMesh) only there, not to log.activeWindow."""
    p = case / OUT
    try:
        if p.stat().st_mtime < (case / WORK_DIR / LOG).stat().st_mtime - 5:
            return None, ""              # a later driver run (started from a terminal) logged after it
        with open(p, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - max_bytes))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return None, ""
    for k in range(len(lines) - 1, -1, -1):
        if lines[k].startswith("start "):
            return None, ""
        m = _EXIT.match(lines[k])
        if m:
            last = ""
            for s in reversed(lines[:k]):
                if s.startswith("start "):
                    break
                if s.strip():
                    last = s.strip()
                    break
            return int(m.group(1)), last
    return None, ""


def _find(plan: Plan, n: int) -> Segment | None:
    return next((g for g in reversed(plan.segments) if not g.full and g.n == n), None)


def _find_t0(plan: Plan, t0: str) -> Segment | None:
    """The segment of the folder w_<t0> (it starts at t0)."""
    try:
        t = float(t0)
    except ValueError:
        return None
    return next((g for g in reversed(plan.segments) if not g.full and abs(g.t0 - t) <= 1e-12 + 1e-9 * abs(t)), None)


# -- the case -----------------------------------------------------------------------------------

def work_dir(case: Path) -> Path:
    return case / WORK_DIR


def is_active(case: Path) -> bool:
    """The case has run (or runs) with an active window."""
    return (case / WORK_DIR / LOG).is_file()


def window_dirs(case: Path) -> list[Path]:
    """The segment cases w_<start time>, by start time."""
    out = []
    try:
        for e in os.scandir(case / WORK_DIR):
            if e.is_dir() and e.name.startswith("w_"):
                try:
                    out.append((float(e.name[2:]), Path(e.path)))
                except ValueError:
                    continue
    except OSError:
        return []
    return [p for _, p in sorted(out)]


def full_case_of(path: Path) -> Path | None:
    """The full case of a segment case (<case>/activeWindow/w_<t>), else None."""
    if path.name.startswith("w_") and path.parent.name == WORK_DIR:
        c = path.parent.parent
        if (c / "system" / "controlDict").is_file():
            return c
    return None


@dataclass
class SegmentResults:
    """Writes of the latest segment case that the full case does not have yet (they are grown back at the
    segment's end): what the Results views point to."""
    case: Path                   # the full case
    window: Path                 # <case>/activeWindow/w_<t>
    times: list[str]             # its time directories after the full case's latest
    segment: Segment | None      # the segment from log.activeWindow (its end time, window)


def segment_results(case: Path) -> SegmentResults | None:
    """The newest segment case's writes not yet in the full case (None: none, or not an active-window case)."""
    if not is_active(case):
        return None
    wins = window_dirs(case)
    if not wins:
        return None
    latest = max((t for t, _ in time_dirs(case)), default=-1.0)
    w = wins[-1]
    times = [n for t, n in time_dirs(w) if t > latest + 1e-12]
    if not times:
        return None
    seg = next((s for s in reversed(parse(read_log(case)).segments) if not s.full), None)
    return SegmentResults(case, w, times, seg)


def _read_line(p: Path) -> str:
    try:
        return p.read_text(errors="replace").strip()
    except OSError:
        return ""


def driver_pid(case: Path) -> int | None:
    """The PID in activeWindow/driver.pid when that process is this case's driver (a driver from da1d1b7 runs):
    its /proc/<pid>/cmdline runs active_window.py with this case among its arguments (not a reused PID)."""
    try:
        pid = int(_read_line(case / WORK_DIR / PID_FILE).split()[0])
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            argv = [a.decode("utf-8", "replace") for a in f.read(8192).split(b"\0") if a]
        cwd = os.readlink(f"/proc/{pid}/cwd")
    except (ValueError, IndexError, OSError):
        return None
    k = next((i for i, a in enumerate(argv) if os.path.basename(a) == DRIVER), None)
    if k is None:
        return None
    try:
        want = case.resolve()
        hit = any(Path(os.path.normpath(os.path.join(cwd, os.path.expanduser(a)))).resolve() == want
                  for a in argv[k + 1:] if not a.startswith("-"))
    except OSError:
        return None
    return pid if hit else None


def current_dir(case: Path) -> Path | None:
    """The folder gpuFVRun runs in now (activeWindow/current: a w_<t> or the case), while a driver runs."""
    s = _read_line(case / WORK_DIR / CURRENT)
    return Path(s) if s and Path(s).is_dir() else None


def stop_request(case: Path) -> str | None:
    """The stop the driver has been asked for ('now' | 'segment'), or None."""
    p = case / WORK_DIR / STOP_FLAG
    return (_read_line(p) or "now") if p.is_file() else None


def stop_argv(driver: Path, case: Path, *, after_segment: bool = False) -> list[str]:
    """The driver's own clean stop: the running part writes (or, after_segment, reaches its planned end), its
    writes are grown back and the driver exits."""
    return ["python3", "-I", str(driver), str(case), "--stop", *(["--after-segment"] if after_segment else [])]


def follow_dir(case: Path, log_name: str = "log.gpuFVRun") -> Path:
    """Where the solver writes now: activeWindow/current while a driver runs, else the segment case or the case
    itself, whichever wrote its log last."""
    cur = current_dir(case)
    if cur is not None:
        return cur
    best, best_t = case, -1.0
    for d in [case, *window_dirs(case)]:
        try:
            t = (d / log_name).stat().st_mtime
        except OSError:
            continue
        if t > best_t:
            best, best_t = d, t
    return best


def console_log(case: Path, name: str, solver_log: str = "log.gpuFVRun") -> Path:
    """The log the console shows for an active-window case: the solver log of the part running now, and the
    driver's log in place of a launcher log the case does not have."""
    if not is_active(case):
        return case / name
    if name == solver_log:
        return follow_dir(case, name) / name
    return case / name if (case / name).exists() else case / WORK_DIR / LOG


def has_solver_log(case: Path, log_name: str = "log.gpuFVRun") -> bool:
    return any((d / log_name).is_file() for d in window_dirs(case))


def read_log(case: Path, max_bytes: int = 1 << 20) -> list[str]:
    p = case / WORK_DIR / LOG
    try:
        with open(p, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            data = f.read()
    except OSError:
        return []
    return data.decode("utf-8", "replace").splitlines()


def requirements(case: Path) -> str:
    """'' when the driver can run this case, else why not: a single-block blockMeshDict and the beam moving to +z."""
    bmd = case / "system" / "blockMeshDict"
    try:
        text = bmd.read_text(errors="replace")
    except OSError:
        return "no system/blockMeshDict (the window is cut from a single-block blockMesh)"
    m = re.search(r"\bblocks\s*\((.*?)\)\s*;", text, re.S)
    blocks = m.group(1) if m else ""
    n = len(re.findall(r"\bhex\b", blocks))
    if n != 1:
        return f"blockMeshDict has {n} blocks: the active window needs a single-block mesh"
    if not re.search(r"\(\s*\d+\s+\d+\s+\d+\s*\)\s*simpleGrading", blocks):
        return "blockMeshDict: no (nx ny nz) simpleGrading block the driver can read"
    try:
        v = FoamDict.from_file(case / "system" / "fvSolution").get_float("MELTING/HS_velocity")
    except OSError:
        v = None
    if v is None:
        return "no MELTING/HS_velocity in system/fvSolution"
    if v <= 0:
        return f"HS_velocity = {v:g}: the active window needs the beam moving to +z"
    return ""


def driver_path(gpufv_root: Path) -> Path:
    return gpufv_root / "tools" / DRIVER


def driver_argv(driver: Path, case: Path, opts: Options, env_script: Path | None = None,
                dry_run: bool = False) -> list[str]:
    argv = ["python3", "-I", str(driver), str(case), *opts.args()]
    if env_script is not None:
        argv += ["--env", str(env_script)]
    return argv + (["--dry-run"] if dry_run else [])


def plan_case(case: Path, driver: Path, opts: Options, timeout: float = 30.0,
              python: str = "python3") -> tuple[Plan, str]:
    """The driver's --dry-run plan from the case's latest written time, run on a temporary copy (system/ and an
    empty latest-time folder: the dry run reads only those), so nothing is written into the case.
    Returns (plan, the driver's output). Raises RuntimeError when the dry run fails."""
    times = time_dirs(case)
    if not times:
        raise RuntimeError("the case has no written time")
    with tempfile.TemporaryDirectory(prefix="gpufv_aw_") as tmp:
        t = Path(tmp) / case.name
        shutil.copytree(case / "system", t / "system")
        (t / times[-1][1]).mkdir()
        argv = [python if python else sys.executable, "-I", str(driver), str(t), *opts.args(), "--dry-run"]
        try:
            r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise RuntimeError(f"dry run failed: {e}") from e
        out = (r.stdout or "") + (r.stderr or "")
        if r.returncode != 0:
            raise RuntimeError("dry run failed: " + (out.strip().splitlines() or ["exit %d" % r.returncode])[-1])
    return parse(out.replace(str(t), str(case))), out.replace(str(t), str(case))


def save_options(case: Path, opts: Options) -> None:
    d = case / WORK_DIR
    d.mkdir(exist_ok=True)
    (d / ARGS_FILE).write_text(json.dumps(opts.to_json(), indent=2))


def load_options(case: Path) -> Options | None:
    try:
        return Options.from_json(json.loads((case / WORK_DIR / ARGS_FILE).read_text()))
    except (OSError, ValueError):
        return None


def options_from_plan(plan: Plan) -> Options:
    """margin and chunk as the driver logged them (the cooling options are not logged: the driver's defaults)."""
    o = Options(cool_write=0.0)
    if plan.margin_mm is not None:
        o.margin = plan.margin_mm * 1e-3
    if plan.chunk_mm is not None:
        o.chunk = plan.chunk_mm * 1e-3
    return o


def render_script(case: Path, driver: Path, opts: Options, env_script: Path, date: str) -> str:
    """<case>/run_window.sh: what Start (active window) runs, and its terminal equivalent."""
    q = shlex.quote
    cmd = " ".join(q(a) for a in driver_argv(driver, case, opts, env_script))
    return (f"#!/bin/bash\n# gpuFV active-window run, written by the gpuFV UI on {date}.\n#\n"
            f"#   bash {q(str(case / SCRIPT))}   # start, or continue from the latest written time\n#\n"
            f"# The driver ({driver.name}) runs the case in segments on a cut copy of the plate\n"
            f"# (activeWindow/w_<time>/) and grows their writes back to the case. It runs the\n"
            f"# case's binaries snapshot (gpufv-binaries/, made from the current build on the\n"
            f"# first start, as run.sh). Clean stop:\n"
            f"#   python3 {q(str(driver))} {q(str(case))} --stop [--after-segment]\n"
            f"set -u\ncd {q(str(case))}\n"
            f"echo \"start $(date '+%F %T'), latest time $(ls -d [0-9]* 2>/dev/null | sort -g | tail -1)\" "
            f">> {OUT}\n"
            f"{cmd} >> {OUT} 2>&1\nrc=$?\n"
            f"echo \"exit $rc $(date '+%F %T')\" >> {OUT}\nexit $rc\n")


# -- ETA ---------------------------------------------------------------------------------------

def eta_seconds(plan: Plan, t: float, sim_rate: float, nw_now: int) -> float | None:
    """Wall seconds to the end of the plan from simulated time t: the rest of the part running now at the current
    simulated-time rate, each later part at that rate scaled by the cells (s/step in proportion to the window's
    cells, the time step as now). None without a plan or a rate."""
    if not plan.segments or not sim_rate or sim_rate <= 0 or nw_now <= 0:
        return None
    total = 0.0
    for g in plan.segments:
        if g.t1 <= t:
            continue
        span = g.t1 - max(g.t0, t)
        total += span * (g.nw / nw_now) / sim_rate
    return total


def running_part(plan: Plan, t: float | None, full: bool) -> Segment | None:
    """The planned part that holds time t (the full plate when the full case runs)."""
    if t is None:
        return None
    parts = [g for g in plan.segments if g.full == full] or plan.segments
    for g in parts:
        if g.t0 - 1e-12 <= t <= g.t1 + 1e-12:
            return g
    return parts[-1] if parts else None


# -- stopping without losing a segment -------------------------------------------------------------
#
# A segment's writes reach the case only when the driver grows them back after the segment's gpuFVRun ends; a new
# driver starts from the case's latest time (and deletes the old segment folder of that time). So a stop:
#   * while a segment runs: stop its gpuFVRun through its command file (it writes); the driver then grows that
#     write back and logs "latest write ... grown": stop the driver then, before it runs the next segment;
#   * while the full plate runs: stop the driver first (it would start the full case again), then gpuFVRun;
#   * between parts (no gpuFVRun): stop the driver, unless it is growing a write back (after "steps in", before
#     "grown": a half-grown time folder would be the next start).

def stop_step(*, driver_alive: bool, solver: str | None, solver_dir: str | None, sent_to: str | None,
              last_kind: str) -> str:
    """The next action of a stop: 'command' (stop the running gpuFVRun), 'kill_driver', 'kill_driver_command'
    (both, the driver first), 'wait' or 'done'. solver: 'window' | 'full' | None (what runs); solver_dir: its
    case folder; sent_to: where the stop command went already; last_kind: Plan.last_kind of the driver's log."""
    if not driver_alive:
        return "command" if solver and solver_dir != sent_to else "done"
    if solver == "full":
        return "kill_driver_command"
    if solver == "window":
        return "wait" if solver_dir == sent_to else "command"
    if last_kind == "steps":                     # growing the segment's last write back
        return "wait"
    return "kill_driver"


def load_stop(case: Path) -> dict | None:
    try:
        d = json.loads((case / WORK_DIR / STOP_FILE).read_text())
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def save_stop(case: Path, d: dict) -> None:
    p = case / WORK_DIR / STOP_FILE
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=2))
    os.replace(tmp, p)


def clear_stop(case: Path) -> None:
    try:
        (case / WORK_DIR / STOP_FILE).unlink()
    except OSError:
        pass
