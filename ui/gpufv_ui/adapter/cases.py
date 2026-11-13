"""Case directories: discovery, status, protection.

A case is a directory with system/controlDict. Status comes from the
process list first, then gpuFV's run.json, then the end of the solver log
and the launcher log; anything missing just narrows what can be said.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Config, Root, expand
from . import active_window as aw
from . import events as ev
from .fields import is_time_name, time_dirs
from .foamdict import FoamDict
from .logparse import LogParser, LogPatterns, read_tail_lines
from .processes import SolverProcess, process_from_record

SKIP_DIRS = {"constant", "system", "gpufv-binaries", "gpuFV", "third_party", "node_modules", "__pycache__",
             "amgx", "lnInclude", "Make", "platforms"}

# Logs of OpenFOAM pre-processing tools (meshgen writes them): not a solver run
PREP_LOGS = {"log.blockMesh", "log.setFields", "log.checkMesh", "log.topoSet", "log.decomposePar"}

STATUS_LABELS = {
    "running": "Running",
    "replay": "Replay",
    "finished": "Finished",
    "stopped": "Stopped",
    "failed": "Failed",
    "new": "Not started",
    "nolog": "Other solver",
    "unknown": "Unknown",
}


@dataclass
class CaseStatus:
    state: str                    # key of STATUS_LABELS
    detail: str = ""
    pid: int | None = None
    log_time: float | None = None  # last "Time =" in the log tail

    @property
    def label(self) -> str:
        return STATUS_LABELS.get(self.state, self.state)


@dataclass
class CaseInfo:
    path: Path
    root: Root | None
    status: CaseStatus
    end_time: float | None = None
    write_interval: float | None = None
    start_from: str | None = None
    times: list[tuple[float, str]] = field(default_factory=list)
    last_activity: float | None = None
    readonly_reason: str = ""
    has_log: bool = False

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def display_name(self) -> str:
        """Path relative to its root (build/ab_melt_A/gpu -> ab_melt_A/gpu)."""
        if self.root is not None:
            try:
                return str(self.path.relative_to(self.root.path))
            except ValueError:
                pass
        return self.path.name

    @property
    def latest_time(self) -> float | None:
        return self.times[-1][0] if self.times else None

    @property
    def progress(self) -> float | None:
        t = self.status.log_time if self.status.log_time is not None else self.latest_time
        if t is None or not self.end_time:
            return None
        return max(0.0, min(1.0, t / self.end_time))


def is_case(d: Path) -> bool:
    return (d / "system" / "controlDict").is_file()


def _time_names(case: Path):
    try:
        for e in os.scandir(case):
            if e.is_dir() and is_time_name(e.name):
                yield e.name
    except OSError:
        return


def discover(cfg: Config) -> list[tuple[Path, Root]]:
    depth = int(cfg.get("roots.scan_depth", 2))
    out: list[tuple[Path, Root]] = []
    seen: set[str] = set()

    def walk(d: Path, root: Root, level: int) -> None:
        try:
            key = str(d.resolve())
        except OSError:
            return
        if key in seen:
            return
        if is_case(d):
            seen.add(key)
            out.append((d, root))
            return
        if level >= depth:
            return
        try:
            entries = sorted(os.scandir(d), key=lambda e: e.name)
        except OSError:
            return
        for e in entries:
            if not e.is_dir(follow_symlinks=False):
                continue
            n = e.name
            if n.startswith(".") or n.startswith("processor") or n in SKIP_DIRS or is_time_name(n):
                continue
            walk(Path(e.path), root, level + 1)

    for root in cfg.roots:
        if root.path.is_dir():
            walk(root.path, root, 0)
    return out


def root_of(path: Path, cfg: Config) -> Root | None:
    try:
        rp = path.resolve()
    except OSError:
        rp = path
    best = None
    for r in cfg.roots:
        try:
            rr = r.path.resolve()
        except OSError:
            continue
        if rp == rr or rr in rp.parents:
            if best is None or len(str(rr)) > len(str(best.path)):
                best = r
    return best


def readonly_reason(path: Path, cfg: Config, running: bool = False) -> str:
    """Why the UI must not write into this case ('' when it may)."""
    try:
        rp = path.resolve()
    except OSError:
        rp = path
    for p in cfg.readonly_paths:
        try:
            pp = p.resolve()
        except OSError:
            pp = p
        if rp == pp or pp in rp.parents:
            return f"under the protected path {p}"
    ref = cfg.get("reference.case")
    if ref:
        try:
            if rp == expand(ref).resolve():
                return "the reference case"
        except OSError:
            pass
    r = root_of(path, cfg)
    if r is not None and r.readonly:
        return f"in the read-only root '{r.label}'"
    if running:
        return "running (a solver is using it)"
    return ""


def started_reason(case: Path, cfg: Config) -> str:
    """'' when the case has not run yet (one time directory, no solver log,
    no gpuFV run record, not decomposed), else why it has."""
    names = list(_time_names(case))
    if len(names) > 1:
        return f"it has already run ({len(names)} time directories)"
    sess = case / str(cfg.get("files.session_dir", "gpuFV/runs"))
    try:
        if sess.is_dir() and any(sess.iterdir()):
            return "it has already run (gpuFV run records)"
    except OSError:
        pass
    log = case / str(cfg.get("files.log", "log.gpuFVRun"))
    try:
        if log.stat().st_size > 0:
            return f"it has already run ({log.name})"
    except OSError:
        pass
    if any(case.glob("processor[0-9]*")):
        return "it is decomposed (processor directories)"
    return ""


def unsupported_files(case: Path, cfg: Config) -> list[str]:
    """Messages for files in the case that gpuFV does not support yet
    (config [[unsupported_files]]): gpuFV prints a warning and runs the case
    as if they were not there."""
    out = []
    for u in cfg.get("unsupported_files", []) or []:
        if isinstance(u, dict) and u.get("path") and (case / str(u["path"])).exists():
            out.append(str(u.get("message") or f"{u['path']} is not supported by gpuFV"))
    return out


def controldict_summary(case: Path) -> dict[str, str | None]:
    try:
        fd = FoamDict.from_file(case / "system" / "controlDict")
    except OSError:
        return {}
    keys = ("endTime", "writeInterval", "startFrom", "deltaT", "maxCo", "maxAlphaCo", "maxDeltaT", "writeFormat",
            "solver", "writeControl", "adjustTimeStep", "stopAt")
    return {k: fd.get(k) for k in keys}


def _launcher_exit(case: Path, cfg: Config) -> int | None:
    lines = read_tail_lines(case / str(cfg.get("files.launcher_log", "log.run")), 20, 8192)
    for line in reversed(lines):
        m = re.match(r"^exit (\d+)", line)
        if m:
            return int(m.group(1))
        if line.startswith("start "):
            return None
    return None


def case_status(case: Path, cfg: Config, procs: dict[Path, SolverProcess], patterns: LogPatterns,
                end_time: float | None = None) -> CaseStatus:
    try:
        key = case.resolve()
    except OSError:
        key = case
    proc = procs.get(key)
    log = case / str(cfg.get("files.log", "log.gpuFVRun"))
    tail = read_tail_lines(log, 400, 96 << 10) if log.exists() else []
    parser = LogParser(patterns)
    steps = parser.feed(tail)
    log_time = steps[-1].time if steps else (parser.cur.time if parser.cur else None)
    aw_on = aw.is_active(case)
    if aw_on and (proc is None or proc.window):
        # an active-window run: the times and the solver's log are those of the segment running (or the last one)
        seg_log = aw.follow_dir(case, log.name) / log.name
        if seg_log != log:
            parser = LogParser(patterns)
            steps = parser.feed(read_tail_lines(seg_log, 400, 96 << 10))
            log_time = steps[-1].time if steps else (parser.cur.time if parser.cur else log_time)
    if proc is not None:
        if proc.is_driver:
            return CaseStatus("running", f"PID {proc.pid} (active-window driver, between segments)", proc.pid,
                              log_time)
        if proc.window:
            return CaseStatus("running", f"PID {proc.pid} (active window, {proc.case.name})", proc.pid, log_time)
        return CaseStatus("running", f"PID {proc.pid}", proc.pid, log_time)
    if aw_on:
        plan = aw.parse(aw.read_log(case))
        if plan.end_reached:
            return CaseStatus("finished", "end time reached (active window)", None, log_time)
        if plan.last_kind == "failed":
            # the solver's own error line (its log was parsed above: the segment's, or the case's) says more than
            # the driver's "failed (5): <command>"
            errs = [f.line for f in parser.flagged if f.kind == "error"]
            return CaseStatus("failed", (errs[-1] if errs else f"active-window driver: solver failed: {plan.why}")
                              [:160], None, log_time)
        rc, last = aw.out_exit(case)
        if rc is not None and 0 < rc < 128 and plan.last_kind not in ("stopped", "early"):
            # a driver failure it logs only to its stdout (a segment that wrote nothing, a failed blockMesh)
            return CaseStatus("failed", f"active-window driver: exit {rc}" + (f": {last}" if last else "")[:140],
                              None, log_time)
        if plan.last_kind == "early" and plan.early_at is not None:
            return CaseStatus("stopped", f"active-window run ended early at t = {plan.early_at:.6g} s (no stop "
                              "requested; see the segment's log.gpuFVRun); Resume continues from the latest written "
                              "time", None, log_time)
        if not log.exists():
            return CaseStatus("stopped", "active-window run stopped (no driver running); Resume continues from the "
                              "latest written time", None, log_time)
    # gpuFV's own record of its process (status.json; gpuFV from 2026-10-16)
    status = ev.read_status(case, cfg)
    if status is not None and status.state in ("running", "paused"):
        rec = process_from_record(case, status.pid, status.get("host"))
        if rec is not None:
            t = status.get("time")
            return CaseStatus("running", f"PID {rec.pid} ({status.state}, gpuFV status.json)", rec.pid,
                              log_time if log_time is not None else (float(t) if isinstance(t, (int, float)) else None))
    marker = case / ".gpufv-ui-replay"
    if marker.exists():
        try:
            if time.time() - log.stat().st_mtime < 30:
                return CaseStatus("replay", "replaying a recorded log", None, log_time)
        except OSError:
            pass
    session = ev.latest_session(case, cfg)
    manifest = ev.read_manifest(session, cfg) if session else None
    result = (manifest or {}).get("result") or {}
    if not log.exists() and not manifest:
        # pre-processing logs (a case made by Setup > Geometry & mesh) are not a solver's
        others = sorted(p.name for p in case.glob("log.*") if p.name != log.name and p.name not in PREP_LOGS)
        n_times = sum(1 for _ in _time_names(case))
        if n_times > 1 or others:
            return CaseStatus("nolog", f"results from another solver ({', '.join(others[:3]) or 'no gpuFV log'})",
                              None, None)
        return CaseStatus("new", "no solver log", None, None)
    errors = [f.line for f in parser.flagged if f.kind == "error"]
    rc = _launcher_exit(case, cfg)
    if errors:
        return CaseStatus("failed", errors[-1][:160], None, log_time)
    if rc not in (None, 0):
        return CaseStatus("failed", f"launcher: exit {rc}", None, log_time)
    if isinstance(manifest, dict) and manifest.get("status") == "failed":
        return CaseStatus("failed", str(result.get("message", "run.json: failed"))[:160], None, log_time)
    reason = result.get("reason") if isinstance(result, dict) else None
    reached_end = (end_time is not None and log_time is not None and log_time >= end_time * (1 - 1e-9))
    if reason == "end_time" or (parser.finished and reached_end):
        return CaseStatus("finished", "end time reached", None, log_time)
    if reason == "stopped" or parser.interrupted:
        return CaseStatus("stopped", "stopped on request (fields written)", None, log_time)
    if parser.finished:
        return CaseStatus("stopped", "solver ended before the end time", None, log_time)
    if log.exists():
        extra = ""
        if status is not None and status.state in ("running", "paused"):
            extra = f"; gpuFV status.json still says {status.state} (last updated {status.age / 60:.0f} min ago)"
        return CaseStatus("stopped", f"no solver process and no end marker (killed or WSL stopped?){extra}", None,
                          log_time)
    return CaseStatus("unknown", "", None, log_time)


def case_info(case: Path, cfg: Config, procs: dict[Path, SolverProcess], patterns: LogPatterns,
              root: Root | None = None) -> CaseInfo:
    cd = controldict_summary(case)

    def num(k: str) -> float | None:
        v = cd.get(k)
        try:
            return float(v.split()[0]) if v else None
        except (ValueError, IndexError):
            return None

    end_time = num("endTime")
    st = case_status(case, cfg, procs, patterns, end_time)
    times = time_dirs(case)
    log = case / str(cfg.get("files.log", "log.gpuFVRun"))
    act = []
    for p in [log, case / str(cfg.get("files.launcher_log", "log.run"))] + [case / n for _, n in times[-1:]]:
        try:
            act.append(p.stat().st_mtime)
        except OSError:
            pass
    info = CaseInfo(case, root or root_of(case, cfg), st, end_time, num("writeInterval"), cd.get("startFrom"),
                    times, max(act) if act else None, readonly_reason(case, cfg, st.state == "running"),
                    has_solver_log(case, log.name))
    return info


def has_solver_log(case: Path, log_name: str = "log.gpuFVRun") -> bool:
    """The case has a solver log: <case>/<log_name>, or, for an active-window run, a segment's
    (activeWindow/w_<t>/<log_name>; the first one appears only once the driver has prepared that segment)."""
    return (case / log_name).exists() or (aw.is_active(case) and aw.has_solver_log(case, log_name))


_SIZE_CACHE: dict[str, tuple[float, int]] = {}


def disk_usage(path: Path, ttl: float = 120.0) -> int:
    """Bytes under path (cached; skips symlinks)."""
    key = str(path)
    now = time.time()
    hit = _SIZE_CACHE.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1]
    total = 0
    stack = [path]
    while stack:
        d = stack.pop()
        try:
            for e in os.scandir(d):
                try:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(Path(e.path))
                    elif e.is_file(follow_symlinks=False):
                        total += e.stat(follow_symlinks=False).st_size
                except OSError:
                    continue
        except OSError:
            continue
    _SIZE_CACHE[key] = (now, total)
    return total
