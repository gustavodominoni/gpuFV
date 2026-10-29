"""Finds running gpuFV solver processes by reading /proc (no psutil).

A process counts when its executable's basename equals config
gpufv.executable; its case is `-case <dir>` resolved against its cwd.

Active-window runs (tools/active_window.py): a segment's gpuFVRun works in
<case>/activeWindow/w_<t>/ and counts for <case>; the driver itself (a
python3 running active_window.py <case>) counts for <case> between its
segments, so the case shows as running and the GPU as taken.
"""

from __future__ import annotations

import os
import socket
import time
from dataclasses import dataclass
from pathlib import Path

from ..config import Config

_CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


@dataclass(frozen=True)
class SolverProcess:
    pid: int
    ppid: int
    case: Path | None
    cmdline: tuple[str, ...]
    exe: str
    started: float | None       # unix time

    @property
    def elapsed(self) -> float | None:
        return time.time() - self.started if self.started else None

    @property
    def is_driver(self) -> bool:
        """An active-window driver (python3 active_window.py), not a solver."""
        return self.exe == DRIVER

    @property
    def window(self) -> bool:
        """A segment's solver of an active-window run (its case is <case>/activeWindow/w_<t>)."""
        return self.case is not None and self.case.parent.name == "activeWindow" and self.case.name.startswith("w_")


DRIVER = "active_window.py"


def _boot_time() -> float | None:
    try:
        with open("/proc/stat") as f:
            for line in f:
                if line.startswith("btime"):
                    return float(line.split()[1])
    except OSError:
        pass
    return None


_BOOT = _boot_time()


def _read(pid: str) -> SolverProcess | None:
    base = f"/proc/{pid}"
    try:
        with open(f"{base}/cmdline", "rb") as f:
            argv = tuple(a.decode("utf-8", "replace") for a in f.read().split(b"\0") if a)
        cwd = os.readlink(f"{base}/cwd")
        with open(f"{base}/stat") as f:
            stat = f.read()
    except OSError:
        return None
    if not argv:
        return None
    rest = stat[stat.rfind(")") + 2:].split()
    ppid = int(rest[1]) if len(rest) > 1 else 0
    started = None
    if _BOOT is not None and len(rest) > 19:
        started = _BOOT + int(rest[19]) / _CLK_TCK
    case_arg = "."
    if "-case" in argv:
        k = argv.index("-case")
        if k + 1 < len(argv):
            case_arg = argv[k + 1]
    case = Path(os.path.normpath(os.path.join(cwd, case_arg)))
    return SolverProcess(int(pid), ppid, case, argv, argv[0], started)


def find_solver_processes(cfg: Config) -> list[SolverProcess]:
    exe = str(cfg.get("gpufv.executable", "gpuFVRun"))
    out: list[SolverProcess] = []
    try:
        pids = [p for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return out
    for pid in pids:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                head = f.read(4096)
        except OSError:
            continue
        arg0 = head.split(b"\0", 1)[0].decode("utf-8", "replace")
        if os.path.basename(arg0) != exe:
            continue
        p = _read(pid)
        if p is not None:
            out.append(p)
    return out


def _driver(pid: str, head: bytes) -> SolverProcess | None:
    """A python process running active_window.py <case> (its case: the first positional argument after the
    script, against its cwd); the bash -lc wrapper around it does not count (the script is inside one argument)."""
    argv = [a.decode("utf-8", "replace") for a in head.split(b"\0") if a]
    if not argv or not os.path.basename(argv[0]).startswith("python"):
        return None
    k = next((i for i, a in enumerate(argv) if os.path.basename(a) == DRIVER), None)
    if k is None or "--stop" in argv[k + 1:] or "--dry-run" in argv[k + 1:]:   # a stop request or a plan: no run
        return None
    case_arg = next((a for a in argv[k + 1:] if not a.startswith("-")), None)
    p = _read(pid)
    if p is None or case_arg is None:
        return None
    try:
        cwd = os.readlink(f"/proc/{pid}/cwd")
    except OSError:
        return None
    case = Path(os.path.normpath(os.path.join(cwd, os.path.expanduser(case_arg))))
    return SolverProcess(p.pid, p.ppid, case, p.cmdline, DRIVER, p.started)


def find_drivers() -> list[SolverProcess]:
    """Running active-window drivers."""
    out: list[SolverProcess] = []
    try:
        pids = [p for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return out
    for pid in pids:
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                head = f.read(4096)
        except OSError:
            continue
        if DRIVER.encode() not in head:
            continue
        d = _driver(pid, head)
        if d is not None:
            out.append(d)
    return out


def case_key(p: SolverProcess) -> Path | None:
    """The case a process counts for: a segment's solver counts for the full case."""
    c = p.case
    if c is None:
        return None
    if p.window:
        c = c.parent.parent
    try:
        return c.resolve()
    except OSError:
        return c


def processes_by_case(cfg: Config, drivers: bool = True) -> dict[Path, SolverProcess]:
    """Running solvers by case (a segment's solver under its full case), plus the active-window drivers of cases
    with no solver running (between two segments)."""
    out: dict[Path, SolverProcess] = {}
    for p in find_solver_processes(cfg):
        k = case_key(p)
        if k is not None:
            out[k] = p
    if drivers:
        for d in find_drivers():
            k = case_key(d)
            if k is not None and k not in out:
                out[k] = d
    return out


def driver_for(case: Path) -> SolverProcess | None:
    """The active-window driver running this case, if any."""
    try:
        rc = case.resolve()
    except OSError:
        rc = case
    return next((d for d in find_drivers() if case_key(d) == rc), None)


def pid_alive(pid: int) -> bool:
    return os.path.exists(f"/proc/{pid}")


def process_from_record(case: Path, pid: int | None, host: str | None) -> SolverProcess | None:
    """The solver process gpuFV recorded for a case (status.json or run.json
    'pid' and 'host', gpuFV from 2026-10-16), when it still runs on this
    machine and works on that case: found without matching the executable's
    name (e.g. a renamed or snapshot binary)."""
    if not pid or (host and host != socket.gethostname()) or not pid_alive(pid):
        return None
    p = _read(str(pid))
    if p is None or p.case is None:
        return None
    try:
        same = p.case.resolve() == case.resolve()
    except OSError:
        same = p.case == case
    return p if same else None
