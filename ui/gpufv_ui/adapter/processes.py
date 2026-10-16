"""Finds running gpuFV solver processes by reading /proc (no psutil).

A process counts when its executable's basename equals config
gpufv.executable; its case is `-case <dir>` resolved against its cwd.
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


def processes_by_case(cfg: Config) -> dict[Path, SolverProcess]:
    out: dict[Path, SolverProcess] = {}
    for p in find_solver_processes(cfg):
        if p.case is not None:
            try:
                out[p.case.resolve()] = p
            except OSError:
                out[p.case] = p
    return out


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
