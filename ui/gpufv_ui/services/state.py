"""Shared application state and the background loops that feed it.

One instance per server. Browser pages only read from it (and ask it to
act); all file and process work happens here, in worker threads, at a low
rate and only while a browser is connected.
"""

from __future__ import annotations

import asyncio
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from ..adapter import active_window as aw
from ..adapter import cases as cs
from ..adapter.gpu import GpuSample, poll_period, query_gpu
from ..adapter.launcher import ActionResult, aw_stop_tick
from ..adapter.logparse import LogPatterns
from ..adapter.processes import SolverProcess, process_from_record, processes_by_case
from ..config import Config
from .cooling import CoolingWatcher
from .monitor import MonitorRegistry
from .runqueue import RunQueue


@dataclass
class Message:
    seq: int
    t: float
    level: str          # info | warning | error | command
    text: str


@dataclass
class Notice:
    seq: int
    t: float
    case: str
    state: str
    text: str


class AppState:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.patterns = LogPatterns(cfg.get("log.patterns", {}), cfg.get("log.header", {}))
        self.monitors = MonitorRegistry(cfg, self.patterns)
        self.queue = RunQueue()
        self.procs: dict[Path, SolverProcess] = {}
        self.procs_at = 0.0
        self.gpu: deque[GpuSample] = deque(maxlen=720)
        self.cases: list[cs.CaseInfo] = []
        self.cases_at = 0.0
        self.cases_lock = threading.Lock()
        self._info_cache: dict[str, tuple[tuple, cs.CaseInfo, float]] = {}
        self.messages: deque[Message] = deque(maxlen=500)
        self.notices: deque[Notice] = deque(maxlen=100)
        self._seq = 0
        self._last_states: dict[str, str] = {}
        self.clients = 0
        self.started = time.time()
        self.git_commit = ""
        self.replay_case: Path | None = None
        self.cooling = CoolingWatcher(cfg, self.message)
        for w in cfg.warnings + [f"bad log pattern {b}" for b in self.patterns.bad]:
            self.message("warning", w)

    # -- messages --------------------------------------------------------------
    def _next(self) -> int:
        self._seq += 1
        return self._seq

    def message(self, level: str, text: str) -> None:
        self.messages.append(Message(self._next(), time.time(), level, text))

    def record(self, res: ActionResult) -> None:
        self.message("info" if res.ok else "error", res.message)
        for c in res.commands:
            self.message("command", c)

    # -- refreshers (worker threads) ------------------------------------------------
    def refresh_procs(self) -> dict[Path, SolverProcess]:
        self.procs = processes_by_case(self.cfg)
        self.procs_at = time.time()
        return self.procs

    def refresh_cases(self) -> list[cs.CaseInfo]:
        procs = self.refresh_procs()
        found = cs.discover(self.cfg)
        # include the replay case and the cases of running processes outside the roots
        extra = [p for p in procs if not any(str(p) == str(c.resolve()) for c, _ in found)]
        if self.replay_case is not None:
            extra.append(self.replay_case)
        infos: list[cs.CaseInfo] = []
        for path, root in found + [(p, None) for p in extra if cs.is_case(p)]:
            sig = self._signature(path, procs)
            hit = self._info_cache.get(str(path))
            # unchanged files and no live state: reuse (most cases are static)
            if hit and hit[0] == sig and hit[1].status.state not in ("running", "replay") \
                    and time.time() - hit[2] < 600:
                infos.append(hit[1])
                continue
            info = cs.case_info(path, self.cfg, procs, self.patterns, root)
            self._info_cache[str(path)] = (sig, info, time.time())
            infos.append(info)
            # a process found through gpuFV's status.json (not by the executable's name): Stop, the
            # queue and the one-GPU check see it too
            if info.status.state == "running" and info.status.pid:
                try:
                    key = path.resolve()
                except OSError:
                    key = path
                if key not in procs:
                    rec = process_from_record(path, info.status.pid, None)
                    if rec is not None:
                        procs[key] = rec
        with self.cases_lock:
            self.cases = infos
            self.cases_at = time.time()
        self._detect_transitions(infos)
        return infos

    def _signature(self, path: Path, procs: dict[Path, SolverProcess]) -> tuple:
        sig: list = []
        for p in (path, path / str(self.cfg.get("files.log")), path / str(self.cfg.get("files.launcher_log")),
                  path / "system" / "controlDict", path / str(self.cfg.get("files.session_dir"))):
            try:
                st = p.stat()
                sig.append((st.st_mtime_ns, st.st_size))
            except OSError:
                sig.append(None)
        try:
            sig.append(procs.get(path.resolve()).pid if procs.get(path.resolve()) else None)
        except OSError:
            sig.append(None)
        # active-window runs: a segment's log (activeWindow/w_<t>/) changes none of the stats above
        sig.append((path / aw.WORK_DIR).is_dir() and cs.has_solver_log(path, str(self.cfg.get("files.log"))))
        return tuple(sig)

    def _detect_transitions(self, infos: list[cs.CaseInfo]) -> None:
        for c in infos:
            key = str(c.path)
            prev = self._last_states.get(key)
            now = c.status.state
            if prev in ("running", "replay") and now in ("finished", "stopped", "failed"):
                text = f"{c.name}: {c.status.label.lower()}" + (f" ({c.status.detail})" if c.status.detail else "")
                self.notices.append(Notice(self._next(), time.time(), key, now, text))
                self.message("warning" if now == "failed" else "info", text)
            self._last_states[key] = now

    def case_info(self, path: Path) -> cs.CaseInfo | None:
        try:
            rp = path.resolve()
        except OSError:
            rp = path
        with self.cases_lock:
            for c in self.cases:
                if c.path == path or c.path.resolve() == rp:
                    return c
        if cs.is_case(path):
            return cs.case_info(path, self.cfg, self.procs, self.patterns)
        return None

    def proc_for(self, path: Path) -> SolverProcess | None:
        try:
            return self.procs.get(path.resolve())
        except OSError:
            return None

    def default_case(self) -> Path | None:
        if self.replay_case is not None:
            return self.replay_case
        if self.procs:
            return next(iter(self.procs))
        with self.cases_lock:
            cands = [c for c in self.cases if c.has_log and not c.readonly_reason.startswith("under")]
            cands.sort(key=lambda c: c.last_activity or 0, reverse=True)
            return cands[0].path if cands else (self.cases[0].path if self.cases else None)

    def refresh_git(self) -> str:
        cmd = str(self.cfg.get("gpufv.git_commit_command", "")).format(root=shlex.quote(str(self.cfg.gpufv_root)))
        try:
            r = subprocess.run(shlex.split(cmd), capture_output=True, text=True, timeout=5, check=False)
            self.git_commit = r.stdout.strip() or "unknown"
        except (OSError, subprocess.TimeoutExpired):
            self.git_commit = "unknown"
        return self.git_commit

    def aw_stop_ticks(self) -> None:
        """The next step of each active-window stop in progress (activeWindow/ui_stop.json; launcher.aw_stop_tick).
        Not in dry-run mode (a test UI must not act on another UI's stop)."""
        if self.cfg.dry_run:
            return
        with self.cases_lock:
            paths = [c.path for c in self.cases]
        for p in paths:
            if (p / aw.WORK_DIR / aw.STOP_FILE).is_file():
                res = aw_stop_tick(p, self.cfg)
                if res is not None and res.ok:
                    self.message("info", f"{p.name}: {res.message}")

    # -- background loops -----------------------------------------------------------
    def gpu_period(self) -> float:
        """Seconds between nvidia-smi samples; <= 0: no polling."""
        return poll_period(float(self.cfg.get("server.gpu_poll_seconds", 15.0)))

    async def run_loops(self) -> None:
        refresh = float(self.cfg.get("server.refresh_seconds", 3.0))
        # nvidia-smi: <= 0 = off (GPUFV_UI_GPU_POLL overrides); a call returns within its deadline even when
        # nvidia-smi hangs in the driver, and none starts while an earlier one has not returned (adapter/gpu.py)
        gpu_every = self.gpu_period()
        queue_every = float(self.cfg.get("launch.queue_poll_seconds", 15.0))
        cooling_every = float(self.cfg.get("cooling.poll_seconds", 20.0))
        await asyncio.to_thread(self.refresh_git)
        await asyncio.to_thread(self.refresh_cases)
        last_gpu = last_cases = last_queue = last_cooling = 0.0
        while True:
            t0 = time.time()
            try:
                if self.clients > 0:
                    await asyncio.to_thread(self.refresh_procs)
                    await asyncio.to_thread(self.monitors.poll_active)
                    if gpu_every > 0 and t0 - last_gpu >= gpu_every:
                        last_gpu = t0
                        self.gpu.append(await asyncio.to_thread(query_gpu))
                if t0 - last_cases >= (30.0 if self.clients > 0 else 120.0):
                    last_cases = t0
                    await asyncio.to_thread(self.refresh_cases)
                # active-window stops in progress: their next step (with or without a browser)
                await asyncio.to_thread(self.aw_stop_ticks)
                if t0 - last_cooling >= cooling_every:
                    # cooling mode: with or without a browser (it stops and resumes runs)
                    last_cooling = t0
                    with self.cases_lock:
                        paths = [c.path for c in self.cases]
                    await asyncio.to_thread(self.cooling.tick, paths)
                if t0 - last_queue >= queue_every and self.queue.auto_start and not self.cooling.holds_gpu():
                    # (a cooling-mode restart keeps the GPU between its stop and its resume)
                    last_queue = t0
                    procs = await asyncio.to_thread(self.refresh_procs)
                    res = self.queue.tick(self.cfg, procs, self.cfg.dry_run)
                    if res is not None:
                        self.record(res)
            except Exception as e:   # keep the loop alive whatever happens
                self.message("error", f"background loop: {type(e).__name__}: {e}")
            await asyncio.sleep(max(0.5, refresh - (time.time() - t0)))

    # -- health -------------------------------------------------------------------
    def health(self) -> list[tuple[str, str, str]]:
        """(check, state ok|warn|fail, detail)."""
        out: list[tuple[str, str, str]] = []
        root = self.cfg.gpufv_root
        out.append(("gpuFV root", "ok" if root.is_dir() else "fail", str(root)))
        env = self.cfg.path_of("gpufv.env_script")
        out.append(("Environment script", "ok" if env.is_file() else "fail", str(env)))
        exe = str(self.cfg.get("gpufv.executable", "gpuFVRun"))
        builds = sorted((root / "platforms").glob(f"*/bin/{exe}")) if root.is_dir() else []
        out.append(("gpuFV build", "ok" if builds else "fail",
                    ", ".join(str(b) for b in builds) or f"no platforms/*/bin/{exe}"))
        out.append(("gpuFV git commit", "ok" if self.git_commit not in ("", "unknown") else "warn",
                    self.git_commit or "unknown"))
        g = self.gpu[-1] if self.gpu else None
        if self.gpu_period() <= 0:
            out.append(("GPU", "ok", "nvidia-smi polling is off (GPUFV_UI_GPU_POLL / server.gpu_poll_seconds)"))
        elif g is None:
            out.append(("GPU", "warn", "no nvidia-smi sample yet"))
        elif g.ok:
            out.append(("GPU", "ok", f"{g.name}, driver {g.driver}"))
        else:
            out.append(("GPU", "fail", g.error))
        if self.procs:
            for p in self.procs.values():
                out.append(("Solver process", "warn", f"PID {p.pid} is using the GPU: {p.case}"))
        else:
            out.append(("Solver process", "ok", "no gpuFVRun running: the GPU is free"))
        for label, path in (("Disk (runs)", self.cfg.path_of("roots.new_runs_dir")), ("Disk (home)", Path.home())):
            try:
                du = shutil.disk_usage(path if path.exists() else Path.home())
                free_gb = du.free / 1e9
                out.append((label, "ok" if free_gb > 50 else ("warn" if free_gb > 10 else "fail"),
                            f"{free_gb:,.0f} GB free of {du.total / 1e9:,.0f} GB"))
            except OSError as e:
                out.append((label, "warn", str(e)))
        try:
            mem = {k: int(v.split()[0]) for k, v in
                   (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line)}
            avail = mem.get("MemAvailable", 0) / 1024 / 1024
            out.append(("WSL memory", "ok" if avail > 1.5 else "warn",
                        f"{avail:.1f} GiB available of {mem.get('MemTotal', 0) / 1024 / 1024:.1f} GiB"))
        except (OSError, ValueError):
            pass
        interop = Path("/proc/sys/fs/binfmt_misc/WSLInterop").exists() and shutil.which("powershell.exe")
        out.append(("Windows interop", "ok" if interop else "warn",
                    "powershell.exe/explorer.exe reachable" if interop else "not available: ParaView button and "
                    "the windows_hidden launch mode will not work"))
        out.append(("Launch mode", "warn" if self.cfg.dry_run else "ok",
                    ("DRY RUN: actions only print commands" if self.cfg.dry_run else "live")
                    + f"; detach mode {self.cfg.get('launch.mode')}; stop by {self.cfg.get('launch.stop_method')}"))
        out.append(("UI Python", "ok", sys.version.split()[0]))
        return out


_STATE: AppState | None = None


def get_state() -> AppState:
    if _STATE is None:
        raise RuntimeError("state not initialised")
    return _STATE


def init_state(cfg: Config) -> AppState:
    global _STATE
    _STATE = AppState(cfg)
    return _STATE
