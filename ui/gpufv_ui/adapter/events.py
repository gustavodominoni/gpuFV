"""gpuFV's machine-readable run outputs, read tolerantly.

<case>/gpuFV/runs/<id>/events.jsonl (schemas/events.json) and run.json
(schemas/run.json). Every reader returns None or empty data when a file or
field is missing or malformed; unknown event types and fields are ignored.
Only the first and last lines and evenly spaced samples of events.jsonl are
read, so files of hundreds of MB cost a few seeks.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import Config


def _num(d: Any, k: str) -> float | None:
    v = d.get(k) if isinstance(d, dict) else None
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


@dataclass
class StepEvent:
    time: float
    time_index: int | None
    steps_done: int | None
    delta_t: float | None
    wall_time: float | None
    wall_step: float | None
    courant_max: float | None = None
    alpha_courant_max: float | None = None
    # gpuFV's per-step solve record (step event "solver": "solves",
    # "epsilon1", "phase1"; gpuFV from 2026-10-16): initial residuals of the
    # first and final solve of each field, epsilon-loop and volume values.
    # Empty/None for older runs.
    initial: dict[str, float] = field(default_factory=dict)        # field -> first solve's initial residual
    final_initial: dict[str, float] = field(default_factory=dict)  # field -> last solve's initial residual
    iterations: dict[str, int] = field(default_factory=dict)       # field -> total iterations of the step
    eps_iterations: int | None = None
    eps_max: float | None = None
    eps_mean: float | None = None
    vol_fraction: float | None = None
    alpha_min: float | None = None
    alpha_max: float | None = None

    @property
    def has_residuals(self) -> bool:
        return bool(self.initial)

    @classmethod
    def from_json(cls, e: dict[str, Any]) -> "StepEvent | None":
        try:
            t = float(e["time"])
        except (KeyError, TypeError, ValueError):
            return None
        solver = e.get("solver") if isinstance(e.get("solver"), dict) else {}

        def integer(k: str) -> int | None:
            v = e.get(k)
            return int(v) if isinstance(v, (int, float)) else None

        s = cls(t, integer("time_index"), integer("steps_done"), _num(e, "delta_t"), _num(e, "wall_time"),
                _num(e, "wall_step"), _num(solver, "courant_max"), _num(solver, "alpha_courant_max"))
        solves = solver.get("solves")
        if isinstance(solves, dict):
            for f, v in solves.items():
                if not isinstance(v, dict):
                    continue
                a, b = _num(v.get("first"), "initial"), _num(v.get("last"), "initial")
                if a is not None:
                    s.initial[str(f)] = a
                if b is not None:
                    s.final_initial[str(f)] = b
                it = _num(v, "iterations")
                if it is not None:
                    s.iterations[str(f)] = int(it)
        eps = solver.get("epsilon1")
        if isinstance(eps, dict):
            it = _num(eps, "iterations")
            s.eps_iterations = int(it) if it is not None else None
            s.eps_max, s.eps_mean = _num(eps, "max_residual"), _num(eps, "mean_residual")
        ph = solver.get("phase1")
        if isinstance(ph, dict):
            s.vol_fraction, s.alpha_min, s.alpha_max = _num(ph, "volume_fraction"), _num(ph, "min"), _num(ph, "max")
        return s


def _loads(line: bytes | str) -> dict[str, Any] | None:
    try:
        v = json.loads(line)
    except (ValueError, UnicodeDecodeError):
        return None
    return v if isinstance(v, dict) else None


def session_dirs(case: Path, cfg: Config) -> list[Path]:
    """Run record directories, oldest first (ids are YYYYMMDD-HHMMSS[-n])."""
    d = case / str(cfg.get("files.session_dir", "gpuFV/runs"))
    try:
        return sorted((p for p in d.iterdir() if p.is_dir()), key=lambda p: p.name)
    except OSError:
        return []


def latest_session(case: Path, cfg: Config) -> Path | None:
    dirs = session_dirs(case, cfg)
    return dirs[-1] if dirs else None


def read_manifest(session: Path, cfg: Config) -> dict[str, Any] | None:
    p = session / str(cfg.get("files.manifest", "run.json"))
    try:
        return _loads(p.read_bytes())
    except OSError:
        return None


def events_path(session: Path, cfg: Config) -> Path:
    return session / str(cfg.get("files.events", "events.jsonl"))


@dataclass
class StatusFile:
    """<case>/gpuFV/status.json (schemas/status.json), rewritten by gpuFV at
    every state change and at most every interval_seconds while running."""
    data: dict[str, Any]
    age: float                      # seconds since the file was written (its mtime)

    def get(self, k: str, default: Any = None) -> Any:
        return self.data.get(k, default)

    @property
    def state(self) -> str:
        return str(self.data.get("state", ""))

    @property
    def pid(self) -> int | None:
        v = self.data.get("pid")
        return int(v) if isinstance(v, (int, float)) else None

    @property
    def interval(self) -> float:
        v = _num(self.data, "interval_seconds")
        return v if v is not None and v >= 0 else 5.0

    @property
    def stale(self) -> bool:
        """A running/paused state that has not been rewritten for well over
        its interval: the process probably ended without finishing."""
        return self.state in ("running", "paused") and self.age > max(30.0, 4 * self.interval)


def read_status(case: Path, cfg: Config) -> StatusFile | None:
    p = case / str(cfg.get("files.status", "gpuFV/status.json"))
    try:
        st = p.stat()
        d = _loads(p.read_bytes())
    except OSError:
        return None
    if not d or d.get("schema") != "gpufv.status/1":
        return None
    return StatusFile(d, max(0.0, time.time() - st.st_mtime))


def effective_options(manifest: dict[str, Any] | None) -> dict[str, str]:
    """run.json 'options' and 'binaries' flattened for display/comparison
    (gpuFV from 2026-10-16; empty for older runs): env GPUFV_* as set,
    resolved values, session options, binary paths."""
    out: dict[str, str] = {}
    if not isinstance(manifest, dict):
        return out
    opts = manifest.get("options") if isinstance(manifest.get("options"), dict) else {}
    for k, v in sorted((opts.get("env") or {}).items()):
        out[f"env {k}"] = str(v)
    for k, v in (opts.get("resolved") or {}).items():
        out[f"resolved {k}"] = " x ".join(str(x) for x in v) if isinstance(v, list) else str(v)
    for k, v in (opts.get("session") or {}).items():
        out[f"session {k}"] = str(v).lower() if isinstance(v, bool) else str(v)
    bins = manifest.get("binaries") if isinstance(manifest.get("binaries"), dict) else {}
    for k in ("executable", "session_library", "core_library", "git"):
        if bins.get(k):
            out[f"binary {k}"] = str(bins[k])
    proc = manifest.get("process") if isinstance(manifest.get("process"), dict) else {}
    if proc:
        out["process"] = f"PID {proc.get('pid', '?')} on {proc.get('host', '?')}"
        if isinstance(proc.get("command_line"), list):
            out["command line"] = " ".join(str(a) for a in proc["command_line"])
    return out


def _lines_at(path: Path, offset: int, nbytes: int) -> list[bytes]:
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read(nbytes)
    parts = data.split(b"\n")
    if offset > 0:
        parts = parts[1:]          # partial first line
    if parts and not data.endswith(b"\n"):
        parts = parts[:-1]         # partial last line
    return [p for p in parts if p.strip()]


def first_events(path: Path, types: set[str], nbytes: int = 1 << 20) -> dict[str, dict[str, Any]]:
    """The first event of each requested type within the first nbytes."""
    out: dict[str, dict[str, Any]] = {}
    try:
        for line in _lines_at(path, 0, nbytes):
            if b'"type"' not in line:
                continue
            e = _loads(line)
            if e and e.get("type") in types and e["type"] not in out:
                out[e["type"]] = e
                if len(out) == len(types):
                    break
    except OSError:
        pass
    return out


def last_events(path: Path, nbytes: int = 64 << 10) -> list[dict[str, Any]]:
    try:
        size = os.path.getsize(path)
        lines = _lines_at(path, max(0, size - nbytes), nbytes)
    except OSError:
        return []
    return [e for e in (_loads(x) for x in lines) if e]


def sample_step_events(path: Path, n: int, chunk: int = 16384) -> list[StepEvent]:
    """About n step events spread evenly over the file."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return []
    out: list[StepEvent] = []
    last_t: float | None = None
    for i in range(n):
        off = int(size * i / n)
        try:
            lines = _lines_at(path, off, chunk)
        except OSError:
            break
        for line in lines:
            if b'"step"' not in line:
                continue
            e = _loads(line)
            if not e or e.get("type") != "step":
                continue
            s = StepEvent.from_json(e)
            if s and (last_t is None or s.time > last_t):
                out.append(s)
                last_t = s.time
            break
    return out


@dataclass
class EventsSummary:
    session: Path
    run_id: str
    first_step: StepEvent | None
    last_step: StepEvent | None
    run_started: dict[str, Any] | None
    run_finished: dict[str, Any] | None
    last_state: str | None
    errors: list[dict[str, Any]]
    end_time: float | None
    size: int

    @property
    def avg_seconds_per_step(self) -> float | None:
        """True average from step timestamps (not gpuFV's moving average)."""
        a, b = self.first_step, self.last_step
        if not a or not b or a.wall_time is None or b.wall_time is None:
            return None
        da = (b.steps_done or 0) - (a.steps_done or 0)
        if da <= 0:
            return None
        # a.wall_time is the end of step a: (b - a) covers the da steps after it
        return (b.wall_time - a.wall_time) / da


def summarize(session: Path, cfg: Config) -> EventsSummary | None:
    path = events_path(session, cfg)
    if not path.exists():
        return None
    try:
        size = path.stat().st_size
    except OSError:
        return None
    firsts = first_events(path, {"run_started", "step", "case_loaded"})
    lasts = last_events(path)
    last_step = None
    last_state = None
    finished = None
    errors: list[dict[str, Any]] = []
    for e in lasts:
        t = e.get("type")
        if t == "step":
            last_step = StepEvent.from_json(e) or last_step
        elif t == "state":
            last_state = str(e.get("to"))
        elif t == "run_finished":
            finished = e
        elif t == "error":
            errors.append(e)
    started = firsts.get("run_started")
    end_time = None
    if started and isinstance(started.get("end_time"), (int, float)):
        end_time = float(started["end_time"])
    cl = firsts.get("case_loaded") or {}
    if end_time is None and isinstance(cl.get("case"), dict):
        v = cl["case"].get("end_time")
        end_time = float(v) if isinstance(v, (int, float)) else None
    first_step = StepEvent.from_json(firsts["step"]) if "step" in firsts else None
    return EventsSummary(session, session.name, first_step, last_step, started, finished, last_state, errors,
                         end_time, size)
