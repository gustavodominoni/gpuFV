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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import Config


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

    @classmethod
    def from_json(cls, e: dict[str, Any]) -> "StepEvent | None":
        try:
            t = float(e["time"])
        except (KeyError, TypeError, ValueError):
            return None
        solver = e.get("solver") if isinstance(e.get("solver"), dict) else {}

        def num(d: dict[str, Any], k: str) -> float | None:
            v = d.get(k)
            return float(v) if isinstance(v, (int, float)) else None

        def integer(k: str) -> int | None:
            v = e.get(k)
            return int(v) if isinstance(v, (int, float)) else None

        return cls(t, integer("time_index"), integer("steps_done"), num(e, "delta_t"), num(e, "wall_time"),
                   num(e, "wall_step"), num(solver, "courant_max"), num(solver, "alpha_courant_max"))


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


def sample_step_events(path: Path, n: int, chunk: int = 4096) -> list[StepEvent]:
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
