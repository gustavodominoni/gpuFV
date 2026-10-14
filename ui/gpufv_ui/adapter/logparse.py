"""Incremental, pattern-driven parser of the OpenFOAM-format solver log.

All line patterns come from config.toml [log.patterns]; a step starts at the
"time" line and ends at the "execution" line (Courant and deltaT lines just
before "Time =" belong to the step that follows). Lines matching no pattern
are ignored, so new or changed log output never breaks the parser: at worst
a series goes empty.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path


def _f(s: str | None) -> float | None:
    if s is None:
        return None
    try:
        return float(s.rstrip(",;s"))
    except ValueError:
        return None


@dataclass
class Solve:
    initial: float | None
    final: float | None
    iterations: int
    solver: str = ""


@dataclass
class StepRecord:
    time: float
    index: int | None = None           # absolute step number in the log (1-based) when known
    delta_t: float | None = None
    co_mean: float | None = None
    co_max: float | None = None
    ico_mean: float | None = None
    ico_max: float | None = None
    solves: dict[str, list[Solve]] = field(default_factory=dict)
    eps_iterations: int | None = None
    eps_mean: float | None = None
    eps_max: float | None = None
    vol_fraction: float | None = None
    alpha_min: float | None = None
    alpha_max: float | None = None
    cont_local: float | None = None
    cont_global: float | None = None
    cont_cumulative: float | None = None
    exec_time: float | None = None
    clock_time: float | None = None
    wall_step: float | None = None     # exec_time difference to the previous step
    segment: int = 0                   # "Starting time loop" lines seen before it (process restarts)

    def first_initial(self, field_name: str) -> float | None:
        s = self.solves.get(field_name)
        return s[0].initial if s else None

    def iterations(self, field_name: str) -> int | None:
        s = self.solves.get(field_name)
        return sum(x.iterations for x in s) if s else None


@dataclass
class Flagged:
    kind: str          # "error" | "warning"
    line: str


class LogPatterns:
    KEYS = ("courant", "interface_courant", "delta_t", "time", "solve", "epsilon", "volume_fraction",
            "continuity", "execution", "loop_start", "finished", "interrupted", "error", "warning")

    def __init__(self, patterns: dict[str, str], header: dict[str, str] | None = None) -> None:
        self.bad: list[str] = []
        self.rx: dict[str, re.Pattern[str] | None] = {}
        for k in self.KEYS:
            self.rx[k] = self._compile(k, patterns.get(k))
        self.header: dict[str, re.Pattern[str]] = {}
        for k, p in (header or {}).items():
            c = self._compile(f"header.{k}", p)
            if c is not None:
                self.header[k] = c

    def _compile(self, name: str, p: str | None) -> re.Pattern[str] | None:
        if not p:
            return None
        try:
            return re.compile(p)
        except re.error as e:
            self.bad.append(f"{name}: {e}")
            return None

    def m(self, key: str, line: str) -> re.Match[str] | None:
        rx = self.rx.get(key)
        return rx.search(line) if rx is not None else None


class LogParser:
    """Feed lines in order; completed steps come back from feed()."""

    def __init__(self, patterns: LogPatterns, first_index: int | None = None) -> None:
        self.p = patterns
        self.next_index = first_index          # absolute index of the next step, if known
        self.cur: StepRecord | None = None
        self.pending: dict[str, float | None] = {}
        self.last_exec: float | None = None
        self.header: dict[str, str] = {}
        self.flagged: list[Flagged] = []
        self.finished = False
        self.interrupted = False
        self.loop_starts = 0                   # "Starting time loop" lines seen
        self.lines_seen = 0
        self.steps_seen = 0

    def _start(self, t: float) -> None:
        if self.cur is not None:
            self._finish()
        rec = StepRecord(time=t, segment=self.loop_starts)
        rec.delta_t = self.pending.get("delta_t")
        rec.co_mean = self.pending.get("co_mean")
        rec.co_max = self.pending.get("co_max")
        rec.ico_mean = self.pending.get("ico_mean")
        rec.ico_max = self.pending.get("ico_max")
        self.pending = {}
        if self.next_index is not None:
            rec.index = self.next_index
            self.next_index += 1
        self.cur = rec
        self.steps_seen += 1

    def _finish(self) -> StepRecord | None:
        rec, self.cur = self.cur, None
        if rec is None:
            return None
        self._done.append(rec)
        return rec

    def feed(self, lines: Iterable[str]) -> list[StepRecord]:
        self._done: list[StepRecord] = []
        p = self.p
        for raw in lines:
            line = raw.rstrip("\r\n")
            self.lines_seen += 1
            if not line:
                continue
            # Most frequent lines first
            if (m := p.m("solve", line)):
                if self.cur is not None:
                    d = m.groupdict()
                    self.cur.solves.setdefault(d["field"], []).append(
                        Solve(_f(d.get("initial")), _f(d.get("final")), int(d.get("iterations") or 0),
                              d.get("solver") or ""))
                continue
            if (m := p.m("time", line)):
                t = _f(m.group("value"))
                if t is not None:
                    self.finished = False
                    self.interrupted = False
                    self._start(t)
                continue
            if (m := p.m("execution", line)):
                ex = _f(m.group("exec"))
                if self.cur is not None:
                    self.cur.exec_time = ex
                    self.cur.clock_time = _f(m.groupdict().get("clock"))
                    if ex is not None and self.last_exec is not None and ex >= self.last_exec:
                        self.cur.wall_step = ex - self.last_exec
                    self._finish()
                if ex is not None:
                    self.last_exec = ex
                continue
            if (m := p.m("volume_fraction", line)):
                if self.cur is not None:
                    self.cur.vol_fraction = _f(m.group("fraction"))
                    self.cur.alpha_min = _f(m.group("min"))
                    self.cur.alpha_max = _f(m.group("max"))
                continue
            if (m := p.m("interface_courant", line)):
                self.pending["ico_mean"] = _f(m.group("mean"))
                self.pending["ico_max"] = _f(m.group("max"))
                continue
            if (m := p.m("courant", line)):
                self.pending["co_mean"] = _f(m.group("mean"))
                self.pending["co_max"] = _f(m.group("max"))
                continue
            if (m := p.m("delta_t", line)):
                self.pending["delta_t"] = _f(m.group("value"))
                continue
            if (m := p.m("epsilon", line)):
                if self.cur is not None:
                    self.cur.eps_iterations = int(m.group("iterations"))
                    self.cur.eps_mean = _f(m.group("mean"))
                    self.cur.eps_max = _f(m.group("max"))
                continue
            if (m := p.m("continuity", line)):
                if self.cur is not None:
                    d = m.groupdict()
                    self.cur.cont_local = _f(d.get("local"))
                    self.cur.cont_global = _f(d.get("global"))
                    if d.get("cumulative"):
                        self.cur.cont_cumulative = _f(d.get("cumulative"))
                continue
            if p.m("loop_start", line):
                self.loop_starts += 1
                self.last_exec = None      # a new process: ExecutionTime restarts
                continue
            if p.m("error", line):
                self.flagged.append(Flagged("error", line))
                continue
            if p.m("warning", line):
                self.flagged.append(Flagged("warning", line))
                continue
            if p.m("interrupted", line):
                self.interrupted = True
                continue
            if p.m("finished", line):
                self.finished = True
                if self.cur is not None:
                    self._finish()
                continue
            if self.cur is None:
                # header lines (between steps only; a resumed run's newer header wins)
                for k, rx in p.header.items():
                    hm = rx.search(line)
                    if hm:
                        self.header[k] = (hm.groupdict().get("value") or hm.group(0)).strip()
                        break
        if len(self.flagged) > 500:
            del self.flagged[:-500]
        return self._done


class LogTail:
    """Incremental reader that remembers its offset; survives truncation and
    file replacement (resets), and caps each read so a large backlog is
    consumed over several polls."""

    def __init__(self, path: Path, initial_tail_bytes: int = 6_000_000, max_read: int = 16_000_000) -> None:
        self.path = Path(path)
        self.initial_tail_bytes = initial_tail_bytes
        self.max_read = max_read
        self.offset: int | None = None
        self.start_offset = 0          # where reading began (line start)
        self.inode: int | None = None
        self.partial = b""
        self.resets = 0

    def size(self) -> int:
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    def read_new(self) -> list[str]:
        try:
            st = self.path.stat()
        except OSError:
            return []
        lines: list[str] = []
        with open(self.path, "rb") as f:
            if self.offset is None or st.st_ino != self.inode or st.st_size < self.offset:
                if self.offset is not None:
                    self.resets += 1
                self.inode = st.st_ino
                start = max(0, st.st_size - self.initial_tail_bytes)
                self.partial = b""
                if start > 0:
                    f.seek(start - 1)
                    head = f.read(1 << 16)
                    nl = head.find(b"\n")
                    start = start - 1 + nl + 1 if nl >= 0 else st.st_size
                self.offset = self.start_offset = start
            if st.st_size <= self.offset:
                return []
            f.seek(self.offset)
            data = f.read(min(st.st_size - self.offset, self.max_read))
        self.offset += len(data)
        data = self.partial + data
        cut = data.rfind(b"\n")
        if cut < 0:
            self.partial = data
            return []
        self.partial = data[cut + 1:]
        text = data[:cut].decode("utf-8", errors="replace")
        lines = text.split("\n")
        return lines

    @property
    def caught_up(self) -> bool:
        return self.offset is not None and self.offset >= self.size()


@dataclass
class MarkerScan:
    end: int
    steps: int                      # step markers before `end`
    loop_offsets: list[tuple[int, int]]   # (offset, steps before it) of each loop start


def scan_markers(path: Path, end: int, step: bytes, loop: bytes, chunk: int = 8 << 20,
                 should_stop: Callable[[], bool] | None = None) -> MarkerScan:
    """Counts step markers in [0, end) with a chunked bytes.count (fast, low
    memory) and records where each time loop started."""
    total = 0
    loops: list[tuple[int, int]] = []
    keep = max(len(step), len(loop)) - 1
    with open(path, "rb") as f:
        pos = 0
        carry = b""
        while pos < end:
            if should_stop and should_stop():
                break
            buf = f.read(min(chunk, end - pos))
            if not buf:
                break
            data = carry + buf
            base = pos - len(carry)
            # Count a match in the chunk where it ENDS: matches starting at
            # s0 or later end inside buf; earlier ones were counted before.
            s0 = max(0, len(carry) - len(step) + 1)
            l0 = max(0, len(carry) - len(loop) + 1)
            k = data.find(loop, l0)
            while k >= 0:   # rare: the markers cannot overlap each other
                loops.append((base + k, total + data.count(step, s0, k)))
                k = data.find(loop, k + 1)
            total += data.count(step, s0)
            pos += len(buf)
            carry = data[-keep:] if keep > 0 else b""
    return MarkerScan(end, total, loops)


def read_head(path: Path, nbytes: int = 1 << 16) -> list[str]:
    try:
        with open(path, "rb") as f:
            data = f.read(nbytes)
    except OSError:
        return []
    cut = data.rfind(b"\n")
    return data[:cut].decode("utf-8", errors="replace").split("\n") if cut >= 0 else []


def read_tail_lines(path: Path, max_lines: int = 400, max_bytes: int = 256 << 10) -> list[str]:
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            start = max(0, size - max_bytes)
            f.seek(start)
            data = f.read()
    except OSError:
        return []
    text = data.decode("utf-8", errors="replace")
    lines = text.split("\n")
    if start > 0:
        lines = lines[1:]
    if lines and lines[-1] == "":
        lines = lines[:-1]
    return lines[-max_lines:]


def read_chunk_at(path: Path, offset: int, nbytes: int) -> list[str]:
    """Whole lines from a chunk starting at offset (the first partial line dropped)."""
    try:
        with open(path, "rb") as f:
            f.seek(max(0, offset))
            data = f.read(nbytes)
    except OSError:
        return []
    if offset > 0:
        nl = data.find(b"\n")
        data = data[nl + 1:] if nl >= 0 else b""
    cut = data.rfind(b"\n")
    return data[:cut].decode("utf-8", errors="replace").split("\n") if cut >= 0 else []


def sample_steps(path: Path, n: int, patterns: LogPatterns, end: int | None = None,
                 chunk: int = 24 << 10) -> list[StepRecord]:
    """About n steps spread evenly over [0, end): one seek per sample, so a
    multi-GB log is summarised without reading it. Each sample holds two
    consecutive steps when possible, giving a true per-step wall time."""
    size = end if end is not None else (os.path.getsize(path) if os.path.exists(path) else 0)
    if size <= 0 or n <= 0:
        return []
    out: list[StepRecord] = []
    last_t: float | None = None
    for i in range(n):
        off = int(size * i / n)
        parser = LogParser(patterns)
        steps = parser.feed(read_chunk_at(path, off, chunk))
        # a chunk often begins mid-step: skip steps without a Courant line
        steps = [s for s in steps if s.exec_time is not None]
        if not steps:
            continue
        s = steps[1] if len(steps) > 1 and steps[1].wall_step is not None else steps[0]
        if last_t is not None and s.time <= last_t:
            continue
        last_t = s.time
        out.append(s)
    return out
