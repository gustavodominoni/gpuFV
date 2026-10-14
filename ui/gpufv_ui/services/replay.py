"""Replay mode: plays a recorded log excerpt into a scratch case under
ui/.runtime/replay/, step by step, so the live dashboard can be exercised
without a GPU or a running solver.

The excerpt's steps are repeated with shifted "Time =" and ExecutionTime
values, giving an endless, monotonic run. The scratch case gets the
fixture's controlDict/blockMeshDict so progress and geometry work.
"""

from __future__ import annotations

import re
import shutil
import threading
import time
from pathlib import Path

from ..config import RUNTIME_DIR

FIXTURES = Path(__file__).resolve().parent.parent.parent / "tests" / "fixtures"

_TIME = re.compile(r"^Time = (\S+?)s?\s*$")
_EXEC = re.compile(r"^ExecutionTime = (\S+) s\s+ClockTime = (\S+) s")


def split_excerpt(text: str) -> tuple[list[str], list[list[str]]]:
    """(header lines, step blocks). A block runs from a 'Courant Number' line
    (or 'Time =') to its 'ExecutionTime' line."""
    lines = text.split("\n")
    header: list[str] = []
    blocks: list[list[str]] = []
    cur: list[str] = []
    in_steps = False
    for line in lines:
        if not in_steps:
            header.append(line)
            if line.startswith("Starting time loop"):
                in_steps = True
            continue
        cur.append(line)
        if _EXEC.match(line):
            blocks.append(cur)
            cur = []
    # drop a leading partial block (no Time line)
    blocks = [b for b in blocks if any(_TIME.match(x) for x in b)]
    # keep the contiguous part after the last jump in ExecutionTime (an
    # excerpt is often "first step + last N steps")
    ex = []
    for b in blocks:
        m = next((_EXEC.match(x) for x in b if _EXEC.match(x)), None)
        ex.append(float(m.group(1)) if m else None)
    diffs = [b - a for a, b in zip(ex, ex[1:]) if a is not None and b is not None]
    if len(diffs) >= 3:
        med = sorted(diffs)[len(diffs) // 2]
        cut = 0
        for k in range(1, len(ex)):
            if ex[k] is not None and ex[k - 1] is not None and ex[k] - ex[k - 1] > 20 * max(med, 1e-9):
                cut = k
        blocks = blocks[cut:]
    return header, blocks


class Replayer:
    def __init__(self, excerpt: Path, name: str = "replay_EB_3D_coarse", steps_per_second: float = 4.0,
                 fixtures: Path = FIXTURES) -> None:
        self.excerpt = excerpt
        self.case = RUNTIME_DIR / "replay" / name
        self.rate = steps_per_second
        self.fixtures = fixtures
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.steps_written = 0

    def prepare(self) -> Path:
        if self.case.exists():
            shutil.rmtree(self.case)
        (self.case / "system").mkdir(parents=True)
        (self.case / "0").mkdir()
        for f in ("controlDict", "fvSolution", "blockMeshDict"):
            src = self.fixtures / f
            if src.exists():
                shutil.copy(src, self.case / "system" / f)
        (self.case / ".gpufv-ui-replay").write_text("replay of " + str(self.excerpt) + "\n")
        return self.case

    def start(self) -> Path:
        case = self.prepare()
        self.thread = threading.Thread(target=self._run, name="replay", daemon=True)
        self.thread.start()
        return case

    def stop(self) -> None:
        self.stop_event.set()

    def _run(self) -> None:
        header, blocks = split_excerpt(self.excerpt.read_text(errors="replace"))
        if not blocks:
            return
        t0 = t1 = None
        e0 = e1 = None
        for b in blocks:
            for line in b:
                if (m := _TIME.match(line)):
                    v = float(m.group(1))
                    t0 = v if t0 is None else t0
                    t1 = v
                if (m := _EXEC.match(line)):
                    v = float(m.group(1))
                    e0 = v if e0 is None else e0
                    e1 = v
        span_t = (t1 - t0) * len(blocks) / max(1, len(blocks) - 1) if t0 is not None and t1 is not None else 0.0
        span_e = (e1 - e0) * len(blocks) / max(1, len(blocks) - 1) if e0 is not None and e1 is not None else 0.0
        log = self.case / "log.gpuFVRun"
        with open(log, "w") as f:
            f.write("\n".join(header) + "\n")
            f.flush()
            loop = 0
            while not self.stop_event.is_set():
                for b in blocks:
                    if self.stop_event.is_set():
                        break
                    out = []
                    for line in b:
                        if (m := _TIME.match(line)):
                            line = f"Time = {float(m.group(1)) + loop * span_t:.10g}s"
                        elif (m := _EXEC.match(line)):
                            e = float(m.group(1)) + loop * span_e
                            line = f"ExecutionTime = {e:.6f} s  ClockTime = {round(e)} s"
                        out.append(line)
                    f.write("\n".join(out) + "\n")
                    f.flush()
                    self.steps_written += 1
                    time.sleep(1.0 / self.rate)
                loop += 1
            f.write("\nInterrupted: stopping at the next step and writing\nEnd\n")
