"""The beam power curve MELTING/HS_Q_profile (gpuFV from a6970e0): pure parts, no NiceGUI.

gpuFV reads it as an OpenFOAM Function1 of the simulated time in W (the absorbed power, like HS_Q). When present it
replaces Q = HS_Q, then max(HS_Q - Q_ramp_rate (t - tshift), 0) after tshift; tshift still starts the focus shift
and HS_Q, Q_ramp_rate, tshift stay required. The UI writes a `table`: linear between the points, clamped outside
them (before the first point its value, after the last the last value: a curve that ends must end with a 0 point),
negative values clipped to 0. beamWeldFoam on the CPU ignores the entry.

Points are (time [s], power [W]) pairs."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

PATH = "MELTING/HS_Q_profile"
FILE = "system/fvSolution"
INSTANT = 1e-6            # a ramp of 0 ("instant") is written as 1 µs: times must strictly increase
CPU_NOTE = ("This case has a beam power curve (MELTING HS_Q_profile), which only gpuFV reads: beamWeldFoam on the "
            "CPU ignores it and uses HS_Q with the ramp-down at tshift.")

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_PAIR = re.compile(rf"\(\s*({_NUM})\s+({_NUM})\s*\)")

Points = list[tuple[float, float]]


class CurveError(ValueError):
    pass


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def parse(value: str | None) -> tuple[str, Points] | None:
    """The entry's value text -> (kind, points). kind 'table' (the points), 'constant' (one point (0, value)) or
    'other' (a Function1 the UI does not model: no points). Accepts the inline and the multi-line forms, a list
    size before the '(' as OpenFOAM writes it, and the dictionary form {type table; values (...);}. None: no entry."""
    if value is None:
        return None
    t = _strip_comments(value).strip().rstrip(";").strip()
    if t.startswith("{") and t.endswith("}"):                        # dictionary form
        inner = t[1:-1]
        m = re.search(r"\btype\s+(\w+)\s*;", inner)
        kind = m.group(1) if m else ""
        if kind == "constant":
            mv = re.search(rf"\bvalue\s+({_NUM})\s*;", inner)
            return ("constant", [(0.0, float(mv.group(1)))]) if mv else ("other", [])
        if kind in ("table", "tableFile") or "values" in inner:
            mv = re.search(r"\bvalues\s*(\d+\s*)?\((.*)\)\s*;", inner, flags=re.S)
            return ("table", _pairs(mv.group(2))) if mv else ("other", [])
        return "other", []
    m = re.match(r"(\w+)\s*(.*)$", t, flags=re.S)
    if not m:
        return "other", []
    kind, rest = m.group(1), m.group(2).strip()
    if kind == "constant":
        try:
            return "constant", [(0.0, float(rest.split()[0]))]
        except (ValueError, IndexError):
            return "other", []
    if kind == "table":
        rest = re.sub(r"^\d+\s*(?=\()", "", rest)                   # an optional list size
        if rest.startswith("(") and rest.endswith(")"):
            return "table", _pairs(rest[1:-1])
    return "other", []


def _pairs(text: str) -> Points:
    return [(float(a), float(b)) for a, b in _PAIR.findall(text)]


def fmt_num(x: float) -> str:
    s = f"{x:.10g}"
    return "0" if s in ("-0", "0") else s


def format_table(points: Sequence[tuple[float, float]]) -> str:
    """The value written into fvSolution (one line: the UI's edits are single-line values)."""
    return "table (" + " ".join(f"({fmt_num(t)} {fmt_num(q)})" for t, q in points) + ")"


@dataclass
class Shape:
    """The common curve: 0 until `start`, a linear ramp up to `peak` over `up`, held until `off`, a linear ramp
    down over `down`. Times in s; a ramp of 0 is an instant step (INSTANT)."""
    start: float = 0.0
    up: float = 0.0
    peak: float = 0.0
    off: float = 0.0
    down: float = 0.0

    def points(self) -> Points:
        up = self.up if self.up > 0 else INSTANT
        down = self.down if self.down > 0 else INSTANT
        a = max(0.0, self.start)
        b = a + up
        c = self.off if self.off > b else b + INSTANT          # off before the ramp ends: held for 1 µs
        r = lambda x: round(x, 12)                              # 0.17 + 0.002 -> 0.172, not 0.17200000000000001
        return [(r(a), 0.0), (r(b), self.peak), (r(c), self.peak), (r(c + down), 0.0)]


def shape_of(points: Sequence[tuple[float, float]]) -> Shape | None:
    """The Shape that makes these points (as Shape.points writes them), or None: a custom curve."""
    if len(points) != 4:
        return None
    (a, q0), (b, p1), (c, p2), (d, q3) = points
    if q0 != 0 or q3 != 0 or p1 != p2 or p1 <= 0:
        return None
    up, down = b - a, d - c
    sh = Shape(a, 0.0 if abs(up - INSTANT) < 1e-12 else up, p1, c, 0.0 if abs(down - INSTANT) < 1e-12 else down)
    got = sh.points()
    return sh if all(math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12) and math.isclose(u, v, rel_tol=1e-9)
                     for (x, u), (y, v) in zip(got, points)) else None


def q_at(points: Sequence[tuple[float, float]], t: float) -> float:
    """gpuFV's value at time t: linear between the points, clamped outside, negative clipped to 0."""
    return max(_raw(points, t), 0.0) if points else 0.0


def _clipped(t0: float, q0: float, t1: float, q1: float) -> float:
    """Integral over [t0, t1] of max(linear q, 0)."""
    if q0 >= 0 and q1 >= 0:
        return 0.5 * (q0 + q1) * (t1 - t0)
    if q0 <= 0 and q1 <= 0:
        return 0.0
    tc = t0 + (0 - q0) / (q1 - q0) * (t1 - t0)
    return 0.5 * q0 * (tc - t0) if q0 > 0 else 0.5 * q1 * (t1 - tc)


def energy(points: Sequence[tuple[float, float]], t_end: float, t_start: float = 0.0) -> float:
    """∫ Q dt [J] from t_start to t_end as gpuFV applies it (clamped ends, negative parts clipped)."""
    if not points or t_end <= t_start:
        return 0.0
    # q is linear between consecutive knots (every point inside is one): trapezoids of the raw (unclipped) line
    knots = sorted({t_start, t_end, *(t for t, _ in points if t_start < t < t_end)})
    return sum(_clipped(a, _raw(points, a), b, _raw(points, b)) for a, b in zip(knots, knots[1:]))


def _raw(points: Sequence[tuple[float, float]], t: float) -> float:
    """q_at without the clip to 0 (the clip is applied per segment by _clipped)."""
    if t <= points[0][0]:
        return points[0][1]
    if t >= points[-1][0]:
        return points[-1][1]
    for (t0, q0), (t1, q1) in zip(points, points[1:]):
        if t0 <= t <= t1:
            return q0 if t1 == t0 else q0 + (q1 - q0) * (t - t0) / (t1 - t0)
    return points[-1][1]


def power_end(points: Sequence[tuple[float, float]]) -> float | None:
    """When the power ends: the first point from which the curve stays 0 to the end of the table (the last value
    is 0). None: the last value is > 0, the power never ends."""
    if not points or points[-1][1] > 0:
        return None
    k = len(points) - 1
    while k > 0 and points[k - 1][1] <= 0:
        k -= 1
    return points[k][0]


def peak(points: Sequence[tuple[float, float]]) -> float:
    return max((q for _, q in points), default=0.0)


@dataclass
class Check:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate(points: Sequence[tuple[float, float]], end_time: float | None = None,
             start_time: float | None = None) -> Check:
    out = Check()
    if len(points) < 2:
        out.errors.append("the curve needs at least 2 points")
    for k, (t, q) in enumerate(points):
        if not (math.isfinite(t) and math.isfinite(q)):
            out.errors.append(f"point {k + 1}: not a number")
        elif q < 0:
            out.errors.append(f"point {k + 1}: power {fmt_num(q)} W < 0")
    for k in range(1, len(points)):
        if not points[k][0] > points[k - 1][0]:
            out.errors.append(f"point {k + 1}: time {fmt_num(points[k][0] * 1e3)} ms is not after "
                              f"{fmt_num(points[k - 1][0] * 1e3)} ms (times must strictly increase)")
    if out.errors or not points:
        return out
    if points[-1][1] > 0 and (end_time is None or points[-1][0] < end_time):
        out.warnings.append(f"the last point is not 0: the power stays at {fmt_num(points[-1][1])} W to the end")
    if start_time is not None and points[0][0] > start_time + 1e-15:
        out.warnings.append(f"the first point ({fmt_num(points[0][0] * 1e3)} ms) is after the start time "
                            f"({fmt_num(start_time * 1e3)} ms): its power {fmt_num(points[0][1])} W holds before it")
    return out


def parse_csv(text: str, ms: bool = True) -> Points:
    """Pasted or imported rows 'time, power' (time in ms by default; commas, semicolons, tabs or spaces; a header
    and blank lines skipped)."""
    out: Points = []
    for line in text.splitlines():
        parts = [p for p in re.split(r"[,;\t ]+", line.strip()) if p]
        if len(parts) < 2:
            continue
        try:
            t, q = float(parts[0]), float(parts[1])
        except ValueError:
            continue                                                # a header
        out.append((t / 1e3 if ms else t, q))
    if not out:
        raise CurveError("no 'time, power' rows found")
    return out
