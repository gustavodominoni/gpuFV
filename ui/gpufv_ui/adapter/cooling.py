"""Cooling mode (opt-in per run): once the beam is off and the metal has
solidified (peak T of the metal cells below TSolidus), or a set time after
the beam went off, whichever comes first, the run is stopped, maxDeltaT is
raised and the run resumed; once the important part is over (metal peak T
below a threshold, or a set time after that switch) writeInterval is made
coarse the same way.

This module is the pure part (unit-tested without a solver): the settings,
when the laser goes off, the phase of one written time, the controlDict
edits, the endTime/writeInterval alignment, the persisted state
(<case>/.gpufv-ui/cooling.json) and the ETA with cooling taken into account.
services/cooling.py runs the actions (stop, edit, resume).

beamWeldFoam (heatSource.C): after tshift the power falls as
Q = max(HS_Q - Q_ramp_rate (t - tshift), 0) and the beam centre moves as
z = HS_velocity t + HS_lg, so the laser is off at tshift + HS_Q/Q_ramp_rate,
or when the beam has left the domain by a few HS_a, whichever comes first.
With gpuFV's power curve (MELTING HS_Q_profile, adapter/power_curve.py) the
power ends where the curve stays 0 to the end of its table instead.
gpuFV reads maxDeltaT only at start (hence the restart); writeInterval is
re-read with runTimeModifiable, but it is changed at a restart too, so both
edits follow one tested path.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from . import power_curve as pc
from .events import StepEvent
from .fields import field_exists, read_field, structured_grid, time_dirs
from .foamdict import FoamDict
from .selection import metal_temperatures

SCHEMA = "gpufv.ui.cooling/1"
STATE_FILE = "cooling.json"
UI_DIR = ".gpufv-ui"
BEAM_MARGIN_A = 3.0            # the beam has left when its centre is this many HS_a outside the domain
RESTART_SECONDS = 30.0         # wall time of one stop + resume (ETA), a measured-order guess
CONFIRM_STEPS = 20             # a resumed run that made this many steps counts as resumed
RESUME_TIMEOUT = 180.0         # seconds for the resumed process to appear

PHASES = {
    "": "Not checked yet",
    "off": "No cooling phase",
    "laser_on": "Laser on",
    "liquid": "Laser off, melt pool liquid",
    "solid": "Increased time step",
    "cooling": "Cooling, coarse write interval",
    "finished": "Finished",
    "failed": "Failed",
}
OPEN_STEPS = ("stop_sent", "stopped", "edited", "resume_sent", "resumed")
GPU_HELD = ("stop_sent", "stopped", "edited", "resume_sent")   # the queue must not take the GPU


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def fmt(v: float) -> str:
    """A dictionary number: shortest exact-enough form (2e-06, 0.05)."""
    return f"{v:.10g}"


# -- settings ------------------------------------------------------------------------

@dataclass
class Settings:
    max_delta_t: float = 2e-6            # maxDeltaT once switched [s]
    eps_check: bool = False              # solid also needs quiet epsilon loops (opt-in) ...
    eps_steps: int = 50                  # ... over the last N steps ...
    eps_max_iterations: int = 2          # ... with at most this many iterations each
    peak_T: float | None = 800.0         # important part done: metal peak T below [K] (None: not used)
    after_solid_s: float | None = None   # ... or this long after the switch [s] (None: not used)
    coarse_write: float | None = 0.05    # writeInterval then [s] (None: writes unchanged)
    combine: bool = True                 # both due at the same write: one restart
    after_laser_off_s: float | None = 0.05   # switch this long after laser off even if not solid [s] (None: not used)
    solid_margin_K: float = 0.0          # solid: metal peak T below TSolidus minus this [K]
    solid_mode: bool = True              # the speed-up restart writes gpuFV's solidMode yes instead of maxDeltaT
                                         # (when the case's binaries have it); with solidMode in the file gpuFV
                                         # switches by itself and there is no speed-up restart at all

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, d: Any) -> "Settings":
        s = cls()
        if not isinstance(d, dict):
            return s
        for f in fields(cls):
            if f.name not in d:
                continue
            v = d[f.name]
            if f.name in ("eps_check", "combine", "solid_mode"):
                if isinstance(v, bool):
                    setattr(s, f.name, v)
            elif f.name in ("eps_steps", "eps_max_iterations"):
                if _num(v) is not None and v >= 0:
                    setattr(s, f.name, int(v))
            elif f.name == "max_delta_t":
                if _num(v) is not None and v > 0:
                    s.max_delta_t = float(v)
            elif f.name == "solid_margin_K":
                if _num(v) is not None and v >= 0:
                    s.solid_margin_K = float(v)
            elif f.name in ("after_laser_off_s", "after_solid_s"):     # 0 is allowed: at once
                if v is None or (_num(v) is not None and v >= 0):
                    setattr(s, f.name, None if v is None else float(v))
            elif v is None or (_num(v) is not None and v > 0):
                setattr(s, f.name, None if v is None else float(v))
        return s


# -- when the laser goes off ---------------------------------------------------------------

@dataclass
class LaserOff:
    t_off: float | None          # None: no cooling phase before endTime
    rule: str                    # how t_off was found, or why there is none
    t_ramp: float | None = None  # power reaches zero
    t_leave: float | None = None # beam centre BEAM_MARGIN_A * HS_a outside the domain
    end_time: float | None = None
    velocity: float | None = None
    radius: float | None = None


MELTING_KEYS = ("HS_Q", "Q_ramp_rate", "tshift", "HS_velocity", "HS_lg", "HS_a")


def laser_off(melting: dict[str, float | None], end_time: float | None,
              z_range: tuple[float, float] | None, margin_a: float = BEAM_MARGIN_A,
              profile: tuple[str, list[tuple[float, float]]] | None = None) -> LaserOff:
    """profile: MELTING/HS_Q_profile as power_curve.parse returns it (gpuFV's power curve), None when absent. With a
    profile the power ends where the curve stays 0 to the end of its table; a curve ending above 0, or a Function1
    the UI does not model, never ends it (only the beam leaving the domain applies)."""
    q, rate, tshift = melting.get("HS_Q"), melting.get("Q_ramp_rate"), melting.get("tshift")
    v, lg, a = melting.get("HS_velocity"), melting.get("HS_lg"), melting.get("HS_a")
    t_ramp = t_leave = None
    if profile is not None:
        t_ramp = pc.power_end(profile[1]) if profile[0] in ("table", "constant") else None
    elif q is not None and q <= 0:
        t_ramp = 0.0
    elif q is not None and tshift is not None and rate is not None and rate > 0:
        t_ramp = tshift + q / rate
    if v and lg is not None and z_range is not None:
        m = margin_a * (a or 0.0)
        edge = z_range[1] + m if v > 0 else z_range[0] - m
        t_leave = max(0.0, (edge - lg) / v)
    cands = [(t, r) for t, r in ((t_ramp, "power"), (t_leave, "beam")) if t is not None]
    out = LaserOff(None, "", t_ramp, t_leave, end_time, v, a)
    if not cands:
        missing = [k for k in ("HS_Q", "tshift", "Q_ramp_rate") if melting.get(k) is None]
        if profile is not None:
            out.rule = ("the power curve (HS_Q_profile) does not end at 0" if profile[0] != "other" else
                        "the power curve (HS_Q_profile) is a Function1 the UI does not model") + \
                " and the beam does not exit the domain"
        else:
            out.rule = (f"MELTING does not define {', '.join(missing)}" if missing else
                        "the power is never ramped down (Q_ramp_rate ≤ 0) and the beam does not exit the domain")
        return out
    t_off, which = min(cands)
    if end_time is not None and t_off >= end_time:
        out.rule = (f"the laser remains on until endTime: switch-off at {fmt(t_off)} s (tshift {fmt(tshift)} s) "
                    f"≥ endTime {fmt(end_time)} s" if tshift is not None and profile is None else
                    f"the laser remains on until endTime (switch-off at {fmt(t_off)} s)")
        return out
    out.t_off = t_off
    if which == "power" and profile is not None:
        out.rule = f"power curve ends at {fmt(t_off)} s"
    elif which == "power":
        if q is not None and q <= 0:
            out.rule = "HS_Q is 0: no laser power"
        elif rate is not None and q is not None and q / rate <= 1e-7:
            out.rule = f"instantaneous cut-off at tshift = {fmt(tshift)} s"
        else:
            out.rule = f"end of power ramp: tshift {fmt(tshift)} s + HS_Q/Q_ramp_rate {fmt(q / rate)} s"
    else:
        out.rule = (f"beam exits the domain: z = HS_lg + HS_velocity·t passes "
                    f"{'z max' if (v or 0) > 0 else 'z min'} by {margin_a:g}·HS_a")
    return out


def melting_values(case: Path) -> dict[str, float | None]:
    try:
        d = FoamDict.from_file(case / "system" / "fvSolution")
    except OSError:
        return {}
    return {k: d.get_float(f"MELTING/{k}") for k in MELTING_KEYS}


def melting_profile(case: Path) -> tuple[str, list[tuple[float, float]]] | None:
    """MELTING/HS_Q_profile parsed (power_curve.parse), None when the case has none."""
    try:
        d = FoamDict.from_file(case / "system" / "fvSolution")
    except OSError:
        return None
    return pc.parse(profile_text(d))


def profile_text(d: FoamDict) -> str | None:
    """The entry's text: a value, or a block (the dictionary form) with its braces."""
    e = d.find(pc.PATH)
    return None if e is None else d.raw(e)


def controldict(case: Path) -> FoamDict:
    return FoamDict.from_file(case / "system" / "controlDict")


def z_range(case: Path) -> tuple[float, float] | None:
    g = structured_grid(case)
    if g is None or g.source == "indices":
        return None
    e = g.edges("z")
    return (float(min(e[0], e[-1])), float(max(e[0], e[-1])))


def laser_off_case(case: Path) -> LaserOff:
    try:
        end = controldict(case).get_float("endTime")
    except OSError:
        end = None
    return laser_off(melting_values(case), end, z_range(case), profile=melting_profile(case))


# -- one written time ----------------------------------------------------------------

@dataclass
class Check:
    time: float
    time_name: str
    molten_cells: int = 0                # epsilon1 > 0.5 in metal cells: shown, not the test (see liquid_cells)
    metal_peak_T: float | None = None
    pool_length_mm: float | None = None
    error: str = ""
    solidus: float | None = None         # TSolidus of the metal (the lower one with metal B)
    liquid_cells: int | None = None      # metal cells at or above TSolidus - margin (None: no TSolidus)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def classify(alpha: np.ndarray, eps: np.ndarray, T: np.ndarray, metal_threshold: float = 0.5,
             molten_threshold: float = 0.5) -> tuple[int, float | None, np.ndarray]:
    """(molten cell count, peak T over the metal cells, molten mask)."""
    alpha, eps, T = np.broadcast_arrays(np.asarray(alpha, float), np.asarray(eps, float), np.asarray(T, float))
    metal = alpha > metal_threshold
    molten = metal & (eps > molten_threshold)
    peak = float(T[metal].max()) if metal.any() else None
    return int(molten.sum()), peak, molten


def liquid_count(alpha: np.ndarray, T: np.ndarray, below: float | np.ndarray, metal_threshold: float = 0.5) -> int:
    """Metal cells (alpha > metal_threshold) whose T is not below `below`
    (TSolidus - margin, per cell with two metals). Not epsilon1: it stays
    near 1 in the part-gas surface cells of the solid bead."""
    alpha, T, below = np.broadcast_arrays(np.asarray(alpha, float), np.asarray(T, float), np.asarray(below, float))
    return int(((alpha > metal_threshold) & (T >= below)).sum())


def solidus_values(case: Path) -> tuple[float | None, float | None]:
    """TSolidus of metal A (physicalProperties.phase1) and of metal B (None without it)."""
    return (metal_temperatures(case).get("Tsolidus"),
            metal_temperatures(case, "constant/physicalProperties.metalB").get("Tsolidus"))


def check_time(case: Path, time_name: str, mp: dict[str, Any] | None = None, margin: float = 0.0) -> Check:
    """Metal cells (alpha.phase1 > 0.5) at or above TSolidus - margin and the
    metal's peak T of one written time, the molten count (epsilon1 > 0.5) for
    information, and the pool length when the mesh is a structured block (for
    the ETA). With metal B, a cell where alpha.metalB is most of the metal
    uses metal B's TSolidus (the lower of the two when alpha.metalB is not
    written)."""
    mp = mp or {}
    d = case / time_name
    c = Check(float(time_name), time_name)
    names = (mp.get("metal_field", "alpha.phase1"), mp.get("molten_field", "epsilon1"),
             mp.get("temperature_field", "Temperature"))
    try:
        alpha, eps, T = (read_field(d / n).scalar() for n in names)
    except (OSError, ValueError) as e:
        c.error = f"{type(e).__name__}: {e}"
        return c
    metal_thr = float(mp.get("metal_threshold", 0.5))
    c.molten_cells, c.metal_peak_T, molten = classify(alpha, eps, T, metal_thr, float(mp.get("molten_threshold", 0.5)))
    ts_a, ts_b = solidus_values(case)
    if ts_a is not None:
        ts: float | np.ndarray = ts_a
        if ts_b is not None:
            c.solidus = min(ts_a, ts_b)
            try:
                b = read_field(d / mp.get("metal_b_field", "alpha.metalB")).scalar()
                ts = np.where(np.asarray(b, float) > 0.5 * np.asarray(alpha, float), ts_b, ts_a)
            except (OSError, ValueError):
                ts = c.solidus
        else:
            c.solidus = ts_a
        c.liquid_cells = liquid_count(alpha, T, np.asarray(ts) - margin, metal_thr)
    if c.molten_cells:
        g = structured_grid(case)
        if g is not None and g.n_cells == molten.size and g.source != "indices":
            zz = g.as_3d(molten).any(axis=(1, 2))
            z = g.zc[zz]
            c.pool_length_mm = float(z.max() - z.min()) * 1e3 + float(abs(g.dz)) * 1e3
    return c


def eps_quiet(steps: list[StepEvent], n: int, max_iterations: int) -> tuple[bool, str]:
    """The last n step events all needed at most max_iterations epsilon
    iterations. Runs whose events carry no counts pass (with a note)."""
    counted = [s for s in steps if s.eps_iterations is not None]
    if not counted:
        return True, "no epsilon-loop counts in gpuFV's events: check skipped"
    if len(counted) < n:
        return False, f"only {len(counted)} of {n} steps with epsilon counts yet"
    worst = max(s.eps_iterations for s in counted[-n:])
    ok = worst <= max_iterations
    return ok, f"last {n} steps: at most {worst} epsilon iteration{'s' if worst != 1 else ''}"


# -- what is due ----------------------------------------------------------------------

def coarse_due(s: Settings, c: Check, solid_since: float | None) -> tuple[bool, str]:
    if s.coarse_write is None:
        return False, ""
    if s.peak_T is not None and c.metal_peak_T is not None and c.metal_peak_T < s.peak_T:
        return True, f"metal peak T {c.metal_peak_T:.0f} K < {s.peak_T:g} K"
    if s.after_solid_s is not None and solid_since is not None and c.time >= solid_since + s.after_solid_s - 1e-12:
        return True, f"{fmt(c.time - solid_since)} s after the time-step switch (>= {fmt(s.after_solid_s)} s)"
    return False, ""


def is_solid(c: Check, eps_ok: bool) -> bool:
    """No metal cell at or above TSolidus - margin (no molten cell when the
    case gives no TSolidus), and quiet epsilon loops when that is checked."""
    cold = c.liquid_cells == 0 if c.liquid_cells is not None else c.molten_cells == 0
    return cold and eps_ok


def timed_switch(s: Settings, lo: LaserOff, c: Check) -> str:
    """The reason when the set time after laser off has passed at c, else ''."""
    if s.after_laser_off_s is None or lo.t_off is None or c.time < lo.t_off + s.after_laser_off_s - 1e-12:
        return ""
    return f"{fmt(s.after_laser_off_s)} s after laser off (t_off {lo.t_off:.4g} s)"


def _below(s: Settings, c: Check) -> str:
    return f"{c.solidus - s.solid_margin_K:g} K (TSolidus{f' - {s.solid_margin_K:g} K' if s.solid_margin_K else ''})"


def _liquid_why(s: Settings, c: Check, eps_ok: bool) -> str:
    info = f"{c.molten_cells} metal cells with epsilon1 > 0.5"
    if c.liquid_cells is None:
        return f"{c.molten_cells} molten cells (no TSolidus found)" if c.molten_cells else "epsilon loops not quiet yet"
    if c.liquid_cells:
        peak = f"metal peak T {c.metal_peak_T:.0f} K" if c.metal_peak_T is not None else "metal T"
        return f"{peak} >= {_below(s, c)} in {c.liquid_cells} cells; {info}"
    return f"epsilon loops not quiet yet; {info}" if not eps_ok else info


def decide(s: Settings, lo: LaserOff, c: Check, eps_ok: bool, applied: set[str],
           solid_since: float | None, *, solid_mode_on: bool = False,
           entered: float | None = None) -> tuple[str, list[str], str]:
    """(phase, actions due, reason) for one written time; actions are
    'speedup' (maxDeltaT, or solidMode yes) and 'coarse' (writeInterval). The
    speed-up is due at solidification or at the set time after laser off,
    whichever is first. solid_mode_on: the case runs with gpuFV's solidMode,
    which switches by itself (entered: when its log says so): no speed-up."""
    if lo.t_off is None:
        return "off", [], lo.rule
    if "coarse" in applied:
        return "cooling", [], ""
    if c.time < lo.t_off - 1e-12:
        return "laser_on", [], f"t {fmt(c.time)} s < laser off {fmt(lo.t_off)} s"
    if solid_mode_on and "speedup" not in applied:
        if entered is None or c.time < entered - 1e-12:
            return "liquid", [], "waiting for gpuFV's solid mode (solidMode yes: it switches by itself); " + \
                _liquid_why(s, c, eps_ok)
        applied = applied | {"speedup"}
    solid = is_solid(c, eps_ok)
    if "speedup" not in applied:
        timed = timed_switch(s, lo, c)
        if not solid and not timed:
            return "liquid", [], _liquid_why(s, c, eps_ok)
        if solid:
            reason = ("solidified: " + (f"metal peak T {c.metal_peak_T:.0f} K < {_below(s, c)}"
                                        if c.liquid_cells is not None and c.metal_peak_T is not None
                                        else "no molten metal cells")
                      + (" and quiet epsilon loops" if s.eps_check else ""))
        else:
            reason = timed
        acts = ["speedup"]
        due, why = coarse_due(s, c, solid_since if solid_since is not None else c.time)
        if due and s.combine:
            acts.append("coarse")
            reason += f"; {why}"
        return "liquid", acts, reason
    due, why = coarse_due(s, c, solid_since)
    return "solid", (["coarse"] if due else []), why


def align_interval(end_time: float | None, coarse: float) -> float:
    """A write interval that divides endTime (so the end is written): the
    nearest whole number of intervals."""
    if not end_time or end_time <= 0 or coarse <= 0:
        return coarse
    k = max(1, round(end_time / coarse))
    return end_time / k


@dataclass
class DictChange:
    path: str
    old: str | None
    new: str
    file: str = "system/controlDict"


SOLID_PATH = "MELTING/solidMode"


def planned_changes(cd: FoamDict, actions: list[str], s: Settings, *, fv: FoamDict | None = None,
                    solid_ok: bool = False) -> tuple[list[DictChange], list[str]]:
    """controlDict changes for the actions (only increases), and notes. With
    s.solid_mode and solid_ok (the case's binaries run gpuFV's solid mode) the
    speed-up writes MELTING solidMode yes into fvSolution instead of maxDeltaT."""
    out: list[DictChange] = []
    notes: list[str] = []
    if "speedup" in actions and s.solid_mode and solid_ok and fv is not None:
        out.append(DictChange(SOLID_PATH, fv.get(SOLID_PATH), "yes", "system/fvSolution"))
        notes.append("gpuFV's solid mode: it switches to the energy equation alone once the metal is solid")
    elif "speedup" in actions:
        old = cd.get_float("maxDeltaT")
        if old is None or old < s.max_delta_t * (1 - 1e-9):
            out.append(DictChange("maxDeltaT", cd.get("maxDeltaT"), fmt(s.max_delta_t)))
        else:
            notes.append(f"maxDeltaT is already {fmt(old)} s: unchanged")
    if "coarse" in actions and s.coarse_write is not None:
        wc = (cd.get("writeControl") or "timeStep").strip()
        if wc not in ("adjustableRunTime", "runTime"):
            notes.append(f"writeControl is {wc}: writeInterval is not in seconds, unchanged")
        else:
            end = cd.get_float("endTime")
            new = align_interval(end, s.coarse_write)
            if abs(new - s.coarse_write) > 1e-12 * s.coarse_write:
                notes.append(f"coarse writeInterval {fmt(s.coarse_write)} s -> {fmt(new)} s so that endTime "
                             f"{fmt(end or 0)} s is a write time")
            old = cd.get_float("writeInterval")
            if old is None or old < new * (1 - 1e-9):
                out.append(DictChange("writeInterval", cd.get("writeInterval"), fmt(new)))
            else:
                notes.append(f"writeInterval is already {fmt(old)} s: unchanged")
    return out, notes


def apply_changes(cd: FoamDict, changes: list[DictChange]) -> None:
    """The changes of cd's file (cd.path's last two parts; a dictionary without a path takes the controlDict ones)."""
    name = "/".join(cd.path.parts[-2:]) if cd.path else "system/controlDict"
    for ch in changes:
        if ch.file == name:
            cd.set(ch.path, ch.new)


def live_write_ok(cd: FoamDict) -> bool:
    """writeInterval can change without a restart: gpuFV calls Time::run() every step, which re-reads controlDict
    when runTimeModifiable is on."""
    v = (cd.get("runTimeModifiable") or "").strip().lower()
    return v in ("yes", "on", "true")


def enable_solid_mode(case: Path, repo: Path, snapshot_dir: str = "gpufv-binaries") -> str:
    """Before a start with cooling mode: MELTING solidMode yes in fvSolution (backup in .gpufv-ui/), when the
    case's binaries run it and the file does not set it already. Returns what was done ('' when nothing)."""
    from . import speed_options as so
    p = case / so.FILE
    try:
        fv = FoamDict.from_file(p)
    except OSError:
        return ""
    if so.is_yes(fv.get(SOLID_PATH)) is not None:          # set either way: the user's choice stays
        return ""
    ok, why = so.support(case, repo, metal_b=(case / "constant" / "physicalProperties.metalB").is_file(),
                         snapshot_dir=snapshot_dir)
    if not ok:
        return f"solid mode not set ({why}): the speed-up raises maxDeltaT"
    if fv.find("MELTING") is None:
        return "solid mode not set: fvSolution has no MELTING block"
    bdir = case / UI_DIR / f"cooling-start-{time.strftime('%Y%m%d-%H%M%S')}"
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / "fvSolution").write_bytes(p.read_bytes())
    fv.set(SOLID_PATH, "yes")
    fv.save()
    return f"MELTING solidMode yes written (gpuFV switches by itself, no restart; backup {bdir.relative_to(case)}/)"


def solid_mode_entered(case: Path, log_name: str = "log.gpuFVRun", nbytes: int = 1 << 20) -> float | None:
    """When gpuFV's solid mode started, from the end of the case's log ('gpuFV: solid mode from t = X s')."""
    from .speed_options import entered_at
    p = case / log_name
    try:
        with open(p, "rb") as f:
            f.seek(max(0, p.stat().st_size - nbytes))
            return entered_at(f.read())
    except OSError:
        return None


# -- persisted state ------------------------------------------------------------------

@dataclass
class Action:
    id: str
    kinds: list[str]                  # speedup, coarse
    sim_time: float                   # the written time that triggered it
    reason: str
    step: str                         # stop_sent stopped edited resume_sent resumed | done failed cancelled
    created: float
    updated: float
    trigger_name: str = ""            # that time directory's name
    command_id: str = ""
    pid: int | None = None            # the process that was stopped
    run_id: str = ""                  # its gpuFV session
    stopped_time: str = ""            # the time directory the stop wrote
    backup: str = ""                  # .gpufv-ui/cooling-<stamp>
    changes: list[dict[str, Any]] = field(default_factory=list)
    resume_at: float | None = None
    new_pid: int | None = None
    error: str = ""
    notes: list[str] = field(default_factory=list)

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Action":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclass
class State:
    enabled: bool = False
    allow_restart: bool = False        # may stop and resume the running process
    settings: Settings = field(default_factory=Settings)
    phase: str = ""
    checked_time: str = ""             # the latest written time checked
    last_check: dict[str, Any] | None = None
    solid_since: float | None = None
    t_off: float | None = None
    t_off_rule: str = ""
    velocity: float | None = None
    radius: float | None = None
    note: str = ""                     # the latest thing worth showing
    actions: list[Action] = field(default_factory=list)
    updated: float = 0.0

    def applied(self) -> set[str]:
        return {k for a in self.actions if a.step == "done" for k in a.kinds}

    def open_action(self) -> Action | None:
        return next((a for a in self.actions if a.step in OPEN_STEPS), None)

    def holds_gpu(self) -> bool:
        a = self.open_action()
        return a is not None and a.step in GPU_HELD

    def set_laser(self, lo: LaserOff) -> None:
        self.t_off, self.t_off_rule, self.velocity, self.radius = lo.t_off, lo.rule, lo.velocity, lo.radius

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema"] = SCHEMA
        return d

    @classmethod
    def from_json(cls, d: Any) -> "State":
        st = cls()
        if not isinstance(d, dict):
            return st
        st.enabled = bool(d.get("enabled", False))
        st.allow_restart = bool(d.get("allow_restart", False))
        st.settings = Settings.from_json(d.get("settings"))
        for k in ("phase", "checked_time", "t_off_rule", "note"):
            if isinstance(d.get(k), str):
                setattr(st, k, d[k])
        for k in ("solid_since", "t_off", "velocity", "radius", "updated"):
            if _num(d.get(k)) is not None:
                setattr(st, k, float(d[k]))
        if isinstance(d.get("last_check"), dict):
            st.last_check = d["last_check"]
        st.actions = [Action.from_json(a) for a in d.get("actions") or [] if isinstance(a, dict)]
        return st


def state_path(case: Path) -> Path:
    return case / UI_DIR / STATE_FILE


def load(case: Path) -> State | None:
    try:
        return State.from_json(json.loads(state_path(case).read_text()))
    except (OSError, ValueError):
        return None


def save(case: Path, st: State) -> None:
    """Atomic (temp file + rename): a crash never leaves half a state."""
    p = state_path(case)
    p.parent.mkdir(exist_ok=True)
    st.updated = time.time()
    fd, tmp = tempfile.mkstemp(prefix=".cooling.", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(st.to_json(), f, indent=2)
        os.chmod(tmp, 0o644)                 # (mkstemp makes it 0600)
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def complete_write(case: Path, name: str, reference: str | None) -> str:
    """'' when time directory `name` looks complete: every file of the
    reference write (an earlier time) is there and not empty, uniform/time
    included. Else what is wrong."""
    d = case / name
    if not d.is_dir():
        return f"{name}/ does not exist"
    files = {p.name for p in d.iterdir() if p.is_file()}
    empty = sorted(f for f in files if (d / f).stat().st_size == 0)
    if empty:
        return f"{name}/ has empty files: {', '.join(empty[:5])}"
    if not (d / "uniform" / "time").is_file():
        return f"{name}/uniform/time is missing"
    if reference and reference != name and (case / reference).is_dir():
        # fields only: rayPaths.vtk (gpuFV laser-rays) is written only while rays are traced
        ref = {p.name for p in (case / reference).iterdir() if p.is_file() and not p.name.endswith(".vtk")}
        missing = sorted(ref - files)
        if missing:
            return f"{name}/ lacks {', '.join(missing[:6])} (written at {reference})"
    for f in ("alpha.phase1", "Temperature", "U", "p_rgh", "epsilon1"):
        if not field_exists(d / f):
            return f"{name}/{f} is missing"
    return ""


def latest_time(case: Path) -> tuple[float, str] | None:
    t = time_dirs(case)
    return t[-1] if t else None


# -- ETA ------------------------------------------------------------------------------

@dataclass
class Eta:
    seconds: float | None
    note: str
    t_switch: float | None = None


def solid_estimate(st: State, t: float) -> float | None:
    """When the time step is expected to be switched: laser off + the time a
    point stays molten (pool length / beam speed; 4 HS_a without a measured
    pool), or laser off + after_laser_off_s when that is earlier."""
    if st.t_off is None:
        return None
    if st.solid_since is not None:
        return st.solid_since
    v = abs(st.velocity or 0.0)
    length = None
    if st.last_check and _num(st.last_check.get("pool_length_mm")):
        length = float(st.last_check["pool_length_mm"]) * 1e-3
    elif st.radius:
        length = 4.0 * st.radius
    dwell = length / v if (length and v > 0) else 0.0
    est = max(t, st.t_off + dwell)
    if st.settings.after_laser_off_s is not None:
        est = min(est, max(t, st.t_off + st.settings.after_laser_off_s))
    return est


def eta(st: State | None, *, t: float | None, end: float | None, sim_rate: float | None,
        delta_t: float | None, s_per_step: float | None, solid_dt: float | None = None,
        solid_in_file: bool = False) -> Eta | None:
    """The ETA to endTime with cooling mode taken into account, or None when
    cooling changes nothing (off, no cooling phase, already applied: the
    measured rate then already shows it). Model: the measured simulated-time
    rate until the expected solidification, then the larger time step at the
    recent s/step (fewer epsilon iterations make it faster still), plus one
    restart per action still to come. Writes are not counted. solid_dt:
    the speed-up is gpuFV's solid mode, steps of solidModeMaxDeltaT then (the
    epsilon loop remains, so about the same s/step); solid_in_file: solidMode
    is already on, gpuFV switches without a restart."""
    if st is None or not st.enabled or st.t_off is None or t is None or not end or t >= end:
        return None
    s = st.settings
    if "speedup" in st.applied() or st.phase in ("finished", "failed", "off"):
        return None
    dt_after = solid_dt if solid_dt else s.max_delta_t
    if not sim_rate or sim_rate <= 0 or not delta_t or not s_per_step or dt_after <= delta_t * (1 + 1e-9):
        return None
    t_sw = min(end, solid_estimate(st, t) or t)
    n = restarts(s, solid_in_file)
    before = (t_sw - t) / sim_rate
    after = (end - t_sw) / dt_after * s_per_step
    total = before + after + n * RESTART_SECONDS
    how = "gpuFV's solid mode" if solid_dt else "Δt"
    return Eta(total, f"with cooling mode: {how} {fmt(dt_after)} s from about t = {t_sw:.4g} s "
                      f"(expected switch), {n} restart{'s' if n != 1 else ''}", t_sw)


def solid_eta_args(case: Path) -> dict[str, Any]:
    """eta() / cooled_steps() keywords for a case with gpuFV's solidMode on in its fvSolution: the time step after
    the switch is solidModeMaxDeltaT and the speed-up needs no restart ({} without solid mode)."""
    from . import speed_options as so
    try:
        o = so.read(FoamDict.from_file(case / "system" / "fvSolution"))
    except OSError:
        return {}
    return {"solid_dt": so.max_delta_t(o), "solid_in_file": True} if o.solid_mode else {}


def restarts(s: Settings, solid_in_file: bool = False) -> int:
    """Restarts still to come: none for the speed-up when gpuFV's solid mode is on in the file (the coarse write
    then goes in live, or with its own restart without runTimeModifiable)."""
    if solid_in_file:
        return 0
    return 1 + (1 if s.coarse_write is not None and not s.combine else 0)


def cooled_steps(st: State | None, lo: LaserOff, end: float | None, dt: float,
                 solid_dt: float | None = None) -> tuple[float, float] | None:
    """(steps to endTime with cooling mode, expected switch time) for a run
    from t = 0 at time step dt (Geometry & mesh estimates); None when
    cooling mode is off for the case or there is no cooling phase. solid_dt:
    the speed-up is gpuFV's solid mode (steps of solidModeMaxDeltaT)."""
    if st is None or not st.enabled or lo.t_off is None or not end or dt <= 0:
        return None
    tmp = State(settings=st.settings, last_check=st.last_check)
    tmp.set_laser(lo)
    t_sw = min(end, solid_estimate(tmp, 0.0) or end)
    return t_sw / dt + (end - t_sw) / max(dt, solid_dt or st.settings.max_delta_t), t_sw


@dataclass
class Saving:
    t_switch: float | None
    steps_before: float | None
    steps_after: float | None
    seconds: float | None
    writes_before: float | None
    writes_after: float | None
    note: str


def saving(st: State, cd: FoamDict, s_per_step: float | None) -> Saving:
    """Rough time saved by cooling mode over the rest of the run (Setup and
    the Start dialog): steps from the expected solidification to endTime at
    the current maxDeltaT and at the new one, and the writes."""
    end = cd.get_float("endTime")
    dt0 = cd.get_float("maxDeltaT")
    wi = cd.get_float("writeInterval")
    t_sw = solid_estimate(st, 0.0)
    if st.t_off is None or end is None or t_sw is None or t_sw >= end:
        return Saving(None, None, None, None, None, None, st.t_off_rule or "no cooling phase")
    s = st.settings
    n0 = (end - t_sw) / dt0 if dt0 else None
    n1 = (end - t_sw) / max(s.max_delta_t, dt0 or 0.0)
    secs = (n0 - n1) * s_per_step if (n0 is not None and s_per_step) else None
    w0 = (end - t_sw) / wi if wi else None
    w1 = (end - t_sw) / align_interval(end, s.coarse_write) if s.coarse_write else w0
    return Saving(t_sw, n0, n1, secs, w0, w1, "")
