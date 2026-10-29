"""gpuFV's opt-in speed options in MELTING (system/fvSolution; gpuFV 3c5b53e/14e691a): pure parts, no NiceGUI.

- solidSurfaceTension no; solidSurfaceMarangoni no; (default yes = beamWeldFoam): the surface-tension (+ recoil) and
  Marangoni face forces scaled by the surface's liquid share clamp01((T - TSolidus)/(TLiquidus - TSolidus)), the
  lower of metal A's and B's solidus and liquidus. On solid surfaces the CSF force drove 15-75 m/s gas currents that
  set the time step through the Courant number (LasSim_2_16mm_1500W(2), 1 ms: all solid 4150 -> 2043 steps; laser
  on 3377 -> 2785, molten cells and peak T -1.3 %, fusion-zone Jaccard 0.998). The UI writes both as one switch.
- solidMode yes; [solidModeStart <s>] [solidModeMargin 50] [solidModeMaxDeltaT 1e-4] [solidModeCheckInterval 100]:
  once the beam power is 0 and the metal's peak T < TSolidus - margin (checked every CheckInterval steps), or from
  solidModeStart, only the energy equation is solved (U = 0, no alpha or pressure step) with maxDeltaT up to
  solidModeMaxDeltaT, inside the running process (log: "gpuFV: solid mode from t = ..."). 1 ms all solid: 45 steps
  instead of 4150, bulk metal T within 0.35 K.
beamWeldFoam on the CPU (foamRun) ignores all of them."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .foamdict import FoamDict

FILE = "system/fvSolution"
SURFACE_KEYS = ("MELTING/solidSurfaceTension", "MELTING/solidSurfaceMarangoni")
SOLID = "MELTING/solidMode"
SOLID_PARAMS = {             # key: (default, unit, help)
    "solidModeStart": (None, "s", "Enter solid mode at this time whatever the temperature (empty: by the test below)"),
    "solidModeMargin": (50.0, "K", "Enter once the metal's peak T is this far below TSolidus (and the power is 0)"),
    "solidModeMaxDeltaT": (1e-4, "s", "maxDeltaT in solid mode (no flow: no Courant limit)"),
    "solidModeCheckInterval": (100, "steps", "How often the solid test runs"),
}
CPU_NOTE = "gpuFV only: beamWeldFoam on the CPU (foamRun) ignores these options."
LOG_RX = re.compile(rb"gpuFV: solid mode from t = ([0-9.eE+-]+) s")
# the gpuFV commits that brought solid mode, and solid mode with metal B
SOLID_COMMIT, SOLID_METAL_B_COMMIT = "2a5685d", "bab7671"


def is_yes(v: str | None) -> bool | None:
    """OpenFOAM's switch words -> True / False; None when absent or not a switch."""
    if v is None:
        return None
    w = v.strip().split()[0].lower() if v.strip() else ""
    return True if w in ("yes", "on", "true", "y", "t") else False if w in ("no", "off", "false", "n", "f", "none") \
        else None


@dataclass
class Options:
    liquid_surface_only: bool = False     # both solidSurface* no
    surface_mixed: bool = False           # only one of the two is no
    solid_mode: bool = False
    params: dict[str, str | None] = None  # the solidMode* values as written (None: default)

    def __post_init__(self) -> None:
        if self.params is None:
            self.params = {k: None for k in SOLID_PARAMS}


def read(fv: FoamDict | None, pending: dict | None = None) -> Options:
    """The options as gpuFV would read them: pending edits ((FILE, path) -> value, None = removed) over the file."""
    pending = pending or {}

    def get(path: str) -> str | None:
        if (FILE, path) in pending:
            return pending[(FILE, path)]
        return fv.get(path) if fv else None
    surf = [is_yes(get(k)) is False for k in SURFACE_KEYS]
    o = Options(liquid_surface_only=all(surf), surface_mixed=any(surf) and not all(surf),
                solid_mode=bool(is_yes(get(SOLID))))
    o.params = {k: get(f"MELTING/{k}") for k in SOLID_PARAMS}
    return o


def surface_edits(on: bool, fv: FoamDict | None) -> dict[str, str | None]:
    """The pending edits (path -> value; None removes) for the 'surface forces only on liquid surfaces' switch:
    on writes both 'no'; off removes them (gpuFV's default is yes) where the file has them."""
    if on:
        return {k: "no" for k in SURFACE_KEYS}
    return {k: None for k in SURFACE_KEYS if fv is not None and fv.find(k) is not None}


def solid_edits(on: bool, params: dict[str, str | None], fv: FoamDict | None) -> dict[str, str | None]:
    """solidMode yes and its parameters (an empty value: the entry removed, gpuFV's default applies); off removes
    solidMode and the parameters the file has."""
    has = lambda p: fv is not None and fv.find(p) is not None  # noqa: E731
    if not on:
        return {p: None for p in [SOLID] + [f"MELTING/{k}" for k in SOLID_PARAMS] if has(p)}
    out: dict[str, str | None] = {SOLID: "yes"}
    for k, v in params.items():
        p = f"MELTING/{k}"
        v = (v or "").strip()
        if v:
            out[p] = v
        elif has(p):
            out[p] = None
    return out


def validate_params(params: dict[str, str | None]) -> list[str]:
    errs = []
    for k, v in params.items():
        v = (v or "").strip()
        if not v:
            continue
        try:
            x = float(v)
        except ValueError:
            errs.append(f"{k}: '{v}' is not a number")
            continue
        if k == "solidModeCheckInterval" and (x < 1 or x != int(x)):
            errs.append(f"{k}: a whole number of steps >= 1")
        elif k in ("solidModeMaxDeltaT",) and x <= 0:
            errs.append(f"{k}: must be > 0")
        elif k in ("solidModeMargin", "solidModeStart") and x < 0:
            errs.append(f"{k}: must be >= 0")
    return errs


def max_delta_t(o: Options) -> float:
    v = o.params.get("solidModeMaxDeltaT")
    try:
        return float(v) if v not in (None, "") else float(SOLID_PARAMS["solidModeMaxDeltaT"][0])
    except ValueError:
        return float(SOLID_PARAMS["solidModeMaxDeltaT"][0])


def recommendation(t_off: float | None, end_time: float | None, o: Options) -> str:
    """'' or a hint: the cooling phase (laser off to endTime) is longer than the laser-on time."""
    if t_off is None or not end_time or end_time <= t_off:
        return ""
    cool, on = end_time - t_off, t_off
    if cool <= on:
        return ""
    missing = [x for x, ok in (("solid mode", o.solid_mode), ("surface forces only on liquid surfaces",
                                                              o.liquid_surface_only)) if not ok]
    if not missing:
        return ""
    return (f"The cooling phase ({cool:.3g} s after laser off at {t_off:.3g} s) is longer than the laser-on time: "
            f"{' and '.join(missing)} would shorten it the most.")


def entered_at(log_tail: bytes) -> float | None:
    """When gpuFV entered solid mode, from its log ('gpuFV: solid mode from t = X s'), else None."""
    m = None
    for m in LOG_RX.finditer(log_tail):
        pass
    try:
        return float(m.group(1)) if m else None
    except ValueError:
        return None


def snapshot_commit(case: Path, snapshot_dir: str = "gpufv-binaries") -> str | None:
    """The gpuFV commit of the case's binaries snapshot (<case>/<snapshot_dir>/commit.txt: 'hash subject'), or
    None when the case has none (run.sh then uses the current build)."""
    try:
        txt = (case / snapshot_dir / "commit.txt").read_text().split()
    except OSError:
        return None
    return txt[0] if txt and re.fullmatch(r"[0-9a-f]{6,40}", txt[0]) else None


def _ancestor(repo: Path, a: str, b: str) -> bool | None:
    try:
        r = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", a, b], capture_output=True,
                           timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return True if r.returncode == 0 else False if r.returncode == 1 else None


def support(case: Path, repo: Path, *, metal_b: bool, snapshot_dir: str = "gpufv-binaries") -> tuple[bool, str]:
    """Can this case's binaries run solidMode? (ok, why). A case without a snapshot uses the current build."""
    snap = snapshot_commit(case, snapshot_dir)
    if snap is None:
        return True, "no binaries snapshot: the current build"
    need = SOLID_METAL_B_COMMIT if metal_b else SOLID_COMMIT
    got = _ancestor(repo, need, snap)
    if got is None:
        return False, f"could not compare the snapshot {snap} with {need} (git)"
    if not got:
        return False, (f"the case's binaries ({snap}) predate solid mode{' with metal B' if metal_b else ''} "
                       f"(gpuFV {need})")
    return True, f"binaries {snap} include {need}"
