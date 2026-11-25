"""The temperature-dependent Marangoni coefficient dsigma/dT(T) (gpuFV branch marangoni-sahoo, ce6b64e; the
solver side is session/beamWeldFoamModule.H readSahoo / sahooValue and beamWeldFoamMetalB.H).

Sahoo, DebRoy & McNallan 1988 (Metall. Trans. B 19B 483), eq. [6], a surface-active solute (S or O in steel):

    K = k1 exp(-dH / (R Tc)),  Tc = max(T, Tmin),  R = 8.314
    dsigma/dT = -A - R GammaS ln(1 + K a) - GammaS dH K a / ((1 + K a) Tc)

Steel's coefficient is then positive near the solidus (inward flow) and negative near the keyhole.

Keys:
- constant/phaseProperties (metal A): `dsigmadTModel constant|sahoo` (default constant: the constant dsigmadT,
  unchanged bit for bit). With sahoo, `sahooCoeffs { A GammaS k1 dH activity [Tmin] }`: the five are required
  (lookup), Tmin defaults to metal A's Tsolidus. dsigmadT is still read but not used.
- constant/physicalProperties.metalB (optional): dsigmadTModel defaults to metal A's; each sahooCoeffs entry
  defaults to metal A's (when metal A is sahoo; otherwise all five are required); Tmin defaults to metal B's
  Tsolidus (not to metal A's Tmin). `dsigmadTModel constant` there keeps metal B's constant dsigmadT.
- The solver stops (FatalIOError) unless Tmin > 0, GammaS, k1, activity >= 0 and -dH/(R Tmin) < 700, or for a
  model other than constant/sahoo.

Output: the field dsigmadT (N/(m K)) at every write while a model is on: the coefficient the Marangoni force used
in each cell (the metal A/B blend where there are two metals). > 0: surface flow towards the hot spot.

An older gpuFV ignores all of these keys without a word (OpenFOAM reads only what it looks up) and runs with
the constant dsigmadT: build_supports() checks the build the UI launches with.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from .materials import Derived

R = 8.314
MODEL = "dsigmadTModel"
BLOCK = "sahooCoeffs"
MODELS = ("constant", "sahoo")
SOLVER_COMMIT = "ce6b64e"          # gpuFV branch marangoni-sahoo
FIELD = "dsigmadT"                 # the output field (written only while a model is on)
REPORT_T = (1800.0, 2000.0, 2200.0, 2500.0, 3000.0)   # the temperatures the solver reports at startup
SCAN_TOP = 4000.0                  # the solver looks for the sign change from Tmin + 1 K up to here, by 1 K

REQUIRED = ("A", "GammaS", "k1", "dH", "activity")
# key -> (label, unit, help)
COEFFS = {
    "A": ("A, pure metal", "N/(m·K)", "-dσ/dT of the pure metal (Sahoo 1988: 4.3e-4 for iron; Keene: 4.9e-4)."),
    "GammaS": ("Γs, surface excess at saturation", "mol/m²", "Fe–S 1.3e-5, Fe–O 2.03e-5."),
    "k1": ("k1, entropy factor", "–", "Fe–S 3.18e-3, Fe–O 1.38e-2."),
    "dH": ("ΔH⁰, heat of adsorption", "J/mol", "Fe–S -1.662e5, Fe–O -1.463e5 (negative)."),
    "activity": ("a, solute activity", "wt%", "The solute content in wt% (activity coefficient 1), e.g. S from the "
                 "material certificate; 0 gives exactly -A."),
    "Tmin": ("Tmin, lower clamp of T", "K", "Below Tmin the value at Tmin is used. Optional: the metal's own "
             "Tsolidus (Ts; metal B's, not metal A's Tmin)."),
}
PRESETS = {   # solute -> GammaS, k1, dH (Sahoo 1988, Tables II and III)
    "Fe–S": {"GammaS": "1.3e-5", "k1": "3.18e-3", "dH": "-1.662e5"},
    "Fe–O": {"GammaS": "2.03e-5", "k1": "1.38e-2", "dH": "-1.463e5"},
}
A_VALUES = (("4.3e-4", "Sahoo 1988"), ("4.9e-4", "Keene"))
ACTIVITIES = ("0.006", "0.010", "0.015")     # wt% S of a cold-rolled low-carbon steel (no certificate)
START = {"A": "4.3e-4", **PRESETS["Fe–S"], "activity": "0.010"}   # what switching to sahoo stages


@dataclass(frozen=True)
class Coeffs:
    A: float
    GammaS: float
    k1: float
    dH: float
    activity: float
    Tmin: float


def value(c: Coeffs, T):
    """dsigma/dT [N/(m K)] at T (a number or an array), in the solver's order of operations
    (beamWeldFoamModule.H sahooValue, the kernel's expression)."""
    rgs, gsdh, k1a, mdhr = R * c.GammaS, c.GammaS * c.dH, c.k1 * c.activity, -c.dH / R
    tc = np.maximum(np.asarray(T, dtype=float), c.Tmin)
    ka = k1a * np.exp(mdhr / tc)
    out = ((-c.A) - (rgs * np.log1p(ka))) - ((gsdh * ka) / ((1.0 + ka) * tc))
    return float(out) if np.ndim(out) == 0 else out


def sign_change(c: Coeffs) -> float | None:
    """The first temperature (Tmin + 1, + 2, ... K up to 4000 K, as the solver scans) where the sign differs
    from the sign at Tmin; None when it does not change."""
    pos = value(c, c.Tmin) > 0
    ts = c.Tmin + np.arange(1.0, math.floor(max(SCAN_TOP - c.Tmin, 0.0)) + 1.0)
    if ts.size == 0:
        return None
    hit = np.nonzero((value(c, ts) > 0) != pos)[0]
    return float(ts[hit[0]]) if hit.size else None


def errors(c: Coeffs) -> list[str]:
    """What makes the solver stop (readSahoo's FatalIOError)."""
    out = []
    if not c.Tmin > 0:
        out.append(f"Tmin {c.Tmin:g} must be > 0")
    for k in ("GammaS", "k1", "activity"):
        if not getattr(c, k) >= 0:
            out.append(f"{k} {getattr(c, k):g} must be ≥ 0")
    if c.Tmin > 0 and not (-c.dH / R) / c.Tmin < 700:
        out.append(f"-dH/(R·Tmin) = {(-c.dH / R) / c.Tmin:.4g} must be < 700 (exp overflow)")
    return out


@dataclass
class Side:
    """One metal's model as the solver resolves it."""
    metal: str                                   # "metal A" / "metal B"
    model: str                                   # constant / sahoo / anything else (an error)
    model_from: str = ""                         # "" (in its file), "default", "metal A"
    coeffs: Coeffs | None = None                 # None: constant, or sahoo with a missing entry
    missing: list[str] = field(default_factory=list)
    source: dict[str, str] = field(default_factory=dict)   # key -> "" (own), "metal A", "Tsolidus"

    @property
    def sahoo(self) -> bool:
        return self.model == "sahoo"


Values = dict  # key -> float | None (None: not in the file)


def resolve_a(model: str | None, vals: Values, tsolidus: float | None) -> Side:
    s = Side("metal A", (model or "constant").strip(), "" if model else "default")
    if s.sahoo:
        _fill(s, vals, None, tsolidus)
    return s


def resolve_b(model: str | None, vals: Values, a: Side, tsolidus_b: float | None) -> Side:
    if model:
        s = Side("metal B", model.strip())
    else:
        s = Side("metal B", "sahoo" if a.sahoo else "constant", "metal A")
    if s.sahoo:
        _fill(s, vals, a if a.sahoo else None, tsolidus_b)
    return s


def _fill(s: Side, vals: Values, fallback: Side | None, tsolidus: float | None) -> None:
    got: dict[str, float] = {}
    for k in REQUIRED:
        v = vals.get(k)
        if v is not None:
            got[k], s.source[k] = v, ""
        elif fallback is not None and fallback.coeffs is not None:
            got[k], s.source[k] = getattr(fallback.coeffs, k), "metal A"
        else:
            s.missing.append(k)
    t = vals.get("Tmin")
    if t is not None:
        got["Tmin"], s.source["Tmin"] = t, ""
    elif tsolidus is not None:
        got["Tmin"], s.source["Tmin"] = tsolidus, "Tsolidus"
    else:
        s.missing.append("Tmin (no Tsolidus either)")
    if not s.missing:
        s.coeffs = Coeffs(**got)


def same(a: Side, b: Side) -> bool:
    """Metal B with exactly metal A's coefficients (the solver then needs no blend of dsigma/dT)."""
    return a.coeffs is not None and b.coeffs is not None and a.coeffs == b.coeffs


def fmt(v: float) -> str:
    return f"{v:+.3g}"


def describe(c: Coeffs) -> str:
    vals = " / ".join(f"{value(c, t) * 1e4:+.2f}" for t in REPORT_T)
    tx = sign_change(c)
    sign = "positive" if value(c, c.Tmin) > 0 else "negative"
    return (f"{vals} ×1e-4 N/(m·K) at {'/'.join(f'{t:.0f}' for t in REPORT_T)} K; {sign} at Tmin {c.Tmin:g} K"
            + (f", changes sign at {tx:.0f} K" if tx is not None else ", no sign change up to 4000 K"))


def checks(a: Side, b: Side | None, *, dsigmadT_a: float | None, b_has_dsigmadT: bool,
           supported: bool | None) -> list[Derived]:
    """The Checks panel rows of the model (a: metal A, b: metal B when it is on)."""
    out: list[Derived] = []
    sides = [a] + ([b] if b is not None else [])
    for s in sides:
        name = "Marangoni " + s.metal
        if s.model not in MODELS:
            out.append(Derived(name, f"dsigmadTModel {s.model}", "crit",
                               "The solver stops: dsigmadTModel is constant or sahoo."))
            continue
        if not s.sahoo:
            continue
        if s.missing:
            where = "constant/phaseProperties" if s.metal == "metal A" else "physicalProperties.metalB"
            out.append(Derived(name, "sahooCoeffs: missing " + ", ".join(s.missing), "crit",
                               f"The solver stops: these entries of {BLOCK} in {where} have no default"
                               + (" (metal A does not use the Sahoo model, so metal B gets nothing from it)."
                                  if s.metal == "metal B" else ".")))
            continue
        errs = errors(s.coeffs)
        if errs:
            out.append(Derived(name, "; ".join(errs), "crit", "The solver stops (readSahoo)."))
            continue
        label = "Marangoni " + (f"{s.metal}, the same as metal A" if s.metal == "metal B" and same(a, s) else s.metal)
        out.append(Derived(label, "Sahoo dσ/dT", "", describe(s.coeffs)))
    if a.sahoo and dsigmadT_a is not None:
        out.append(Derived("Marangoni metal A", f"dsigmadT {dsigmadT_a:g} not used", "",
                           "dsigmadTModel sahoo: phaseProperties dsigmadT is still read but not used."))
    if b is not None and b.sahoo and b_has_dsigmadT:
        out.append(Derived("Marangoni metal B", "its dsigmadT is not used", "warn",
                           "Metal B uses the Sahoo model" + (" (from metal A)" if b.model_from else "")
                           + "; set dsigmadTModel constant in physicalProperties.metalB to use its dsigmadT."))
    if b is not None and a.sahoo and not b.sahoo and b.model in MODELS:
        out.append(Derived("Marangoni metal B", "constant dsigmadT", "",
                           "Metal B keeps its constant dsigmadT (or metal A's): the force blends the two."))
    if any(s.sahoo for s in sides) and supported is False:
        out.append(Derived("Marangoni model", "not in this gpuFV build", "crit",
                           f"The build the UI launches with (gpufv.env_script) does not read {MODEL}: it would run "
                           f"with the constant dsigmadT without a word. It needs gpuFV {SOLVER_COMMIT} "
                           f"(branch marangoni-sahoo) or later."))
    return out


# -- the build the UI launches with ---------------------------------------------------------------------------

MARKER = b"dsigmadTModel"


def session_lib(env_script: Path) -> Path | None:
    """libgpuFVSession.so of the gpuFV tree env_script belongs to (etc/env.sh -> <root>/platforms/*/lib)."""
    root = Path(env_script).expanduser().parent.parent
    libs = sorted(root.glob("platforms/*/lib/libgpuFVSession.so"))
    libs = [p for p in libs if "-oracle" not in p.parent.parent.name] or libs
    return libs[0] if libs else None


@lru_cache(maxsize=8)
def _has_marker(path: str, _mtime: float, _size: int) -> bool:
    """(_mtime, _size: cache keys only, so a rebuilt library is read again)"""
    with open(path, "rb") as f:
        return MARKER in f.read()


def build_supports(env_script: Path) -> bool | None:
    """Does the build read dsigmadTModel? None when it cannot be told (no library found)."""
    lib = session_lib(env_script)
    if lib is None:
        return None
    try:
        st = lib.stat()
        return _has_marker(str(lib), st.st_mtime, st.st_size)
    except OSError:
        return None


# -- the solver's startup report (log.gpuFVRun) ---------------------------------------------------------------

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_HEAD = re.compile(r"^gpuFV: Marangoni dsigmadT model sahoo \(([^)]*)\): (.*)$")
_VALS = re.compile(r"^\s*dsigmadT at ([\d/]+) K:\s*(.*)$")
_SIGN = re.compile(r"^\s*sign: (positive|negative) at Tmin(?:, changes sign at (" + _NUM + r") K)?")
_UNUSED = re.compile(r"^gpuFV: (?:dsigmadTModel sahoo: phaseProperties dsigmadT (\S+) is not used for metal A"
                     r"|metal B's dsigmadT (\S+) is not used.*)$")


@dataclass
class LogReport:
    metal: str                                    # "metal A", "metal B", "metal B, the same as metal A"
    params: dict[str, float] = field(default_factory=dict)
    temps: list[float] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    sign: str = ""
    change_at: float | None = None


@dataclass
class LogScan:
    reports: list[LogReport] = field(default_factory=list)
    unused: list[str] = field(default_factory=list)          # the "... is not used" lines


def scan_log(path: Path, max_lines: int = 3000) -> LogScan:
    """The Sahoo startup lines of a log (the first max_lines lines: they are written before the first step)."""
    out = LogScan()
    try:
        f = open(path, "rb")
    except OSError:
        return out
    cur: LogReport | None = None
    with f:
        for n, b in enumerate(f):
            if n >= max_lines:
                break
            line = b.decode("latin-1").rstrip("\r\n")
            m = _HEAD.match(line)
            if m:
                cur = LogReport(m.group(1))
                for part in m.group(2).split(","):
                    kv = part.split()
                    if len(kv) == 2:
                        try:
                            cur.params[kv[0]] = float(kv[1])
                        except ValueError:
                            pass
                out.reports.append(cur)
                continue
            if cur is not None:
                m = _VALS.match(line)
                if m:
                    cur.temps = [float(t) for t in m.group(1).split("/")]
                    cur.values = [float(v) for v in re.findall(_NUM, m.group(2))]
                    continue
                m = _SIGN.match(line)
                if m:
                    cur.sign = m.group(1)
                    cur.change_at = float(m.group(2)) if m.group(2) else None
                    cur = None
                    continue
            if _UNUSED.match(line):
                out.unused.append(line[len("gpuFV: "):])
    return out


def report_coeffs(r: LogReport) -> Coeffs | None:
    try:
        return Coeffs(**{k: r.params[k] for k in (*REQUIRED, "Tmin")})
    except KeyError:
        return None


def curve(c: Coeffs, t0: float = 1500.0, t1: float = 3500.0, step: float = 10.0) -> list[list[float]]:
    """[[T, dsigma/dT ×1e4], ...] for a chart."""
    ts = np.arange(t0, t1 + step / 2, step)
    return [[float(t), float(v) * 1e4] for t, v in zip(ts, value(c, ts))]
