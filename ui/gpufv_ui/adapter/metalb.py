"""beamWeldFoam's optional second metal, "metal B" (the user's fork,
gustavodominoni/beamWeldFoam PR #4; ported in gpuFV's Phase 9,
session/beamWeldFoamMetalB.H, which reads the same entries).

The solver enables it when constant/physicalProperties.metalB exists, and
then reads the field alpha.metalB (metal B's volume fraction, MUST_READ) at
the start time. Phase 1 is the metal, metal A where alpha.metalB is 0
(metalB.C, readMetalB):

- required in physicalProperties.metalB: rho nu cp kappa Tsolidus Tliquidus
  LatentHeat beta (plain numbers); cpsolid and kappasolid default to metal
  B's cp and kappa;
- optional: Tvap, Mm, LatentHeatVap, dsigmadT (default: metal A's, in
  constant/phaseProperties) and sigma (only when metal A's sigma is a plain
  number; the solver stops otherwise). Values that differ from metal A's
  switch on Raoult's-law vaporisation, the solutal Marangoni term and the
  blended dsigma/dT.

Here: the starting files the UI writes when metal B is added (a property
file with metal A's values, alpha.metalB made from alpha.phase1 with every
value 0) and the checks shown in Setup > Materials.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Config
from .cases import started_reason
from .fields import time_dirs
from .foamdict import DELETE_FILE, NEW_FILE, FoamDict, has_binary_data  # noqa: F401  (re-exported)
from .materials import Derived, derived, split_value

PROPS = "constant/physicalProperties.metalB"
ALPHA = "alpha.metalB"
FRACTION = "metalBFraction"
PHASE1 = "constant/physicalProperties.phase1"
IFACE = "constant/phaseProperties"

REQUIRED = ("rho", "nu", "cp", "kappa", "Tsolidus", "Tliquidus", "LatentHeat", "beta")
OPTIONAL_OWN = {"cpsolid": "cp", "kappasolid": "kappa"}           # default: metal B's own value
FROM_METAL_A = ("Tvap", "Mm", "LatentHeatVap", "dsigmadT", "sigma")   # default: metal A's (phaseProperties)

# (key, comment) in the order written; units in ASCII (the files are latin-1)
_LAYOUT = [
    ("nu", "Kinematic viscosity of the liquid [m^2/s]"),
    ("rho", "Density [kg/m^3]"),
    ("cp", "Liquid specific heat capacity [J/kg/K]"),
    ("cpsolid", "Solid specific heat capacity [J/kg/K]"),
    ("kappa", "Liquid thermal conductivity [W/m/K]"),
    ("kappasolid", "Solid thermal conductivity [W/m/K]"),
    ("Tsolidus", "Solidus temperature [K]"),
    ("Tliquidus", "Liquidus temperature [K]"),
    ("LatentHeat", "Latent heat of fusion [J/kg]"),
    ("beta", "Thermal expansion coefficient [1/K]"),
]

_HEADER = """/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  13
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{
    format      ascii;
    class       dictionary;
    location    "constant";
    object      physicalProperties.metalB;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

// Metal B: beamWeldFoam's second metal (its volume fraction is alpha.metalB).
// The presence of this file enables it. Written by the gpuFV UI with the
// values of metal A (constant/physicalProperties.phase1): replace them with
// the data of metal B.

"""

_FOOTER = """
// Optional vaporisation and surface properties of metal B: Tvap, Mm,
// LatentHeatVap, sigma, dsigmadT. When absent, those of metal A in
// constant/phaseProperties are used.

// ************************************************************************* //
"""


def _num(doc: FoamDict | None, key: str) -> str | None:
    if doc is None:
        return None
    e = doc.find(key)
    if e is None or e.parent or e.is_block:
        return None
    sv = split_value(doc.raw(e))
    return sv[1] if sv else None


def props_template(phase1: FoamDict | None) -> str:
    """physicalProperties.metalB with metal A's numbers (plain numbers: the
    solver reads them as scalars, without dimensions). An entry metal A does
    not have is left out (a required one is then flagged by the checks)."""
    lines = []
    for key, comment in _LAYOUT:
        v = _num(phase1, key)
        if v is None:
            continue
        lines.append(f"// {comment}\n{key:<15} {v};\n\n")
    return _HEADER + "".join(lines).rstrip("\n") + "\n" + _FOOTER


def alpha_template(alpha1_text: str) -> str | None:
    """alpha.metalB from a plain-text alpha.phase1: the same boundary types,
    every value 0. None when alpha.phase1 holds per-cell/per-face data."""
    if has_binary_data(alpha1_text.encode("latin-1")) or re.search(r"\bnonuniform\b", alpha1_text):
        return None
    t = re.sub(r'(\bobject\s+)"?[^\s;"]+"?(\s*;)', r"\1alpha.metalB\2", alpha1_text, count=1)   # FoamFile header
    return re.sub(r"\buniform\s+[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", "uniform 0", t)


def alpha_source(case: Path) -> str | None:
    """The text alpha.metalB is made from: a plain-text alpha.phase1 of
    initial/, else of the first time directory."""
    cands = [case / "initial" / "alpha.phase1"]
    times = time_dirs(case)
    if times:
        cands.append(case / times[0][1] / "alpha.phase1")
    for p in cands:
        try:
            t = alpha_template(p.read_bytes().decode("latin-1"))
        except OSError:
            continue
        if t is not None:
            return t
    return None


@dataclass
class Staging:
    files: dict[str, str] = field(default_factory=dict)      # rel -> text of the new file
    notes: list[str] = field(default_factory=list)


def stage_new(case: Path, cfg: Config) -> Staging:
    """The files 'Add metal B' creates: the property file and alpha.metalB in
    initial/ and, in a case that has not run, in its start-time directory."""
    st = Staging()
    if not (case / PROPS).exists():
        try:
            phase1 = FoamDict.from_file(case / PHASE1)
        except OSError:
            phase1 = None
        st.files[PROPS] = props_template(phase1)
    alpha = alpha_source(case)
    targets = []
    if (case / "initial").is_dir():
        targets.append("initial")
    times = time_dirs(case)
    if times and not started_reason(case, cfg):
        targets.append(times[0][1])
    for d in targets:
        if (case / d / ALPHA).exists():
            continue
        if alpha is None:
            st.notes.append(f"{d}/{ALPHA} is not created: alpha.phase1 holds per-cell data. Setup > Geometry & mesh "
                            f"> Generate new case creates it.")
        else:
            st.files[f"{d}/{ALPHA}"] = alpha
    if not targets:
        st.notes.append(f"{ALPHA} is not created here (the case has run and has no initial/): Generate new case "
                        f"(Geometry & mesh) creates it.")
    return st


Pending = dict  # (file, dictionary path) -> value text, as in web.context.Ctx.pending


def pending_new(pending: Pending) -> set[str]:
    return {f for (f, p) in pending if p == NEW_FILE}


def pending_deleted(pending: Pending) -> set[str]:
    return {f for (f, p) in pending if p == DELETE_FILE}


def is_on(case: Path, pending: Pending) -> bool:
    """Is metal B on once the pending changes are saved?"""
    return PROPS in pending_new(pending) or ((case / PROPS).exists() and PROPS not in pending_deleted(pending))


def alpha_files(case: Path) -> list[str]:
    """alpha.metalB as the solver reads it: in initial/ and in the start time (the latest)."""
    times = time_dirs(case)
    dirs = ["initial"] + ([times[-1][1]] if times else [])
    return [f"{d}/{ALPHA}" for d in dirs if (case / d / ALPHA).exists()]


def add(case: Path, cfg: Config, pending: Pending) -> Staging:
    """'Add metal B': stage the new files. While the removal of metal B is
    staged, Add undoes it instead (the files are still there)."""
    st = Staging()
    if PROPS in pending_deleted(pending):
        for f in [f for f in pending_deleted(pending) if f == PROPS or f.endswith("/" + ALPHA)]:
            pending.pop((f, DELETE_FILE), None)
        return st
    st = stage_new(case, cfg)
    for rel, text in st.files.items():
        pending[(rel, NEW_FILE)] = text
    return st


def remove(case: Path, pending: Pending, *, delete_alpha: bool = True) -> list[str]:
    """'Remove metal B'. Metal B that is only staged: drop the staged files
    and the edits made on them. Metal B on disk: stage the deletion of its
    property file (and, with delete_alpha, of alpha.metalB in initial/ and
    the start time; a backup is kept when saved). Returns the staged
    deletions."""
    for k in [k for k in pending if k[0] == PROPS and k[1] != DELETE_FILE]:
        del pending[k]                                      # edits of the file that goes away
    for f in pending_new(pending):
        if f == PROPS or f.endswith("/" + ALPHA):
            del pending[(f, NEW_FILE)]
    out: list[str] = []
    if (case / PROPS).exists():
        pending[(PROPS, DELETE_FILE)] = ""
        out.append(PROPS)
    if delete_alpha:
        for f in alpha_files(case):
            pending[(f, DELETE_FILE)] = ""
            out.append(f)
    return out


def start_field_ok(case: Path, pending_new: set[str]) -> tuple[bool, str]:
    """Is alpha.metalB in the time directory the solver starts from (the
    latest), on disk or as a pending new file?"""
    times = time_dirs(case)
    if not times:
        return False, ""
    t = times[-1][1]
    return (case / t / ALPHA).exists() or f"{t}/{ALPHA}" in pending_new, t


def alpha_without_props(case: Path, pending_new: set[str], props_removed: bool = False,
                        deleted: set[str] | frozenset[str] = frozenset()) -> Derived | None:
    """alpha.metalB in initial/ or the start time while there is no
    physicalProperties.metalB (on disk or pending): gpuFV then runs one metal
    and ignores alpha.metalB without a word. `deleted`: files whose deletion
    is pending."""
    has_props = ((case / PROPS).exists() and not props_removed) or PROPS in pending_new
    if has_props:
        return None
    times = time_dirs(case)
    dirs = ["initial"] + ([times[-1][1]] if times else [])
    found = [d for d in dirs if ((case / d / ALPHA).exists() and f"{d}/{ALPHA}" not in deleted)
             or f"{d}/{ALPHA}" in pending_new]
    if not found:
        return None
    return Derived("Metal B", f"{ALPHA} without {PROPS}", "warn",
                   f"{', '.join(f'{d}/{ALPHA}' for d in found)} is there but {PROPS} is not: gpuFV runs a single "
                   f"metal and ignores {ALPHA}. Add metal B (Setup > Materials) or delete the field.")


def options(b: dict[str, float | None], a_iface: dict[str, float | None], sigma_given: bool) -> list[str]:
    """The solver switches these values turn on (metalB.C readMetalB)."""
    out = []
    vap = [k for k in ("Tvap", "Mm", "LatentHeatVap") if b.get(k) is not None and b.get(k) != a_iface.get(k)]
    if vap:
        out.append("vaporisation of each metal (Raoult's law), from " + ", ".join(vap))
    if sigma_given and b.get("sigma") is not None and b.get("sigma") != a_iface.get("sigma"):
        out.append("blended surface tension and the solutal Marangoni force, from sigma")
    if b.get("dsigmadT") is not None and b.get("dsigmadT") != a_iface.get("dsigmadT"):
        out.append("blended dsigma/dT (thermal Marangoni), from dsigmadT")
    return out


def checks(b: dict[str, float | None], a_iface: dict[str, float | None], *, sigma_a_number: bool,
           sigma_given: bool, alpha_ok: bool, start: str, rho_a: float | None = None) -> list[Derived]:
    """Metal B's checks and derived values; b holds metal B's values
    (pending edits included, None when absent), rho_a metal A's density."""
    out: list[Derived] = []
    missing = [k for k in REQUIRED if b.get(k) is None]
    if missing:
        out.append(Derived("Metal B", "missing " + ", ".join(missing), "crit",
                           "beamWeldFoam stops: these entries of physicalProperties.metalB have no default."))
    # gpuFV stops unless both densities and molar masses are positive (the
    # mole fraction of Raoult's law is then in [0, 1])
    mm_b = b.get("Mm") if b.get("Mm") is not None else a_iface.get("Mm")
    bad = [name for name, v in (("rho (metal B)", b.get("rho")), ("rho (metal A)", rho_a),
                                ("Mm (metal B)", mm_b), ("Mm (metal A)", a_iface.get("Mm")))
           if v is not None and not v > 0]
    if bad:
        out.append(Derived("Metal B", "not positive: " + ", ".join(bad), "crit",
                           "gpuFV stops: metal B needs positive densities and molar masses."))
    if sigma_given and not sigma_a_number:
        out.append(Derived("Metal B surface tension", "not allowed here", "crit",
                           "sigma of metal B can only be given when metal A's sigma (phaseProperties) is a constant: "
                           "beamWeldFoam stops otherwise."))
    elif sigma_given and b.get("sigma") is not None and a_iface.get("sigma") == 0:
        out.append(Derived("Metal B surface tension", "metal A's sigma is 0", "crit",
                           "The blend uses sigmaB/sigmaA: with metal A's sigma = 0 it is infinite and the forces become "
                           "NaN (gpuFV and the CPU solver alike). Give metal A a sigma > 0 or remove metal B's."))
    if not alpha_ok:
        where = f"{start}/" if start else "the start time"
        out.append(Derived("Start field", f"{ALPHA} missing in {where}", "crit",
                           f"gpuFV stops: it must read {ALPHA} at the start time when {PROPS} exists. Setup > "
                           f"Geometry & mesh > Generate new case creates it with the plate regions of metal B."))
    full = dict(b)
    for k in ("cpsolid", "kappasolid"):
        if full.get(k) is None:
            full[k] = full.get(OPTIONAL_OWN[k])
    iface_b = {k: (b.get(k) if b.get(k) is not None else a_iface.get(k)) for k in ("Tvap", "Mm", "LatentHeatVap")}
    for d in derived(full, iface_b):
        out.append(Derived(f"Metal B: {d.label}", d.value, d.level, d.help))
    for o in options(b, a_iface, sigma_given):
        out.append(Derived("Metal B switches on", o, "", "These differ from metal A's values (metalB.C readMetalB)."))
    return out
