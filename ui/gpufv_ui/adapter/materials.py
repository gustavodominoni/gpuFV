"""Material properties (constant/physicalProperties.*, phaseProperties).

Values are plain numbers or dimensioned ("[0 2 -1 0 0 0 0] 2e-06",
"nu [0 2 -1 0 0] 2e-06"): the editor changes only the number and keeps the
dimension prefix as written. Also the derived checks shown next to the
table (melting range, diffusivity, Prandtl number...).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_VALUE = re.compile(rf"^(?P<pre>(?:\w+\s+)?\[[^\]]*\]\s*)?(?P<num>{_NUM})$")


def split_value(raw: str | None) -> tuple[str, str] | None:
    """(dimension prefix, number text) of a value, or None when it is not
    a (dimensioned) number: ('', '1100'), ('[0 2 -1 0 0 0 0] ', '2e-06')."""
    if raw is None:
        return None
    m = _VALUE.match(raw.strip())
    if not m:
        return None
    return m.group("pre") or "", m.group("num")


def is_number(text: str) -> bool:
    return re.fullmatch(_NUM, text.strip()) is not None


def to_float(raw: str | None) -> float | None:
    sv = split_value(raw)
    return float(sv[1]) if sv else None


@dataclass
class Derived:
    label: str
    value: str
    level: str = ""          # "", "warn", "crit"
    help: str = ""


def _g(d: dict[str, float | None], k: str, fallback: str = "") -> float | None:
    v = d.get(k)
    if v is None and fallback:
        v = d.get(fallback)
    return v


def derived(metal: dict[str, float | None], iface: dict[str, float | None]) -> list[Derived]:
    """Checks and derived numbers of the metal phase (values with pending
    edits). Missing values are skipped."""
    out: list[Derived] = []
    ts, tl = metal.get("Tsolidus"), metal.get("Tliquidus")
    if ts is not None and tl is not None:
        if tl <= ts:
            out.append(Derived("Melting range", f"{tl - ts:.4g} K", "crit",
                               "Tliquidus must be above Tsolidus: the liquid fraction is (T - Ts)/(Tl - Ts)."))
        else:
            out.append(Derived("Melting range", f"{tl - ts:.4g} K (Ts {ts:.6g} K .. Tl {tl:.6g} K)"))
    rho, cp, k, nu = metal.get("rho"), metal.get("cp"), metal.get("kappa"), metal.get("nu")
    if rho and cp and k:
        out.append(Derived("Thermal diffusivity, liquid", f"{k / (rho * cp):.3e} m²/s", help="kappa/(rho*cp)"))
    cps, ks = _g(metal, "cpsolid", "cp"), _g(metal, "kappasolid", "kappa")
    if rho and cps and ks:
        out.append(Derived("Thermal diffusivity, solid", f"{ks / (rho * cps):.3e} m²/s",
                           help="kappasolid/(rho*cpsolid); the liquid values when the solid ones are not set"))
    if rho and cp and k and nu:
        out.append(Derived("Prandtl number, liquid", f"{nu * rho * cp / k:.4g}", help="nu*rho*cp/kappa"))
    lat = metal.get("LatentHeat")
    if lat and cp:
        out.append(Derived("Latent heat / cp", f"{lat / cp:.4g} K",
                           help="Temperature rise the latent heat of fusion is worth in the liquid"))
    tv = iface.get("Tvap")
    if tv is not None and tl is not None and tv <= tl:
        out.append(Derived("Vaporisation temperature", f"{tv:.6g} K", "crit",
                           "Tvap must be above Tliquidus (recoil pressure and evaporation start at Tvap)."))
    for key, name in (("rho", "Density"), ("cp", "Specific heat"), ("kappa", "Conductivity"), ("nu", "Viscosity")):
        v = metal.get(key)
        if v is not None and v <= 0:
            out.append(Derived(name, f"{v:.4g}", "crit", f"{key} must be positive"))
    return out
