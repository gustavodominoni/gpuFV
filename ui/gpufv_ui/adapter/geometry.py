"""Geometry & mesh of a single-block blockMesh case.

Reads system/blockMeshDict and system/setFieldsDict into small models whose
numbers keep their exact character spans, so an edit replaces only the
digits that change (comments, alignment and the boundary section stay byte
for byte). Only one axis-aligned hex block, with local axes along +x, +y,
+z and simpleGrading, is editable: that is what gpuFV's structured fast path
and the heat-source columns (rays along y) need. Anything else is reported
read-only with the reason.

The grading of an axis is a number (last/first cell size) or blockMesh's
multi-section form, a tuple of (length fraction, cell fraction, last/first
cell size) sections; axis_edges divides them as blockMesh's lineDivide.C
does. Band/band_grading build the sections of a fine band (e.g. around the
beam) whose cells grow geometrically towards both walls.

Also here: the derived estimates (cell sizes, GPU memory, time step, cost)
and the beam-path checks. The beam model is beamWeldFoam's heatSource.C
(and gpuFV's EngineBeam.cu, which reproduces it):

    zc(t)   = HS_velocity*t + HS_lg
    xc(t)   = HS_bg + Oscillation_Amplitude*cos(2*pi*Oscillation_Frequency*t)
    focnow  = focY - foc_shift_vel*(t - tshift)       (t > tshift, else focY)
    w(y)    = HS_a*sqrt(1 + ((y - focnow)/Y_R)^2)
    I       = 2*Q/(pi*w^2) * exp(-2*((x - xc)^2 + (z - zc)^2)/w^2)

deposited, per (x, z) column, in the lowest-y cell whose alpha.phase1 is
above HS_deposition_cutoff: the beam enters from the y-min side.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .foamdict import FoamDict

MM = 1e-3
AXES = "xyz"
# hex vertex order (OpenFOAM): local (i, j, k) corner of each of the 8 vertices
CORNERS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]


# -- tokens with spans ------------------------------------------------------------

@dataclass
class Tok:
    kind: str      # "p" punctuation ( ) { } ;   "n" number   "w" word
    text: str
    start: int
    end: int

    @property
    def value(self) -> float:
        return float(self.text)


def tokens(text: str, start: int = 0, end: int | None = None) -> list[Tok]:
    """Tokens of text[start:end], comments skipped, absolute offsets."""
    end = len(text) if end is None else end
    out: list[Tok] = []
    i = start
    while i < end:
        c = text[i]
        if c in " \t\r\n":
            i += 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = end if j < 0 or j > end else j + 1
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = end if j < 0 or j > end else j + 2
        elif c in "(){};":
            out.append(Tok("p", c, i, i + 1))
            i += 1
        elif c == '"':
            j = text.find('"', i + 1)
            j = end if j < 0 or j >= end else j + 1
            out.append(Tok("w", text[i:j], i, j))
            i = j
        else:
            j = i
            while j < end and text[j] not in " \t\r\n(){};\"" and not text.startswith("//", j) \
                    and not text.startswith("/*", j):
                j += 1
            s = text[i:j]
            try:
                float(s)
                kind = "n"
            except ValueError:
                kind = "w"
            out.append(Tok(kind, s, i, j))
            i = j
    return out


def strip_comments(text: str) -> str:
    """Comments replaced by spaces (offsets kept)."""
    def blank(m: re.Match[str]) -> str:
        return re.sub(r"[^\n]", " ", m.group(0))
    return re.sub(r"//[^\n]*|/\*.*?\*/", blank, text, flags=re.S)


def fmt_num(v: float) -> str:
    """Short, exact-enough spelling for a dictionary (12 significant digits)."""
    if v == 0:
        return "0"
    r = round(v)
    if abs(v - r) <= 1e-12 * max(1.0, abs(v)) and abs(r) < 1e15:
        return str(int(r))
    s = f"{v:.12g}"
    if "e" in s:
        mant, ex = s.split("e")
        s = f"{mant}e{int(ex)}"
    return s


def _close(a: float, b: float, rel: float = 1e-10) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def _apply(text: str, repl: list[tuple[int, int, str]]) -> str:
    for s, e, new in sorted(repl, key=lambda r: r[0], reverse=True):
        text = text[:s] + new + text[e:]
    return text


# -- grading -------------------------------------------------------------------------

Section = tuple[float, float, float]          # (length fraction, cell fraction, last/first cell size)
Grading = float | tuple[Section, ...]


def is_sections(g: Grading) -> bool:
    return isinstance(g, tuple)


def is_uniform(g: Grading) -> bool:
    if is_sections(g):
        return all(_close(s[2], 1.0, 1e-12) for s in g)
    return _close(float(g), 1.0, 1e-12)


def grading_text(g: Grading) -> str:
    """As written in simpleGrading: 2 or ((0.3 12 0.25) (0.4 60 1) (0.3 12 4))."""
    if not is_sections(g):
        return fmt_num(float(g))
    return "(" + " ".join(f"({fmt_num(a)} {fmt_num(b)} {fmt_num(c)})" for a, b, c in g) + ")"


def grading_close(a: Grading, b: Grading, rel: float = 1e-10) -> bool:
    """Same grading. Section fractions are relative (blockMesh normalises them)."""
    if is_sections(a) != is_sections(b):
        if is_sections(a) and len(a) == 1:
            return _close(a[0][2], float(b), rel)
        if is_sections(b) and len(b) == 1:
            return _close(b[0][2], float(a), rel)
        return False
    if not is_sections(a):
        return _close(float(a), float(b), rel)
    if len(a) != len(b):
        return False
    sa = [sum(s[i] for s in a) for i in (0, 1)]
    sb = [sum(s[i] for s in b) for i in (0, 1)]
    return all(_close(x[0] / sa[0], y[0] / sb[0], rel) and _close(x[1] / sa[1], y[1] / sb[1], rel)
               and _close(x[2], y[2], rel) for x, y in zip(a, b))


def validate_grading(g: Grading) -> None:
    if not is_sections(g):
        if not (math.isfinite(float(g)) and float(g) > 0):
            raise GeometryError("grading must be a positive number")
        return
    if not g:
        raise GeometryError("grading has no sections")
    for i, s in enumerate(g):
        if len(s) != 3 or not all(math.isfinite(v) and v > 0 for v in s):
            raise GeometryError(f"grading section {i + 1}: three positive numbers (length, cells, ratio)")


def parse_grading_text(text: str) -> Grading:
    """'2', '((0.3 0.2 0.25) (0.4 0.6 1) (0.3 0.2 4))' (a bare number inside the
    list is a section with fractions 1 1, as blockMesh reads it)."""
    toks = tokens(text)
    if len(toks) == 1 and toks[0].kind == "n":
        g: Grading = toks[0].value
    else:
        got = _sections(toks, 0)
        if got is None or got[1] != len(toks):
            raise GeometryError("grading: a number, or sections ((length cells ratio) ...)")
        g = got[0]
    validate_grading(g)
    return g


def _sections(toks: list[Tok], k: int) -> tuple[tuple[Section, ...], int] | None:
    """A multi-section grading list starting at toks[k] == '(': (sections, index after)."""
    if k >= len(toks) or toks[k].text != "(":
        return None
    out: list[Section] = []
    j = k + 1
    while j < len(toks) and toks[j].text != ")":
        if toks[j].kind == "n":
            out.append((1.0, 1.0, toks[j].value))
            j += 1
        elif toks[j].text == "(":
            grp = toks[j + 1:j + 4]
            if len(grp) != 3 or any(t.kind != "n" for t in grp) or j + 4 >= len(toks) or toks[j + 4].text != ")":
                return None
            out.append((grp[0].value, grp[1].value, grp[2].value))
            j += 5
        else:
            return None
    if j >= len(toks) or not out:
        return None
    return tuple(out), j + 1


def section_cells(n: int, secs: tuple[Section, ...]) -> list[int]:
    """Cells per section, as blockMesh's lineDivide distributes them (the
    largest section takes the rounding remainder)."""
    tot = sum(s[1] for s in secs)
    fr = [s[1] / tot for s in secs]
    divs = [int(f * n + 0.5) for f in fr]
    big = 0
    for i, f in enumerate(fr):
        if f > fr[big]:
            big = i
    divs[big] += n - sum(divs)
    return divs


def axis_edges(lo: float, hi: float, n: int, grading: Grading = 1.0) -> np.ndarray:
    """Cell edges of a graded axis (grading = last/first cell size, or
    sections divided as blockMesh's lineDivide.C)."""
    n = max(1, int(n))
    if is_sections(grading):
        secs = grading
        lam = np.empty(n + 1)
        lam[0], lam[n] = 0.0, 1.0
        if n >= len(secs):
            tot = sum(s[0] for s in secs)
            start, i0 = 0.0, 1
            for s, m in zip(secs, section_cells(n, secs)):
                frac, ratio = s[0] / tot, s[2]
                k = np.arange(1, m + 1)
                if ratio == 1.0:
                    lam[i0:i0 + m] = start + frac * k / m
                else:
                    q = ratio ** (1.0 / (m - 1)) if m > 1 else 0.0
                    lam[i0:i0 + m] = start + frac * (1.0 - q ** k) / (1.0 - q ** m)
                start = lam[i0 + m - 1] if m else start
                i0 += m
        else:
            lam = np.arange(n + 1) / n
        lam[n] = 1.0
        return lo + (hi - lo) * lam
    if n == 1 or _close(grading, 1.0, 1e-12):
        return np.linspace(lo, hi, n + 1)
    q = grading ** (1.0 / (n - 1))
    sizes = q ** np.arange(n)
    sizes = sizes / sizes.sum() * (hi - lo)
    return np.concatenate([[lo], lo + np.cumsum(sizes)])


def max_neighbour_ratio(edges: np.ndarray) -> float:
    """Largest size ratio of two neighbouring cells (>= 1)."""
    d = np.diff(edges)
    if len(d) < 2 or d.min() <= 0:
        return 1.0
    r = d[1:] / d[:-1]
    return float(max(r.max(), (1.0 / r).max()))


def max_size_in(edges: np.ndarray, a: float, b: float) -> float:
    """Largest cell overlapping [a, b] (the cell holding a when a == b)."""
    d = np.diff(edges)
    a, b = min(a, b), max(a, b)
    sel = (edges[1:] > a) & (edges[:-1] < b)
    if not sel.any():
        i = int(np.clip(np.searchsorted(edges, a) - 1, 0, len(d) - 1))
        return float(d[i])
    return float(d[sel].max())


@dataclass
class Band:
    """A fine band of uniform cells on one axis, cells growing geometrically
    (at most `growth` from one cell to the next) towards both walls. mm/µm.
    An optional core (e.g. a joint gap) in the middle of the band has finer
    cells still; inside the band the cells shrink towards it (at most
    `growth` too)."""
    centre: float          # mm
    width: float           # mm
    cell_um: float         # cell size in the band [µm]
    growth: float          # max neighbour size ratio in the sides (>= 1)
    core_width: float = 0.0    # mm, 0 = no core
    core_um: float = 0.0       # cell size in the core [µm]

    @property
    def has_core(self) -> bool:
        return self.core_width > 0 and self.core_um > 0


@dataclass
class BandGrading:
    n: int
    grading: tuple[Section, ...]
    cells: tuple[int, int, int]          # low side, band, high side
    band_cell: float                     # mm (the band's own, after rounding to whole cells)
    largest: tuple[float, float]         # largest cell of the low / high side [mm]
    q: tuple[float, float]               # actual neighbour ratio of the low / high side
    lo_band: float = 0.0                 # band edges [mm] (clipped to the domain)
    hi_band: float = 0.0
    core_cells: int = 0                  # cells in the core (0: no core)
    core_cell: float = 0.0               # mm


def _side(length: float, h: float, growth: float) -> tuple[int, float]:
    """(cells, ratio q) of a side of `length` whose cells are h*q, h*q^2, ...,
    h*q^m (q <= growth, as few cells as that allows)."""
    if growth <= 1.0 + 1e-12:
        m = max(1, round(length / h))
        return m, 1.0
    x = math.log(1.0 + length * (growth - 1.0) / (h * growth)) / math.log(growth)
    m = max(1, math.ceil(x - 1e-9))

    def total(q: float) -> float:
        return h * m if abs(q - 1.0) < 1e-14 else h * q * (q ** m - 1.0) / (q - 1.0)
    a, b = 1e-6, max(growth, 1.0) * 1.0001
    while total(b) < length:
        b *= 2.0
    for _ in range(200):
        c = 0.5 * (a + b)
        if total(c) < length:
            a = c
        else:
            b = c
    return m, 0.5 * (a + b)


def _towards(length: float, hc: float, h: float, growth: float, tiny: float) -> tuple[list[Section], float]:
    """Sections leading away from a core of cell hc over `length`: cells
    growing (at most `growth`) up to h, then uniform h. Returns the sections
    (from the core outwards, ratio = last/first) and the outermost cell."""
    if length <= tiny:
        return [], hc
    k = math.ceil(math.log(h / hc) / math.log(growth) - 1e-9) if growth > 1.0 + 1e-12 else 0
    if k < 1:                                  # no room to grow: straight to h
        nu = max(1, round(length / h))
        return [(length, float(nu), 1.0)], length / nu
    q = (h / hc) ** (1.0 / k)
    lt = hc * q * (q ** k - 1.0) / (q - 1.0)   # hc*q .. hc*q^k (= h)
    if lt >= length - tiny:                    # the band ends while the cells still grow
        m, q2 = _side(length, hc, growth)
        return [(length, float(m), q2 ** (m - 1) if m > 1 else 1.0)], hc * q2 ** m
    nu = max(1, round((length - lt) / h))
    return [(lt, float(k), q ** (k - 1)), (length - lt, float(nu), 1.0)], (length - lt) / nu


def band_grading(lo: float, hi: float, band: Band) -> BandGrading:
    """Sections for blockMesh (lengths in mm and cell counts as weights:
    blockMesh normalises both)."""
    if not (band.width > 0 and band.cell_um > 0 and band.growth >= 1.0) or not all(
            math.isfinite(v) for v in (band.centre, band.width, band.cell_um, band.growth, band.core_width,
                                       band.core_um)):
        raise GeometryError("band: width and cell size > 0, growth >= 1")
    length = hi - lo
    a0, a1 = max(lo, band.centre - band.width / 2), min(hi, band.centre + band.width / 2)
    if a1 - a0 <= 1e-9 * length:
        raise GeometryError("band: outside the domain")
    h = band.cell_um / 1e3
    tiny = 1e-9 * length
    core_cells, core_cell = 0, 0.0
    if band.has_core:
        if band.core_um >= band.cell_um:
            raise GeometryError("band: the core cell must be smaller than the band cell")
        c0, c1 = max(a0, band.centre - band.core_width / 2), min(a1, band.centre + band.core_width / 2)
        if c1 - c0 <= tiny:
            raise GeometryError("band: the core is outside the band")
        core_cells = max(1, round((c1 - c0) / (band.core_um / 1e3)))
        core_cell = (c1 - c0) / core_cells
        low, e_lo = _towards(c0 - a0, core_cell, h, band.growth, tiny)
        high, e_hi = _towards(a1 - c1, core_cell, h, band.growth, tiny)
        inner = [(ln, n, 1.0 / r) for ln, n, r in reversed(low)] + [(c1 - c0, float(core_cells), 1.0)] + high
        hb = h
    else:
        nb = max(1, round((a1 - a0) / h))
        hb = e_lo = e_hi = (a1 - a0) / nb
        inner = [(a1 - a0, float(nb), 1.0)]
    secs: list[Section] = []
    cells = [0, int(sum(s[1] for s in inner)), 0]
    largest = [0.0, 0.0]
    qs = [1.0, 1.0]
    if a0 - lo > tiny:
        m, q = _side(a0 - lo, e_lo, band.growth)
        secs.append((a0 - lo, float(m), q ** -(m - 1) if m > 1 else 1.0))
        cells[0], largest[0], qs[0] = m, e_lo * q ** m, q
    secs += inner
    if hi - a1 > tiny:
        m, q = _side(hi - a1, e_hi, band.growth)
        secs.append((hi - a1, float(m), q ** (m - 1) if m > 1 else 1.0))
        cells[2], largest[1], qs[1] = m, e_hi * q ** m, q
    return BandGrading(sum(cells), tuple(secs), (cells[0], cells[1], cells[2]), hb, (largest[0], largest[1]),
                       (qs[0], qs[1]), a0, a1, core_cells, core_cell)


def _core_band_from(lo: float, hi: float, n: int, g: tuple[Section, ...]) -> Band | None:
    """A band with a core as band_grading writes it: walls shrinking towards the band, (uniform band cells,)
    cells shrinking into the uniform core, and the mirror image above it; 5 or 7 sections."""
    r = [s[2] for s in g]

    def one(v: float) -> bool:
        return _close(v, 1.0, 1e-9)
    if len(g) == 5 and r[0] < 1 and r[1] < 1 and one(r[2]) and r[3] > 1 and r[4] > 1:
        b0, b1, core = 1, 3, 2
    elif len(g) == 7 and r[0] < 1 and one(r[1]) and r[2] < 1 and one(r[3]) and r[4] > 1 and one(r[5]) and r[6] > 1:
        b0, b1, core = 1, 5, 3
    else:
        return None
    e = axis_edges(lo, hi, n, g)
    cells = section_cells(n, g)
    at = [sum(cells[:k]) for k in range(len(g) + 1)]
    a0, a1, c0, c1 = e[at[b0]], e[at[b1 + 1]], e[at[core]], e[at[core + 1]]
    tidy = 1e-9 * (hi - lo)

    def rd(v: float) -> float:
        return round(round(v / tidy) * tidy, 12)
    return Band(rd((a0 + a1) / 2), rd(a1 - a0), round(float(e[at[b0] + 1] - e[at[b0]]) * 1e3, 6),
                round(max_neighbour_ratio(e), 6), rd(c1 - c0), round(float(c1 - c0) / cells[core] * 1e3, 6))


def band_from(lo: float, hi: float, n: int, g: Grading) -> Band | None:
    """The Band a multi-section grading looks like (one uniform section,
    shrinking towards it from below, growing above it; or such a band with a
    finer core), or None."""
    if is_sections(g) and len(g) in (5, 7) and n >= len(g):
        return _core_band_from(lo, hi, n, g)
    if not is_sections(g) or len(g) > 3 or n < len(g):
        return None
    mids = [i for i, s in enumerate(g) if _close(s[2], 1.0, 1e-9)]
    if len(mids) != 1 or len(g) == 1:
        return None
    i = mids[0]
    if any(g[k][2] > 1.0 + 1e-9 for k in range(i)) or any(g[k][2] < 1.0 - 1e-9 for k in range(i + 1, len(g))):
        return None
    e = axis_edges(lo, hi, n, g)
    cells = section_cells(n, g)
    i0 = sum(cells[:i])
    a0, a1 = e[i0], e[i0 + cells[i]]
    hb = (a1 - a0) / cells[i]
    growth = max_neighbour_ratio(e) if len(e) > 2 else 1.0
    tidy = 1e-9 * (hi - lo)          # drop round-off such as a centre of -2.2e-16

    def r(v: float) -> float:
        return round(round(v / tidy) * tidy, 12)
    return Band(r((a0 + a1) / 2), r(a1 - a0), round(hb * 1e3, 6), round(growth, 6))


# -- joint templates -------------------------------------------------------------------

@dataclass
class ButtJoint:
    """Two plates side by side along the beam path (x = centre), a gas gap
    between them, gas above (the beam side, y min) and below. mm / µm."""
    thickness: float = 1.0
    gap: float = 0.05              # 0: the plates touch
    gas_above: float = 1.0
    gas_below: float = 1.0         # 0: the plates sit on the y-max wall
    half_width: float = 2.5        # domain x = centre +- half_width
    centre: float = 0.0            # x of the gap centre (the beam axis HS_bg)
    gap_um: float = 12.5           # cells across the gap
    pool_width: float = 2.4        # fine x band around the gap (the melt pool)
    pool_um: float = 70.0          # its cells
    plate_um: float = 50.0         # y cells through the plate thickness
    growth: float = 1.05           # max neighbour ratio (into the gap and towards the walls)
    metal_b: bool = False          # the x > centre plate is metal B (dissimilar joint)
    open_bottom: bool = True       # the y-max side joins the top's (atmosphere) patch


@dataclass
class JointLayout:
    lo: list[float]                # mm, x and y (z is kept)
    hi: list[float]
    bands: dict[int, Band]
    regions: list[tuple[str, list[float], list[float]]]     # (metal, lo, hi) in metres, z from z_lo_m..z_hi_m


def butt_joint_layout(j: ButtJoint, z_lo_m: float, z_hi_m: float) -> JointLayout:
    vals = (j.thickness, j.gap, j.gas_above, j.gas_below, j.half_width, j.centre, j.gap_um, j.pool_width,
            j.pool_um, j.plate_um, j.growth)
    if not all(math.isfinite(v) for v in vals):
        raise GeometryError("butt joint: every value must be a number")
    if j.thickness <= 0 or j.half_width <= 0 or j.pool_um <= 0 or j.plate_um <= 0:
        raise GeometryError("butt joint: thickness, half width and cell sizes must be > 0")
    if j.gap < 0 or j.gas_above < 0 or j.gas_below < 0:
        raise GeometryError("butt joint: gap and gas layers must be >= 0")
    if j.growth < 1:
        raise GeometryError("butt joint: growth must be >= 1")
    if j.gap > 0 and not 0 < j.gap_um < j.pool_um:
        raise GeometryError("butt joint: the gap cell must be > 0 and smaller than the pool-band cell")
    if not j.gap < j.pool_width <= 2 * j.half_width:
        raise GeometryError("butt joint: the pool band must be wider than the gap and fit in the domain")
    c, hw, g = j.centre, j.half_width, j.gap
    y0, y1 = j.gas_above, j.gas_above + j.thickness
    lo, hi = [c - hw, 0.0], [c + hw, y1 + j.gas_below]
    xb = Band(c, j.pool_width, j.pool_um, j.growth, g if g > 0 else 0.0, j.gap_um if g > 0 else 0.0)
    yb = Band((y0 + y1) / 2, j.thickness, j.plate_um, j.growth)
    m = MM
    regions = [("A", [lo[0] * m, y0 * m, z_lo_m], [(c - g / 2) * m, y1 * m, z_hi_m]),
               ("B" if j.metal_b else "A", [(c + g / 2) * m, y0 * m, z_lo_m], [hi[0] * m, y1 * m, z_hi_m])]
    return JointLayout(lo, hi, {0: xb, 1: yb}, regions)


# -- blockMeshDict -------------------------------------------------------------------

@dataclass
class Patch:
    name: str
    type: str
    sides: list[str] = field(default_factory=list)    # e.g. ["y min"]
    # spans in the text: each face (side, start, end), the whole entry's lines, the ")" closing its faces list
    faces: list[tuple[str, int, int]] = field(default_factory=list)
    start: int = -1
    end: int = -1
    faces_close: int = -1


@dataclass
class GradeSpec:
    """One simpleGrading entry: its text span and value."""
    start: int
    end: int
    value: Grading


@dataclass
class BlockMesh:
    text: str
    path: Path | None = None
    scale: float = 1.0
    scale_key: str = ""
    vertices: list[list[Tok]] = field(default_factory=list)
    hex: list[int] = field(default_factory=list)
    cells: list[Tok] = field(default_factory=list)
    grading: list[GradeSpec] = field(default_factory=list)
    patches: list[Patch] = field(default_factory=list)
    n_blocks: int = 0
    reason: str = ""                  # '' = editable

    @property
    def editable(self) -> bool:
        return not self.reason

    @property
    def valid(self) -> bool:
        """The box geometry is known (editable implies valid)."""
        return len(self.hex) == 8 and len(self.cells) == 3 and len(self.vertices) > max(self.hex, default=-1)

    # geometry in metres / millimetres -----------------------------------------------
    def _corner(self, i: int) -> list[float]:
        return [t.value * self.scale for t in self.vertices[self.hex[i]]]

    @property
    def lo_m(self) -> list[float]:
        return self._corner(0)

    @property
    def hi_m(self) -> list[float]:
        return self._corner(6)

    @property
    def lo_mm(self) -> list[float]:
        return [round(v / MM, 12) for v in self.lo_m]

    @property
    def hi_mm(self) -> list[float]:
        return [round(v / MM, 12) for v in self.hi_m]

    @property
    def n(self) -> list[int]:
        return [int(t.value) for t in self.cells]

    @property
    def grades(self) -> list[Grading]:
        return [s.value for s in self.grading] if len(self.grading) == 3 else [1.0, 1.0, 1.0]

    @property
    def n_cells(self) -> int:
        a, b, c = self.n
        return a * b * c

    def render(self, lo_mm: list[float], hi_mm: list[float], cells: list[int], grading: list[Grading],
               sides: dict[str, str] | None = None) -> str:
        """The dictionary with new extents/cells/grading: only the numbers
        that change are rewritten, in the file's own units. sides: block sides
        moved to another patch (see side_edits)."""
        if not self.editable:
            raise GeometryError(f"blockMeshDict is read-only here: {self.reason}")
        validate_box(lo_mm, hi_mm, cells, grading)
        repl: list[tuple[int, int, str]] = []
        for i, corner in enumerate(CORNERS):
            for a in range(3):
                target = (hi_mm[a] if corner[a] else lo_mm[a]) * MM / self.scale
                tok = self.vertices[self.hex[i]][a]
                if not _close(tok.value, target):
                    repl.append((tok.start, tok.end, fmt_num(target)))
        for a in range(3):
            if int(self.cells[a].value) != int(cells[a]):
                repl.append((self.cells[a].start, self.cells[a].end, str(int(cells[a]))))
            if not grading_close(self.grading[a].value, grading[a]):
                repl.append((self.grading[a].start, self.grading[a].end, grading_text(grading[a])))
        # a vertex shared by... (cannot be: 8 distinct labels) -> no overlapping spans; the boundary edits are
        # after the blocks
        if sides:
            repl += side_edits(self, sides)
        return _apply(self.text, repl)


class GeometryError(ValueError):
    pass


def validate_box(lo_mm: list[float], hi_mm: list[float], cells: list[int], grading: list[Grading]) -> None:
    for a in range(3):
        if not (math.isfinite(lo_mm[a]) and math.isfinite(hi_mm[a])):
            raise GeometryError(f"{AXES[a]}: not a number")
        if hi_mm[a] <= lo_mm[a]:
            raise GeometryError(f"{AXES[a]}: max must be larger than min")
        if int(cells[a]) != cells[a] or int(cells[a]) < 1:
            raise GeometryError(f"{AXES[a]}: cells must be a whole number >= 1")
        try:
            validate_grading(grading[a])
        except GeometryError as e:
            raise GeometryError(f"{AXES[a]}: {e}") from None
        if is_sections(grading[a]) and int(cells[a]) < len(grading[a]):
            raise GeometryError(f"{AXES[a]}: fewer cells ({int(cells[a])}) than grading sections "
                                f"({len(grading[a])})")
        if is_sections(grading[a]) and 0 in section_cells(int(cells[a]), grading[a]):
            raise GeometryError(f"{AXES[a]}: a grading section gets no cells (blockMesh would drop its length)")


def _list_body(toks: list[Tok]) -> list[Tok] | None:
    """Tokens inside an outer ( ... ), or None."""
    if len(toks) < 2 or toks[0].text != "(" or toks[-1].text != ")":
        return None
    return toks[1:-1]


def _groups(toks: list[Tok]) -> list[list[Tok]] | None:
    """A flat sequence of ( a b c ) groups, or None if anything else is there."""
    out: list[list[Tok]] = []
    i = 0
    while i < len(toks):
        if toks[i].text != "(":
            return None
        j = i + 1
        grp = []
        while j < len(toks) and toks[j].text != ")":
            if toks[j].kind != "n":
                return None
            grp.append(toks[j])
            j += 1
        if j >= len(toks):
            return None
        out.append(grp)
        i = j + 1
    return out


def parse_blockmesh(text: str, path: Path | None = None) -> BlockMesh:
    bm = BlockMesh(text=text, path=path)
    fd = FoamDict(text)
    reasons: list[str] = []

    for key in ("convertToMeters", "scale"):
        e = fd.find(key)
        if e is not None and not e.is_block:
            raw = fd.raw(e)
            try:
                bm.scale = float(raw)
                bm.scale_key = key
            except ValueError:
                reasons.append(f"{key} is not a plain number ({raw})")
            break

    ve, be = fd.find("vertices"), fd.find("blocks")
    if ve is None or be is None or ve.is_block or be.is_block:
        bm.reason = "no vertices/blocks lists"
        return bm

    body = _list_body(tokens(text, ve.value_start, ve.value_end))
    groups = _groups(body) if body is not None else None
    if groups is None or any(len(g) != 3 for g in groups):
        bm.reason = "the vertices use variables, #calc or named vertices"
        return bm
    bm.vertices = groups

    body = _list_body(tokens(text, be.value_start, be.value_end))
    if body is None:
        bm.reason = "blocks list not understood"
        return bm
    bm.n_blocks = sum(1 for t in body if t.kind == "w" and t.text == "hex")
    if bm.n_blocks != 1:
        bm.reason = (f"{bm.n_blocks} blocks: gpuFV's structured fast path and the heat-source columns need "
                     f"exactly one hex block")
        return bm
    i = next(k for k, t in enumerate(body) if t.text == "hex")
    seq = body[i + 1:]

    def take_group(k: int) -> tuple[list[Tok], int] | None:
        if k >= len(seq) or seq[k].text != "(":
            return None
        j = k + 1
        grp = []
        while j < len(seq) and seq[j].text != ")":
            if seq[j].text == "(":
                return None          # nested: multi-section grading
            grp.append(seq[j])
            j += 1
        return (grp, j + 1) if j < len(seq) else None

    got = take_group(0)
    if got is None or len(got[0]) != 8 or any(t.kind != "n" for t in got[0]):
        bm.reason = "the hex vertex labels are not 8 numbers"
        return bm
    bm.hex = [int(t.value) for t in got[0]]
    k = got[1]
    if k < len(seq) and seq[k].kind == "w":
        k += 1                   # optional zone name
    got = take_group(k)
    if got is None or len(got[0]) != 3 or any(t.kind != "n" for t in got[0]):
        bm.reason = "the cell counts are not 3 numbers"
        return bm
    bm.cells = got[0]
    k = got[1]
    if max(bm.hex) >= len(bm.vertices) or min(bm.hex) < 0:
        bm.reason = "a hex vertex label is out of range"
        return bm
    if k >= len(seq) or seq[k].text != "simpleGrading":
        reasons.append(f"grading '{seq[k].text if k < len(seq) else '?'}' (only simpleGrading is editable)")
    else:
        got_g = _simple_grading(seq, k + 1)
        if got_g is None:
            reasons.append("grading not understood (simpleGrading needs 3 entries: numbers or "
                           "((length cells ratio) ...) sections)")
        else:
            bm.grading, k = got_g
    if k < len(seq) and seq[k:] and any(t.text not in (")",) for t in seq[k:]) and not reasons:
        reasons.append("extra entries after the hex block")

    for key, what in (("edges", "curved edges"), ("mergePatchPairs", "merged patch pairs")):
        e = fd.find(key)
        if e is not None and not e.is_block:
            b = _list_body(tokens(text, e.value_start, e.value_end))
            if b:
                reasons.append(f"the dictionary has {what}")

    # axis-aligned box with local axes along +x, +y, +z
    lo, hi = bm.lo_m, bm.hi_m
    span = max(abs(hi[a] - lo[a]) for a in range(3)) or 1.0
    aligned = all(hi[a] > lo[a] for a in range(3))
    for i, corner in enumerate(CORNERS):
        p = bm._corner(i)
        for a in range(3):
            if abs(p[a] - (hi[a] if corner[a] else lo[a])) > 1e-9 * span:
                aligned = False
    if not aligned:
        reasons.append("the block is not an axis-aligned box with its local axes along +x, +y, +z")

    bm.patches = _patches(text, fd, bm)
    bm.reason = "; ".join(reasons)
    return bm


def _simple_grading(seq: list[Tok], k: int) -> tuple[list[GradeSpec], int] | None:
    """simpleGrading ( e e e ) at seq[k] == '(', each e a number or a
    sections list: (specs, index after the closing parenthesis)."""
    if k >= len(seq) or seq[k].text != "(":
        return None
    specs: list[GradeSpec] = []
    j = k + 1
    while j < len(seq) and seq[j].text != ")":
        if seq[j].kind == "n":
            specs.append(GradeSpec(seq[j].start, seq[j].end, seq[j].value))
            j += 1
            continue
        got = _sections(seq, j)
        if got is None:
            return None
        specs.append(GradeSpec(seq[j].start, seq[got[1] - 1].end, got[0]))
        j = got[1]
    if j >= len(seq) or len(specs) != 3:
        return None
    try:
        for s in specs:
            validate_grading(s.value)
    except GeometryError:
        return None
    return specs, j + 1


def _patches(text: str, fd: FoamDict, bm: BlockMesh) -> list[Patch]:
    e = fd.find("boundary")
    if e is None or e.is_block:
        return []
    off = e.value_start
    clean = strip_comments(text[e.value_start:e.value_end])
    out: list[Patch] = []
    pos = {label: i for i, label in enumerate(bm.hex)}
    for m in re.finditer(r"(\w[\w.:-]*)\s*\{([^{}]*)\}", clean):
        name, body, b0 = m.group(1), m.group(2), m.start(2)
        t = re.search(r"\btype\s+(\w+)\s*;", body)
        p = Patch(name, t.group(1) if t else "?")
        for f in re.finditer(r"\(\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*\)", body):
            labels = [int(x) for x in f.groups()]
            side = ""
            if all(lb in pos for lb in labels):
                bits = [CORNERS[pos[lb]] for lb in labels]
                for a in range(3):
                    vals = {b[a] for b in bits}
                    if len(vals) == 1:
                        side = f"{AXES[a]} {'max' if vals.pop() else 'min'}"
                        if side not in p.sides:
                            p.sides.append(side)
            p.faces.append((side, off + b0 + f.start(), off + b0 + f.end()))
        fl = re.search(r"\bfaces\s*\(", body)
        if fl:                                 # the ")" that closes the faces list
            depth, k = 0, fl.end() - 1
            while k < len(body):
                depth += {"(": 1, ")": -1}.get(body[k], 0)
                if depth == 0:
                    p.faces_close = off + b0 + k
                    break
                k += 1
        s0 = off + m.start(1)
        p.start = text.rfind("\n", 0, s0) + 1
        nl = text.find("\n", off + m.end())
        p.end = len(text) if nl < 0 else nl + 1
        out.append(p)
    return out


def _line_or_span(text: str, a: int, b: int) -> tuple[int, int]:
    """[a, b) widened to its whole line when nothing else is on it."""
    ls = text.rfind("\n", 0, a) + 1
    le = text.find("\n", b)
    le = len(text) if le < 0 else le
    if not text[ls:a].strip() and not text[b:le].strip():
        return ls, min(len(text), le + 1)
    return a, b


def side_edits(bm: "BlockMesh", sides: dict[str, str]) -> list[tuple[int, int, str]]:
    """Text replacements that move block sides to other patches: sides maps
    e.g. "y max" -> "atmosphere". A patch left without faces is removed (its
    entries in the field files are then ignored by OpenFOAM)."""
    names = {p.name: i for i, p in enumerate(bm.patches)}
    owner: dict[str, list[tuple[int, int, int]]] = {}
    for i, p in enumerate(bm.patches):
        for s, a, b in p.faces:
            if s:
                owner.setdefault(s, []).append((i, a, b))
    left = {i: len(p.faces) for i, p in enumerate(bm.patches)}
    gone: dict[int, list[tuple[int, int]]] = {}
    ins: dict[int, list[str]] = {}
    for s, target in sides.items():
        if s not in owner:
            raise GeometryError(f"side {s}: no face of the block's boundary is on it")
        if target not in names:
            raise GeometryError(f"side {s}: no patch named {target}")
        ti = names[target]
        if bm.patches[ti].faces_close < 0:
            raise GeometryError(f"patch {target}: its faces list is not understood")
        for i, a, b in owner[s]:
            if i != ti:
                left[i] -= 1
                gone.setdefault(i, []).append((a, b))
                ins.setdefault(ti, []).append(bm.text[a:b])
    repl: list[tuple[int, int, str]] = []
    for i, spans in gone.items():
        p = bm.patches[i]
        if left[i] == 0 and i not in ins:
            repl.append((p.start, p.end, ""))
        else:
            repl += [(*_line_or_span(bm.text, a, b), "") for a, b in spans]
    for ti, faces in ins.items():
        p, t = bm.patches[ti], bm.text
        close = p.faces_close
        ls = t.rfind("\n", 0, close) + 1
        if p.faces:                            # indent like the patch's own faces
            a = p.faces[0][1]
            ind = t[t.rfind("\n", 0, a) + 1:a]
            ind = ind if not ind.strip() else "            "
        else:
            ind = t[ls:close] + "    " if not t[ls:close].strip() else "            "
        if not t[ls:close].strip():
            repl.append((ls, ls, "".join(f"{ind}{f}\n" for f in faces)))
        else:
            repl.append((close, close, "".join(f" {f}" for f in faces) + " "))
    return repl


def read_blockmesh(case: Path) -> BlockMesh | None:
    p = case / "system" / "blockMeshDict"
    try:
        return parse_blockmesh(p.read_bytes().decode("latin-1"), p)
    except OSError:
        return None


# -- setFieldsDict -------------------------------------------------------------------

METAL_FIELD = "alpha.phase1"
METAL_B_FIELD = "alpha.metalB"
METAL_NAMES = {"A": "Metal A", "B": "Metal B", "gas": "Gas", "other": "Other fields"}


def field_values(text: str) -> dict[str, float]:
    """'volScalarFieldValue alpha.phase1 1.0 volScalarFieldValue alpha.metalB 1'
    -> {'alpha.phase1': 1.0, 'alpha.metalB': 1.0} (scalar values only)."""
    out: dict[str, float] = {}
    toks = text.split()
    for i, t in enumerate(toks[:-2]):
        if t == "volScalarFieldValue":
            try:
                out[toks[i + 1]] = float(toks[i + 2])
            except ValueError:
                pass
    return out


def region_metal(values: dict[str, float]) -> str:
    """What a region fills: 'B' (alpha.metalB set), 'A' (alpha.phase1 set),
    'gas' (alpha.phase1 cleared) or 'other'."""
    if values.get(METAL_B_FIELD, 0.0) > 0.5:
        return "B"
    if METAL_FIELD in values:
        return "A" if values[METAL_FIELD] > 0.5 else "gas"
    return "other"


def metal_values(metal: str, two_metals: bool) -> list[tuple[str, str]]:
    """fieldValues of a new region. A metal-A region also clears
    alpha.metalB when the case has metal B (it may cover a metal-B region
    listed before it: setFields applies the regions in order)."""
    if metal == "B":
        return [(METAL_FIELD, "1"), (METAL_B_FIELD, "1")]
    if metal == "gas":
        return [(METAL_FIELD, "0")] + ([(METAL_B_FIELD, "0")] if two_metals else [])
    return [(METAL_FIELD, "1")] + ([(METAL_B_FIELD, "0")] if two_metals else [])


@dataclass
class NewRegion:
    """A boxToCell region added in the editor (corners in metres)."""
    metal: str
    lo: list[float]
    hi: list[float]


@dataclass
class SetBox:
    index: int                 # region number in the regions list
    lo: list[Tok]
    hi: list[Tok]
    values: str                # fieldValues, e.g. "volScalarFieldValue alpha.phase1 1.0"
    start: int = -1            # span of the whole region (name ... closing brace)
    end: int = -1

    @property
    def lo_m(self) -> list[float]:
        return [t.value for t in self.lo]

    @property
    def hi_m(self) -> list[float]:
        return [t.value for t in self.hi]

    @property
    def values_d(self) -> dict[str, float]:
        return field_values(self.values)

    @property
    def metal(self) -> str:
        return region_metal(self.values_d)


@dataclass
class SetFields:
    text: str
    path: Path | None = None
    defaults: str = ""
    boxes: list[SetBox] = field(default_factory=list)
    others: list[str] = field(default_factory=list)     # regions shown read-only
    reason: str = ""
    defaults_close: int = -1      # offset of the ')' closing defaultFieldValues
    regions_close: int = -1       # offset of the ')' closing regions

    @property
    def defaults_d(self) -> dict[str, float]:
        return field_values(self.defaults)

    @property
    def has_metal_b(self) -> bool:
        return METAL_B_FIELD in self.defaults_d or any(METAL_B_FIELD in b.values_d for b in self.boxes)

    def render(self, boxes_m: dict[int, tuple[list[float], list[float]]], *, removed: frozenset[int] | set[int] = frozenset(),
               added: list[NewRegion] | tuple = (), two_metals: bool = False) -> str:
        """New box corners in metres (setFields uses mesh coordinates, no
        convertToMeters); unchanged numbers keep their spelling. `removed`:
        region indices whose whole region is deleted; `added`: regions
        appended at the end of the list (applied last by setFields). When a
        region sets alpha.metalB and defaultFieldValues does not, it gets
        'volScalarFieldValue alpha.metalB 0'. two_metals: the case has
        constant/physicalProperties.metalB, so a new metal-A region also
        writes alpha.metalB 0."""
        repl: list[tuple[int, int, str]] = []
        for b in self.boxes:
            if b.index in removed:
                if b.start < 0:
                    raise GeometryError(f"region {b.index + 1} cannot be removed")
                ls = self.text.rfind("\n", 0, b.start) + 1
                le = self.text.find("\n", b.end)
                le = len(self.text) if le < 0 else le + 1
                if self.text[ls:b.start].strip() or self.text[b.end:le].strip():
                    ls, le = b.start, b.end
                repl.append((ls, le, ""))
                continue
            if b.index not in boxes_m:
                continue
            lo, hi = boxes_m[b.index]
            for a in range(3):
                if not (math.isfinite(lo[a]) and math.isfinite(hi[a])) or hi[a] <= lo[a]:
                    raise GeometryError(f"plate box {AXES[a]}: max must be larger than min")
                for tok, v in ((b.lo[a], lo[a]), (b.hi[a], hi[a])):
                    if not _close(tok.value, v):
                        repl.append((tok.start, tok.end, fmt_num(v)))
        if added:
            if self.regions_close < 0:
                raise GeometryError(f"setFieldsDict: {self.reason or 'no regions list'}: regions cannot be added")
            two = two_metals or self.has_metal_b or any(r.metal == "B" for r in added)
            blocks = []
            for r in added:
                for a in range(3):
                    if not (math.isfinite(r.lo[a]) and math.isfinite(r.hi[a])) or r.hi[a] <= r.lo[a]:
                        raise GeometryError(f"new region {AXES[a]}: max must be larger than min")
                vals = "".join(f"            volScalarFieldValue {f} {v}\n" for f, v in metal_values(r.metal, two))
                blocks.append(f"    // {METAL_NAMES.get(r.metal, r.metal)} (added in the gpuFV UI)\n"
                              f"    boxToCell\n    {{\n"
                              f"        box ({' '.join(fmt_num(v) for v in r.lo)}) "
                              f"({' '.join(fmt_num(v) for v in r.hi)});\n"
                              f"        fieldValues\n        (\n{vals}        );\n    }}\n")
            repl.append(self._before_close(self.regions_close, "\n" + "\n".join(blocks)))
        kept = [b for b in self.boxes if b.index not in removed]
        needs_b = any(METAL_B_FIELD in b.values_d for b in kept) or any(r.metal == "B" for r in added)
        if needs_b and METAL_B_FIELD not in self.defaults_d:
            if self.defaults_close < 0:
                raise GeometryError("setFieldsDict has no defaultFieldValues list: alpha.metalB cannot be added")
            repl.append(self._before_close(self.defaults_close, f"    volScalarFieldValue {METAL_B_FIELD} 0\n",
                                           inline=f" volScalarFieldValue {METAL_B_FIELD} 0 "))
        return _apply(self.text, repl)

    def _before_close(self, close: int, block: str, inline: str | None = None) -> tuple[int, int, str]:
        """Insert before a list's closing ')': on its own line when the ')'
        starts a line, else inline."""
        ls = self.text.rfind("\n", 0, close) + 1
        if self.text[ls:close].strip() == "":
            return ls, ls, block
        return close, close, inline if inline is not None else "\n" + block


def setfields_cells(lo_m: list[float], hi_m: list[float], n: list[int], grading: list[Grading],
                    defaults: dict[str, float], regions: list[tuple[dict[str, float], list[float], list[float]]],
                    fields: tuple[str, ...] = (METAL_FIELD, METAL_B_FIELD)) -> dict[str, int]:
    """Cells whose value is above 0.5 after setFields, per field: defaults
    first, then each boxToCell region in order (cell centres inside the
    box), later regions overriding earlier ones. Fields neither set nor
    defaulted stay 0 (the start fields are uniform 0). Exact and cheap: the
    cells are grouped into the blocks the region boundaries cut."""
    ranges: list[list[tuple[int, int]]] = []
    cuts: list[list[int]] = []
    for a in range(3):
        e = axis_edges(lo_m[a], hi_m[a], n[a], grading[a])
        c = (e[:-1] + e[1:]) / 2
        tol = 1e-12 * max(1.0, abs(hi_m[a] - lo_m[a]))
        ra, ca = [], {0, int(n[a])}
        for _, blo, bhi in regions:
            idx = np.nonzero((c >= blo[a] - tol) & (c <= bhi[a] + tol))[0]
            r = (int(idx[0]), int(idx[-1]) + 1) if idx.size else (0, 0)
            ra.append(r)
            ca.update(r)
        ranges.append(ra)
        cuts.append(sorted(ca))
    out = {f: 0 for f in fields}
    for i0, i1 in zip(cuts[0][:-1], cuts[0][1:]):
        for j0, j1 in zip(cuts[1][:-1], cuts[1][1:]):
            for k0, k1 in zip(cuts[2][:-1], cuts[2][1:]):
                vals = {f: defaults.get(f, 0.0) for f in fields}
                for r, (v, _, _) in enumerate(regions):
                    (a0, a1), (b0, b1), (c0, c1) = ranges[0][r], ranges[1][r], ranges[2][r]
                    if a0 <= i0 < a1 and b0 <= j0 < b1 and c0 <= k0 < c1:
                        for f in fields:
                            if f in v:
                                vals[f] = v[f]
                for f in fields:
                    if vals[f] > 0.5:
                        out[f] += (i1 - i0) * (j1 - j0) * (k1 - k0)
    return out


METAL_B_STEP_FACTOR = 1.2


def metal_split(counts: dict[str, int]) -> tuple[int, int]:
    """(metal A cells, metal B cells) from setfields_cells: alpha.phase1 is
    all the metal, alpha.metalB the part of it that is metal B."""
    b = int(counts.get(METAL_B_FIELD, 0))
    return max(0, int(counts.get(METAL_FIELD, 0)) - b), b


def metal_b_factor(new_has_b: bool, measured_with_b: bool) -> float:
    """Cost factor of two metals on the time per step (estimate: +20 %; gpuFV
    measured +6..17 %). Applied only when the new case has metal B and the
    measured rate comes from a case WITHOUT it."""
    return METAL_B_STEP_FACTOR if new_has_b and not measured_with_b else 1.0


def _squash(s: str) -> str:
    return " ".join(strip_comments(s).replace("(", " ( ").replace(")", " ) ").split()).replace("( ", "(")\
        .replace(" )", ")")


def parse_setfields(text: str, path: Path | None = None) -> SetFields:
    sf = SetFields(text=text, path=path)
    fd = FoamDict(text)
    d = fd.find("defaultFieldValues")
    if d is not None and not d.is_block:
        sf.defaults = _squash(fd.raw(d)).strip("()").strip()
        dt = tokens(text, d.value_start, d.value_end)
        if dt and dt[-1].text == ")":
            sf.defaults_close = dt[-1].start
    r = fd.find("regions")
    if r is None or r.is_block:
        sf.reason = "no regions list"
        return sf
    rt = tokens(text, r.value_start, r.value_end)
    body = _list_body(rt)
    if body is None:
        sf.reason = "regions list not understood"
        return sf
    sf.regions_close = rt[-1].start
    i = 0
    index = 0
    while i < len(body):
        t = body[i]
        if t.kind == "w" and i + 1 < len(body) and body[i + 1].text == "{":
            depth = 0
            j = i + 1
            while j < len(body):
                if body[j].text == "{":
                    depth += 1
                elif body[j].text == "}":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            inner = body[i + 2:j]
            box = _box_of(inner) if t.text == "boxToCell" else None
            fv = _field_values(inner)
            if box is not None:
                end = body[j].end if j < len(body) else body[-1].end
                sf.boxes.append(SetBox(index, box[0], box[1], fv, t.start, end))
            else:
                sf.others.append(f"{t.text}" + (f" ({fv})" if fv else "") + " (read-only here)")
            index += 1
            i = j + 1
        else:
            i += 1
    return sf


def _box_of(toks: list[Tok]) -> tuple[list[Tok], list[Tok]] | None:
    for k, t in enumerate(toks):
        if t.kind == "w" and t.text == "box":
            seq = toks[k + 1:k + 11]
            if (len(seq) == 10 and seq[0].text == "(" and seq[4].text == ")" and seq[5].text == "("
                    and seq[9].text == ")" and all(x.kind == "n" for x in seq[1:4] + seq[6:9])):
                return seq[1:4], seq[6:9]
            return None
    return None


def _field_values(toks: list[Tok]) -> str:
    for k, t in enumerate(toks):
        if t.text == "fieldValues" and k + 1 < len(toks) and toks[k + 1].text == "(":
            depth, j = 0, k + 1
            parts = []
            while j < len(toks):
                if toks[j].text == "(":
                    depth += 1
                elif toks[j].text == ")":
                    depth -= 1
                    if depth == 0:
                        break
                if j > k + 1:
                    parts.append(toks[j].text)
                j += 1
            return " ".join(parts)
    return ""


def read_setfields(case: Path) -> SetFields | None:
    p = case / "system" / "setFieldsDict"
    try:
        return parse_setfields(p.read_bytes().decode("latin-1"), p)
    except OSError:
        return None


def unbounded_axes(lo_m: list[float], hi_m: list[float], dom_lo_m: list[float], dom_hi_m: list[float]) -> list[bool]:
    """Axes along which a setFields box extends beyond the domain on both
    sides (e.g. +-85 m): kept as they are by the editor."""
    out = []
    for a in range(3):
        span = dom_hi_m[a] - dom_lo_m[a]
        out.append(lo_m[a] < dom_lo_m[a] - 1e-9 * span and hi_m[a] > dom_hi_m[a] + 1e-9 * span)
    return out


# -- cell sizes and estimates ----------------------------------------------------------

def axis_sizes(lo: float, hi: float, n: int, grading: Grading = 1.0) -> tuple[float, float]:
    """(smallest, largest) cell size along an axis."""
    d = np.diff(axis_edges(lo, hi, n, grading))
    return float(d.min()), float(d.max())


def cells_in_box(lo: list[float], hi: list[float], n: list[int], grading: list[Grading],
                 blo: list[float], bhi: list[float]) -> int:
    """Number of cells whose centre is inside a box (what boxToCell selects)."""
    count = 1
    for a in range(3):
        e = axis_edges(lo[a], hi[a], n[a], grading[a])
        c = (e[:-1] + e[1:]) / 2
        tol = 1e-12 * max(1.0, abs(hi[a] - lo[a]))
        count *= int(np.count_nonzero((c >= blo[a] - tol) & (c <= bhi[a] + tol)))
    return count


@dataclass
class DtModel:
    """Courant-limited time step proportional to the smallest cell size,
    capped by maxDeltaT: dt(h) = min(k*h, max_dt)."""
    k: float                    # [s/m]
    max_dt: float | None
    basis: str
    measured: bool = False

    def dt(self, h: float) -> float:
        v = self.k * h
        return min(v, self.max_dt) if self.max_dt else v


def dt_model(steps: list[tuple[float, float | None, float | None]], h_src: float, *, max_dt: float | None,
             max_co: float | None, max_alpha_co: float | None, ref_dt: float, ref_h: float,
             where: str = "") -> DtModel:
    """steps: (delta_t, courant_max, alpha_courant_max) of the source run.
    Each step's Courant-limited dt is delta_t*min(maxCo/Co, maxAlphaCo/aCo);
    their median gives k = dt_lim/h_src. Without steps: the reference."""
    lims = []
    for dt, co, aco in steps:
        if not dt or dt <= 0:
            continue
        f = math.inf
        if co and co > 0 and max_co:
            f = min(f, max_co / co)
        if aco and aco > 0 and max_alpha_co:
            f = min(f, max_alpha_co / aco)
        if math.isfinite(f):
            lims.append(dt * f)
    if len(lims) >= 5 and h_src > 0:
        lim = float(np.median(lims))
        return DtModel(lim / h_src, max_dt, f"measured in {where or 'the source run'}: Courant-limited "
                       f"time step {lim:.3g} s at {h_src / MM * 1e3:.1f} µm cells (median of {len(lims)} steps)",
                       True)
    return DtModel(ref_dt / ref_h, max_dt, f"no steps in the source case: gpuFV reference run ({ref_dt:.3g} s at "
                   f"{ref_h / MM * 1e3:.1f} µm cells)")


@dataclass
class Estimate:
    cells: int
    size_min: list[float]          # smallest cell per axis [m]
    size_max: list[float]
    h_min: float
    gpu_bytes: float
    gpu_total_bytes: float
    dt: float
    dt_src: float
    cells_ratio: float
    cost_ratio: float              # GPU time per simulated second, new / source
    s_per_step: float | None       # when the source has a measured rate
    gpu_level: str                 # "", "warn", "crit"


def estimate(lo_m: list[float], hi_m: list[float], n: list[int], grading: list[Grading], *, src_cells: int,
             src_h: float, dtm: DtModel, bytes_per_cell: float, gpu_total_bytes: float, warn_cells: int,
             src_s_per_step: float | None = None) -> Estimate:
    smin, smax = [], []
    for a in range(3):
        a0, a1 = axis_sizes(lo_m[a], hi_m[a], n[a], grading[a])
        smin.append(a0)
        smax.append(a1)
    cells = int(n[0]) * int(n[1]) * int(n[2])
    h = min(smin)
    dt_new, dt_src = dtm.dt(h), dtm.dt(src_h)
    ratio = cells / src_cells if src_cells else math.nan
    cost = ratio * (dt_src / dt_new) if dt_new > 0 else math.inf
    mem = cells * bytes_per_cell
    level = "crit" if mem > 0.9 * gpu_total_bytes else ("warn" if cells > warn_cells else "")
    sps = src_s_per_step * ratio if src_s_per_step else None
    return Estimate(cells, smin, smax, h, mem, gpu_total_bytes, dt_new, dt_src, ratio, cost, sps, level)


# -- the beam --------------------------------------------------------------------------

@dataclass
class Beam:
    Q: float = 0.0
    a: float = 0.0
    bg: float = 0.0
    lg: float = 0.0
    velocity: float = 0.0
    amp: float = 0.0
    freq: float = 0.0
    focY: float = 0.0
    Y_R: float = 1.0
    foc_shift_vel: float = 0.0
    tshift: float = math.inf
    missing: list[str] = field(default_factory=list)

    KEYS = {"Q": "HS_Q", "a": "HS_a", "bg": "HS_bg", "lg": "HS_lg", "velocity": "HS_velocity",
            "amp": "Oscillation_Amplitude", "freq": "Oscillation_Frequency", "focY": "focY", "Y_R": "Y_R",
            "foc_shift_vel": "foc_shift_vel", "tshift": "tshift"}

    @classmethod
    def from_values(cls, get: Callable[[str], float | None]) -> "Beam":
        """get(key) -> MELTING/<key> value (pending edits included)."""
        b = cls()
        for attr, key in cls.KEYS.items():
            v = get(key)
            if v is None:
                b.missing.append(key)
            else:
                setattr(b, attr, v)
        return b

    def zc(self, t: float) -> float:
        return self.velocity * t + self.lg

    def x_range(self) -> tuple[float, float]:
        return self.bg - abs(self.amp), self.bg + abs(self.amp)

    def focus(self, t: float) -> float:
        return self.focY - self.foc_shift_vel * (t - self.tshift) if t > self.tshift else self.focY

    def radius(self, y: float, t: float = 0.0) -> float:
        yr = self.Y_R if self.Y_R else 1e300
        return self.a * math.sqrt(1.0 + ((y - self.focus(t)) / yr) ** 2)


@dataclass
class Check:
    level: str        # "ok", "info", "warn", "crit"
    text: str


def plate_span(lo_m: list[float], hi_m: list[float], boxes: list[tuple[list[float], list[float]]],
               axis: int = 1) -> tuple[float, float] | None:
    """The metal's extent along an axis inside the domain (union of the boxes' clipped ranges)."""
    spans = []
    for blo, bhi in boxes:
        a, b = max(blo[axis], lo_m[axis]), min(bhi[axis], hi_m[axis])
        if b > a and all(min(bhi[k], hi_m[k]) > max(blo[k], lo_m[k]) for k in range(3)):
            spans.append((a, b))
    if not spans:
        return None
    return min(s[0] for s in spans), max(s[1] for s in spans)


def metal_checks(lo_m: list[float], hi_m: list[float], n: list[int], grading: list[Grading],
                 regions: list[tuple[str, list[float], list[float]]], *, has_props: bool) -> list[Check]:
    """Per-metal plate checks for two metals (beamWeldFoam's metal B):
    regions = (metal 'A'/'B'/..., lo, hi) in metres, has_props = the case
    has (or will have) constant/physicalProperties.metalB."""
    out: list[Check] = []
    mm = lambda v: f"{v / MM:.4g} mm"  # noqa: E731
    kinds = {k for k, _, _ in regions}
    if "B" not in kinds and not has_props:
        return out
    edges = axis_edges(lo_m[1], hi_m[1], n[1], grading[1])
    yc = (edges[:-1] + edges[1:]) / 2
    tops: dict[str, float] = {}
    for k in ("A", "B"):
        boxes = [(blo, bhi) for kk, blo, bhi in regions if kk == k]
        span = plate_span(lo_m, hi_m, boxes) if boxes else None
        if span is None:
            continue
        xs = plate_span(lo_m, hi_m, boxes, axis=0)
        top, bottom = span
        tops[k] = top
        cells = int(np.count_nonzero((yc >= top) & (yc <= bottom)))
        out.append(Check("info", f"{METAL_NAMES[k]}: x {mm(xs[0])} … {mm(xs[1])}, y {mm(top)} … {mm(bottom)} "
                                 f"({mm(bottom - top)}, {cells} cells thick)." if xs else
                         f"{METAL_NAMES[k]}: y {mm(top)} … {mm(bottom)}."))
    if "A" in tops and "B" in tops and abs(tops["A"] - tops["B"]) > 0.5 * float(np.min(np.diff(edges))):
        out.append(Check("info", f"The plates have different thickness: surface at y = {mm(tops['A'])} (metal A) and "
                                 f"{mm(tops['B'])} (metal B). The beam heats the first metal cell of each column from "
                                 f"the y-min side, so it follows the step."))
    if "B" in kinds and not has_props:
        out.append(Check("warn", "Metal B regions, but no constant/physicalProperties.metalB: beamWeldFoam then "
                                 "ignores alpha.metalB (all metal is metal A). Add metal B in Setup > Materials."))
    if has_props and "B" not in kinds:
        out.append(Check("warn", "constant/physicalProperties.metalB is set, but no region fills metal B "
                                 "(alpha.metalB): all the metal would be metal A. Add a metal-B plate region."))
    return out


def beam_checks(lo_m: list[float], hi_m: list[float], n: list[int], grading: list[Grading],
                boxes: list[tuple[list[float], list[float]]], beam: Beam, end_time: float | None, *,
                src_lo_m: list[float] | None = None, src_hi_m: list[float] | None = None) -> list[Check]:
    """Does the beam path, its focus and the plate still fit the domain?"""
    out: list[Check] = []
    mm = lambda v: f"{v / MM:.4g} mm"  # noqa: E731
    if beam.missing:
        out.append(Check("warn", "MELTING is missing " + ", ".join(beam.missing) + ": beam checks are partial"))
    # z path
    if beam.velocity or beam.lg:
        z0 = beam.zc(0.0)
        if not lo_m[2] <= z0 <= hi_m[2]:
            out.append(Check("crit", f"The beam starts outside the domain: z = {mm(z0)} at t = 0 "
                                     f"(domain z {mm(lo_m[2])} … {mm(hi_m[2])})."))
        if end_time:
            z1 = beam.zc(end_time)
            if z1 > hi_m[2] * (1 + 1e-9) + 1e-12 and beam.velocity > 0:
                t_exit = (hi_m[2] - beam.lg) / beam.velocity
                out.append(Check("warn", f"The beam centre leaves the domain at t = {t_exit * 1e3:.4g} ms "
                                         f"(z = {mm(hi_m[2])}); endTime is {end_time * 1e3:.4g} ms (z = {mm(z1)})."))
            elif z1 < lo_m[2] * (1 + 1e-9) - 1e-12 and beam.velocity < 0:
                out.append(Check("warn", f"The beam centre leaves the domain at z = {mm(lo_m[2])} before endTime."))
            else:
                out.append(Check("ok", f"Beam path z = {mm(z0)} → {mm(z1)} over 0 … {end_time * 1e3:.4g} ms stays "
                                       f"in the domain."))
    # x position and spot size
    x0, x1 = beam.x_range()
    if x0 < lo_m[0] or x1 > hi_m[0]:
        out.append(Check("crit", f"The beam axis x = {mm(x0)}" + (f" … {mm(x1)}" if x1 != x0 else "")
                         + f" is outside the domain x {mm(lo_m[0])} … {mm(hi_m[0])}."))
    elif beam.a and (x0 - 2 * beam.a < lo_m[0] or x1 + 2 * beam.a > hi_m[0]):
        out.append(Check("info", f"The beam spot (2·HS_a = {mm(2 * beam.a)}) reaches an x boundary."))
    # plate
    span = plate_span(lo_m, hi_m, boxes)
    dy = (hi_m[1] - lo_m[1]) / max(1, n[1])
    if not boxes:
        out.append(Check("warn", "No editable plate box in setFieldsDict: the metal region is not checked."))
    elif span is None:
        out.append(Check("crit", "No metal: the setFields box does not overlap the domain."))
    else:
        top, bottom = span
        gas = top - lo_m[1]
        edges = axis_edges(lo_m[1], hi_m[1], n[1], grading[1])
        centres = (edges[:-1] + edges[1:]) / 2
        n_plate = int(np.count_nonzero((centres >= top) & (centres <= bottom)))
        n_gas = int(np.count_nonzero(centres < top))
        if gas <= 1e-12:
            out.append(Check("warn", "No gas layer above the plate: the beam would enter directly in metal "
                                     "(the beam comes from the y-min side)."))
        elif n_gas < 3:
            out.append(Check("warn", f"Only {n_gas} cell(s) of gas above the plate ({mm(gas)})."))
        if n_plate < 4:
            out.append(Check("warn", f"Only {n_plate} cell(s) across the plate thickness ({mm(bottom - top)})."))
        if bottom < hi_m[1] - 1e-9 * (hi_m[1] - lo_m[1]):
            out.append(Check("warn", f"The plate does not reach the y-max wall: {mm(hi_m[1] - bottom)} of gas "
                                     f"below it."))
        if gas > 1e-12 and n_gas >= 3 and n_plate >= 4:
            out.append(Check("ok", f"Plate y = {mm(top)} … {mm(bottom)}: {n_plate} cells thick, {n_gas} gas cells "
                                   f"above it (cell height {mm(dy)} if uniform)."))
        # focus and spot at the surface
        if beam.a:
            w = beam.radius(top)
            inside = lo_m[1] <= beam.focY <= hi_m[1]
            was_inside = (src_lo_m is not None and src_hi_m is not None
                          and src_lo_m[1] <= beam.focY <= src_hi_m[1])
            if was_inside and not inside:
                out.append(Check("warn", f"The focal plane y = {mm(beam.focY)} was inside the source domain and is "
                                         f"no longer inside this one."))
            where = "inside" if inside else "outside"
            out.append(Check("info", f"Focal plane y = {mm(beam.focY)} ({where} the domain); spot radius at the "
                                     f"plate surface {mm(w)} = {w / beam.a:.4g} × HS_a (Y_R = {mm(beam.Y_R)})."))
    return out
