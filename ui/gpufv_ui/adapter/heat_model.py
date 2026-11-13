"""The laser heat-source model in MELTING (system/fvSolution; gpuFV branch laser-rays, a01a838): pure parts, no NiceGUI.

- HS_model column | rayTracing (default column = beamWeldFoam: all power absorbed in the first metal cell of each
  column). rayTracing traces rays through the keyhole with reflections; it needs a single-block structured mesh (a
  rectilinear cell lattice), else gpuFV stops ("MELTING HS_model rayTracing needs a single-block structured mesh").
- HS_rayAbsorption fresnel | constant; HS_fresnelEpsilon (fresnel, default 0.25; the 11-03 calibration of the CR3 +
  metal B butt joint points to ~0.3); HS_absorptivity (constant, default 1); HS_fresnelEpsilonB (e2fc2d2: metal B's
  own ε, default HS_fresnelEpsilon, blended by the metal B fraction at each hit; Fresnel with metal B only).
- Advanced: HS_rayMaxReflections, HS_raySpacing, HS_rayExtent, HS_rayMinPower, HS_rayReportInterval,
  HS_rayPathSpacing (ray paths at writes, fc14ed8), HS_rayReportBand (e2fc2d2, report only).
- pVapFactor (fc14ed8, any model): the recoil pressure's factor, default 0.54 as in beamWeldFoam.
An unknown HS_model or HS_rayAbsorption word is fatal in gpuFV. Builds before a01a838 (and beamWeldFoam on the CPU)
ignore all of these and run the column model. Values are written as text (foamDictionary -set rounds numbers).

gpuFV logs the absorbed power every HS_rayReportInterval steps and at writes, in the text log only (not the events):
  gpuFV: beam rays at t = <t>: <Q> W in <n> rays: absorbed <A> W, escaped <E> W, lost <L> W
and from e2fc2d2, right after it, where the escaped power left (far side direct: through without touching metal):
  gpuFV: beam rays escaped: launch side <a> W, far side direct <b> W, far side reflected <c> W, sides <d> W
         [; far side direct within <w> m about x = <x0> <e> W]     (HS_rayReportBand > 0)
         [; absorbed in metal B <f> W]                              (a case with metal B)
In active-window runs each window w_<t> has its own log, gzipped (log.gpuFVRun.gz) once a calibration run is done."""

from __future__ import annotations

import gzip
import math
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

from .foamdict import FoamDict
from .speed_options import _ancestor, snapshot_commit

FILE = "system/fvSolution"
MODEL = "MELTING/HS_model"
ABSORPTION = "MELTING/HS_rayAbsorption"
MODELS = {"column": "Column (beamWeldFoam): all power in the first metal cell of each column",
          "rayTracing": "Ray tracing: rays reflect in the keyhole, absorbed share per hit"}
ABSORPTIONS = {"fresnel": "Fresnel (angle-dependent)", "constant": "Constant share per hit"}
# key: (default, unit, label, help, whole number)
PARAMS = {
    "HS_fresnelEpsilon": (0.25, "-", "Fresnel ε", "Fresnel absorptivity parameter ε (Fresnel absorption only). The "
                          "11-03 calibration (CR3 + metal B butt joint, fibre laser ~1.07 µm) points to about 0.3.",
                          False),
    "HS_absorptivity": (1.0, "-", "Absorptivity", "Share of a ray's power absorbed at each hit (constant absorption "
                        "only), 0 < A <= 1.", False),
    # default None: the value of HS_fresnelEpsilon
    "HS_fresnelEpsilonB": (None, "-", "Fresnel ε, metal B", "Metal B's own Fresnel ε (Fresnel absorption, cases with "
                           "metal B): each ray hit uses ε blended by the cell's metal B fraction. Empty: the same as "
                           "metal A's ε. gpuFV from e2fc2d2; older builds use metal A's ε for both.", False),
}
EPS_B = "HS_fresnelEpsilonB"
SPLIT_COMMIT = "e2fc2d2"             # gpuFV commit with HS_fresnelEpsilonB, HS_rayReportBand and the escaped split
ADVANCED = {
    "HS_rayMaxReflections": (20, "-", "Max reflections", "A ray stops after this many reflections.", True),
    "HS_raySpacing": (0.02, "w", "Ray spacing", "Distance between launched rays, in beam radii w.", False),
    "HS_rayExtent": (2.0, "w", "Launch extent", "Rays are launched within this many beam radii w of the axis.",
                     False),
    "HS_rayMinPower": (1e-4, "-", "Min ray power", "A ray stops below this share of its launch power.", False),
    "HS_rayReportInterval": (1000, "steps", "Report interval", "Steps between the absorbed-power log lines; 0: only "
                             "at writes.", True),
    "HS_rayPathSpacing": (0.25, "w", "Ray-path spacing", "At each write gpuFV records the rays of a launch sub-grid "
                          "this many beam radii w apart (rounded to a multiple of the ray spacing) in "
                          "<time>/rayPaths.vtk, shown in 3-D view › Streamlines › Show rays; 0: none. gpuFV from "
                          "fc14ed8.", False),
    "HS_rayReportBand": (0.0, "m", "Report band", "Report only: full width of a band about x = HS_bg (the joint's "
                         "gap; 5e-5 suits a 0.05 mm gap). The ray report then also gives the far-side direct power "
                         "that left within it (Monitors › Beam absorption). 0: not reported. gpuFV from e2fc2d2.",
                         False),
}
RAY_KEYS = [ABSORPTION] + [f"MELTING/{k}" for k in (*PARAMS, *ADVANCED)]
RAYS_COMMIT = "a01a838"              # gpuFV commit (branch laser-rays) that reads HS_model
CPU_NOTE = ("gpuFV from a01a838 (branch laser-rays) only: older builds and beamWeldFoam on the CPU ignore HS_model and "
            "run the column model.")
# the recoil pressure's factor (any heat-source model; gpuFV laser-rays fc14ed8): pVap = clamp01(r)*pVapFactor*p0*exp(X)
PVAP = "MELTING/pVapFactor"
PVAP_DEFAULT = 0.54                  # beamWeldFoam's constant
PVAP_COMMIT = "fc14ed8"
PVAP_HELP = ("Factor of the recoil pressure pVap = pVapFactor*p0*exp(X) (default 0.54, beamWeldFoam's constant); the "
             "evaporative cooling does not use it. gpuFV from fc14ed8 (branch laser-rays) logs a non-default value at "
             "start-up; older builds and beamWeldFoam on the CPU use 0.54 whatever is written.")


@dataclass
class Model:
    model: str = "column"            # the word as written ('column' when absent)
    absorption: str = "fresnel"
    params: dict[str, str | None] = field(default_factory=dict)  # PARAMS and ADVANCED as written (None: default)
    pvap: str | None = None          # MELTING pVapFactor as written (None: 0.54)

    @property
    def pvap_value(self) -> float:
        try:
            return float(self.pvap) if self.pvap not in (None, "") else PVAP_DEFAULT
        except ValueError:
            return math.nan

    @property
    def rays(self) -> bool:
        return self.model == "rayTracing"

    def value(self, key: str) -> float:
        """The value gpuFV uses: the written one, else the default (NaN when not a number)."""
        v = self.params.get(key)
        d = {**PARAMS, **ADVANCED}[key][0]
        if v in (None, ""):
            return self.value("HS_fresnelEpsilon") if d is None else float(d)
        try:
            return float(v)
        except ValueError:
            return math.nan


def _word(v: str | None) -> str | None:
    return v.strip().split()[0].rstrip(";") if v and v.strip() else None


def read(fv: FoamDict | None, pending: dict | None = None) -> Model:
    """The model as gpuFV would read it: pending edits ((FILE, path) -> value, None = removed) over the file."""
    pending = pending or {}

    def get(path: str) -> str | None:
        if (FILE, path) in pending:
            return pending[(FILE, path)]
        return fv.get(path) if fv else None
    return Model(model=_word(get(MODEL)) or "column", absorption=_word(get(ABSORPTION)) or "fresnel",
                 params={k: get(f"MELTING/{k}") for k in (*PARAMS, *ADVANCED)}, pvap=_word(get(PVAP)))


def summary(m: Model) -> str:
    """'column', 'rays, Fresnel ε 0.3', 'rays, constant A 0.4', or the unknown word; ', pVap 0.27' added when
    pVapFactor is not 0.54."""
    if m.model == "column":
        s = "column"
    elif not m.rays:
        s = f"{m.model} (unknown)"
    elif m.absorption == "fresnel":
        s = f"rays, Fresnel ε {m.value('HS_fresnelEpsilon'):g}"
        if m.params.get(EPS_B) not in (None, "") and m.value(EPS_B) != m.value("HS_fresnelEpsilon"):
            s += f", ε B {m.value(EPS_B):g}"
    elif m.absorption == "constant":
        s = f"rays, constant A {m.value('HS_absorptivity'):g}"
    else:
        s = f"rays, {m.absorption} (unknown)"
    pv = m.pvap_value
    return s if pv == PVAP_DEFAULT else s + (f", pVap {pv:g}" if pv == pv else f", pVap {m.pvap}")


def case_summary(case: Path) -> str:
    """summary() of a case's system/fvSolution ('' when it cannot be read); cached by the file's mtime."""
    p = case / FILE
    try:
        st = p.stat()
    except OSError:
        return ""
    hit = _SUMMARY_CACHE.get(str(p))
    if hit and hit[0] == st.st_mtime_ns:
        return hit[1]
    try:
        s = summary(read(FoamDict.from_file(p)))
    except (OSError, ValueError):
        s = ""
    _SUMMARY_CACHE[str(p)] = (st.st_mtime_ns, s)
    return s


_SUMMARY_CACHE: dict[str, tuple[int, str]] = {}


def edits(model: str, absorption: str, params: dict[str, str | None], fv: FoamDict | None) -> dict[str, str | None]:
    """The pending edits (path -> value text; None removes) for the chosen model. column removes HS_model and the ray
    keys the file has (column is gpuFV's default). rayTracing writes HS_model, HS_rayAbsorption and the parameters
    typed in (empty: the entry removed, gpuFV's default applies); the absorption value that does not apply
    (HS_absorptivity with Fresnel, HS_fresnelEpsilon with constant) is left as it is."""
    has = lambda p: fv is not None and fv.find(p) is not None  # noqa: E731
    if model != "rayTracing":
        return {p: None for p in [MODEL] + RAY_KEYS if has(p)}
    out: dict[str, str | None] = {MODEL: "rayTracing", ABSORPTION: absorption}
    skip = _not_used(absorption)
    for k, v in params.items():
        if k in skip:
            continue
        p = f"MELTING/{k}"
        v = (v or "").strip()
        if v:
            out[p] = v
        elif has(p):
            out[p] = None
    return out


def _not_used(absorption: str) -> tuple[str, ...]:
    """The absorption keys the other absorption uses (left as they are in the file)."""
    return ("HS_absorptivity",) if absorption == "fresnel" else ("HS_fresnelEpsilon", EPS_B)


def validate(absorption: str, params: dict[str, str | None]) -> list[str]:
    errs = []
    if absorption not in ABSORPTIONS:
        errs.append(f"HS_rayAbsorption: '{absorption}' is not fresnel or constant")
    for k, v in params.items():
        v = (v or "").strip()
        if not v or k in _not_used(absorption):
            continue
        try:
            x = float(v)
        except ValueError:
            errs.append(f"{k}: '{v}' is not a number")
            continue
        whole = {**PARAMS, **ADVANCED}[k][4]
        if whole and (x != int(x) or x < 0):
            errs.append(f"{k}: a whole number >= 0")
        elif k == "HS_absorptivity" and not 0 < x <= 1:
            errs.append(f"{k}: 0 < A <= 1")
        elif k == "HS_rayMinPower" and not 0 < x < 1:
            errs.append(f"{k}: 0 < share < 1")
        elif k in ("HS_fresnelEpsilon", "HS_raySpacing", "HS_rayExtent") and x <= 0:
            errs.append(f"{k}: must be > 0")
        elif k == "HS_rayPathSpacing" and x < 0:
            errs.append(f"{k}: must be >= 0 (0: no ray paths)")
        elif k == EPS_B and x < 0:
            errs.append(f"{k}: must be >= 0")                 # gpuFV's own check
        elif k == "HS_rayReportBand" and x < 0:
            errs.append(f"{k}: must be >= 0 (0: not reported)")
    return errs


def pvap_edit(v: str | None, fv: FoamDict | None) -> tuple[dict[str, str | None], str]:
    """({PVAP: value text, or None to remove the entry when emptied}, error) for the pVapFactor input."""
    v = (v or "").strip()
    if not v:
        return ({PVAP: None} if fv is not None and fv.find(PVAP) is not None else {}), ""
    try:
        x = float(v)
    except ValueError:
        return {}, f"pVapFactor: '{v}' is not a number"
    if x < 0:
        return {}, "pVapFactor: must be >= 0"
    return {PVAP: v}, ""


def mesh_check(case: Path) -> str:
    """'' when the case's blockMeshDict is a single block (ray tracing needs a rectilinear cell lattice), else why
    not. gpuFV checks the lattice itself at start-up."""
    from .geometry import read_blockmesh
    bm = read_blockmesh(case)
    if bm is None:
        return ("no system/blockMeshDict: ray tracing needs a single-block structured mesh (gpuFV checks the mesh at "
                "start-up)")
    if bm.n_blocks != 1:
        return f"blockMeshDict has {bm.n_blocks} blocks: ray tracing needs a single-block structured mesh"
    return ""


def start_check(case: Path) -> str:
    """'' when the case's heat-source settings let gpuFV start, else why gpuFV would stop at start-up."""
    try:
        m = read(FoamDict.from_file(case / FILE))
    except (OSError, ValueError):
        return ""
    if m.model not in MODELS:
        return f"MELTING HS_model '{m.model}' is not column or rayTracing (gpuFV would stop at start-up)"
    if not m.rays:
        return ""
    if m.absorption not in ABSORPTIONS:
        return f"MELTING HS_rayAbsorption '{m.absorption}' is not fresnel or constant (gpuFV would stop at start-up)"
    why = mesh_check(case)
    return f"HS_model rayTracing: {why}" if why else ""


def support(case: Path, repo: Path, snapshot_dir: str = "gpufv-binaries", commit: str = RAYS_COMMIT,
            what: str = "ray tracing") -> tuple[bool, str]:
    """Do the binaries this case runs with have `what` (gpuFV `commit`, default: HS_model)? (ok, why). The case's
    binaries snapshot when it has one, else the build of the repository's checked-out branch."""
    snap = snapshot_commit(case, snapshot_dir)
    if snap is not None:
        got = _ancestor(repo, commit, snap)
        if got is None:
            return False, f"could not compare the snapshot {snap} with {commit} (git)"
        return (True, f"binaries {snap} include {what}") if got else \
            (False, f"the case's binaries ({snap}) predate {what} (gpuFV {commit}, branch laser-rays)")
    got = _ancestor(repo, commit, "HEAD")
    if got is None:
        return False, f"could not check the current build for {commit} (git)"
    return (True, f"the current build includes {what}") if got else \
        (False, f"the current build does not include {what} yet (gpuFV {commit}, branch laser-rays, not merged)")


# -- the absorbed-power log lines -------------------------------------------------------------------------------------
_N = rb"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
REPORT_RX = re.compile(rb"gpuFV: beam rays at t = (" + _N + rb"): (" + _N + rb") W in (\d+) rays: absorbed (" + _N
                       + rb") W, escaped (" + _N + rb") W, lost (" + _N + rb") W")
SPLIT_RX = re.compile(rb"gpuFV: beam rays escaped: launch side (" + _N + rb") W, far side direct (" + _N
                      + rb") W, far side reflected (" + _N + rb") W, sides (" + _N + rb") W"
                      + rb"(?:; far side direct within (" + _N + rb") m about x = (" + _N + rb") (" + _N + rb") W)?"
                      + rb"(?:; absorbed in metal B (" + _N + rb") W)?")
EPS_RX = re.compile(rb"gpuFV: (ray absorptivity epsilon A [^\r\n]*|HS_fresnelEpsilonB [^\r\n]* is not used [^\r\n]*)")
START_RX = re.compile(rb"gpuFV: laser heat source by ray tracing ([^\r\n]*)")
LOG = "log.gpuFVRun"


@dataclass(frozen=True)
class Report:
    t: float
    q: float               # launched power [W]
    rays: int
    absorbed: float
    escaped: float
    lost: float
    split: Split | None = None   # where the escaped power left (gpuFV from e2fc2d2), from the next line

    @property
    def absorbed_share(self) -> float | None:
        return self.absorbed / self.q if self.q > 0 else None

    @property
    def escaped_share(self) -> float | None:
        return self.escaped / self.q if self.q > 0 else None


@dataclass(frozen=True)
class Split:
    """'gpuFV: beam rays escaped: ...' [W]: the escaped power by exit; far side direct = rays through without touching
    metal."""
    launch_side: float
    far_direct: float
    far_reflected: float
    sides: float
    band_width: float | None = None     # HS_rayReportBand [m] about x = band_x [m]
    band_x: float | None = None
    far_direct_band: float | None = None
    absorbed_b: float | None = None     # absorbed in metal B (a case with metal B)


def _f(b: bytes | None) -> float | None:
    return float(b) if b is not None else None


def _parse(data: bytes) -> tuple[list[Report], Split | None]:
    """(reports, a split line before the first report in data: it belongs to the report of an earlier read)."""
    out: list[Report] = []
    lead = None
    events = sorted([(m.start(), 0, m) for m in REPORT_RX.finditer(data)]
                    + [(m.start(), 1, m) for m in SPLIT_RX.finditer(data)], key=lambda e: e[0])
    for _, kind, m in events:
        try:
            if kind == 0:
                out.append(Report(float(m.group(1)), float(m.group(2)), int(m.group(3)), float(m.group(4)),
                                  float(m.group(5)), float(m.group(6))))
                continue
            sp = Split(float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)),
                       _f(m.group(5)), _f(m.group(6)), _f(m.group(7)), _f(m.group(8)))
        except ValueError:
            continue
        if not out:
            lead = sp if lead is None else lead
        elif out[-1].split is None:
            out[-1] = replace(out[-1], split=sp)
    return out, lead


def parse(data: bytes) -> list[Report]:
    return _parse(data)[0]


def _attach(reports: list[Report], data: bytes) -> None:
    """Append data's reports; a split line at its head goes to the last report already read (the log was read
    between the two lines)."""
    reps, lead = _parse(data)
    if lead is not None and reports and reports[-1].split is None:
        reports[-1] = replace(reports[-1], split=lead)
    reports.extend(reps)


def eps_line(data: bytes) -> str | None:
    """The start-up line about metal B's Fresnel ε (gpuFV from e2fc2d2), else None."""
    m = EPS_RX.search(data)
    return m.group(1).decode("utf-8", "replace").strip() if m else None


def start_line(data: bytes) -> str | None:
    """The start-up line's text after 'gpuFV: laser heat source by ray tracing ', else None."""
    m = START_RX.search(data)
    return m.group(1).decode("utf-8", "replace").strip() if m else None


@dataclass
class _Scan:
    key: tuple                  # (inode, size or mtime) the scan is valid for
    offset: int                 # plain logs: bytes scanned (whole lines)
    reports: list[Report]
    start: str | None
    eps: str | None = None      # the metal B ε start-up line (gpuFV from e2fc2d2)

    def head(self, data: bytes) -> None:
        """The start-up lines, looked for in the first 4 MB."""
        if self.offset < (4 << 20):
            if self.start is None:
                self.start = start_line(data)
            if self.eps is None:
                self.eps = eps_line(data)


_SCANS: dict[str, _Scan] = {}
CHUNK = 8 << 20


def _scan_plain(p: Path, st: os.stat_result) -> _Scan:
    old = _SCANS.get(str(p))
    with open(p, "rb") as f:
        key = (st.st_ino, f.read(512))         # a log written anew (same inode) has another head
        if old is not None and old.key == key and old.offset <= st.st_size:
            s = old
            if s.offset == st.st_size:
                return s
        else:
            s = _Scan(key, 0, [], None)
        f.seek(s.offset)
        rest = b""
        while True:
            chunk = f.read(CHUNK)
            if not chunk:
                break
            data = rest + chunk
            cut = data.rfind(b"\n") + 1          # whole lines only; the rest waits for the next read
            s.head(data[:cut])
            _attach(s.reports, data[:cut])
            s.offset += cut
            rest = data[cut:]
    _SCANS[str(p)] = s
    return s


def _scan_gz(p: Path, st: os.stat_result) -> _Scan:
    key = (st.st_ino, st.st_size, st.st_mtime_ns)
    old = _SCANS.get(str(p))
    if old is not None and old.key == key:
        return old
    s = _Scan(key, 0, [], None)
    try:
        with gzip.open(p, "rb") as f:
            rest = b""
            while True:
                chunk = f.read(CHUNK)
                if not chunk:
                    break
                data = rest + chunk
                cut = data.rfind(b"\n") + 1
                s.head(data[:cut])
                _attach(s.reports, data[:cut])
                s.offset += cut
                rest = data[cut:]
            _attach(s.reports, rest)
    except (OSError, EOFError, gzip.BadGzipFile):
        pass                                    # a log being gzipped: what was read
    _SCANS[str(p)] = s
    return s


def scan_log(p: Path) -> tuple[list[Report], str | None, str | None]:
    """(reports, start-up text, metal B ε line) of one log, plain or .gz; plain logs are read on from where the last
    call stopped."""
    try:
        st = p.stat()
    except OSError:
        return [], None, None
    s = _scan_gz(p, st) if p.suffix == ".gz" else _scan_plain(p, st)
    return s.reports, s.start, s.eps


def _log_of(d: Path, name: str) -> Path | None:
    for n in (name, name + ".gz"):
        if (d / n).is_file():
            return d / n
    return None


def sources(case: Path, log_name: str = LOG) -> list[tuple[float, Path]]:
    """(start time, log) of the case's log and of each active-window segment w_<t>, by start time."""
    from .active_window import window_dirs
    out = []
    p = _log_of(case, log_name)
    if p is not None:
        out.append((0.0, p))
    for w in window_dirs(case):
        p = _log_of(w, log_name)
        if p is not None:
            out.append((float(w.name[2:]), p))
    return sorted(out, key=lambda x: x[0])


@dataclass
class CaseReports:
    reports: list[Report]
    start: str | None           # the latest start-up line's text
    logs: int                   # logs with ray reports
    eps: str | None = None      # the latest metal B ε start-up line

    @property
    def has_split(self) -> bool:
        return any(r.split is not None for r in self.reports)


def case_reports(case: Path, log_name: str = LOG) -> CaseReports:
    """All ray reports of a case by time. A segment that starts at t0 replaces what earlier logs reported after t0
    (a restart from an earlier write)."""
    out: list[Report] = []
    start, eps, n = None, None, 0
    for t0, p in sources(case, log_name):
        reps, st, ep = scan_log(p)
        if st:
            start = st
        if ep:
            eps = ep
        if reps:
            n += 1
        out = [r for r in out if r.t <= t0] + reps
    out.sort(key=lambda r: r.t)
    return CaseReports(out, start, n, eps)
