"""Derived fields and regions: the per-case filter pipeline.

A case's pipeline (ui/.runtime/pipelines/, never inside the case, so read-only
and running cases work too) holds named items:

  temporal  a per-cell statistic over a time range of one field: min, max,
            mean, std, integral (time-weighted, trapezoid over the written
            times), time above a threshold, first / last time above it, time
            of the maximum. Static: the same at every time.
  ddt       the rate of change of one field between written times
            (backward or central difference).
  region    cells meeting conditions on fields and coordinates (all / any),
            e.g. alpha.phase1 > 0.5 and epsilon1 > 0.5.

Every view reads fields through read_field_any(path): a written field file
as before, or, when the file does not exist and its name is a derived field
of that case's pipeline, the computed values. Temporal statistics are
computed in one pass over the times and cached (ui/.runtime/cache/derived);
new writes of a running case are added incrementally.

Pipelines can be saved as templates and applied to other cases.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import RUNTIME_DIR
from .fields import FieldData, field_exists, read_field, structured_grid, time_dirs

PIPE_DIR = RUNTIME_DIR / "pipelines"
TEMPLATE_DIR = PIPE_DIR / "templates"
CACHE_DIR = RUNTIME_DIR / "cache" / "derived"

KINDS = ("temporal", "ddt", "region")
TEMPORAL_OPS = {
    "max": "maximum",
    "min": "minimum",
    "mean": "time-weighted mean",
    "std": "time-weighted standard deviation",
    "integral": "time integral ∫f dt",
    "time_above": "time above the threshold",
    "first_above": "first time above the threshold",
    "last_above": "last time above the threshold",
    "time_of_max": "time of the maximum",
}
THRESHOLD_OPS = ("time_above", "first_above", "last_above")
COND_OPS = (">", ">=", "<", "<=", "between")
COORDS = {"x": 0, "y": 1, "z": 2}             # coordinates usable in region conditions [mm]
BUILTIN_REGIONS = {
    "All cells": [],
    "Metal": [{"field": "alpha.phase1", "op": ">", "value": 0.5}],
    "Molten metal": [{"field": "alpha.phase1", "op": ">", "value": 0.5},
                     {"field": "epsilon1", "op": ">", "value": 0.5}],
    "Gas": [{"field": "alpha.phase1", "op": "<=", "value": 0.5}],
}
_NAME_RX = re.compile(r"^[A-Za-z0-9_.()\[\]+\-:, ]{1,64}$")


class DerivedError(ValueError):
    pass


# -- pipeline ---------------------------------------------------------------------------

@dataclass
class Item:
    id: str
    kind: str                       # temporal | ddt | region
    name: str
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def is_field(self) -> bool:
        return self.kind in ("temporal", "ddt")

    def describe(self) -> str:
        p = self.params
        if self.kind == "temporal":
            op = p.get("op", "max")
            rng = time_range_text(p.get("t_from"), p.get("t_to"))
            thr = f" {p.get('threshold'):g}" if op in THRESHOLD_OPS and p.get("threshold") is not None else ""
            return f"{TEMPORAL_OPS.get(op, op)}{thr} of {p.get('source')} over {rng}"
        if self.kind == "ddt":
            return f"∂{p.get('source')}/∂t ({p.get('scheme', 'backward')} difference between written times)"
        conds = p.get("conditions") or []
        join = " and " if p.get("combine", "all") == "all" else " or "
        return join.join(cond_text(c) for c in conds) or "all cells"


def time_range_text(t0: Any, t1: Any) -> str:
    if t0 is None and t1 is None:
        return "all written times"
    return f"{'start' if t0 is None else f'{t0:g} s'} … {'latest' if t1 is None else f'{t1:g} s'}"


def cond_text(c: dict[str, Any]) -> str:
    f, op = c.get("field", "?"), c.get("op", ">")
    unit = " mm" if f in COORDS else ""
    if op == "between":
        return f"{c.get('value'):g} ≤ {f} ≤ {c.get('value2'):g}{unit}"
    return f"{f} {op} {c.get('value'):g}{unit}"


@dataclass
class Pipeline:
    items: list[Item] = field(default_factory=list)
    updated: float = 0.0

    def get(self, name: str) -> Item | None:
        return next((i for i in self.items if i.name == name), None)

    def fields(self) -> list[Item]:
        return [i for i in self.items if i.is_field]

    def regions(self) -> list[Item]:
        return [i for i in self.items if i.kind == "region"]

    def region_names(self) -> list[str]:
        return list(BUILTIN_REGIONS) + [i.name for i in self.regions() if i.name not in BUILTIN_REGIONS]

    def to_json(self) -> dict[str, Any]:
        return {"schema": "gpufv.ui.pipeline/1", "items": [asdict(i) for i in self.items], "updated": self.updated}

    @classmethod
    def from_json(cls, d: Any) -> "Pipeline":
        out = cls()
        if isinstance(d, dict):
            for x in d.get("items") or []:
                if isinstance(x, dict) and x.get("kind") in KINDS and isinstance(x.get("name"), str):
                    out.items.append(Item(str(x.get("id") or new_id()), x["kind"], x["name"],
                                          dict(x.get("params") or {})))
            out.updated = float(d.get("updated") or 0.0)
        return out


def new_id() -> str:
    return f"d{int(time.time() * 1000) % 10**10}{os.getpid() % 100:02d}"


def _key(case: Path) -> str:
    try:
        rp = str(case.resolve())
    except OSError:
        rp = str(case)
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(rp).name)[:40]
    return f"{slug}-{hashlib.sha1(rp.encode()).hexdigest()[:10]}"


def pipeline_path(case: Path, root: Path | None = None) -> Path:
    return (root or PIPE_DIR) / f"{_key(case)}.json"


_LOADED: dict[str, tuple[float, Pipeline]] = {}
_LOCK = threading.Lock()


def load(case: Path, root: Path | None = None) -> Pipeline:
    p = pipeline_path(case, root)
    try:
        mt = p.stat().st_mtime
    except OSError:
        return Pipeline()
    with _LOCK:
        hit = _LOADED.get(str(p))
        if hit and hit[0] == mt:
            return hit[1]
    try:
        pipe = Pipeline.from_json(json.loads(p.read_text()))
    except (OSError, ValueError):
        pipe = Pipeline()
    with _LOCK:
        _LOADED[str(p)] = (mt, pipe)
    return pipe


def _atomic_write(p: Path, data: dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.chmod(tmp, 0o644)
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def save(case: Path, pipe: Pipeline, root: Path | None = None) -> None:
    pipe.updated = time.time()
    _atomic_write(pipeline_path(case, root), pipe.to_json())


def validate_item(pipe: Pipeline, item: Item, written: list[str]) -> None:
    """Raises DerivedError when the item cannot be added (or replace its namesake)."""
    if not _NAME_RX.match(item.name or ""):
        raise DerivedError("name: 1-64 letters, digits, spaces and _ . ( ) [ ] + - : ,")
    if item.kind == "region":
        if item.name in BUILTIN_REGIONS:
            raise DerivedError(f"{item.name} is a built-in region")
    elif item.name in written or item.name in COORDS:
        raise DerivedError(f"{item.name} is a written field name: choose another")
    other = pipe.get(item.name)
    if other is not None and other.id != item.id:
        raise DerivedError(f"{item.name} already exists in the pipeline")
    p = item.params
    if item.is_field:
        src = p.get("source")
        if not src:
            raise DerivedError("no source field")
        if src == item.name:
            raise DerivedError("a field cannot be derived from itself")
        if _depends_on(pipe, src, item.name):
            raise DerivedError(f"{src} depends on {item.name}: circular")
    if item.kind == "temporal":
        if p.get("op") not in TEMPORAL_OPS:
            raise DerivedError(f"unknown statistic {p.get('op')}")
        if p.get("op") in THRESHOLD_OPS and not isinstance(p.get("threshold"), (int, float)):
            raise DerivedError("this statistic needs a threshold")
        t0, t1 = p.get("t_from"), p.get("t_to")
        if t0 is not None and t1 is not None and t1 < t0:
            raise DerivedError("the time range ends before it starts")
    if item.kind == "ddt" and p.get("scheme", "backward") not in ("backward", "central"):
        raise DerivedError("scheme: backward or central")
    if item.kind == "region":
        for c in p.get("conditions") or []:
            if c.get("op") not in COND_OPS:
                raise DerivedError(f"condition operator {c.get('op')}")
            if not isinstance(c.get("value"), (int, float)):
                raise DerivedError(f"condition on {c.get('field')}: no value")
            if c.get("op") == "between" and not isinstance(c.get("value2"), (int, float)):
                raise DerivedError(f"condition on {c.get('field')}: 'between' needs two values")
            if pipe.get(c.get("field", "")) is not None and pipe.get(c["field"]).kind == "region":
                raise DerivedError("a condition uses a field, not a region")


def _depends_on(pipe: Pipeline, name: str, target: str, depth: int = 0) -> bool:
    it = pipe.get(name)
    if it is None or not it.is_field or depth > 20:
        return False
    src = it.params.get("source")
    return src == target or _depends_on(pipe, src, target, depth + 1)


def upsert(pipe: Pipeline, item: Item) -> None:
    for k, it in enumerate(pipe.items):
        if it.id == item.id:
            pipe.items[k] = item
            return
    pipe.items.append(item)


def remove(pipe: Pipeline, item_id: str) -> Item | None:
    for k, it in enumerate(pipe.items):
        if it.id == item_id:
            return pipe.items.pop(k)
    return None


# -- templates ------------------------------------------------------------------------------

def templates(root: Path | None = None) -> list[str]:
    d = (root or TEMPLATE_DIR)
    try:
        return sorted(p.stem for p in d.glob("*.json"))
    except OSError:
        return []


def save_template(name: str, pipe: Pipeline, root: Path | None = None) -> Path:
    if not re.match(r"^[A-Za-z0-9_. -]{1,48}$", name or ""):
        raise DerivedError("template name: letters, digits, space, _ . -")
    p = (root or TEMPLATE_DIR) / f"{name}.json"
    _atomic_write(p, pipe.to_json())
    return p


def apply_template(name: str, pipe: Pipeline, written: list[str], root: Path | None = None) -> tuple[int, list[str]]:
    """Adds the template's items (new ids); skips name clashes and items whose
    source is neither written nor derived. Returns (added, notes)."""
    try:
        tpl = Pipeline.from_json(json.loads(((root or TEMPLATE_DIR) / f"{name}.json").read_text()))
    except (OSError, ValueError) as e:
        raise DerivedError(f"template {name}: {e}") from e
    added, notes = 0, []
    for it in tpl.items:
        it = Item(new_id(), it.kind, it.name, dict(it.params))
        src = it.params.get("source")
        if it.is_field and src not in written and pipe.get(src) is None:
            notes.append(f"{it.name}: source {src} not in this case, skipped")
            continue
        try:
            validate_item(pipe, it, written)
        except DerivedError as e:
            notes.append(f"{it.name}: {e}, skipped")
            continue
        pipe.items.append(it)
        added += 1
    return added, notes


# -- reading ------------------------------------------------------------------------------

def _case_of(path: Path) -> tuple[Path, str, str]:
    return path.parent.parent, path.parent.name, path.name


def read_field_any(path: Path, *, pipe: Pipeline | None = None, n_cells: int | None = None) -> FieldData:
    """read_field for <case>/<time>/<name>, or the derived field <name> of
    that case's pipeline when there is no such file."""
    if field_exists(path):
        return read_field(path)
    case, tname, name = _case_of(path)
    pipe = pipe if pipe is not None else load(case)
    it = pipe.get(name)
    if it is None or not it.is_field:
        return read_field(path)                       # the usual "no such file" error
    vals = derived_values(case, tname, it, pipe, n_cells)
    return FieldData(name, vals, False, "derived", "volScalarField")


def n_cells_of(case: Path, n_cells: int | None = None) -> int | None:
    if n_cells:
        return n_cells
    g = structured_grid(case)
    return g.n_cells if g is not None else None


def read_values(case: Path, tname: str, name: str, pipe: Pipeline | None = None,
                n_cells: int | None = None) -> np.ndarray:
    """Scalar values (expanded, magnitude for vectors) of a written or derived field."""
    n = n_cells_of(case, n_cells)
    return read_field_any(case / tname / name, pipe=pipe, n_cells=n).scalar(n)


def times_with(case: Path, name: str, pipe: Pipeline | None = None) -> list[tuple[float, str]]:
    """Written times at which a written or derived field is available."""
    pipe = pipe if pipe is not None else load(case)
    it = pipe.get(name)
    if it is None or not it.is_field:
        return [(t, n) for t, n in time_dirs(case) if field_exists(case / n / name)]
    src = times_with(case, it.params["source"], pipe)
    if it.kind == "temporal":
        sel = _in_range(src, it.params)
        return [(t, n) for t, n in time_dirs(case)] if sel else []
    if it.params.get("scheme", "backward") == "central":
        return src[1:-1] if len(src) > 2 else []
    return src[1:]


def field_names(case: Path, tname: str, written: list[str], pipe: Pipeline | None = None) -> list[str]:
    """The written scalar fields of a time plus the derived fields available then."""
    pipe = pipe if pipe is not None else load(case)
    out = list(written)
    for it in pipe.fields():
        if it.name in out:
            continue
        if any(n == tname for _, n in times_with(case, it.name, pipe)):
            out.append(it.name)
    return out


def unit(name: str, pipe: Pipeline, base: dict[str, str]) -> str:
    it = pipe.get(name)
    if it is None or not it.is_field:
        return base.get(name, "")
    src_unit = unit(it.params.get("source", ""), pipe, base)
    if it.kind == "ddt":
        return f"{src_unit}/s" if src_unit and src_unit != "-" else "1/s"
    op = it.params.get("op")
    if op in ("time_above", "first_above", "last_above", "time_of_max"):
        return "s"
    if op == "integral":
        return f"{src_unit}·s" if src_unit and src_unit != "-" else "s"
    return src_unit


def derived_values(case: Path, tname: str, it: Item, pipe: Pipeline, n_cells: int | None = None,
                   progress: Callable[[int, int], None] | None = None,
                   cancel: threading.Event | None = None) -> np.ndarray:
    if it.kind == "ddt":
        return _ddt(case, tname, it, pipe, n_cells)
    if it.kind == "temporal":
        return temporal(case, it, pipe, n_cells, progress, cancel)
    raise DerivedError(f"{it.name} is a region, not a field")


def _ddt(case: Path, tname: str, it: Item, pipe: Pipeline, n_cells: int | None) -> np.ndarray:
    src = it.params["source"]
    ts = times_with(case, src, pipe)
    names = [n for _, n in ts]
    if tname not in names:
        raise DerivedError(f"{src} is not written at {tname}")
    k = names.index(tname)
    central = it.params.get("scheme", "backward") == "central"
    if k == 0 or (central and k == len(names) - 1):
        raise DerivedError(f"∂{src}/∂t needs the neighbouring written times of {tname}")
    a, b = (k - 1, k + 1) if central else (k - 1, k)
    fa = read_values(case, names[a], src, pipe, n_cells)
    fb = read_values(case, names[b], src, pipe, n_cells)
    dt = ts[b][0] - ts[a][0]
    if dt <= 0:
        raise DerivedError("zero time difference")
    return (fb - fa) / dt


# -- temporal statistics (one pass, cached, incremental) -------------------------------------

def _in_range(ts: list[tuple[float, str]], p: dict[str, Any]) -> list[tuple[float, str]]:
    t0, t1 = p.get("t_from"), p.get("t_to")
    eps = 1e-12
    return [(t, n) for t, n in ts if (t0 is None or t >= t0 - eps) and (t1 is None or t <= t1 + eps)]


@dataclass
class Accum:
    """Running per-cell statistics over the times seen so far."""
    times: list[str]
    t_first: float
    t_last: float
    f_last: np.ndarray
    mn: np.ndarray
    mx: np.ndarray
    t_max: np.ndarray
    integ: np.ndarray
    integ2: np.ndarray
    above: np.ndarray
    first: np.ndarray
    last: np.ndarray

    @classmethod
    def start(cls, name: str, t: float, f: np.ndarray, thr: float | None) -> "Accum":
        z = np.zeros_like(f)
        nan = np.full_like(f, np.nan)
        first = nan.copy() if thr is None else np.where(f >= thr, t, np.nan)
        last = first.copy()
        return cls([name], t, t, f.copy(), f.copy(), f.copy(), np.full_like(f, t), z, z.copy(), z.copy(), first, last)

    def add(self, name: str, t: float, f: np.ndarray, thr: float | None) -> None:
        f0, t0 = self.f_last, self.t_last
        dt = t - t0
        if dt <= 0:
            return
        self.integ += 0.5 * (f0 + f) * dt
        self.integ2 += 0.5 * (f0 * f0 + f * f) * dt
        new_max = f > self.mx
        self.mx = np.where(new_max, f, self.mx)
        self.t_max = np.where(new_max, t, self.t_max)
        self.mn = np.minimum(self.mn, f)
        if thr is not None:
            a0, a1 = f0 >= thr, f >= thr
            with np.errstate(divide="ignore", invalid="ignore"):
                frac_down = np.where(f0 != f, (f0 - thr) / (f0 - f), 0.0)    # above at the start, then below
                frac_up = np.where(f0 != f, (thr - f0) / (f - f0), 0.0)      # below at the start, then above
            self.above += np.where(a0 & a1, dt, np.where(a0 & ~a1, frac_down * dt,
                                                         np.where(~a0 & a1, (1.0 - frac_up) * dt, 0.0)))
            cross_up = t0 + frac_up * dt
            self.first = np.where(np.isnan(self.first) & ~a0 & a1, cross_up, self.first)
            self.last = np.where(a1, t, np.where(a0 & ~a1, t0 + frac_down * dt, self.last))
        self.f_last, self.t_last = f.copy(), t
        self.times.append(name)

    def result(self, op: str) -> np.ndarray:
        span = self.t_last - self.t_first
        if op == "max":
            return self.mx
        if op == "min":
            return self.mn
        if op == "time_of_max":
            return self.t_max
        if op == "integral":
            return self.integ
        if op in ("mean", "std"):
            if span <= 0:
                return self.f_last if op == "mean" else np.zeros_like(self.f_last)
            mean = self.integ / span
            return mean if op == "mean" else np.sqrt(np.maximum(self.integ2 / span - mean * mean, 0.0))
        if op == "time_above":
            return self.above
        if op == "first_above":
            return self.first
        if op == "last_above":
            return self.last
        raise DerivedError(f"unknown statistic {op}")

    def save(self, p: Path) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + f".{os.getpid()}.tmp.npz")
        np.savez(tmp, times=np.array(self.times), meta=np.array([self.t_first, self.t_last]), f_last=self.f_last,
                 mn=self.mn, mx=self.mx, t_max=self.t_max, integ=self.integ, integ2=self.integ2, above=self.above,
                 first=self.first, last=self.last)
        os.replace(tmp, p)

    @classmethod
    def load(cls, p: Path) -> "Accum | None":
        try:
            with np.load(p, allow_pickle=False) as d:
                return cls([str(x) for x in d["times"]], float(d["meta"][0]), float(d["meta"][1]), d["f_last"].copy(),
                           d["mn"].copy(), d["mx"].copy(), d["t_max"].copy(), d["integ"].copy(), d["integ2"].copy(),
                           d["above"].copy(), d["first"].copy(), d["last"].copy())
        except (OSError, ValueError, KeyError):
            return None


def _source_sig(case: Path, src: str, names: list[str], pipe: Pipeline) -> list[str]:
    """Identity of the source data per time: written file mtime/size, or the derived item's definition."""
    it = pipe.get(src)
    out = []
    for n in names:
        if it is None:
            p = case / n / src
            try:
                st = (p if p.exists() else p.with_name(p.name + ".gz")).stat()
                out.append(f"{n}:{st.st_mtime_ns}:{st.st_size}")
            except OSError:
                out.append(f"{n}:?")
        else:
            out.append(f"{n}:{json.dumps(it.params, sort_keys=True)}")
    return out


def _accum_path(case: Path, it: Item, cache: Path | None) -> Path:
    p = it.params
    key = json.dumps({"case": _key(case), "src": p.get("source"), "thr": p.get("threshold")
                      if p.get("op") in THRESHOLD_OPS else None, "t0": p.get("t_from"), "t1": p.get("t_to")},
                     sort_keys=True)
    return (cache or CACHE_DIR) / f"{_key(case)}-{hashlib.sha1(key.encode()).hexdigest()[:16]}.npz"


_ACC_LOCK = threading.Lock()
_MEM: dict[str, tuple[tuple[str, ...], Accum]] = {}


def temporal_status(case: Path, it: Item, pipe: Pipeline | None = None, cache: Path | None = None) -> tuple[int, int]:
    """(times already in the cache, times in the range now)."""
    pipe = pipe if pipe is not None else load(case)
    names = [n for _, n in _in_range(times_with(case, it.params.get("source", ""), pipe), it.params)]
    acc = Accum.load(_accum_path(case, it, cache))
    if acc is None:
        return 0, len(names)
    k = 0
    while k < len(acc.times) and k < len(names) and acc.times[k] == names[k]:
        k += 1
    return k, len(names)


def temporal(case: Path, it: Item, pipe: Pipeline, n_cells: int | None = None,
             progress: Callable[[int, int], None] | None = None, cancel: threading.Event | None = None,
             cache: Path | None = None) -> np.ndarray:
    """The statistic of a temporal item; reuses and extends the cached pass."""
    p = it.params
    src = p["source"]
    ts = _in_range(times_with(case, src, pipe), p)
    if not ts:
        raise DerivedError(f"{src} is not written in {time_range_text(p.get('t_from'), p.get('t_to'))}")
    names = [n for _, n in ts]
    thr = float(p["threshold"]) if p.get("op") in THRESHOLD_OPS else None
    path = _accum_path(case, it, cache)
    sig = tuple(_source_sig(case, src, names, pipe))
    with _ACC_LOCK:
        hit = _MEM.get(str(path))
    if hit is not None and hit[0] == sig:
        return hit[1].result(p["op"])
    acc = Accum.load(path)
    sig_path = path.with_suffix(".sig.json")
    old_sig: list[str] = []
    try:
        old_sig = json.loads(sig_path.read_text())
    except (OSError, ValueError):
        acc = None
    # the cached pass is reusable while its times are a prefix of the range with unchanged files
    if acc is not None:
        k = len(acc.times)
        if acc.times != names[:k] or list(old_sig[:k]) != list(sig[:k]):
            acc = None
    start = 0 if acc is None else len(acc.times)
    total = len(names)
    for k in range(start, total):
        if cancel is not None and cancel.is_set():
            raise DerivedError("cancelled")
        f = read_values(case, names[k], src, pipe, n_cells).astype(np.float64)
        if acc is None:
            acc = Accum.start(names[k], ts[k][0], f, thr)
        else:
            acc.add(names[k], ts[k][0], f, thr)
        if progress is not None:
            progress(k + 1, total)
    if start < total:
        acc.save(path)
        sig_path.write_text(json.dumps(list(sig)))
    with _ACC_LOCK:
        _MEM[str(path)] = (sig, acc)
        while len(_MEM) > 8:
            _MEM.pop(next(iter(_MEM)))
    return acc.result(p["op"])


# -- regions -------------------------------------------------------------------------------

def region_conditions(name: str, pipe: Pipeline) -> tuple[list[dict[str, Any]], str]:
    if name in BUILTIN_REGIONS:
        return BUILTIN_REGIONS[name], "all"
    it = pipe.get(name)
    if it is None or it.kind != "region":
        raise DerivedError(f"no region {name}")
    return list(it.params.get("conditions") or []), str(it.params.get("combine", "all"))


def is_filter(region: str | None) -> bool:
    """A region filter that removes cells (None, '' and All cells keep everything)."""
    return bool(region) and region != "All cells"


def region_signature(case: Path, region: str | None, pipe: Pipeline | None = None) -> str | None:
    """Cache-key part of a region filter (None: no filter); it changes when the region's definition does."""
    if not is_filter(region):
        return None
    conds, combine = region_conditions(region, pipe if pipe is not None else load(case))
    return json.dumps([region, combine, conds], sort_keys=True)


def outside(case: Path, tname: str, region: str | None, n_cells: int | None = None,
            pipe: Pipeline | None = None) -> np.ndarray | None:
    """True for the cells outside a region filter at a time (its conditions read at that time); None: no filter."""
    if not is_filter(region):
        return None
    return ~region_mask(case, tname, region, pipe, n_cells)


def coordinates_mm(case: Path) -> np.ndarray:
    """(n, 3) cell centres [mm] in blockMesh order (structured single-block meshes)."""
    g = structured_grid(case)
    if g is None:
        raise DerivedError("coordinate conditions need a structured single-block mesh")
    zz, yy, xx = np.meshgrid(g.zc, g.yc, g.xc, indexing="ij")
    return np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1) * 1e3


def apply_condition(values: np.ndarray, c: dict[str, Any]) -> np.ndarray:
    op, v = c.get("op", ">"), float(c.get("value", 0.0))
    with np.errstate(invalid="ignore"):
        if op == ">":
            return values > v
        if op == ">=":
            return values >= v
        if op == "<":
            return values < v
        if op == "<=":
            return values <= v
        if op == "between":
            lo, hi = sorted((v, float(c.get("value2", v))))
            return (values >= lo) & (values <= hi)
    raise DerivedError(f"operator {op}")


def region_mask(case: Path, tname: str, region: str | list[dict[str, Any]], pipe: Pipeline | None = None,
                n_cells: int | None = None, combine: str = "all") -> np.ndarray:
    """True for the cells of the region at a time (a region name, or a list of conditions)."""
    pipe = pipe if pipe is not None else load(case)
    if isinstance(region, str):
        conds, combine = region_conditions(region, pipe)
    else:
        conds = region
    n = n_cells_of(case, n_cells)
    if n is None:
        raise DerivedError("unknown cell count (not a structured mesh)")
    if not conds:
        return np.ones(n, dtype=bool)
    xyz = None
    out = None
    for c in conds:
        f = c.get("field", "")
        if f in COORDS:
            if xyz is None:
                xyz = coordinates_mm(case)
            vals = xyz[:, COORDS[f]]
        else:
            vals = read_values(case, tname, f, pipe, n)
        m = apply_condition(np.asarray(vals, float), c)
        out = m if out is None else ((out & m) if combine == "all" else (out | m))
    return out
