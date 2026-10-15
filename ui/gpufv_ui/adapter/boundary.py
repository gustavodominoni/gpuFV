"""Boundary conditions of the start-time fields: read, and plan line-level
edits (type and parameters per patch and field).

Edits only go into plain-text field files of the start time (initial/ and
the first time directory) of a case that has not run yet; files holding
binary data are read-only. The offered types are gpuFV's (config.toml
[[boundary.types]], from session/fieldAdapter.C bcTypeFromName), each with
the entries it needs; constraint types (empty, symmetryPlane, symmetry)
must match the mesh patch type, which the UI never changes.

The editor (web/views_boundary.py) keeps the desired entries of each
(field, patch); sync_pending turns them into the pending edits of that
patch (replacing its previous plan; None removes an entry) and
desired_entries rebuilds them from the pending edits. Per-face
(nonuniform) values are never rewritten.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Config
from .fields import read_boundary_types, time_dirs
from .foamdict import DictEditError, FoamDict, has_binary_data
from .geometry import read_blockmesh, strip_comments
from .launcher import Edit

CONSTRAINT_PATCH_TYPES = {"empty", "symmetryPlane", "symmetry", "wedge", "cyclic", "cyclicAMI", "processor"}


@dataclass(frozen=True)
class BcType:
    name: str
    applies: str = "any"                         # any | scalar | vector
    constraint: bool = False
    required: dict[str, str] = field(default_factory=dict)    # entry -> kind
    optional: dict[str, str] = field(default_factory=dict)
    help: str = ""

    def allows(self, key: str) -> bool:
        return key == "type" or key in self.required or key in self.optional

    def kind_of(self, key: str) -> str:
        return self.required.get(key) or self.optional.get(key) or "text"


def bc_types(cfg: Config) -> dict[str, BcType]:
    out: dict[str, BcType] = {}
    for t in cfg.get("boundary.types", []) or []:
        if isinstance(t, dict) and t.get("name"):
            out[str(t["name"])] = BcType(str(t["name"]), str(t.get("applies", "any")), bool(t.get("constraint", False)),
                                         {str(k): str(v) for k, v in (t.get("required") or {}).items()},
                                         {str(k): str(v) for k, v in (t.get("optional") or {}).items()},
                                         str(t.get("help", "")))
    return out


def field_kind(field_class: str) -> str:
    if "Scalar" in field_class:
        return "scalar"
    if "Vector" in field_class:
        return "vector"
    return "other"


_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_PATTERNS = {
    "scalar": re.compile(rf"^uniform\s+{_NUM}$"),
    "vector": re.compile(rf"^uniform\s+\(\s*{_NUM}\s+{_NUM}\s+{_NUM}\s*\)$"),
    "word": re.compile(r"^[A-Za-z_][\w.:]*$"),
    "number": re.compile(rf"^{_NUM}$"),
}


def default_for(kind: str, fkind: str, key: str) -> str:
    if kind == "field":
        return "uniform (0 0 0)" if fkind == "vector" else "uniform 0"
    if kind == "sfield":
        return "uniform 1" if key == "valueFraction" else "uniform 0"
    if kind == "vfield":
        return "uniform (0 0 0)"
    if kind == "word":
        return "none" if key == "psi" else key
    if kind == "number":
        return "1"
    return ""


def validate_param(kind: str, fkind: str, value: str) -> str:
    """'' when acceptable, else a short reason."""
    try:
        v = FoamDict.validate_value(value)
    except DictEditError as e:
        return str(e)
    if kind in ("field", "sfield", "vfield"):
        want = "scalar" if kind == "sfield" else ("vector" if kind == "vfield" else fkind)
        rx = _PATTERNS.get(want)
        if rx and not rx.match(v):
            return "expected 'uniform <number>'" if want == "scalar" else "expected 'uniform (x y z)'"
    elif kind in _PATTERNS and not _PATTERNS[kind].match(v):
        return {"word": "expected a name", "number": "expected a number"}[kind]
    return ""


# -- files -----------------------------------------------------------------------------

@dataclass
class FieldFile:
    rel: str                                 # e.g. initial/U or 0/U
    editable: bool
    reason: str = ""
    field_class: str = ""
    patches: dict[str, dict[str, str]] = field(default_factory=dict)    # full raw values (editable files)
    exact: set[str] = field(default_factory=set)                        # patches with their own block


def _class_of(data: bytes) -> str:
    m = re.search(rb"\bclass\s+(\w+)\s*;", data[:4096])
    return m.group(1).decode("latin-1") if m else ""


def read_field_file(case: Path, rel: str) -> FieldFile:
    p = case / rel
    try:
        data = p.read_bytes()
    except OSError as e:
        return FieldFile(rel, False, f"unreadable: {e}")
    ff = FieldFile(rel, True, field_class=_class_of(data))
    if has_binary_data(data):
        ff.editable = False
        ff.reason = "binary data (written by setFields or the solver)"
        ff.patches = read_boundary_types(p)
        ff.exact = set(ff.patches)
        return ff
    try:
        fd = FoamDict.for_field(p)
    except DictEditError as e:
        ff.editable, ff.reason = False, str(e)
        return ff
    for e in fd.entries:
        if len(e.parent) == 1 and e.parent[0] == "boundaryField" and e.is_block and not e.quoted:
            ff.exact.add(e.keyword)
        if len(e.parent) == 2 and e.parent[0] == "boundaryField" and not e.is_block:
            ff.patches.setdefault(e.parent[1], {})[e.keyword] = fd.raw(e)
    return ff


@dataclass
class BcField:
    name: str
    files: list[FieldFile]

    @property
    def kind(self) -> str:
        return field_kind(next((f.field_class for f in self.files if f.field_class), ""))

    @property
    def targets(self) -> list[FieldFile]:
        return [f for f in self.files if f.editable]

    @property
    def reference(self) -> FieldFile | None:
        """The file whose values are shown/edited: the first editable one
        (initial/ before the start time), else the first readable one."""
        return next(iter(self.targets), None) or next(iter(self.files), None)

    def entries(self, patch: str) -> dict[str, str]:
        ref = self.reference
        return dict(ref.patches.get(patch, {})) if ref else {}

    def out_of_sync(self, patch: str) -> list[str]:
        """Files whose entries for this patch differ from the reference."""
        ref = self.entries(patch)
        out = []
        for f in self.files:
            if f is self.reference:
                continue
            cur = f.patches.get(patch, {})
            a = {k: v for k, v in ref.items() if not v.startswith("nonuniform")}
            b = {k: v for k, v in cur.items() if not v.startswith("nonuniform")}
            if a.get("type") != b.get("type") or {k: v for k, v in a.items() if k != "value"} != \
                    {k: v for k, v in b.items() if k != "value"}:
                out.append(f.rel)
        return out


def start_time_name(case: Path) -> str | None:
    t = time_dirs(case)
    return t[0][1] if t else None


def scan_fields(case: Path, cfg: Config) -> list[BcField]:
    """The start-time fields (initial/ and the first time directory)."""
    t0 = start_time_name(case)
    names: list[str] = []
    for d in ("initial", t0):
        if d and (case / d).is_dir():
            for p in sorted((case / d).iterdir()):
                if p.is_file() and not p.name.startswith(".") and not p.name.endswith((".orig", ".gz", "~")) \
                        and p.name not in names:
                    names.append(p.name)
    order = [f for f in cfg.get("boundary.fields", []) or [] if f in names]
    names = order + [n for n in names if n not in order]
    out = []
    for n in names:
        files = [read_field_file(case, f"{d}/{n}") for d in ("initial", t0) if d and (case / d / n).is_file()]
        files = [f for f in files if f.field_class.startswith("vol") or f.patches]
        if files:
            out.append(BcField(n, files))
    return out


def mesh_patches(case: Path) -> dict[str, str]:
    """name -> patch type: constant/polyMesh/boundary, else blockMeshDict."""
    b = case / "constant" / "polyMesh" / "boundary"
    out: dict[str, str] = {}
    try:
        data = strip_comments(b.read_bytes().decode("latin-1"))
        txt = data[data.find("}") + 1:] if "FoamFile" in data else data
        for m in re.finditer(r"(\w[\w.:-]*)\s*\{([^{}]*)\}", txt):
            t = re.search(r"\btype\s+(\w+)\s*;", m.group(2))
            if t:
                out[m.group(1)] = t.group(1)
        if out:
            return out
    except OSError:
        pass
    bm = read_blockmesh(case)
    if bm is not None:
        for p in bm.patches:
            out[p.name] = p.type
    return out


def allowed_types(types: dict[str, BcType], fkind: str, patch_type: str | None) -> list[str]:
    """Types offered for a field on a patch: a constraint patch (empty,
    symmetryPlane...) only takes its own type; other patches no constraint type."""
    if patch_type in CONSTRAINT_PATCH_TYPES:
        return [patch_type] if patch_type in types else []
    return [n for n, t in types.items() if not t.constraint and (t.applies == "any" or t.applies == fkind)]


def switch_type(entries: dict[str, str], new_type: str, bt: BcType, fkind: str) -> dict[str, str]:
    """Entries after a type change: 'type' first, kept entries the new type
    understands, defaults for its missing required entries."""
    out = {"type": new_type}
    for k, v in entries.items():
        if k != "type" and bt.allows(k):
            out[k] = v
    for k, kind in bt.required.items():
        if k not in out:
            out[k] = default_for(kind, fkind, k)
    return out


def is_nonuniform(value: str) -> bool:
    return value.lstrip().startswith("nonuniform")


def summarize(value: str, limit: int = 60) -> str:
    """A value short enough for a table cell: per-face lists become
    'nonuniform List<scalar> (N values)'."""
    v = " ".join(value.split())
    if is_nonuniform(v):
        m = re.match(r"nonuniform\s+(List<\w+>)\s*(\d+)?", v)
        if m and m.group(2):
            return f"nonuniform {m.group(1)} ({m.group(2)} values)"
        if m and "values)" in v:
            return v[:limit]
        return f"nonuniform {m.group(1)}" if m else "nonuniform"
    return v if len(v) <= limit else v[:limit - 3] + "..."


def pattern_files(fld: BcField, patch: str) -> list[str]:
    """Editable files where `patch` has no block of its own (set through a
    regex key such as ".*Wall"): the patch cannot be edited there."""
    return [f.rel for f in fld.targets if patch not in f.exact]


def plan_edits(fld: BcField, patch: str, desired: dict[str, str]) -> list[Edit]:
    """Line-level edits that turn every editable file's entries for `patch`
    into `desired` (changed values set, new ones added, dropped ones removed).
    Per-face (nonuniform) values are never written: each file keeps its own."""
    edits: list[Edit] = []
    for f in fld.targets:
        if patch not in f.exact:
            raise DictEditError(f"{f.rel}: patch {patch} has no block of its own (set through a pattern)")
        cur = f.patches.get(patch, {})
        base = f"boundaryField/{patch}"
        if desired.get("type") and cur.get("type") != desired["type"]:
            edits.append(Edit(f.rel, f"{base}/type", desired["type"]))
        for k, v in desired.items():
            if k != "type" and cur.get(k) != v and not is_nonuniform(v):
                edits.append(Edit(f.rel, f"{base}/{k}", v))
        for k in cur:
            if k not in desired:
                edits.append(Edit(f.rel, f"{base}/{k}", None))
    return edits


# -- pending edits <-> desired entries (Setup > Boundary conditions) -------------------------

Pending = Mapping[tuple[str, str], str | None]      # (file, dictionary path) -> value text; None removes


def _patch_prefix(patch: str) -> str:
    return f"boundaryField/{patch}/"


def desired_entries(fld: BcField, patch: str, pending: Pending) -> dict[str, str]:
    """The entries the user wants for `patch`: the reference file's entries
    with its pending edits applied (None removes). The inverse of sync_pending,
    so the editor can always be rebuilt from the pending edits alone."""
    out = fld.entries(patch)
    ref = fld.reference
    if ref is None or not ref.editable:
        return out
    prefix = _patch_prefix(patch)
    for (rel, path), v in pending.items():
        if rel != ref.rel or not path.startswith(prefix):
            continue
        k = path[len(prefix):]
        if not k or "/" in k:
            continue
        if v is None:
            out.pop(k, None)
        else:
            out[k] = v
    if "type" in out:
        out = {"type": out["type"], **{k: v for k, v in out.items() if k != "type"}}
    return out


def sync_pending(pending: Pending, fld: BcField, patch: str, desired: dict[str, str]) -> dict[tuple[str, str], str | None]:
    """A new pending map: the pending keys of `patch` in fld's editable files
    (keys (rel, 'boundaryField/<patch>/...')) replaced by the edits that turn
    those files into `desired`. Desired entries equal to the reference file's
    leave no pending edit for the patch (going back to the file's state
    discards the change, also in a start-time file that is out of sync).
    Raises DictEditError when a file sets the patch through a pattern."""
    rels = {f.rel for f in fld.targets}
    prefix = _patch_prefix(patch)
    out = {k: v for k, v in pending.items() if not (k[0] in rels and k[1].startswith(prefix))}
    if desired != fld.entries(patch):
        for e in plan_edits(fld, patch, desired):
            out[(e.file, e.path)] = e.value
    return out


def pending_by_patch(pending: Pending) -> dict[str, set[str]]:
    """patch -> names of the fields with pending boundary edits on it."""
    out: dict[str, set[str]] = {}
    for (rel, path), _ in pending.items():
        if path.startswith("boundaryField/"):
            parts = path.split("/")
            if len(parts) >= 3:
                out.setdefault(parts[1], set()).add(rel.rsplit("/", 1)[-1])
    return out
