"""Small tolerant reader of OpenFOAM volume fields and the structured mesh.

Reads `internalField uniform v;` and `internalField nonuniform List<T> N (...)`
in binary (raw little-endian doubles, as gpuFV and beamWeldFoam write) or
ASCII, optionally gzip-compressed. Anything else raises FieldFormatError,
which the UI shows as "not available".

Geometry: a single-block blockMesh (i fastest, then j, then k). Cell
centres come from constant/polyMesh/points when it has the structured
size, else from blockMeshDict's vertices, else cell indices are used.
"""

from __future__ import annotations

import gzip
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .foamdict import FoamDict

_NCOMP = {"scalar": 1, "vector": 3, "symmTensor": 6, "tensor": 9, "sphericalTensor": 1}


class FieldFormatError(ValueError):
    pass


def _read_bytes(path: Path) -> bytes:
    if path.exists():
        return path.read_bytes()
    gz = path.with_name(path.name + ".gz")
    if gz.exists():
        return gzip.decompress(gz.read_bytes())
    raise FileNotFoundError(str(path))


def field_exists(path: Path) -> bool:
    return path.exists() or path.with_name(path.name + ".gz").exists()


def _header_value(head: bytes, key: bytes) -> str | None:
    m = re.search(rb"\b" + key + rb"\s+([^;]+);", head)
    return m.group(1).decode("latin-1").strip().strip('"') if m else None


@dataclass
class FieldData:
    name: str
    values: np.ndarray        # (n,) or (n, ncomp); uniform fields are expanded only on request
    uniform: bool
    fmt: str
    field_class: str

    def scalar(self, n_cells: int | None = None) -> np.ndarray:
        v = self.values
        if v.ndim == 2:
            v = np.linalg.norm(v, axis=1) if v.shape[1] > 1 else v[:, 0]
        if self.uniform and n_cells is not None:
            return np.full(n_cells, float(v.reshape(-1)[0]))
        return v


def _parse_list(buf: bytes, start: int, n: int, ncomp: int, binary: bool, scalar_bytes: int = 8) -> np.ndarray:
    if binary:
        nbytes = n * ncomp * scalar_bytes
        if start + nbytes > len(buf):
            raise FieldFormatError("binary list truncated")
        dtype = "<f8" if scalar_bytes == 8 else "<f4"
        arr = np.frombuffer(buf, dtype=dtype, count=n * ncomp, offset=start).astype(np.float64)
    else:
        # ASCII: find the matching ')' (vectors nest one level)
        depth = 1
        j = start
        end = len(buf)
        while j < end and depth > 0:
            c = buf[j]
            if c == 0x28:
                depth += 1
            elif c == 0x29:
                depth -= 1
            j += 1
        body = buf[start:j - 1].replace(b"(", b" ").replace(b")", b" ")
        arr = np.array(body.split(), dtype=np.float64)
        if arr.size != n * ncomp:
            raise FieldFormatError(f"ASCII list has {arr.size} values, expected {n * ncomp}")
    return arr.reshape(n, ncomp) if ncomp > 1 else arr


def read_field(path: Path) -> FieldData:
    buf = _read_bytes(path)
    head = buf[:4096]
    fmt = (_header_value(head, b"format") or "ascii").lower()
    fclass = _header_value(head, b"class") or ""
    arch = _header_value(head, b"arch") or ""
    scalar_bytes = 4 if "scalar=32" in arch else 8
    k = buf.find(b"internalField")
    if k < 0:
        raise FieldFormatError("no internalField")
    m = re.compile(rb"internalField\s+uniform\s+([^;]+);").match(buf, k)
    if m:
        txt = m.group(1).decode("latin-1").replace("(", " ").replace(")", " ").split()
        vals = np.array([float(x) for x in txt], dtype=np.float64)
        return FieldData(path.name, vals.reshape(1, -1) if vals.size > 1 else vals, True, fmt, fclass)
    m = re.compile(rb"internalField\s+nonuniform\s+List<(\w+)>\s*(\d+)\s*\(").match(buf, k)
    if not m:
        raise FieldFormatError("unsupported internalField syntax")
    ncomp = _NCOMP.get(m.group(1).decode(), 0)
    if ncomp == 0:
        raise FieldFormatError(f"unsupported type List<{m.group(1).decode()}>")
    n = int(m.group(2))
    vals = _parse_list(buf, m.end(), n, ncomp, fmt == "binary", scalar_bytes)
    return FieldData(path.name, vals, False, fmt, fclass)


_LIST_START = re.compile(rb"nonuniform\s+List<(\w+)>\s*(\d+)\s*\(")


def _summarise_lists(buf: bytes, binary: bool, scalar_bytes: int = 8) -> bytes:
    """Replace the body of every `nonuniform List<T> N (...)` by a short
    placeholder, so that binary bytes (which may contain ';', '{' or '}')
    never reach the dictionary parser: `nonuniform List<T> (N values)`."""
    out: list[bytes] = []
    pos = 0
    while True:
        m = _LIST_START.search(buf, pos)
        if not m:
            out.append(buf[pos:])
            return b"".join(out)
        typ, n = m.group(1), int(m.group(2))
        ncomp = _NCOMP.get(typ.decode("latin-1"), 0)
        if binary and ncomp:
            end = m.end() + n*ncomp*scalar_bytes
            if end >= len(buf) or buf[end:end + 1] != b")":
                # Not the layout we expect: drop the rest rather than show bytes
                out.append(buf[pos:m.start()] + b"nonuniform List<" + typ + b"> (unreadable);")
                return b"".join(out)
            end += 1
        else:
            # ASCII (or an unknown type): the matching ')', lists nest one level
            depth = 1
            end = m.end()
            while end < len(buf) and depth > 0:
                c = buf[end]
                if c == 0x28:
                    depth += 1
                elif c == 0x29:
                    depth -= 1
                end += 1
        out.append(buf[pos:m.start()] + b"nonuniform List<" + typ + b"> (" + str(n).encode() + b" values)")
        pos = end


def read_boundary_types(path: Path) -> dict[str, dict[str, str]]:
    """patch -> {type, value/gradient/...} of a field's boundaryField (text part).
    Nonuniform lists are summarised as `nonuniform List<T> (N values)`."""
    try:
        buf = _read_bytes(path)
    except OSError:
        return {}
    head = buf[:4096]
    fmt = (_header_value(head, b"format") or "ascii").lower()
    arch = _header_value(head, b"arch") or ""
    scalar_bytes = 4 if "scalar=32" in arch else 8
    k = buf.find(b"boundaryField")
    if k < 0:
        return {}
    text = _summarise_lists(buf[k:], fmt == "binary", scalar_bytes).decode("latin-1", errors="replace")
    fd = FoamDict(text)
    out: dict[str, dict[str, str]] = {}
    for e in fd.entries:
        if len(e.parent) == 2 and e.parent[0] == "boundaryField" and not e.is_block:
            v = fd.raw(e)
            if len(v) > 80:
                v = v[:77] + "..."
            out.setdefault(e.parent[1], {})[e.keyword] = v
    return out


# -- mesh ---------------------------------------------------------------------

@dataclass
class StructuredGrid:
    nx: int
    ny: int
    nz: int
    xc: np.ndarray            # cell-centre coordinates along each axis [m] (or indices)
    yc: np.ndarray
    zc: np.ndarray
    source: str               # "points", "blockMeshDict" or "indices"
    # cell edges along each axis (n + 1 values) when known (from the points); else derived from the centres
    xe: np.ndarray | None = None
    ye: np.ndarray | None = None
    ze: np.ndarray | None = None

    @property
    def n_cells(self) -> int:
        return self.nx * self.ny * self.nz

    def edges(self, axis: str) -> np.ndarray:
        """Cell edges along 'x', 'y' or 'z': the mesh points, or half-way between
        the centres (the ends half a neighbouring gap out) when they are not known."""
        e = {"x": self.xe, "y": self.ye, "z": self.ze}[axis]
        if e is not None:
            return e
        c = np.asarray({"x": self.xc, "y": self.yc, "z": self.zc}[axis], dtype=float)
        if len(c) == 1:
            return np.array([c[0] - 0.5, c[0] + 0.5])
        mid = (c[:-1] + c[1:]) / 2
        return np.concatenate([[c[0] - (c[1] - c[0]) / 2], mid, [c[-1] + (c[-1] - c[-2]) / 2]])

    @property
    def dx(self) -> float:
        return float(np.mean(np.diff(self.xc))) if self.nx > 1 else 0.0

    @property
    def dy(self) -> float:
        return float(np.mean(np.diff(self.yc))) if self.ny > 1 else 0.0

    @property
    def dz(self) -> float:
        return float(np.mean(np.diff(self.zc))) if self.nz > 1 else 0.0

    @property
    def cell_volume(self) -> float:
        """Mean cell volume (exact only for uniform cells: see cell_volumes)."""
        return abs(self.dx * self.dy * self.dz)

    def cell_volumes(self) -> np.ndarray:
        """(nz, ny, nx) volume of every cell from the cell edges (graded meshes too)."""
        dx, dy, dz = (np.abs(np.diff(self.edges(a))) for a in "xyz")
        return dz[:, None, None] * dy[None, :, None] * dx[None, None, :]

    def as_3d(self, values: np.ndarray) -> np.ndarray:
        """(nz, ny, nx) view of a cell array in blockMesh order."""
        return values.reshape(self.nz, self.ny, self.nx)


_BLOCK_RX = re.compile(r"hex\s*\(([\d\s]+)\)\s*\(\s*(\d+)\s+(\d+)\s+(\d+)\s*\)\s*simpleGrading\s*\(\s*([^)]*)\)")


def _block_dims(case: Path) -> tuple[int, int, int, list[int], bool] | None:
    p = case / "system" / "blockMeshDict"
    try:
        text = p.read_text(encoding="latin-1")
    except OSError:
        return None
    # drop comments before matching
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    blocks = _BLOCK_RX.findall(text)
    if len(blocks) != 1:
        return None
    verts, nx, ny, nz, grading = blocks[0]
    try:          # a multi-section grading ((...) ...) is not uniform (the cell centres come from the points)
        uniform = all(abs(float(g) - 1.0) < 1e-12 for g in grading.split() if g)
    except ValueError:
        uniform = False
    return int(nx), int(ny), int(nz), [int(v) for v in verts.split()], uniform


def _points(case: Path) -> np.ndarray | None:
    p = case / "constant" / "polyMesh" / "points"
    try:
        buf = _read_bytes(p)
    except OSError:
        return None
    head = buf[:4096]
    fmt = (_header_value(head, b"format") or "ascii").lower()
    end_hdr = buf.find(b"}", buf.find(b"FoamFile"))
    m = re.compile(rb"\s(\d+)\s*\(").search(buf, max(end_hdr, 0))
    if not m:
        return None
    try:
        return _parse_list(buf, m.end(), int(m.group(1)), 3, fmt == "binary")
    except (FieldFormatError, ValueError):
        return None


@lru_cache(maxsize=8)
def _grid_cached(case_str: str, mtime_key: float) -> StructuredGrid | None:
    case = Path(case_str)
    dims = _block_dims(case)
    if dims is None:
        return None
    nx, ny, nz, verts, uniform = dims
    pts = _points(case)
    if pts is not None and len(pts) == (nx + 1) * (ny + 1) * (nz + 1):
        P = pts.reshape(nz + 1, ny + 1, nx + 1, 3)
        xs, ys, zs = P[0, 0, :, 0], P[0, :, 0, 1], P[:, 0, 0, 2]
        aligned = (np.allclose(P[..., 0], xs[None, None, :]) and np.allclose(P[..., 1], ys[None, :, None])
                   and np.allclose(P[..., 2], zs[:, None, None]))
        if aligned:
            return StructuredGrid(nx, ny, nz, (xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2,
                                  (zs[:-1] + zs[1:]) / 2, "points", xs.copy(), ys.copy(), zs.copy())
    # blockMeshDict vertices (axis-aligned box, uniform grading)
    try:
        fd = FoamDict.from_file(case / "system" / "blockMeshDict")
        scale = fd.get_float("convertToMeters") or fd.get_float("scale") or 1.0
        raw = fd.get("vertices") or ""
        raw = re.sub(r"//[^\n]*", "", raw)
        vs = [tuple(float(x) for x in t.split()) for t in re.findall(r"\(([^()]*)\)", raw)]
        box = np.array([vs[v] for v in verts]) * scale
        lo, hi = box.min(axis=0), box.max(axis=0)
        if uniform and box.shape == (8, 3):
            def centres(a: float, b: float, n: int) -> np.ndarray:
                e = np.linspace(a, b, n + 1)
                return (e[:-1] + e[1:]) / 2
            return StructuredGrid(nx, ny, nz, centres(lo[0], hi[0], nx), centres(lo[1], hi[1], ny),
                                  centres(lo[2], hi[2], nz), "blockMeshDict")
    except (OSError, ValueError, IndexError):
        pass
    return StructuredGrid(nx, ny, nz, np.arange(nx, dtype=float), np.arange(ny, dtype=float),
                          np.arange(nz, dtype=float), "indices")


def structured_grid(case: Path) -> StructuredGrid | None:
    keys = []
    for p in (case / "system" / "blockMeshDict", case / "constant" / "polyMesh" / "points"):
        try:
            keys.append(p.stat().st_mtime)
        except OSError:
            keys.append(0.0)
    return _grid_cached(str(case), sum(keys))


# -- time directories -------------------------------------------------------------

def is_time_name(name: str) -> bool:
    try:
        float(name)
        return True
    except ValueError:
        return False


def time_dirs(case: Path) -> list[tuple[float, str]]:
    """Written times (value, directory name), ascending; 0 included."""
    out = []
    try:
        for e in os.scandir(case):
            if e.is_dir() and is_time_name(e.name):
                out.append((float(e.name), e.name))
    except OSError:
        return []
    return sorted(out)


def scalar_fields_in(time_dir: Path) -> list[str]:
    """volScalarField files of a time directory (header sniffed)."""
    out = []
    try:
        entries = sorted(os.scandir(time_dir), key=lambda e: e.name)
    except OSError:
        return out
    for e in entries:
        if not e.is_file():
            continue
        try:
            with open(e.path, "rb") as f:
                head = f.read(1024)
        except OSError:
            continue
        if e.name.endswith(".gz"):
            continue
        if b"volScalarField" in head:
            out.append(e.name)
    return out


def slice_plane(grid: StructuredGrid, values: np.ndarray, plane: str, index: int) -> np.ndarray:
    """2-D slice (rows: vertical axis, columns: horizontal axis).
    plane 'xy' at k=index -> (ny, nx); 'zy' at i=index -> (ny, nz); 'zx' at j=index -> (nx, nz)."""
    a = grid.as_3d(values)
    if plane == "xy":
        return a[min(max(index, 0), grid.nz - 1), :, :]
    if plane == "zy":
        return a[:, :, min(max(index, 0), grid.nx - 1)].T
    if plane == "zx":
        return a[:, min(max(index, 0), grid.ny - 1), :].T
    raise ValueError(plane)


def nearest_index(coords: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(coords - value))) if coords.size else 0
