"""Frames of a 2-D slice over the written times (the data of the Field preview's time playback; pure numpy).

slice_frames reads one field per time (the same reader as selection.time_series: ~13 ms binary, ~280 ms ASCII on
486 k cells) and keeps the slice as float32. Slices are cached per (case, field, plane, index, time, mtimes) in
a byte-capped LRU, so replaying, changing the speed or the range never re-reads a time. A later 3-D view reuses
FrameCache / FrameSet (its frames are volumes instead of slices) and the time helpers."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field as dc_field
from pathlib import Path

import numpy as np

from .derived import is_filter, outside, read_field_any
from .fields import StructuredGrid, read_field, slice_plane

GAS_ALPHA = 1e-6                 # alpha.phase1 below this: gas (same as web.charts.GAS_ALPHA)
MAX_BYTES = 50_000_000           # one frame set (float32) in the browser; above this: a sub-range or every n-th time
CACHE_BYTES = 200_000_000        # the server-side LRU
MASK_FIELD = "alpha.phase1"


def is_ratio_field(name: str) -> bool:
    """Fields that are a share of the metal (empty in the gas): metalBFraction and metalB* (not alpha.metalB)."""
    return name == "metalBFraction" or (name.startswith("metalB") and name != "alpha.metalB")


# -- choosing the times ----------------------------------------------------------------------

def select_times(names: Sequence[str], start: str | None = None, end: str | None = None, every: int = 1) -> list[str]:
    """The time directory names from `start` to `end` (inclusive, by value), every n-th one (the last of the
    range is always kept so a stride never drops the final state)."""
    vals = [float(n) for n in names]
    lo = float(start) if start not in (None, "") else float("-inf")
    hi = float(end) if end not in (None, "") else float("inf")
    if lo > hi:
        lo, hi = hi, lo
    inside = [n for n, v in zip(names, vals) if lo <= v <= hi]
    every = max(1, int(every))
    out = inside[::every]
    if inside and out[-1] != inside[-1]:
        out.append(inside[-1])
    return out


def frame_bytes(n_frames: int, rows: int, cols: int) -> int:
    return int(n_frames) * int(rows) * int(cols) * 4


def plan_stride(n_frames: int, rows: int, cols: int, max_bytes: int = MAX_BYTES) -> int:
    """The smallest 'every n-th' for which the frames fit in max_bytes (1: everything fits)."""
    per = max(1, rows * cols * 4)
    fit = max(1, max_bytes // per)
    return max(1, -(-int(n_frames) // fit))


# -- the cache -------------------------------------------------------------------------------

class FrameCache:
    """LRU of numpy arrays by key, capped in bytes (thread-safe)."""

    def __init__(self, max_bytes: int = CACHE_BYTES) -> None:
        self.max_bytes = max_bytes
        self._d: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key: tuple) -> np.ndarray | None:
        with self._lock:
            a = self._d.get(key)
            if a is not None:
                self._d.move_to_end(key)
            return a

    def put(self, key: tuple, a: np.ndarray) -> None:
        with self._lock:
            old = self._d.pop(key, None)
            if old is not None:
                self._bytes -= old.nbytes
            self._d[key] = a
            self._bytes += a.nbytes
            while self._bytes > self.max_bytes and len(self._d) > 1:
                _, ev = self._d.popitem(last=False)
                self._bytes -= ev.nbytes

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self._bytes = 0

    def __len__(self) -> int:
        return len(self._d)

    @property
    def nbytes(self) -> int:
        return self._bytes


CACHE = FrameCache()


def _mtime(path: Path) -> float | None:
    for p in (path, path.with_name(path.name + ".gz")):
        try:
            return os.stat(p).st_mtime
        except OSError:
            continue
    return None


def frame_key(case: Path, field: str, plane: str, index: int, name: str, masked: bool) -> tuple:
    """Cache key of one frame: the field file's mtime (a rewritten time is read again), and the mask field's."""
    return (str(case), field, plane, int(index), name, _mtime(case / name / field),
            _mtime(case / name / MASK_FIELD) if masked else None)


# -- frames ----------------------------------------------------------------------------------

@dataclass
class FrameSet:
    field: str
    plane: str
    index: int
    names: list[str]                       # time directory names of the frames that were read
    times: list[float]                     # s
    data: np.ndarray                       # (n, rows, cols) float32; NaN: empty (gas of a ratio field, or unreadable)
    errors: dict[str, str] = dc_field(default_factory=dict)      # name -> message (that frame is all NaN)
    cancelled: bool = False
    requested: int = 0                     # times asked for (len(names) < requested when cancelled)

    @property
    def vmin(self) -> float | None:
        return self._finite_range()[0]

    @property
    def vmax(self) -> float | None:
        return self._finite_range()[1]

    def _finite_range(self) -> tuple[float | None, float | None]:
        d = self.data
        if d.size == 0:
            return None, None
        with np.errstate(invalid="ignore"):
            lo, hi = np.nanmin(d), np.nanmax(d)
        return (None, None) if not (np.isfinite(lo) and np.isfinite(hi)) else (float(lo), float(hi))

    @property
    def nbytes(self) -> int:
        return int(self.data.nbytes)

    def to_bytes(self) -> bytes:
        """Little-endian float32, frame after frame (row-major slices): what the browser's Float32Array reads."""
        return np.ascontiguousarray(self.data, dtype="<f4").tobytes()


def one_frame(case: Path, grid: StructuredGrid, field: str, plane: str, index: int, name: str, *,
              mask_gas: bool = False, region: str | None = None) -> np.ndarray:
    """The float32 slice of `field` at time `name`. mask_gas: cells with alpha.phase1 < GAS_ALPHA become NaN
    (ratio fields); region: so do the cells outside that pipeline region at this time. Raises OSError /
    ValueError when a file cannot be read."""
    vals = read_field_any(case / name / field, n_cells=grid.n_cells).scalar(grid.n_cells)     # written or derived
    if vals.size != grid.n_cells:
        raise ValueError(f"{field} has {vals.size} values for {grid.n_cells} cells")
    if mask_gas:
        a = read_field(case / name / MASK_FIELD).scalar(grid.n_cells)
        if a.size != grid.n_cells:
            raise ValueError(f"{MASK_FIELD} has {a.size} values for {grid.n_cells} cells")
        vals = np.where(a < GAS_ALPHA, np.nan, vals)
    out_r = outside(case, name, region, grid.n_cells)
    if out_r is not None:
        vals = np.where(out_r, np.nan, vals)
    return np.ascontiguousarray(slice_plane(grid, vals, plane, index), dtype=np.float32)


def slice_frames(case: Path, grid: StructuredGrid, field: str, plane: str, index: int, names: Sequence[str], *,
                 cancel: threading.Event | None = None, progress: list[int] | None = None,
                 cache: FrameCache | None = None, region: str | None = None) -> FrameSet:
    """The slice at every time in `names` (in that order). An unreadable time gives an all-NaN frame and an entry
    in `errors`; a gas-masked ratio field reads alpha.phase1 as well; region: the cells outside that pipeline
    region at each time are NaN (such frames are not cached: the region's fields may be derived or rewritten).
    Stops at `cancel` (frames so far, cancelled set); progress[0] counts the times done (cached ones too)."""
    cache = CACHE if cache is None else cache
    masked = is_ratio_field(field)
    use_cache = not is_filter(region)
    frames: list[np.ndarray] = []
    done: list[str] = []
    errors: dict[str, str] = {}
    shape: tuple[int, int] | None = None
    cancelled = False
    for name in names:
        if cancel is not None and cancel.is_set():
            cancelled = True
            break
        key = frame_key(case, field, plane, index, name, masked)
        a = cache.get(key) if use_cache else None
        if a is None:
            try:
                a = one_frame(case, grid, field, plane, index, name, mask_gas=masked, region=region)
                if use_cache:
                    cache.put(key, a)
            except (OSError, ValueError) as e:
                errors[name] = f"{type(e).__name__}: {e}"
                a = None
        if a is not None:
            shape = a.shape
        frames.append(a)           # type: ignore[arg-type]
        done.append(name)
        if progress is not None:
            progress[0] += 1
    if shape is None:
        shape = slice_plane(grid, np.zeros(grid.n_cells), plane, index).shape
    full = [f if f is not None else np.full(shape, np.nan, dtype=np.float32) for f in frames]
    data = np.stack(full) if full else np.zeros((0,) + shape, dtype=np.float32)
    return FrameSet(field, plane, int(index), done, [float(n) for n in done], data, errors, cancelled, len(names))
