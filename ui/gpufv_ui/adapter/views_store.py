"""Saved views of the Results plots: named presets (field, plane, slice, colours, zoom, selection box, playback)
stored per case in <case>/gpuFV/ui_views.json, or in ui/.runtime/views/<case-hash>.json when the case is
read-only or not writable (reference copies, the user's tutorial run). Reading merges both files (the case's own
file wins), so a view saved while the case was writable is still found when it is not, and the other way round.

File: {"version": 1, "views": {"<name>": {...}}}. A view is a plain JSON dict; the keys this UI writes (all
optional on read, unknown keys are kept):
  kind "2d" | "3d", field, plane, index (slice cell), time (directory name), cmap, range [lo, hi] | null, lock,
  zoom {"x": [%, %], "y": [%, %], "plane"} | null, sel {x, y, z: [lo, hi] (m), layer, plane} | null,
  point [i, j, k] | null, play {from, to, every, fps, loop, auto_range} and, for 3-D later, camera {...}."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from ..config import RUNTIME_DIR

VERSION = 1
MAX_NAME = 60


class ViewError(ValueError):
    """A view name or file that cannot be used (the message is shown to the user)."""


def clean_name(name: str) -> str:
    n = " ".join((name or "").split())
    if not n:
        raise ViewError("Give the view a name")
    if len(n) > MAX_NAME:
        raise ViewError(f"The name is longer than {MAX_NAME} characters")
    if any(c in n for c in '\\/&?#"<>%'):
        raise ViewError("The name may not contain \\ / & ? # % \" < >")
    return n


def jsonable(v: Any) -> Any:
    """v with numpy scalars/arrays, tuples and non-finite floats turned into plain JSON types."""
    try:
        import numpy as np
    except ImportError:                                    # pragma: no cover
        np = None
    if np is not None and isinstance(v, np.generic):
        v = v.item()
    if np is not None and isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return str(v)


def _read(path: Path) -> dict[str, dict[str, Any]]:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    views = d.get("views") if isinstance(d, dict) else None
    return {str(k): v for k, v in views.items() if isinstance(v, dict)} if isinstance(views, dict) else {}


def _write(path: Path, views: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".ui_views.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"version": VERSION, "views": views}, f, indent=1, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class ViewStore:
    """The views of one case. readonly: the case must not be written (policy), so views go to the fallback."""

    def __init__(self, case: Path, *, readonly: bool = False, runtime_dir: Path | None = None) -> None:
        self.case = Path(case)
        self.readonly = readonly
        self.runtime_dir = Path(runtime_dir) if runtime_dir is not None else RUNTIME_DIR

    # -- where ---------------------------------------------------------------------------
    @property
    def case_path(self) -> Path:
        return self.case / "gpuFV" / "ui_views.json"

    @property
    def fallback_path(self) -> Path:
        h = hashlib.sha1(str(self.case.resolve() if self.case.exists() else self.case).encode()).hexdigest()[:12]
        return self.runtime_dir / "views" / f"{self.case.name}-{h}.json"

    def _case_writable(self) -> bool:
        if self.readonly:
            return False
        d = self.case / "gpuFV"
        if d.is_dir():
            return os.access(d, os.W_OK)
        return self.case.is_dir() and os.access(self.case, os.W_OK)

    @property
    def path(self) -> Path:
        """The file a save goes to."""
        return self.case_path if self._case_writable() else self.fallback_path

    # -- read ----------------------------------------------------------------------------
    def load(self) -> dict[str, dict[str, Any]]:
        out = _read(self.fallback_path)
        out.update(_read(self.case_path))
        return out

    def names(self) -> list[str]:
        v = self.load()
        return sorted(v, key=lambda n: (str(v[n].get("saved", "")), n))

    def get(self, name: str) -> dict[str, Any] | None:
        return self.load().get(name)

    # -- write ---------------------------------------------------------------------------
    def _target(self, name: str) -> Path:
        """The file that holds `name` for a change (a view stays where it is; new ones go to path)."""
        for p in (self.case_path, self.fallback_path):
            if name in _read(p):
                if p == self.case_path and not self._case_writable():
                    raise ViewError(f"View {name!r} is stored in the case, which cannot be written now")
                return p
        return self.path

    def save(self, name: str, view: dict[str, Any]) -> str:
        """Saves (or replaces) a view; returns the clean name. Raises ViewError / OSError."""
        n = clean_name(name)
        p = self._target(n)
        views = _read(p)
        views[n] = {**jsonable(view), "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
        _write(p, views)
        return n

    def delete(self, name: str) -> bool:
        gone = False
        for p in (self.case_path, self.fallback_path):
            views = _read(p)
            if name in views:
                if p == self.case_path and not self._case_writable():
                    raise ViewError(f"View {name!r} is stored in the case, which cannot be written now")
                del views[name]
                _write(p, views)
                gone = True
        return gone

    def rename(self, old: str, new: str) -> str:
        n = clean_name(new)
        v = self.load()
        if old not in v:
            raise ViewError(f"No view called {old!r}")
        if n != old and n in v:
            raise ViewError(f"A view called {n!r} exists already")
        src = self._target(old)
        views = _read(src)
        views[n] = views.pop(old)
        _write(src, views)
        return n
