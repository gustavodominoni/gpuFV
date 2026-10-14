"""Parameter sweeps: a grid over settings, one case copy per point.

Values are kept exactly as typed (no float round-trip), so 0.04166666 stays
0.04166666 in the dictionaries. Cases are created and optionally queued;
nothing is ever started from here.
"""

from __future__ import annotations

import itertools
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from ..adapter.launcher import Edit, LaunchError, create_run, validate_new_name
from ..config import Config, SettingSpec


@dataclass
class SweepAxis:
    setting: SettingSpec
    values: list[str]


def parse_values(text: str) -> list[str]:
    """'700, 800, 900' or '700 800 900' -> ['700', '800', '900'] (validated as numbers)."""
    vals = [v for v in re.split(r"[,\s;]+", text.strip()) if v]
    for v in vals:
        float(v)   # raises ValueError for a non-number
    return vals


def _tag(v: str) -> str:
    return re.sub(r"[^0-9A-Za-z.+-]", "_", v)


def grid(axes: list[SweepAxis]) -> list[dict[str, str]]:
    if not axes or any(not a.values for a in axes):
        return []
    return [dict(zip([a.setting.id for a in axes], combo)) for combo in itertools.product(*[a.values for a in axes])]


def case_names(base: str, axes: list[SweepAxis], points: list[dict[str, str]]) -> list[str]:
    names = []
    for k, p in enumerate(points):
        parts = [f"{a.setting.id.split('.')[-1]}{_tag(p[a.setting.id])}" for a in axes]
        names.append(validate_new_name(f"{base}_{k + 1:02d}_" + "_".join(parts)))
    return names


def create_sweep(source: Path, start_time: str, base: str, axes: list[SweepAxis], cfg: Config,
                 dest_root: Path, env: dict[str, str] | None = None,
                 extra_edits: list[Edit] | None = None) -> tuple[Path, list[Path]]:
    base = validate_new_name(base)
    points = grid(axes)
    if not points:
        raise LaunchError("the grid is empty")
    if len(points) > 200:
        raise LaunchError(f"{len(points)} points: limit 200 per sweep")
    names = case_names(base, axes, points)
    sweep_dir = dest_root / base
    if sweep_dir.exists():
        raise LaunchError(f"{sweep_dir} already exists")
    sweep_dir.mkdir(parents=True)
    created: list[Path] = []
    for name, p in zip(names, points):
        edits = list(extra_edits or [])
        for a in axes:
            edits.append(Edit(a.setting.file, a.setting.path, p[a.setting.id]))
        dest = sweep_dir / name
        create_run(source, dest, cfg, start_time=start_time, edits=edits, env=env, note=f"sweep {base}: {p}")
        created.append(dest)
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": str(source), "start_time": start_time,
        "axes": [{"id": a.setting.id, "file": a.setting.file, "path": a.setting.path, "values": a.values}
                 for a in axes],
        "cases": [{"name": n, "values": p} for n, p in zip(names, points)],
    }
    (sweep_dir / "sweep.json").write_text(json.dumps(manifest, indent=2))
    return sweep_dir, created
