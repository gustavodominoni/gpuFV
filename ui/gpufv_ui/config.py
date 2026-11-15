"""Configuration: ui/config.toml merged over built-in defaults.

Every gpuFV-specific constant (paths, command templates, file names, log
patterns, editable settings) comes from here, so a change in gpuFV means
editing config.toml (or one adapter module), not the UI.
"""

from __future__ import annotations

import copy
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

UI_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = UI_DIR / "config.toml"
RUNTIME_DIR = UI_DIR / ".runtime"

# Fallbacks for a missing or partial config.toml. Lists of settings/presets
# are not duplicated here: without them the editor only shows raw files.
DEFAULTS: dict[str, Any] = {
    "server": {"host": "127.0.0.1", "port": 8765, "refresh_seconds": 3.0, "gpu_poll_seconds": 15.0},
    "gpufv": {
        "root": "~/gpuFV",
        "env_script": "~/gpuFV/etc/env.sh",
        "solver": "beamWeldFoam",
        "executable": "gpuFVRun",
        "appbin_var": "GPUFV_APPBIN",
        "libbin_var": "GPUFV_LIBBIN",
        "snapshot_dir": "gpufv-binaries",
        "run_args": "-case . -solver {solver}",
        "git_commit_command": "git -C {root} log -1 --format=%h",
    },
    "files": {
        "log": "log.gpuFVRun",
        "launcher_log": "log.run",
        "run_script": "run.sh",
        "session_dir": "gpuFV/runs",
        "events": "events.jsonl",
        "manifest": "run.json",
        "command_file": "gpuFV/commands.jsonl",
        "status": "gpuFV/status.json",
        "foam_file_suffix": ".foam",
    },
    "launch": {"dry_run": True, "mode": "windows_hidden", "stop_method": "signal", "queue_poll_seconds": 15.0},
    "roots": {"scan_depth": 2, "new_runs_dir": "~/gpuFV/runs", "cases": [{"path": "~/gpuFV/runs", "label": "runs"}]},
    "protection": {"readonly_paths": ["~/OpenFOAM", "/opt"]},
    "reference": {"case": "", "label": "reference"},
    "windows": {"distro": "", "paraview": ""},
    "experiment": {"exportmeltg_runs": ""},
    "monitor": {
        "initial_tail_bytes": 6_000_000,
        "recent_steps": 4000,
        "overview_points": 600,
        "rate_window_steps": 500,
        "console_lines": 400,
    },
    "meltpool": {
        "metal_field": "alpha.phase1",
        "metal_threshold": 0.5,
        "molten_field": "epsilon1",
        "molten_threshold": 0.5,
        "temperature_field": "Temperature",
        "solidus_K": 1878.0,
        "fusion_zone_field": "fusionZone",
        "tmax_field": "Tmax",
        "metal_b_field": "alpha.metalB",
    },
    "preview": {
        "fields": ["Temperature", "alpha.phase1", "epsilon1", "alpha.metalB", "metalBFraction"],
        "depth_axis": "y",
        "beam_velocity_key": "MELTING/HS_velocity",
        "beam_offset_key": "MELTING/HS_lg",
        "beam_x_key": "MELTING/HS_bg",
    },
    "log": {
        "patterns": {
            "courant": r"^Courant Number mean: (?P<mean>\S+) max: (?P<max>\S+)",
            "interface_courant": r"^Interface Courant Number mean: (?P<mean>\S+) max: (?P<max>\S+)",
            "delta_t": r"^deltaT = (?P<value>\S+)",
            "time": r"^Time = (?P<value>[-+0-9.eE]+)s?\s*$",
            "solve": (
                r"^(?P<solver>\w+):\s+Solving for (?P<field>[^,\s]+), Initial residual = (?P<initial>[^,\s]+),"
                r" Final residual = (?P<final>[^,\s]+), No Iterations (?P<iterations>\d+)"
            ),
            "epsilon": (
                r"^Correcting epsilon1: (?P<iterations>\d+) iterations, mean residual = (?P<mean>[^,\s]+),"
                r" max residual = (?P<max>\S+)"
            ),
            "volume_fraction": (
                r"^Phase-1 volume fraction = (?P<fraction>\S+)\s+Min\(alpha\.phase1\) = (?P<min>\S+)"
                r"\s+Max\(alpha\.phase1\) = (?P<max>\S+)"
            ),
            "continuity": (
                r"^time step continuity errors : sum local = (?P<local>[^,\s]+), global = (?P<global>[^,\s]+)"
                r"(?:, cumulative = (?P<cumulative>\S+))?"
            ),
            "execution": r"^ExecutionTime = (?P<exec>\S+) s\s+ClockTime = (?P<clock>\S+) s",
            "loop_start": r"^Starting time loop",
            "finished": r"^(End\s*$|gpuFV: \d+ steps)",
            "interrupted": r"^Interrupted: stopping",
            "error": r"(FOAM FATAL|^gpuFV error|^gpuFVRun: .*failed|Segmentation fault|CUDA error|terminate called)",
            "warning": r"(FOAM Warning|^gpuFV warning|^warning:|^Warning:)",
        },
        "header": {
            "pid": r"^PID\s*:\s*(?P<value>\d+)",
            "date": r"^Date\s*:\s*(?P<value>.+?)\s*$",
            "start_clock": r"^Time\s*:\s*(?P<value>\d\d:\d\d:\d\d)",
            "run_id": r"^gpuFV run (?P<value>\S+)",
        },
        "markers": {"step": "\nTime = ", "loop_start": "\nStarting time loop"},
    },
    "mesh": {
        "env_script": "/opt/openfoam13/etc/bashrc",
        "block_mesh": "blockMesh -case {case}",
        "set_fields": "setFields -case {case}",
        "check_mesh": "checkMesh -case {case}",
        "timeout_seconds": 900,
        "nice": 10,
        "max_cells": 20_000_000,
        "estimate": {"gpu_bytes_per_cell": 5760.0, "gpu_memory_mib": 8192, "warn_cells": 3_000_000,
                     "ref_courant_dt": 2.16e-7, "ref_min_cell_m": 3.3333e-5, "ref_s_per_step": 0.085,
                     "ref_cells": 364_500},
    },
    "boundary": {"fields": [], "types": []},
    "materials": {"phase_files": ["constant/physicalProperties.phase1", "constant/physicalProperties.phase2"],
                  "phase_labels": ["Phase 1", "Phase 2"], "interface_file": "constant/phaseProperties",
                  "metal_b_file": "constant/physicalProperties.metalB", "metal_b_label": "Metal B",
                  "phase_labels_two_metals": ["Phase 1 (metal A)", "Phase 2 (gas)"],
                  "phase": [], "interface": []},
    "unsupported_files": [],
    "settings": [],
    "presets": [],
    "env_options": [],
}


def expand(p: str | os.PathLike[str]) -> Path:
    """~ and $VAR expansion, no resolution (paths may not exist)."""
    return Path(os.path.expandvars(os.path.expanduser(str(p))))


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass(frozen=True)
class Root:
    path: Path
    label: str
    readonly: bool = False


@dataclass(frozen=True)
class SettingSpec:
    id: str
    file: str
    path: str
    label: str
    group: str = ""
    unit: str = ""
    help: str = ""
    kind: str = "number"


@dataclass(frozen=True)
class Preset:
    name: str
    description: str
    values: dict[str, str]


@dataclass(frozen=True)
class EnvOption:
    name: str
    default: str
    help: str = ""


@dataclass(frozen=True)
class MaterialSpec:
    key: str
    label: str
    unit: str = ""
    help: str = ""
    default_from: str = ""      # optional entry: the solver uses this key's value when it is absent
    metal_b: bool = False       # interface entry metal B can override (physicalProperties.metalB)


@dataclass
class Config:
    data: dict[str, Any]
    path: Path | None = None
    warnings: list[str] = field(default_factory=list)

    # -- generic access -------------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path_of(self, dotted: str) -> Path:
        return expand(self.get(dotted, ""))

    # -- typed views ----------------------------------------------------------
    @property
    def gpufv_root(self) -> Path:
        return self.path_of("gpufv.root")

    @property
    def roots(self) -> list[Root]:
        out = []
        for r in self.get("roots.cases", []) or []:
            if isinstance(r, dict) and r.get("path"):
                out.append(Root(expand(r["path"]), str(r.get("label", r["path"])), bool(r.get("readonly", False))))
        return out

    @property
    def readonly_paths(self) -> list[Path]:
        return [expand(p) for p in self.get("protection.readonly_paths", []) or []]

    @property
    def settings(self) -> list[SettingSpec]:
        out = []
        for s in self.get("settings", []) or []:
            try:
                out.append(SettingSpec(
                    id=str(s["id"]), file=str(s["file"]), path=str(s["path"]), label=str(s.get("label", s["id"])),
                    group=str(s.get("group", "")), unit=str(s.get("unit", "")), help=str(s.get("help", "")),
                    kind=str(s.get("kind", "number")),
                ))
            except (KeyError, TypeError):
                self.warnings.append(f"ignored malformed [[settings]] entry: {s!r}")
        return out

    def setting(self, sid: str) -> SettingSpec | None:
        return next((s for s in self.settings if s.id == sid), None)

    @property
    def presets(self) -> list[Preset]:
        out = []
        for p in self.get("presets", []) or []:
            if isinstance(p, dict) and "name" in p:
                out.append(Preset(str(p["name"]), str(p.get("description", "")),
                                  {str(k): str(v) for k, v in (p.get("values") or {}).items()}))
        return out

    @property
    def env_options(self) -> list[EnvOption]:
        return [EnvOption(str(e["name"]), str(e.get("default", "")), str(e.get("help", "")))
                for e in self.get("env_options", []) or [] if isinstance(e, dict) and "name" in e]

    def materials(self, section: str) -> list[MaterialSpec]:
        """[[materials.phase]] or [[materials.interface]] entries."""
        out = []
        for m in self.get(f"materials.{section}", []) or []:
            if isinstance(m, dict) and m.get("key"):
                out.append(MaterialSpec(str(m["key"]), str(m.get("label", m["key"])), str(m.get("unit", "")),
                                        str(m.get("help", "")), str(m.get("default_from", "")),
                                        bool(m.get("metal_b", False))))
        return out

    @property
    def distro(self) -> str:
        return str(self.get("windows.distro") or os.environ.get("WSL_DISTRO_NAME", "") or "Ubuntu")

    @property
    def dry_run(self) -> bool:
        return bool(self.get("launch.dry_run", True))

    @dry_run.setter
    def dry_run(self, value: bool) -> None:
        self.data.setdefault("launch", {})["dry_run"] = bool(value)


def load_config(path: Path | None = None) -> Config:
    """Loads config.toml; a missing or broken file falls back to defaults."""
    path = path or Path(os.environ.get("GPUFV_UI_CONFIG", DEFAULT_CONFIG_PATH))
    warnings: list[str] = []
    user: dict[str, Any] = {}
    try:
        with open(path, "rb") as f:
            user = tomllib.load(f)
    except FileNotFoundError:
        warnings.append(f"{path} not found: using built-in defaults")
    except (tomllib.TOMLDecodeError, OSError) as e:
        warnings.append(f"{path} unreadable ({e}): using built-in defaults")
    return Config(_merge(DEFAULTS, user), path, warnings)


_CONFIG: Config | None = None


def get_config() -> Config:
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = load_config()
    return _CONFIG


def set_config(cfg: Config) -> None:
    global _CONFIG
    _CONFIG = cfg
