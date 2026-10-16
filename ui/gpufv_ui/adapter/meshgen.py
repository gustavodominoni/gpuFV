"""Generate a new case with a new mesh (Setup > Geometry & Mesh).

Always into a NEW directory, never in place:

  1. copy system/ and constant/ (without constant/polyMesh) of the source;
  2. write the edited blockMeshDict / setFieldsDict (line-level edits made
     by adapter.geometry) and apply the other pending edits line by line;
  3. rebuild 0/ from initial/ (or, without initial/, copy 0/ when all its
     fields are uniform, i.e. mesh-independent; otherwise refuse);
  4. run OpenFOAM's CPU tools blockMesh, setFields and checkMesh (command
     templates in config.toml [mesh]); logs go to log.<tool> in the case;
  5. verify the cell count and the single structured block, count the
     metal cells, and finish the case like every UI-created run (run.sh,
     .foam, .gpufv-ui/origin.json).

On a failure the new directory is removed and the logs are returned. A
changed mesh means a fresh run from t = 0.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import Config
from . import metalb
from .cases import is_case, readonly_reason
from .fields import FieldFormatError, is_time_name, read_field, structured_grid, time_dirs
from .foamdict import has_binary_data
from .geometry import Grading, axis_edges, cells_in_box, grading_text, is_sections
from .launcher import Edit, LaunchError, apply_edits, finish_new_case, validate_new_name

TOOLS = ("blockMesh", "setFields", "checkMesh")


@dataclass
class GenResult:
    ok: bool
    dest: Path
    message: str
    log: list[str] = field(default_factory=list)          # what the UI did
    tool_logs: dict[str, str] = field(default_factory=dict)
    cells: int | None = None
    metal_cells: int | None = None
    expected_metal: int | None = None
    check_mesh: str = ""
    commands: list[str] = field(default_factory=list)
    field_cells: dict[str, tuple[int, int]] = field(default_factory=dict)    # field -> (after setFields, expected)


def tool_commands(dest: Path, cfg: Config, with_setfields: bool = True) -> list[tuple[str, str]]:
    """(tool, bash command) in order, from the config templates."""
    q = shlex.quote(str(dest))
    out = [("blockMesh", str(cfg.get("mesh.block_mesh", "blockMesh -case {case}")).format(case=q))]
    if with_setfields:
        out.append(("setFields", str(cfg.get("mesh.set_fields", "setFields -case {case}")).format(case=q)))
    out.append(("checkMesh", str(cfg.get("mesh.check_mesh", "checkMesh -case {case}")).format(case=q)))
    return out


def human_commands(dest: Path, cfg: Config, with_setfields: bool = True) -> list[str]:
    env = shlex.quote(str(cfg.path_of("mesh.env_script")))
    return [f"source {env}", f"cd {shlex.quote(str(dest))}"] + \
        [f"{cmd} > log.{tool} 2>&1" for tool, cmd in tool_commands(dest, cfg, with_setfields)]


def check_target(root: Path, name: str, cfg: Config) -> Path:
    """The new case directory, or LaunchError: a fresh path, writable, and
    not inside an existing case."""
    nm = validate_new_name(name)
    if not str(root).strip():
        raise LaunchError("choose a target folder")
    root = Path(os.path.expanduser(str(root)))
    if not root.is_absolute():
        raise LaunchError(f"target folder must be an absolute path: {root}")
    dest = root / nm
    for p in [root, *root.parents]:
        if is_case(p):
            raise LaunchError(f"the target folder is inside the case {p}: choose a folder outside any case")
    if dest.exists():
        raise LaunchError(f"{dest} already exists")
    why = readonly_reason(dest, cfg)
    if why:
        raise LaunchError(f"cannot write {dest}: {why}")
    return dest


def start_fields_plan(source: Path, initial_from: Path | None = None) -> tuple[str, str]:
    """How 0/ will be rebuilt: ("initial", "") or ("copy0", "") or ("", reason).
    initial_from: take initial/ from that case instead (e.g. the tutorial a
    run copy came from, when the copy has no initial/)."""
    if initial_from is not None:
        return ("initial", "") if (initial_from / "initial").is_dir() else ("", f"{initial_from} has no initial/")
    if (source / "initial").is_dir():
        return "initial", ""
    zero = source / "0"
    if not zero.is_dir():
        return "", "the source has neither initial/ nor 0/"
    for f in sorted(zero.iterdir()):
        if not f.is_file():
            continue
        data = f.read_bytes()
        if has_binary_data(data) or re.search(rb"\bnonuniform\b", data):
            return "", (f"the source has no initial/ and 0/{f.name} holds per-cell or per-face data "
                        f"(nonuniform): it cannot be reused on a new mesh")
    return "copy0", ""


def _run_tool(dest: Path, cfg: Config, tool: str, cmd: str, timeout: float) -> tuple[int, str]:
    env_script = shlex.quote(str(cfg.path_of("mesh.env_script")))
    nice = int(cfg.get("mesh.nice", 10))
    script = (f"source {env_script} >/dev/null 2>&1 || {{ echo 'cannot source {env_script}'; exit 97; }}\n"
              f"exec nice -n {nice} {cmd}\n")
    log_path = dest / f"log.{tool}"
    with open(log_path, "wb") as out:
        try:
            p = subprocess.run(["bash", "-c", script], cwd=str(dest), stdin=subprocess.DEVNULL, stdout=out,
                               stderr=subprocess.STDOUT, timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = 124
    text = log_path.read_bytes().decode("utf-8", errors="replace")
    if rc == 124:
        text += f"\n[gpuFV UI] {tool} stopped after {timeout:.0f} s (mesh.timeout_seconds)\n"
    return rc, text


def _owner_cells(dest: Path) -> int | None:
    try:
        with open(dest / "constant" / "polyMesh" / "owner", "rb") as f:
            head = f.read(4096)
    except OSError:
        return None
    m = re.search(rb"nCells:\s*(\d+)", head)
    return int(m.group(1)) if m else None


def _check_mesh_summary(text: str) -> str:
    if "Mesh OK." in text:
        return "Mesh OK."
    m = re.search(r"Failed (\d+) mesh checks?", text)
    if m:
        return f"checkMesh: failed {m.group(1)} mesh check(s) (see log.checkMesh)"
    return "checkMesh: no verdict (see log.checkMesh)"


def generate_case(source: Path, dest: Path, cfg: Config, *, blockmesh_text: str, setfields_text: str | None,
                  expected: tuple[list[float], list[float], list[int], list[Grading]],
                  plate_boxes_m: list[tuple[list[float], list[float]]] | None = None,
                  edits: list[Edit] | None = None, env: dict[str, str] | None = None,
                  note: str = "", initial_from: Path | None = None,
                  expected_cells: dict[str, int] | None = None) -> GenResult:
    """See the module docstring. expected = (lo_m, hi_m, cells, grading) of
    the edited block, used to verify the generated mesh. initial_from: the
    case whose initial/ rebuilds 0/ (default: the source's own).
    expected_cells: field -> cells above 0.5 after setFields (the regions in
    order, geometry.setfields_cells), checked and reported; without it the
    metal cells are the sum over plate_boxes_m."""
    lo_m, hi_m, n, grading = expected
    n_expected = int(n[0]) * int(n[1]) * int(n[2])
    res = GenResult(False, dest, "", commands=human_commands(dest, cfg, setfields_text is not None))
    max_cells = int(cfg.get("mesh.max_cells", 20_000_000))
    if n_expected > max_cells:
        res.message = f"{n_expected:,} cells is above mesh.max_cells ({max_cells:,})"
        return res
    if not is_case(source):
        res.message = f"{source} is not a case"
        return res
    plan, why = start_fields_plan(source, initial_from)
    if not plan:
        res.message = f"Refused: {why}"
        return res
    env_script = cfg.path_of("mesh.env_script")
    if not env_script.is_file():
        res.message = f"OpenFOAM environment not found: {env_script} (config mesh.env_script)"
        return res
    if dest.exists():
        res.message = f"{dest} already exists"
        return res
    inside = next((p for p in dest.parents if is_case(p)), None)
    if inside is not None:
        res.message = f"{dest} would be inside the case {inside}"
        return res
    why = readonly_reason(dest, cfg)
    if why:
        res.message = f"cannot write {dest}: {why}"
        return res

    timeout = float(cfg.get("mesh.timeout_seconds", 900))
    dest.mkdir(parents=True)
    try:
        # 1. system and constant (no polyMesh)
        shutil.copytree(source / "system", dest / "system", symlinks=True)
        shutil.copytree(source / "constant", dest / "constant", symlinks=True,
                        ignore=lambda d, names: ["polyMesh"] if Path(d) == source / "constant" else [])
        res.log.append(f"copied system/ and constant/ (without polyMesh) from {source}")
        # 2. edited dictionaries (texts made by line-level edits)
        (dest / "system" / "blockMeshDict").write_bytes(blockmesh_text.encode("latin-1"))
        if setfields_text is not None:
            (dest / "system" / "setFieldsDict").write_bytes(setfields_text.encode("latin-1"))
        res.log.append("wrote the edited system/blockMeshDict" + (" and system/setFieldsDict"
                                                                  if setfields_text is not None else ""))
        # 3. start fields
        own, skipped = [], []
        for e in edits or []:
            first = e.file.split("/", 1)[0]
            if first in ("system", "constant") or (first == "initial" and plan == "initial"):
                own.append(e)
            elif is_time_name(first) and plan == "copy0":
                own.append(Edit("0/" + e.file.split("/", 1)[1], e.path, e.value))
            else:
                skipped.append(e)
        if plan == "initial":
            shutil.copytree((initial_from or source) / "initial", dest / "initial", symlinks=True)
            if initial_from is not None:
                res.log.append(f"initial/ copied from {initial_from}")
        else:
            shutil.copytree(source / "0", dest / "0", symlinks=True)
        if own:
            for f, d in apply_edits(dest, own).items():
                res.log.append(f"edited {f}:\n{d.diff(f)}")
        if skipped:
            res.log.append(f"{len(skipped)} pending edit(s) of start-time files not applied: 0/ is rebuilt from "
                           f"initial/ (their initial/ counterparts are applied)")
        # metal B (beamWeldFoam's second metal): its start field, when the regions or the properties need it
        start_dir = dest / ("initial" if plan == "initial" else "0")
        needs_b = (setfields_text is not None and re.search(r"\balpha\.metalB\b", setfields_text)) \
            or (dest / metalb.PROPS).exists()
        if needs_b and not (start_dir / metalb.ALPHA).exists():
            src_alpha = start_dir / "alpha.phase1"
            try:
                tmpl = metalb.alpha_template(src_alpha.read_bytes().decode("latin-1"))
            except OSError:
                tmpl = None
            if tmpl is None:
                raise LaunchError(f"{start_dir.name}/{metalb.ALPHA} is needed (metal B) but cannot be made: "
                                  f"{start_dir.name}/alpha.phase1 is missing or holds per-cell data")
            (start_dir / metalb.ALPHA).write_text(tmpl, encoding="latin-1")
            res.log.append(f"created {start_dir.name}/{metalb.ALPHA} from alpha.phase1 (same boundary types, all "
                           f"values 0); setFields fills the metal-B regions")
        if plan == "initial":
            shutil.copytree(dest / "initial", dest / "0", symlinks=True)
            res.log.append("0/ rebuilt from initial/")
        else:
            res.log.append("0/ copied from the source (uniform fields only, no initial/)")
        # 4. OpenFOAM tools
        for tool, cmd in tool_commands(dest, cfg, setfields_text is not None):
            t0 = time.monotonic()
            rc, text = _run_tool(dest, cfg, tool, cmd, timeout)
            res.tool_logs[tool] = text
            res.log.append(f"{tool}: exit {rc} in {time.monotonic() - t0:.1f} s")
            fatal = "FOAM FATAL" in text
            if tool == "checkMesh":
                res.check_mesh = _check_mesh_summary(text)
                res.log.append(res.check_mesh)
            elif rc != 0 or fatal:
                raise LaunchError(f"{tool} failed (exit {rc}); see its log")
        # 5. verification
        res.cells = _owner_cells(dest)
        if res.cells != n_expected:
            raise LaunchError(f"blockMesh made {res.cells} cells, expected {n_expected}")
        grid = structured_grid(dest)
        if grid is None or grid.source != "points" or (grid.nx, grid.ny, grid.nz) != tuple(int(v) for v in n):
            raise LaunchError("the mesh is not the expected single structured block")
        for a, cs in enumerate((grid.xc, grid.yc, grid.zc)):
            e = axis_edges(lo_m[a], hi_m[a], int(n[a]), grading[a])
            if not np.allclose(cs, (e[:-1] + e[1:]) / 2, rtol=0, atol=1e-7 * (hi_m[a] - lo_m[a])):
                raise LaunchError(f"the generated cell centres along {'xyz'[a]} differ from the edited geometry")
        res.log.append(f"verified: {res.cells:,} cells, one structured {n[0]}×{n[1]}×{n[2]} block")
        if setfields_text is not None and expected_cells:
            for fname, exp in expected_cells.items():
                try:
                    vals = read_field(dest / "0" / fname).scalar(res.cells)
                    got = int(np.count_nonzero(vals > 0.5))
                except (OSError, FieldFormatError, ValueError) as e:
                    res.log.append(f"could not read 0/{fname}: {e}")
                    continue
                res.field_cells[fname] = (got, exp)
                res.log.append(f"setFields: {got:,} cells with {fname} > 0.5 (expected {exp:,} from the regions)")
            metal = str(cfg.get("meltpool.metal_field", "alpha.phase1"))
            if metal in res.field_cells:
                res.metal_cells, res.expected_metal = res.field_cells[metal]
        elif setfields_text is not None and plate_boxes_m:
            res.expected_metal = 0
            for blo, bhi in plate_boxes_m:
                res.expected_metal += cells_in_box(lo_m, hi_m, list(n), list(grading), blo, bhi)
            try:
                alpha = read_field(dest / "0" / str(cfg.get("meltpool.metal_field", "alpha.phase1")))
                vals = alpha.scalar(res.cells)
                res.metal_cells = int(np.count_nonzero(vals > 0.5))
                res.log.append(f"setFields: {res.metal_cells:,} metal cells (expected {res.expected_metal:,} "
                               f"from the plate box{'es' if len(plate_boxes_m) > 1 else ''})")
            except (OSError, FieldFormatError, ValueError) as e:
                res.log.append(f"could not read the metal field: {e}")
        res.log += finish_new_case(dest, cfg, source=source, start_time="0", edits=edits, env=env, note=note,
                                   extra={"generated_mesh": {"cells": [int(v) for v in n],
                                                             "lo_m": lo_m, "hi_m": hi_m,
                                                             "grading": [grading_text(g) if is_sections(g)
                                                                         else float(g) for g in grading]},
                                          **({"initial_from": str(initial_from)} if initial_from else {})})
        if len(time_dirs(dest)) != 1:
            res.log.append("warning: the new case has more than one time directory")
    except Exception as e:  # roll back: never leave a half-made case
        shutil.rmtree(dest, ignore_errors=True)
        res.ok = False
        res.message = f"{type(e).__name__}: {e}" if not isinstance(e, LaunchError) else str(e)
        res.log.append(f"removed the incomplete {dest}")
        return res
    res.ok = True
    res.message = f"Generated {dest.name}: {res.cells:,} cells. {res.check_mesh}"
    return res
