"""Case generation with a new mesh. The integration tests run OpenFOAM's
blockMesh, setFields and checkMesh (CPU, a 6x6x12 mesh, well under a
second) and are skipped when OpenFOAM is not installed."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from gpufv_ui.adapter import geometry as geo
from gpufv_ui.adapter import meshgen
from gpufv_ui.adapter.launcher import Edit, LaunchError


def openfoam_available(cfg) -> bool:
    env = cfg.path_of("mesh.env_script")
    if not env.is_file():
        return False
    r = subprocess.run(["bash", "-c", f"source '{env}' >/dev/null 2>&1; command -v blockMesh && command -v setFields"],
                       capture_output=True)
    return r.returncode == 0


def source_case(root: Path, fix: Path, name: str = "src", initial: bool = True) -> Path:
    c = root / name
    (c / "system").mkdir(parents=True)
    (c / "constant").mkdir()
    for f in ("controlDict", "fvSolution", "fvSchemes", "blockMeshDict", "setFieldsDict"):
        shutil.copy(fix / f, c / "system" / f)
    for f in ("physicalProperties.phase1", "physicalProperties.phase2", "phaseProperties"):
        shutil.copy(fix / f, c / "constant" / f)
    (c / "constant" / "polyMesh").mkdir()
    (c / "constant" / "polyMesh" / "points").write_text("old mesh: must not be copied")
    if initial:
        shutil.copytree(fix / "initial", c / "initial")
    shutil.copytree(fix / "initial", c / "0")
    return c


def tiny(src: Path):
    """The reference geometry with 6 x 6 x 12 cells."""
    bm = geo.read_blockmesh(src)
    sf = geo.read_setfields(src)
    n = [6, 6, 12]
    text = bm.render(bm.lo_mm, bm.hi_mm, n, bm.grades)
    boxes = [(b.lo_m, b.hi_m) for b in sf.boxes]
    return bm, sf, text, n, boxes


def test_check_target(tmp_path, cfg, fix):
    src = source_case(tmp_path / "runs", fix)
    with pytest.raises(LaunchError, match="inside the case"):
        meshgen.check_target(src / "sub", "new", cfg)
    with pytest.raises(LaunchError, match="already exists"):
        meshgen.check_target(tmp_path / "runs", "src", cfg)
    with pytest.raises(LaunchError, match="protected"):
        meshgen.check_target(tmp_path / "protected", "x", cfg)
    assert meshgen.check_target(tmp_path / "runs", "new", cfg) == tmp_path / "runs" / "new"


def test_start_fields_plan(tmp_path, cfg, fix):
    src = source_case(tmp_path, fix, initial=False)
    assert meshgen.start_fields_plan(src) == ("copy0", "")
    (src / "0" / "alpha.phase1").write_text("FoamFile{format ascii;}\ninternalField nonuniform List<scalar> 2(0 1);\n")
    plan, why = meshgen.start_fields_plan(src)
    assert plan == "" and "alpha.phase1" in why
    res = meshgen.generate_case(src, tmp_path / "new", cfg, blockmesh_text="", setfields_text=None,
                                expected=([0, 0, 0], [1, 1, 1], [1, 1, 1], [1, 1, 1]))
    assert not res.ok and "Refused" in res.message and not (tmp_path / "new").exists()


def test_generate_tiny_case(tmp_path, cfg, fix):
    if not openfoam_available(cfg):
        pytest.skip("OpenFOAM (blockMesh/setFields) not available")
    src = source_case(tmp_path / "runs", fix)
    bm, sf, text, n, boxes = tiny(src)
    dest = meshgen.check_target(tmp_path / "runs", "tiny", cfg)
    edits = [Edit("constant/physicalProperties.phase1", "cp", "1200"),
             Edit("initial/Temperature", "boundaryField/lowerWall/gradient", "uniform -50"),
             Edit("0/Temperature", "boundaryField/lowerWall/gradient", "uniform -50")]
    res = meshgen.generate_case(src, dest, cfg, blockmesh_text=text, setfields_text=sf.text,
                                expected=(bm.lo_m, bm.hi_m, n, bm.grades), plate_boxes_m=boxes, edits=edits,
                                note="test")
    assert res.ok, (res.message, res.log, res.tool_logs)
    assert res.cells == 432 and res.check_mesh == "Mesh OK."
    # plate y = 1..3 mm of 0..3 mm with 6 rows of 0.5 mm: 4 rows -> 6 * 4 * 12
    assert res.expected_metal == 288 and res.metal_cells == 288
    for f in ("log.blockMesh", "log.setFields", "log.checkMesh", "run.sh", "tiny.foam", "0/alpha.phase1",
              "constant/polyMesh/owner", ".gpufv-ui/origin.json"):
        assert (dest / f).exists(), f
    # the edited dictionaries: only the cell counts changed; the source is untouched
    assert (dest / "system" / "blockMeshDict").read_text() == text
    assert (src / "system" / "blockMeshDict").read_text() == (fix / "blockMeshDict").read_text()
    assert "(6 6 12)" in text and text.replace("(6 6 12)", "(45 45 180)") == (fix / "blockMeshDict").read_text()
    # pending edits: constant/ and initial/ applied, 0/ rebuilt from the edited initial/
    assert "cp              1200;" in (dest / "constant" / "physicalProperties.phase1").read_text()
    assert "gradient uniform -50;" in (dest / "initial" / "Temperature").read_text()
    assert "gradient uniform -50;" in (dest / "0" / "Temperature").read_text()
    assert [p.name for p in dest.iterdir() if p.name[0].isdigit()] == ["0"]
    meta = json.loads((dest / ".gpufv-ui" / "origin.json").read_text())
    assert meta["generated_mesh"]["cells"] == [6, 6, 12] and meta["start_time"] == "0"
    assert "initial_from" not in meta and not any("initial/ copied from" in line for line in res.log)
    assert "startFrom       latestTime" in (dest / "system" / "controlDict").read_text()


NONUNIFORM = "FoamFile{format ascii;class volScalarField;}\ninternalField nonuniform List<scalar> 2(0 1);\n"


def test_start_fields_plan_initial_from(tmp_path, fix):
    run = source_case(tmp_path, fix, name="run", initial=False)         # a run copy: no initial/
    tut = source_case(tmp_path, fix, name="tut", initial=True)
    assert meshgen.start_fields_plan(run) == ("copy0", "")
    assert meshgen.start_fields_plan(run, tut) == ("initial", "")
    (run / "0" / "alpha.phase1").write_text(NONUNIFORM)                  # per-cell data: 0/ cannot be reused
    assert meshgen.start_fields_plan(run)[0] == ""
    assert meshgen.start_fields_plan(run, tut) == ("initial", "")       # ... but another case's initial/ can
    plan, why = meshgen.start_fields_plan(tut, run)                      # initial_from wins over the own initial/
    assert plan == "" and why == f"{run} has no initial/"
    assert meshgen.start_fields_plan(run, tmp_path / "missing")[0] == ""


def test_generate_with_initial_from(tmp_path, cfg, fix):
    if not openfoam_available(cfg):
        pytest.skip("OpenFOAM (blockMesh/setFields) not available")
    src = source_case(tmp_path / "runs", fix, name="run", initial=False)
    (src / "0" / "alpha.phase1").write_text(NONUNIFORM)
    # the tutorial lives in a read-only root (conftest: tmp/ref); mark its initial/ to trace the copy
    tut = source_case(tmp_path / "ref", fix, name="tut", initial=True)
    t_file = tut / "initial" / "Temperature"
    t_file.write_text(t_file.read_text().replace("gradient uniform -1.0e2;\n    }\n    atmosphere",
                                                 "gradient uniform -42;\n    }\n    atmosphere"))
    tut_before = {p.name: p.read_bytes() for p in (tut / "initial").iterdir()}
    bm, sf, text, n, boxes = tiny(src)
    dest = meshgen.check_target(tmp_path / "runs", "from_tut", cfg)
    res = meshgen.generate_case(src, dest, cfg, blockmesh_text=text, setfields_text=sf.text,
                                expected=(bm.lo_m, bm.hi_m, n, bm.grades), plate_boxes_m=boxes,
                                edits=[Edit("initial/Temperature", "boundaryField/atmosphere/gradient", "uniform -7")],
                                note="test", initial_from=tut)
    assert res.ok, (res.message, res.log, res.tool_logs)
    assert res.cells == 432 and res.metal_cells == res.expected_metal == 288
    assert f"initial/ copied from {tut}" in res.log
    for rel in ("initial/Temperature", "0/Temperature"):
        t = (dest / rel).read_text()
        assert "gradient uniform -42;" in t and "gradient uniform -7;" in t      # tutorial's initial/ + the edit
    meta = json.loads((dest / ".gpufv-ui" / "origin.json").read_text())
    assert meta["initial_from"] == str(tut) and meta["source"] == str(src)
    assert {p.name: p.read_bytes() for p in (tut / "initial").iterdir()} == tut_before     # read only
    assert not list(tut.glob("log.*")) and not (tut / "constant" / "polyMesh" / "owner").exists()


def test_generate_failure_rolls_back(tmp_path, cfg, fix):
    if not openfoam_available(cfg):
        pytest.skip("OpenFOAM (blockMesh/setFields) not available")
    src = source_case(tmp_path / "runs", fix)
    bm, sf, text, n, boxes = tiny(src)
    broken = text.replace("hex (0 1 2 3 4 5 6 7)", "hex (0 1 2 3 4 5 6 9)")
    dest = tmp_path / "runs" / "broken"
    res = meshgen.generate_case(src, dest, cfg, blockmesh_text=broken, setfields_text=sf.text,
                                expected=(bm.lo_m, bm.hi_m, n, bm.grades), plate_boxes_m=boxes)
    assert not res.ok and "blockMesh failed" in res.message
    assert "FOAM FATAL" in res.tool_logs["blockMesh"]
    assert not dest.exists()
