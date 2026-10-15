import shutil
import struct

import pytest

from gpufv_ui.adapter import boundary as bc
from gpufv_ui.adapter.cases import started_reason
from gpufv_ui.adapter.foamdict import DictEditError, FoamDict, has_binary_data
from gpufv_ui.adapter.launcher import Edit, apply_edits

from conftest import make_case


def binary_alpha(n: int = 4) -> bytes:
    """A binary-format field like the one setFields writes (raw doubles)."""
    head = (b"FoamFile\n{\n    format      binary;\n    class       volScalarField;\n    object      alpha.phase1;\n}\n"
            b"dimensions      [];\n\ninternalField   nonuniform List<scalar> \n" + str(n).encode() + b"\n(")
    body = struct.pack(f"<{n}d", *([1.0, 0.0] * (n // 2)))
    # the patch values hold bytes that look like ; } { to a text parser
    tail = (b")\n;\n\nboundaryField\n{\n    atmosphere\n    {\n        type            inletOutlet;\n"
            b"        inletValue      uniform 0;\n        value           nonuniform List<scalar> 2(\x00;}{"
            + b"\x00" * 12 + b");\n    }\n}\n")
    return head + body + tail


@pytest.fixture
def case(tmp_path, fix):
    c = make_case(tmp_path / "runs", "bc")
    shutil.copytree(fix / "initial", c / "initial")
    shutil.rmtree(c / "0")
    shutil.copytree(fix / "initial", c / "0")
    (c / "0" / "alpha.phase1").write_bytes(binary_alpha())
    return c


def test_binary_detection(fix):
    assert has_binary_data(binary_alpha())
    # a binary header with uniform values only is plain text (initial/Temperature)
    t = (fix / "initial" / "Temperature").read_bytes()
    assert b"format      binary" in t and not has_binary_data(t)
    assert not has_binary_data(b"FoamFile{format binary;}\nvalue nonuniform List<scalar> 0();")


def test_bc_types_from_config(cfg):
    types = bc.bc_types(cfg)
    assert set(types) == {"zeroGradient", "fixedValue", "fixedGradient", "calculated", "mixed", "inletOutlet", "slip",
                          "noSlip", "pressureInletOutletVelocity", "fixedFluxPressure", "totalPressure",
                          "prghTotalPressure", "empty", "symmetryPlane", "symmetry"}
    scalar = bc.allowed_types(types, "scalar", "patch")
    assert "fixedFluxPressure" in scalar and "noSlip" not in scalar and "empty" not in scalar
    vector = bc.allowed_types(types, "vector", "wall")
    assert "pressureInletOutletVelocity" in vector and "totalPressure" not in vector
    assert bc.allowed_types(types, "scalar", "empty") == ["empty"]


def test_scan_fields_and_targets(case, cfg):
    fields = {f.name: f for f in bc.scan_fields(case, cfg)}
    assert list(fields)[:5] == ["Temperature", "alpha.phase1", "p_rgh", "U", "gradTSol"]
    t = fields["Temperature"]
    assert [f.rel for f in t.targets] == ["initial/Temperature", "0/Temperature"] and t.kind == "scalar"
    assert t.entries("lowerWall") == {"type": "fixedGradient", "gradient": "uniform -1.0e2"}
    a = fields["alpha.phase1"]
    assert [f.rel for f in a.targets] == ["initial/alpha.phase1"]
    zero = [f for f in a.files if f.rel == "0/alpha.phase1"][0]
    assert not zero.editable and "binary" in zero.reason
    assert zero.patches["atmosphere"]["type"] == "inletOutlet"     # read through the binary summary
    assert fields["U"].kind == "vector"
    assert bc.mesh_patches(case)["lowerWall"] == "wall"           # from blockMeshDict (no polyMesh)


def test_switch_type_and_plan(case, cfg, fix):
    types = bc.bc_types(cfg)
    fields = {f.name: f for f in bc.scan_fields(case, cfg)}
    t = fields["Temperature"]
    desired = bc.switch_type(t.entries("lowerWall"), "fixedValue", types["fixedValue"], "scalar")
    assert desired == {"type": "fixedValue", "value": "uniform 0"}
    desired["value"] = "uniform 301.3"
    edits = bc.plan_edits(t, "lowerWall", desired)
    assert Edit("initial/Temperature", "boundaryField/lowerWall/type", "fixedValue") in edits
    assert Edit("0/Temperature", "boundaryField/lowerWall/gradient", None) in edits
    apply_edits(case, edits)
    for rel in ("initial/Temperature", "0/Temperature"):
        new = (case / rel).read_text()
        old = (fix / "initial" / "Temperature").read_text()
        assert new == old.replace("type fixedGradient;\ngradient uniform -1.0e2;\n    }\n    atmosphere",
                                  "type fixedValue;\nvalue           uniform 301.3;\n    }\n    atmosphere")
    # keeping the type keeps unknown entries; switching drops what the new type does not know
    u = fields["U"]
    keep = bc.switch_type(u.entries("atmosphere"), "pressureInletOutletVelocity",
                          types["pressureInletOutletVelocity"], "vector")
    assert "rho" not in keep and keep["tangentialVelocity"] == "uniform (0 0 0)"
    p = fields["p_rgh"]
    tp = bc.switch_type(p.entries("leftWall"), "totalPressure", types["totalPressure"], "scalar")
    assert tp == {"type": "totalPressure", "value": "uniform 0", "p0": "uniform 0"}


def test_binary_files_are_never_edited(case):
    with pytest.raises(DictEditError):
        apply_edits(case, [Edit("0/alpha.phase1", "boundaryField/atmosphere/inletValue", "uniform 1")])
    assert (case / "0" / "alpha.phase1").read_bytes() == binary_alpha()


def test_validate_param():
    assert bc.validate_param("field", "scalar", "uniform 300") == ""
    assert bc.validate_param("field", "scalar", "uniform -1.0e2") == ""
    assert bc.validate_param("field", "vector", "uniform (0 0 1e-3)") == ""
    assert bc.validate_param("field", "vector", "uniform 300")
    assert bc.validate_param("field", "scalar", "nonuniform List<scalar> 0()")
    assert bc.validate_param("word", "scalar", "phi") == ""
    assert bc.validate_param("word", "scalar", "two words")
    assert bc.validate_param("field", "scalar", "uniform 1; type x")


def test_remove_and_field_diff_line_numbers(fix, tmp_path):
    p = tmp_path / "U"
    p.write_bytes((fix / "initial" / "U").read_bytes())
    d = FoamDict.for_field(p)
    assert d.start > 0 and d.find("boundaryField/atmosphere/rho") is not None
    assert d.remove("boundaryField/atmosphere/rho") and not d.remove("boundaryField/atmosphere/nothing")
    assert "rho rho;" not in d.text and d.text.replace("rho rho;\n", "") == d.text
    whole = p.read_text()
    assert d.text == whole.replace("rho rho;\n", "")
    line = whole.splitlines().index("rho rho;") + 1
    hunk = [ln for ln in d.diff("U").splitlines() if ln.startswith("@@")][0]
    first = int(hunk.split()[1].split(",")[0].lstrip("-"))
    assert first <= line <= first + 4


def test_sync_pending_round_trip_and_back_to_original(case, cfg):
    types = bc.bc_types(cfg)
    fields = {f.name: f for f in bc.scan_fields(case, cfg)}
    t = fields["Temperature"]
    other = {("system/controlDict", "endTime"): "0.2",
             ("initial/Temperature", "boundaryField/atmosphere/gradient"): "uniform -5"}
    pending = dict(other)
    # a type change: both start-time files get the same edits, other keys stay
    desired = bc.switch_type(t.entries("lowerWall"), "fixedValue", types["fixedValue"], "scalar")
    desired["value"] = "uniform 301.3"
    new = bc.sync_pending(pending, t, "lowerWall", desired)
    assert pending == other                       # pure: the input is not changed
    for rel in ("initial/Temperature", "0/Temperature"):
        assert new[(rel, "boundaryField/lowerWall/type")] == "fixedValue"
        assert new[(rel, "boundaryField/lowerWall/value")] == "uniform 301.3"
        assert new[(rel, "boundaryField/lowerWall/gradient")] is None
    assert {k: v for k, v in new.items() if k in other} == other
    # the editor state is rebuilt from the pending edits alone
    assert bc.desired_entries(t, "lowerWall", new) == desired
    assert list(bc.desired_entries(t, "lowerWall", new))[0] == "type"
    assert bc.desired_entries(t, "atmosphere", new)["gradient"] == "uniform -5"
    assert bc.pending_by_patch(new) == {"lowerWall": {"Temperature"}, "atmosphere": {"Temperature"}}
    # a second change replaces the first plan, it does not add to it
    desired2 = {"type": "fixedGradient", "gradient": "uniform -50"}
    new2 = bc.sync_pending(new, t, "lowerWall", desired2)
    assert {k: v for k, v in new2.items() if "lowerWall" in k[1]} == {
        ("initial/Temperature", "boundaryField/lowerWall/gradient"): "uniform -50",
        ("0/Temperature", "boundaryField/lowerWall/gradient"): "uniform -50"}
    # back to the file's state: no pending edit left for the patch
    for p in (new, new2):
        back = bc.sync_pending(p, t, "lowerWall", t.entries("lowerWall"))
        assert back == other
    assert bc.sync_pending({}, t, "lowerWall", dict(t.entries("lowerWall"))) == {}
    # applying the plan gives files whose entries are the desired ones
    apply_edits(case, [Edit(f, p, v) for (f, p), v in new.items() if f.endswith("Temperature")])
    t2 = {f.name: f for f in bc.scan_fields(case, cfg)}["Temperature"]
    assert t2.entries("lowerWall") == desired
    assert [f.patches["lowerWall"] for f in t2.files] == [desired, desired]


def test_sync_pending_binary_and_out_of_sync(case, cfg):
    fields = {f.name: f for f in bc.scan_fields(case, cfg)}
    a = fields["alpha.phase1"]
    want = dict(a.entries("atmosphere"), inletValue="uniform 1")
    new = bc.sync_pending({}, a, "atmosphere", want)
    # 0/alpha.phase1 is binary (setFields): only initial/ is planned
    assert new == {("initial/alpha.phase1", "boundaryField/atmosphere/inletValue"): "uniform 1"}
    # a start-time file out of sync with initial/: untouched until something is changed
    p = case / "0" / "Temperature"
    p.write_text(p.read_text().replace("gradient uniform -1.0e2;\n    }\n    atmosphere",
                                       "gradient uniform -7;\n    }\n    atmosphere"))
    t = {f.name: f for f in bc.scan_fields(case, cfg)}["Temperature"]
    assert t.out_of_sync("lowerWall") == ["0/Temperature"] and t.out_of_sync("atmosphere") == []
    assert bc.sync_pending({}, t, "lowerWall", t.entries("lowerWall")) == {}
    changed = bc.sync_pending({}, t, "lowerWall", {"type": "fixedGradient", "gradient": "uniform -1.0e2", "value":
                                                   "uniform 300"})
    assert changed == {("initial/Temperature", "boundaryField/lowerWall/value"): "uniform 300",
                       ("0/Temperature", "boundaryField/lowerWall/gradient"): "uniform -1.0e2",
                       ("0/Temperature", "boundaryField/lowerWall/value"): "uniform 300"}


def test_sync_pending_keeps_nonuniform_and_refuses_patterns():
    big = "nonuniform List<scalar> 2(1 2)"
    f1 = bc.FieldFile("initial/X", True, field_class="volScalarField",
                      patches={"w": {"type": "fixedValue", "value": big}}, exact={"w"})
    f2 = bc.FieldFile("0/X", True, field_class="volScalarField",
                      patches={"w": {"type": "fixedValue", "value": "nonuniform List<scalar> 2(3 4)"}}, exact={"w"})
    fld = bc.BcField("X", [f1, f2])
    new = bc.sync_pending({}, fld, "w", {"type": "calculated", "value": big})
    # the type changes in both files; each file keeps its own per-face values
    assert new == {("initial/X", "boundaryField/w/type"): "calculated", ("0/X", "boundaryField/w/type"): "calculated"}
    assert bc.summarize(big) == "nonuniform List<scalar> (2 values)"
    assert bc.summarize("uniform   (0 0  0)") == "uniform (0 0 0)"
    # a patch set through a regex key cannot be edited
    f3 = bc.FieldFile("initial/Y", True, field_class="volScalarField",
                      patches={"w": {"type": "zeroGradient"}}, exact=set())
    fy = bc.BcField("Y", [f3])
    assert bc.pattern_files(fy, "w") == ["initial/Y"]
    with pytest.raises(DictEditError):
        bc.sync_pending({}, fy, "w", {"type": "fixedValue", "value": "uniform 1"})


def test_pending_text_shows_removals():
    from gpufv_ui.web.actions import pending_text
    assert pending_text("0/U", "boundaryField/atmosphere/rho", None) == "0/U: boundaryField/atmosphere/rho (removed)"
    assert pending_text("0/U", "boundaryField/atmosphere/rho", None, short=True) == "U atmosphere/rho (removed)"
    assert pending_text("system/controlDict", "endTime", "0.1", short=True) == "endTime = 0.1"
    assert pending_text("constant/physicalProperties.phase2", "cp", "600", short=True) == "phase2 cp = 600"
    assert pending_text("constant/phaseProperties", "sigma", "1.6", short=True) == "sigma = 1.6"


def test_started_reason(case, cfg):
    assert started_reason(case, cfg) == ""
    (case / "0.001").mkdir()
    assert "already run" in started_reason(case, cfg)
    (case / "0.001").rmdir()
    (case / "log.gpuFVRun").write_text("x")
    assert "log.gpuFVRun" in started_reason(case, cfg)
