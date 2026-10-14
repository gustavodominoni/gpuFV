import math

import pytest

from gpufv_ui.adapter import geometry as geo

BM_TEMPLATE = """FoamFile {{ format ascii; class dictionary; object blockMeshDict; }}
{scale}
vertices
(
    ({x0} {y0} {z0}) // 0
    ({x1} {y0} {z0})
    ({x1} {y1} {z0})
    ({x0} {y1} {z0})
    ({x0} {y0} {z1})
    ({x1} {y0} {z1})
    ({x1} {y1} {z1})
    ({x0} {y1} {z1})
);
blocks ( {blocks} );
edges ( );
boundary ( top {{ type patch; faces ( (3 7 6 2) ); }} );
"""


def bm_text(scale="convertToMeters 0.001;", x=(-1, 1), y=(0, 2), z=(0, 4),
            blocks="hex (0 1 2 3 4 5 6 7) (4 4 8) simpleGrading (1 1 1)") -> str:
    return BM_TEMPLATE.format(scale=scale, x0=x[0], x1=x[1], y0=y[0], y1=y[1], z0=z[0], z1=z[1], blocks=blocks)


# -- blockMeshDict --------------------------------------------------------------------

def test_reference_blockmesh_model(fix):
    bm = geo.parse_blockmesh((fix / "blockMeshDict").read_text())
    assert bm.editable, bm.reason
    assert bm.scale == 0.001 and bm.scale_key == "convertToMeters"
    assert bm.lo_mm == [-1.5, 0, 0] and bm.hi_mm == [1.5, 3, 6]
    assert bm.n == [45, 45, 180] and bm.n_cells == 364500 and bm.grades == [1, 1, 1]
    sides = {p.name: (p.type, p.sides) for p in bm.patches}
    assert sides["lowerWall"] == ("wall", ["y max"])
    assert sides["atmosphere"] == ("patch", ["y min"])
    assert sides["rightWall"][1] == ["x max"] and sides["leftWall"][1] == ["x min"]
    assert sides["frontAndBack"][1] == ["z min", "z max"]


def test_render_unchanged_is_byte_identical(fix):
    text = (fix / "blockMeshDict").read_text()
    bm = geo.parse_blockmesh(text)
    assert bm.render(bm.lo_mm, bm.hi_mm, bm.n, bm.grades) == text


def test_render_changes_only_the_numbers(fix):
    text = (fix / "blockMeshDict").read_text()
    bm = geo.parse_blockmesh(text)
    new = bm.render([-2, 0, 0], [2, 3, 9], [60, 45, 270], [1, 1, 1])
    a, b = text.splitlines(), new.splitlines()
    assert len(a) == len(b)
    changed = {i for i, (x, y) in enumerate(zip(a, b)) if x != y}
    assert {a[i].strip() for i in changed} == {
        "(-1.5 0 0)//0", "(1.5 0 0)//1", "(1.5 3 0)//2", "(-1.5 3 0)//3", "(-1.5 0 6)//4\t//shoule be 69",
        "(1.5 0 6)//5", "(1.5 3 6)//6", "(-1.5 3 6)//7", "hex (0 1 2 3 4 5 6 7) (45 45 180) simpleGrading (1 1 1)\t\t//REGION 1"}
    assert "    (-2 0 0)//0" in b and "    (2 3 9)//6" in b and "    (-2 0 9)//4\t//shoule be 69" in b
    assert "    hex (0 1 2 3 4 5 6 7) (60 45 270) simpleGrading (1 1 1)\t\t//REGION 1" in b
    # comments (incl. the commented-out vertices) and the boundary section are untouched
    assert text[text.index("boundary"):] == new[new.index("boundary"):]
    assert text[:text.index("    (-1.5 0 0)")] == new[:new.index("    (-2 0 0)")]


def test_mm_to_file_units():
    # metres in the file (no convertToMeters): 2 mm -> 0.002
    bm = geo.parse_blockmesh(bm_text(scale="", x=(-0.001, 0.001), y=(0, 0.002), z=(0, 0.004)))
    assert bm.editable and bm.scale == 1.0
    assert bm.lo_mm == [-1, 0, 0] and bm.hi_mm == [1, 2, 4]
    new = bm.render([-2, 0, 0], [2, 2, 4], [4, 4, 8], [1, 1, 1])
    assert "(-0.002 0 0) // 0" in new and "(0.002 0.002 0.004)" in new
    # 'scale' keyword (OpenFOAM >= 7) in micrometres
    bm = geo.parse_blockmesh(bm_text(scale="scale 1e-6;", x=(-1000, 1000), y=(0, 2000), z=(0, 4000)))
    assert bm.scale_key == "scale" and bm.lo_mm == [-1, 0, 0] and bm.hi_mm == [1, 2, 4]
    assert "(-1500 0 0) // 0" in bm.render([-1.5, 0, 0], [1, 2, 4], [4, 4, 8], [1, 1, 1])
    assert geo.fmt_num(0.0015) == "0.0015" and geo.fmt_num(3.0) == "3" and geo.fmt_num(1e-5) == "1e-5"
    assert geo.fmt_num(-85) == "-85" and geo.fmt_num(0.1 + 0.2) == "0.3"


@pytest.mark.parametrize("kw, why", [
    ({"blocks": "hex (0 1 2 3 4 5 6 7) (4 4 8) simpleGrading (1 1 1) hex (0 1 2 3 4 5 6 7) (4 4 8) "
               "simpleGrading (1 1 1)"}, "2 blocks"),
    ({"blocks": "hex (1 2 3 0 5 6 7 4) (4 4 8) simpleGrading (1 1 1)"}, "axis-aligned"),
    ({"blocks": "hex (0 1 2 3 4 5 6 7) (4 4 8) edgeGrading (1 1 1 1 1 1 1 1 1 1 1 1)"}, "grading"),
    ({"blocks": "hex (0 1 2 3 4 5 6 7) (4 4 8) simpleGrading (1 ((0.5 0.5 2) (0.5 0.5 0.5)) 1)"}, "grading"),
    ({"x": ("$xmin", 1)}, "variables"),
])
def test_readonly_reasons(kw, why):
    bm = geo.parse_blockmesh(bm_text(**kw))
    assert not bm.editable and why in bm.reason
    if bm.valid:
        with pytest.raises(geo.GeometryError):
            bm.render([-1, 0, 0], [1, 2, 4], [4, 4, 8], [1, 1, 1])


def test_curved_edges_are_readonly():
    t = bm_text().replace("edges ( );", "edges ( arc 0 1 (0 -0.1 0) );")
    bm = geo.parse_blockmesh(t)
    assert not bm.editable and "curved edges" in bm.reason


def test_validation():
    bm = geo.parse_blockmesh(bm_text())
    for args in (([1, 0, 0], [1, 2, 4], [4, 4, 8], [1, 1, 1]),
                 ([-1, 0, 0], [1, 2, 4], [0, 4, 8], [1, 1, 1]),
                 ([-1, 0, 0], [1, 2, 4], [4, 4, 8], [1, -1, 1]),
                 ([-1, 0, 0], [1, math.nan, 4], [4, 4, 8], [1, 1, 1])):
        with pytest.raises(geo.GeometryError):
            bm.render(*args)
    # grading is written when changed
    assert "simpleGrading (1 2 1)" in bm.render([-1, 0, 0], [1, 2, 4], [4, 4, 8], [1, 2, 1])


# -- setFieldsDict ----------------------------------------------------------------------

def test_setfields_model_and_unbounded(fix):
    sf = geo.parse_setfields((fix / "setFieldsDict").read_text())
    assert not sf.reason and not sf.others
    assert sf.defaults == "volScalarFieldValue alpha.phase1 0"
    (b,) = sf.boxes
    assert b.index == 0 and b.lo_m == [-85, 0.001, -1] and b.hi_m == [85, 0.003, 1]
    assert b.values == "volScalarFieldValue alpha.phase1 1.0"
    assert geo.unbounded_axes(b.lo_m, b.hi_m, [-0.0015, 0, 0], [0.0015, 0.003, 0.006]) == [True, False, True]


def test_setfields_render_mm_to_metres_keeps_other_bytes(fix):
    text = (fix / "setFieldsDict").read_text()
    sf = geo.parse_setfields(text)
    b = sf.boxes[0]
    assert sf.render({0: (b.lo_m, b.hi_m)}) == text
    # plate top moved to y = 1.5 mm; the unbounded x/z values (+-85, +-1 m) are kept as written
    new = sf.render({0: ([b.lo_m[0], 1.5 * geo.MM, b.lo_m[2]], b.hi_m)})
    assert new == text.replace("box (-85 0.001 -1) (85 0.003 1);", "box (-85 0.0015 -1) (85 0.003 1);")
    with pytest.raises(geo.GeometryError):
        sf.render({0: ([0, 0.003, 0], [1, 0.001, 1])})


def test_setfields_other_regions_readonly():
    t = ("regions ( cylinderToCell { p1 (0 0 0); p2 (0 0 1); radius 1; fieldValues ( volScalarFieldValue a 1 ); }\n"
         "boxToCell { box (0 0 0) (1 1 1); fieldValues ( volScalarFieldValue a 1 ); } );")
    sf = geo.parse_setfields(t)
    assert len(sf.boxes) == 1 and sf.boxes[0].index == 1
    assert sf.others and sf.others[0].startswith("cylinderToCell")


# -- estimates --------------------------------------------------------------------------

def test_cell_sizes_and_box_counts():
    assert geo.axis_sizes(0, 3e-3, 45) == pytest.approx((3e-3 / 45, 3e-3 / 45))
    lo, hi = geo.axis_sizes(0, 7.0, 3, 4.0)          # sizes 1, 2, 4
    assert (lo, hi) == pytest.approx((1.0, 4.0))
    assert geo.axis_edges(0, 7.0, 3, 0.25)[1] == pytest.approx(4.0)
    # the reference plate: x and z unbounded, y 1..3 mm of 0..3 mm -> 30 of 45 rows
    n = geo.cells_in_box([-1.5e-3, 0, 0], [1.5e-3, 3e-3, 6e-3], [45, 45, 180], [1, 1, 1],
                         [-85, 0.001, -1], [85, 0.003, 1])
    assert n == 45 * 30 * 180


def test_dt_model_measured_and_reference():
    h = 6e-3 / 180
    steps = [(2.0e-7, 0.15, 0.0999)] * 10
    m = geo.dt_model(steps, h, max_dt=4e-7, max_co=0.2, max_alpha_co=0.1, ref_dt=1, ref_h=1)
    assert m.measured and m.dt(h) == pytest.approx(2.0e-7 * 0.1 / 0.0999)
    assert m.dt(h * 10) == 4e-7                         # capped by maxDeltaT
    r = geo.dt_model([], h, max_dt=4e-7, max_co=0.2, max_alpha_co=0.1, ref_dt=2.16e-7, ref_h=3.3333e-5)
    assert not r.measured and r.dt(3.3333e-5) == pytest.approx(2.16e-7)


def test_estimate_refine_and_coarsen():
    dtm = geo.DtModel(2.16e-7 / 3.3333e-5, 4e-7, "ref")
    lo, hi = [-1.5e-3, 0, 0], [1.5e-3, 3e-3, 6e-3]
    src_h = 6e-3 / 180
    fine = geo.estimate(lo, hi, [90, 90, 360], [1, 1, 1], src_cells=364500, src_h=src_h, dtm=dtm,
                        bytes_per_cell=5760, gpu_total_bytes=8 * 2**30, warn_cells=3_000_000)
    assert fine.cells == 2_916_000 and fine.cells_ratio == pytest.approx(8)
    assert fine.dt == pytest.approx(fine.dt_src / 2) and fine.cost_ratio == pytest.approx(16, rel=1e-3)
    assert fine.gpu_bytes == pytest.approx(2_916_000 * 5760) and fine.gpu_level == "crit"
    same = geo.estimate(lo, hi, [45, 45, 180], [1, 1, 1], src_cells=364500, src_h=src_h, dtm=dtm,
                        bytes_per_cell=5760, gpu_total_bytes=8 * 2**30, warn_cells=3_000_000, src_s_per_step=0.1)
    assert same.cost_ratio == pytest.approx(1) and same.gpu_level == "" and same.s_per_step == pytest.approx(0.1)
    coarse = geo.estimate(lo, hi, [23, 23, 90], [1, 1, 1], src_cells=364500, src_h=src_h, dtm=dtm,
                          bytes_per_cell=5760, gpu_total_bytes=8 * 2**30, warn_cells=3_000_000)
    assert coarse.dt == 4e-7                           # the Courant limit would allow more: capped
    assert coarse.cost_ratio == pytest.approx(23 * 23 * 90 / 364500 * 2.16e-7 / 4e-7, rel=1e-3)


# -- beam checks ---------------------------------------------------------------------------

def beam() -> geo.Beam:
    vals = {"HS_Q": 700, "HS_a": 0.00018, "HS_bg": 0.0, "HS_lg": 0.001, "HS_velocity": 0.04166666,
            "Oscillation_Amplitude": 0.0, "Oscillation_Frequency": 0.0, "focY": 0.0165, "Y_R": 0.2,
            "foc_shift_vel": 0.0, "tshift": 2.5}
    return geo.Beam.from_values(vals.get)


PLATE = [([-85, 0.001, -1], [85, 0.003, 1])]


def levels(checks):
    return {c.level for c in checks}


def test_beam_checks_reference_fits():
    lo, hi = [-1.5e-3, 0, 0], [1.5e-3, 3e-3, 6e-3]
    cs = geo.beam_checks(lo, hi, [45, 45, 180], [1, 1, 1], PLATE, beam(), 0.12)
    assert "crit" not in levels(cs) and "warn" not in levels(cs), cs
    assert any("outside the domain" in c.text and c.level == "info" for c in cs)     # focY = 16.5 mm
    b = beam()
    assert b.radius(0.001) / b.a == pytest.approx(math.sqrt(1 + ((0.001 - 0.0165) / 0.2) ** 2))


def test_beam_checks_warnings():
    b = beam()
    # shorter domain: the beam leaves at z = 5 mm, t = 96 ms
    cs = geo.beam_checks([-1.5e-3, 0, 0], [1.5e-3, 3e-3, 5e-3], [45, 45, 150], [1, 1, 1], PLATE, b, 0.12)
    leave = [c for c in cs if "leaves the domain" in c.text]
    assert leave and leave[0].level == "warn" and "96 ms" in leave[0].text
    # deeper domain: gas below the plate
    cs = geo.beam_checks([-1.5e-3, 0, 0], [1.5e-3, 4e-3, 6e-3], [45, 60, 180], [1, 1, 1], PLATE, b, 0.12)
    assert any("does not reach the y-max wall" in c.text for c in cs)
    # domain ends above the plate: no metal
    cs = geo.beam_checks([-1.5e-3, 0, 0], [1.5e-3, 0.8e-3, 6e-3], [45, 12, 180], [1, 1, 1], PLATE, b, 0.12)
    assert any(c.level == "crit" and "No metal" in c.text for c in cs)
    # beam axis outside a narrow domain
    b.bg = 2e-3
    cs = geo.beam_checks([-1.5e-3, 0, 0], [1.5e-3, 3e-3, 6e-3], [45, 45, 180], [1, 1, 1], PLATE, b, 0.12)
    assert any(c.level == "crit" and "beam axis" in c.text for c in cs)
    # focus moved out of the domain by the edit
    b = beam()
    b.focY = 2e-3
    cs = geo.beam_checks([-1.5e-3, 0, 0], [1.5e-3, 1.8e-3, 6e-3], [45, 27, 180], [1, 1, 1],
                         [([-85, 0.001, -1], [85, 0.0018, 1])], b, 0.12,
                         src_lo_m=[-1.5e-3, 0, 0], src_hi_m=[1.5e-3, 3e-3, 6e-3])
    assert any(c.level == "warn" and "no longer inside" in c.text for c in cs)
