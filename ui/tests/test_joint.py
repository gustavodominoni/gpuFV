"""Butt joints in Setup > Geometry & mesh: a band with a finer core, block sides moved to another patch, the
butt-joint layout."""

import numpy as np
import pytest

from gpufv_ui.adapter import geometry as geo

BM = """FoamFile { version 2.0; format ascii; class dictionary; object blockMeshDict; }
convertToMeters 0.001;
vertices
(
    (-2.5 0 0)//0
    (2.5 0 0)//1
    (2.5 3 0)//2
    (-2.5 3 0)//3
    (-2.5 0 8)//4
    (2.5 0 8)//5
    (2.5 3 8)//6
    (-2.5 3 8)//7
);
blocks
(
    hex (0 1 2 3 4 5 6 7) (50 30 80) simpleGrading (1 1 1)
);
edges
(
);
boundary
(
    lowerWall
    {
        type wall;
        faces
        (
            (3 7 6 2)
        );
    }
    atmosphere
    {
        type patch;
        faces
        (
            (1 5 4 0)
        );
    }
    rightWall
    {
        type patch;
        faces
        (
            (1 2 6 5)
        );
    }
    leftWall
    {
        type patch;
        faces
        (
            (0 4 7 3)
        );
    }
    frontAndBack
    {
        type patch;
        faces
        (
            (0 3 2 1)
            (5 6 7 4)
        );
    }
);
mergePatchPairs
(
);
"""


def test_band_with_core_has_exact_gap_cells_and_bounded_growth():
    band = geo.Band(0.0, 2.4, 70.0, 1.05, core_width=0.05, core_um=12.5)
    bg = geo.band_grading(-2.5, 2.5, band)
    e = geo.axis_edges(-2.5, 2.5, bg.n, bg.grading)
    assert bg.core_cells == 4 and bg.core_cell == pytest.approx(0.0125)
    assert np.diff(e).min() == pytest.approx(0.0125)
    assert geo.max_neighbour_ratio(e) <= 1.05 + 1e-6
    for x in (-0.025, 0.025, -1.2, 1.2):                  # the gap and the band edges are cell faces
        assert np.abs(e - x).min() < 1e-9
    assert bg.n == sum(geo.section_cells(bg.n, bg.grading))


def test_band_from_reads_a_core_band_back():
    band = geo.Band(0.0, 2.4, 70.0, 1.05, core_width=0.05, core_um=12.5)
    bg = geo.band_grading(-2.5, 2.5, band)
    got = geo.band_from(-2.5, 2.5, bg.n, bg.grading)
    assert got is not None and got.has_core
    assert got.centre == pytest.approx(0.0, abs=1e-9) and got.width == pytest.approx(2.4)
    assert got.core_width == pytest.approx(0.05) and got.core_um == pytest.approx(12.5)
    # the solver session's hand-made butt-gap grading (5 sections) is recognised too
    g = geo.parse_grading_text("((1.3 10 0.35) (1.175 35 0.178571428571) (0.05 4 1) (1.175 35 5.6) (1.3 10 2.85714285714))")
    hand = geo.band_from(-2.5, 2.5, 94, g)
    assert hand is not None and hand.core_um == pytest.approx(12.5) and hand.cell_um == pytest.approx(70.0, rel=2e-3)


def test_band_core_errors():
    with pytest.raises(geo.GeometryError):
        geo.band_grading(-2.5, 2.5, geo.Band(0.0, 2.4, 70.0, 1.05, 0.05, 80.0))        # core coarser than band
    plain = geo.band_grading(-2.5, 2.5, geo.Band(0.0, 2.4, 70.0, 1.05))
    assert plain.core_cells == 0 and len(plain.grading) == 3                         # no core: as before


def test_side_edits_open_bottom_moves_face_and_drops_empty_patch():
    bm = geo.parse_blockmesh(BM)
    assert bm.editable
    out = bm.render(bm.lo_mm, bm.hi_mm, bm.n, bm.grades, sides={"y max": "atmosphere"})
    new = geo.parse_blockmesh(out)
    names = {p.name: p for p in new.patches}
    assert "lowerWall" not in names
    assert sorted(names["atmosphere"].sides) == ["y max", "y min"]
    assert "(3 7 6 2)" in out and out.count("(3 7 6 2)") == 1
    assert new.editable and new.n == bm.n


def test_side_edits_with_geometry_changes_and_bad_target():
    bm = geo.parse_blockmesh(BM)
    out = bm.render([-3, 0, 0], [3, 4, 8], [60, 40, 80], [1.0, 1.0, 1.0], sides={"y max": "atmosphere"})
    new = geo.parse_blockmesh(out)
    assert new.lo_mm == [-3, 0, 0] and new.hi_mm == [3, 4, 8] and new.n == [60, 40, 80]
    with pytest.raises(geo.GeometryError):
        bm.render(bm.lo_mm, bm.hi_mm, bm.n, bm.grades, sides={"y max": "nowhere"})


def test_side_edits_keep_patch_with_faces_left():
    bm = geo.parse_blockmesh(BM)
    out = bm.render(bm.lo_mm, bm.hi_mm, bm.n, bm.grades, sides={"z min": "atmosphere"})
    names = {p.name: p for p in geo.parse_blockmesh(out).patches}
    assert names["frontAndBack"].sides == ["z max"] and "z min" in names["atmosphere"].sides


def test_butt_joint_layout():
    lay = geo.butt_joint_layout(geo.ButtJoint(), 0.0, 8e-3)
    assert lay.lo == [-2.5, 0.0] and lay.hi == [2.5, 3.0]
    assert lay.bands[0].has_core and lay.bands[0].core_width == 0.05
    assert lay.bands[1].centre == 1.5 and lay.bands[1].width == 1.0
    (ma, alo, ahi), (mb, blo, bhi) = lay.regions
    assert ma == mb == "A"
    assert ahi[0] == pytest.approx(-2.5e-5) and blo[0] == pytest.approx(2.5e-5)
    assert alo[1] == pytest.approx(1e-3) and ahi[1] == pytest.approx(2e-3) and bhi[2] == 8e-3
    touch = geo.butt_joint_layout(geo.ButtJoint(gap=0.0, gas_below=0.0, metal_b=True), 0.0, 8e-3)
    assert not touch.bands[0].has_core and touch.hi[1] == 2.0 and touch.regions[1][0] == "B"
    with pytest.raises(geo.GeometryError):
        geo.butt_joint_layout(geo.ButtJoint(pool_width=0.04), 0.0, 8e-3)              # band narrower than the gap
