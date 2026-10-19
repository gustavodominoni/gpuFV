"""Multi-section grading (blockMesh's lineDivide), the fine band, and the
beam envelope in the schematic."""

import re

import numpy as np
import pytest

from gpufv_ui.adapter import geometry as geo
from gpufv_ui.adapter import meshgen
from gpufv_ui.web.schematic import beam_envelope, domain_svg
from test_geometry import bm_text
from test_meshgen import openfoam_available, source_case


# -- lineDivide ---------------------------------------------------------------------------

def test_sections_as_linedivide():
    # 2 + 2 cells; ratio 2 then 0.5: sizes 1/6, 1/3 | 1/3, 1/6 (worked by hand from lineDivide.C)
    e = geo.axis_edges(0.0, 1.0, 4, ((0.5, 0.5, 2.0), (0.5, 0.5, 0.5)))
    assert e == pytest.approx([0, 1 / 6, 0.5, 5 / 6, 1])
    # fractions are relative weights (blockMesh normalises them)
    assert geo.axis_edges(0, 1, 4, ((5, 7, 2.0), (5, 7, 0.5))) == pytest.approx(e)
    # a single number inside the list = a section with fractions 1 1; one section = simple grading
    assert geo.axis_edges(0, 7, 3, ((1, 1, 4.0),)) == pytest.approx(geo.axis_edges(0, 7, 3, 4.0))
    # cells per section: rounded, the largest section takes the remainder (first of equals)
    assert geo.section_cells(10, ((1, 1, 1), (1, 1, 1), (1, 1, 1))) == [4, 3, 3]
    assert geo.section_cells(84, ((2.2, 12, 0.3), (0.6, 60, 1), (2.2, 12, 3))) == [12, 60, 12]
    # fewer cells than sections: uniform, as blockMesh does
    assert geo.axis_edges(0, 1, 2, ((1, 1, 2), (1, 1, 1), (1, 1, 3))) == pytest.approx([0, 0.5, 1])


def test_grading_text_parse_close_validate():
    g = ((0.3, 0.2, 0.25), (0.4, 0.6, 1.0), (0.3, 0.2, 4.0))
    assert geo.grading_text(g) == "((0.3 0.2 0.25) (0.4 0.6 1) (0.3 0.2 4))"
    assert geo.parse_grading_text(geo.grading_text(g)) == g
    assert geo.parse_grading_text(" 2 ") == 2.0
    assert geo.parse_grading_text("((1 1 2) 3)") == ((1, 1, 2), (1, 1, 3))
    for bad in ("", "-1", "((1 1))", "((1 1 0))", "(1 2", "abc"):
        with pytest.raises(geo.GeometryError):
            geo.parse_grading_text(bad)
    assert geo.grading_close(g, ((3, 2, 0.25), (4, 6, 1), (3, 2, 4)))          # relative fractions
    assert not geo.grading_close(g, 1.0) and geo.grading_close(((1, 1, 2),), 2.0)
    assert geo.is_uniform(((1, 2, 1), (3, 4, 1))) and not geo.is_uniform(g)


def test_blockmesh_multi_section_is_editable_and_rendered_in_place():
    t = bm_text(blocks="hex (0 1 2 3 4 5 6 7) (8 4 8) simpleGrading (((0.5 0.5 2) (0.5 0.5 0.5)) 1 1)")
    bm = geo.parse_blockmesh(t)
    assert bm.editable, bm.reason
    assert bm.grades == [((0.5, 0.5, 2.0), (0.5, 0.5, 0.5)), 1.0, 1.0]
    assert bm.render(bm.lo_mm, bm.hi_mm, bm.n, bm.grades) == t                  # byte identical
    g = ((1, 2, 0.5), (1, 6, 1), (1, 2, 2))
    new = bm.render(bm.lo_mm, bm.hi_mm, [10, 4, 8], [g, 1, 3])
    assert "(10 4 8) simpleGrading (((1 2 0.5) (1 6 1) (1 2 2)) 1 3)" in new
    assert geo.parse_blockmesh(new).grades == [g, 1.0, 3.0]
    # a simple number becomes sections and back
    t2 = bm_text()
    bm2 = geo.parse_blockmesh(t2)
    assert "simpleGrading (((1 2 0.5) (1 6 1) (1 2 2)) 1 1)" in bm2.render([-1, 0, 0], [1, 2, 4], [10, 4, 8],
                                                                          [g, 1, 1])
    with pytest.raises(geo.GeometryError, match="fewer cells"):
        bm2.render([-1, 0, 0], [1, 2, 4], [2, 4, 8], [g, 1, 1])
    with pytest.raises(geo.GeometryError, match="no cells"):
        bm2.render([-1, 0, 0], [1, 2, 4], [10, 4, 8], [((1, 0.01, 1), (1, 1, 1)), 1, 1])


# -- the fine band --------------------------------------------------------------------------

def test_band_grading():
    band = geo.Band(centre=0.0, width=1.2, cell_um=20.0, growth=1.1)
    bg = geo.band_grading(-2.5, 2.5, band)
    lo_c, mid, hi_c = bg.cells
    assert mid == 60 and lo_c == hi_c and bg.n == lo_c + mid + hi_c
    e = geo.axis_edges(-2.5, 2.5, bg.n, bg.grading)
    d = np.diff(e)
    assert e[0] == pytest.approx(-2.5) and e[-1] == pytest.approx(2.5)
    assert d[lo_c:lo_c + mid] == pytest.approx(0.02)                            # uniform band
    assert e[lo_c] == pytest.approx(-0.6) and e[lo_c + mid] == pytest.approx(0.6)
    assert geo.max_neighbour_ratio(e) <= 1.1 + 1e-9                            # growth never above the limit
    assert d[0] == pytest.approx(d[-1]) and d[0] > 5 * 0.02                    # symmetric, coarse at the walls
    assert d[lo_c - 1] == pytest.approx(0.02 * bg.q[0])                         # smooth into the band
    # far fewer cells than uniform 20 µm (250)
    assert bg.n < 120
    # and back: the band a grading looks like
    back = geo.band_from(-2.5, 2.5, bg.n, bg.grading)
    assert back.centre == pytest.approx(0.0) and back.width == pytest.approx(1.2)
    assert back.cell_um == pytest.approx(20.0) and back.growth == pytest.approx(bg.q[0], rel=1e-5)
    assert geo.band_from(0, 1, 10, 1.0) is None and geo.band_from(0, 1, 10, ((1, 1, 2), (1, 1, 2))) is None


def test_band_at_a_wall_and_errors():
    # band against the y-min wall: no low side
    bg = geo.band_grading(0.0, 3.0, geo.Band(centre=0.0, width=1.0, cell_um=50, growth=1.15))
    assert bg.cells[0] == 0 and len(bg.grading) == 2 and bg.cells[1] == 10
    e = geo.axis_edges(0.0, 3.0, bg.n, bg.grading)
    assert np.diff(e)[:10] == pytest.approx(0.05) and e[10] == pytest.approx(0.5)
    # growth 1: uniform sides
    bg = geo.band_grading(0.0, 3.0, geo.Band(1.5, 1.0, 100, 1.0))
    assert np.diff(geo.axis_edges(0, 3, bg.n, bg.grading)) == pytest.approx(0.1)
    for bad in (geo.Band(9.0, 1.0, 50, 1.1), geo.Band(0, 0, 50, 1.1), geo.Band(0, 1, 50, 0.9)):
        with pytest.raises(geo.GeometryError):
            geo.band_grading(0.0, 3.0, bad)


def test_max_size_in():
    e = np.array([0.0, 1.0, 3.0, 4.0])
    assert geo.max_size_in(e, 0.2, 0.8) == 1.0 and geo.max_size_in(e, 0.5, 3.5) == 2.0
    assert geo.max_size_in(e, 3.5, 3.5) == 1.0


def test_generate_with_band_grading(tmp_path, cfg, fix):
    """blockMesh's own division matches axis_edges (generate_case verifies the
    cell centres against it) and the metal count."""
    if not openfoam_available(cfg):
        pytest.skip("OpenFOAM (blockMesh/setFields) not available")
    src = source_case(tmp_path / "runs", fix)
    bm, sf = geo.read_blockmesh(src), geo.read_setfields(src)
    bx = geo.band_grading(bm.lo_mm[0], bm.hi_mm[0], geo.Band(0.0, 1.0, 100, 1.12))
    by = geo.band_grading(bm.lo_mm[1], bm.hi_mm[1], geo.Band(1.0, 0.6, 100, 1.12))
    n = [bx.n, by.n, 12]
    g = [bx.grading, by.grading, 1.0]
    text = bm.render(bm.lo_mm, bm.hi_mm, n, g)
    boxes = [(b.lo_m, b.hi_m) for b in sf.boxes]
    dest = meshgen.check_target(tmp_path / "runs", "banded", cfg)
    res = meshgen.generate_case(src, dest, cfg, blockmesh_text=text, setfields_text=sf.text,
                                expected=(bm.lo_m, bm.hi_m, n, g), plate_boxes_m=boxes, note="test")
    assert res.ok, (res.message, res.log, res.tool_logs)
    assert res.cells == n[0] * n[1] * n[2] and res.check_mesh == "Mesh OK."
    assert res.metal_cells == res.expected_metal > 0
    assert "simpleGrading (((" in (dest / "system" / "blockMeshDict").read_text()


# -- graded meshes in Results ---------------------------------------------------------------

def _graded_grid():
    from gpufv_ui.adapter.fields import StructuredGrid
    xe = np.array([0.0, 4.0, 5.0, 6.0, 10.0])          # coarse - fine - fine - coarse
    ye = np.array([0.0, 1.0, 3.0])
    ze = np.array([0.0, 2.0])
    c = lambda e: (e[:-1] + e[1:]) / 2                 # noqa: E731
    return StructuredGrid(4, 2, 1, c(xe), c(ye), c(ze), "points", xe, ye, ze)


def test_grid_edges_and_volumes():
    from gpufv_ui.adapter.fields import StructuredGrid
    g = _graded_grid()
    assert g.edges("x").tolist() == [0, 4, 5, 6, 10]
    v = g.cell_volumes()
    assert v.shape == (1, 2, 4) and v[0, 0].tolist() == [8, 2, 2, 8] and v[0, 1].tolist() == [16, 4, 4, 16]
    assert v.sum() == pytest.approx(10 * 3 * 2)
    # without stored edges: half-way between the centres
    u = StructuredGrid(3, 1, 1, np.array([0.5, 1.5, 2.5]), np.array([0.5]), np.array([0.5]), "blockMeshDict")
    assert u.edges("x").tolist() == [0, 1, 2, 3] and u.edges("y").tolist() == [0, 1]


def test_meltpool_volume_uses_true_cell_volumes():
    from gpufv_ui.adapter.meltpool import extent
    g = _graded_grid()
    mask = np.zeros(g.n_cells, bool)
    mask[[1, 2]] = True                                 # the two fine cells of row 0
    e = extent(mask, g)
    # 2 + 2 grid units^3 (x 1e9: m^3 -> mm^3); the mean cell volume would give 2 * 7.5
    assert e.cells == 2 and e.volume_mm3 == pytest.approx(4e9)


def test_heatmap_with_edges_draws_true_cell_sizes():
    from gpufv_ui.web import charts
    xe, ye = [0.0, 4.0, 5.0, 6.0, 10.0], [0.0, 1.0, 3.0]
    z = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    o = charts.heatmap_options(False, [2, 4.5, 5.5, 8], [0.5, 2], z, x_name="x [mm]", y_name="y [mm]", vmin=1,
                               vmax=8, cmap=["#000", "#fff"], invert_y=True, unit="K", field="T", grid_px=(200, 100),
                               x_edges=xe, y_edges=ye)
    s = o["series"][0]
    assert s["type"] == "custom" and ":renderItem" in s and s["encode"] == {"x": [6, 7], "y": [8, 9]}
    assert o["xAxis"]["type"] == "value" and (o["xAxis"]["min"], o["xAxis"]["max"]) == (0.0, 10.0)
    assert o["yAxis"]["inverse"] is True and (o["yAxis"]["min"], o["yAxis"]["max"]) == (0.0, 3.0)
    cells = {(d[0], d[1]): d[6:10] for d in s["data"]}
    assert cells[(0, 0)] == [0.0, 4.0, 0.0, 1.0] and cells[(1, 1)] == [4.0, 5.0, 1.0, 3.0]
    with pytest.raises(ValueError):
        charts.heatmap_options(False, [0, 1], [0], [[1, 2]], x_name="x", y_name="y", vmin=0, vmax=1, cmap=[],
                               invert_y=False, unit="", field="", grid_px=(1, 1), x_edges=[0, 1], y_edges=[0, 1])


# -- beam envelope -------------------------------------------------------------------------

def _beam(**kw) -> geo.Beam:
    b = geo.Beam(Q=600.0, a=1.8e-4, bg=0.0, lg=1e-3, velocity=0.03, focY=1e-3, Y_R=0.5e-3)
    for k, v in kw.items():
        setattr(b, k, v)
    return b


def test_beam_envelope_is_an_hourglass():
    env = beam_envelope(_beam(), 0.0, 0.0, 0.0, 2.0)
    ys = [y for y, _, _ in env]
    half = {y: (r - l) / 2 for y, l, r in env}
    assert 1.0 in ys and half[1.0] == pytest.approx(0.18)                       # the waist w0 = HS_a at focY
    assert half[0.0] == pytest.approx(0.18 * np.sqrt(1 + 4)) == half[2.0]        # w(y) = w0 sqrt(1 + (dy/Y_R)^2)
    widths = [half[y] for y in ys]
    i = ys.index(1.0)
    assert all(a >= b for a, b in zip(widths[:i], widths[1:i + 1]))             # narrows to the waist
    assert all(a <= b for a, b in zip(widths[i:], widths[i + 1:]))              # then widens
    # an oscillation band widens it by the band
    l, r = beam_envelope(_beam(), -0.1, 0.1, 1.0, 1.0 + 1e-9, samples=1)[0][1:]
    assert (l, r) == pytest.approx((-0.28, 0.28))


def test_schematic_draws_the_envelope():
    lo, hi, n, g = [-1.5, 0.0, 0.0], [1.5, 3.0, 6.0], [12, 12, 24], [1.0, 1.0, 1.0]
    plate = [([-85000.0, 1.0, -1000.0], [85000.0, 3.0, 1000.0])]
    # focus 0.5 mm into the plate: solid above the surface, a faint outline down past the waist
    s = domain_svg(view="section", lo_mm=lo, hi_mm=hi, n=n, grading=g, plates_mm=plate,
                   beam=_beam(focY=1.5e-3), end_time=0.1)
    paths = re.findall(r'<path d="(M[^"]+)" style="fill:var\(--gf-beam\);fill-opacity:([.\d]+)', s)
    assert [op for _, op in paths] == [".08", ".28"]
    assert len(paths[1][0].split("L")) > 50                                       # a curve, not a trapezoid
    assert "clip-path=" in s and "Gaussian beam" in s and "beam, spot" in s
    side = domain_svg(view="side", lo_mm=lo, hi_mm=hi, n=n, grading=g, plates_mm=plate, beam=_beam(), end_time=0.1)
    assert side.count("fill:var(--gf-beam);fill-opacity:.28") == 1 and "beam, t = 0" in side
    # graded mesh lines follow the band
    bg = geo.band_grading(-1.5, 1.5, geo.Band(0.0, 1.0, 100, 1.2))
    s2 = domain_svg(view="section", lo_mm=lo, hi_mm=hi, n=[bg.n, 12, 24], grading=[bg.grading, 1.0, 1.0],
                    plates_mm=plate, beam=_beam())
    xs = sorted(float(x) for x in re.findall(r'<line x1="([\d.]+)" y1="30.0" x2="\1"', s2))
    gaps = np.diff(xs)
    assert gaps.max() > 1.8 * gaps.min()                                          # 100 µm band, ~200 µm walls
    mid = (xs[0] + xs[-1]) / 2
    assert min(gaps) == pytest.approx(gaps[int(np.argmin(np.abs(np.array(xs[:-1]) - mid)))], abs=0.2)
