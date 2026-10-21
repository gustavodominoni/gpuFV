import numpy as np
import pytest

from gpufv_ui.web import charts


def grid(nx=8, ny=6):
    xs, ys = np.arange(nx) + 0.5, np.arange(ny) + 0.5
    return xs, ys


def coords(g):
    return [d["coords"] for d in g.series[1]["data"]]


def test_components_per_plane():
    assert charts.glyph_components("xy") == (0, 1)
    assert charts.glyph_components("zy") == (2, 1)
    assert charts.glyph_components("zx") == (2, 0)


def test_sign_follows_axis_with_inverted_depth():
    xs, ys = grid()
    uh, uv = np.zeros((6, 8)), np.zeros((6, 8))
    uv[:] = -2.0
    uh[:] = 1.0
    g = charts.glyph_series(xs, ys, uh, uv, stride=1)
    for a, b in coords(g):
        assert b[0] > a[0] and b[1] < a[1]          # +u to larger h; -v to smaller v (up on an inverted axis' top)
    opts = charts.heatmap_options(False, list(xs), list(ys), uh.tolist(), x_name="x [mm]", y_name="y [mm]", vmin=0,
                                  vmax=1, cmap=["#000", "#fff"], invert_y=True, unit="", field="U", grid_px=(100, 80))
    assert opts["yAxis"]["inverse"] is True         # same data space: negative v ends at a smaller y = nearer the top


def test_stride_and_default():
    xs, ys = grid(64, 20)
    z = np.ones((20, 64))
    assert charts.glyph_stride(64, 20) == 3                # ceil(64 / 22): at most ~22 arrows along the longer axis
    assert charts.glyph_stride(45, 45) == 3
    assert charts.glyph_stride(10, 5) == 1
    g = charts.glyph_series(xs, ys, z, z, stride=4)
    assert g.stride == 4 and g.n == 16 * 5
    assert charts.glyph_series(xs, ys, z, z).stride == 3


def test_still_cells_get_no_arrow():
    xs, ys = grid(10, 10)
    uh = np.full((10, 10), 1e-3)
    uh[5, 5] = 10.0                                      # one fast cell, the rest at 0.01 % of it
    g = charts.glyph_series(xs, ys, uh, np.zeros((10, 10)), stride=1)
    assert g.n == 1


def test_phase_filter_and_scale_uses_phase():
    xs, ys = grid()
    uh = np.ones((6, 8))
    uh[:, :4] = 10.0                                 # fast gas on the left
    alpha = np.ones((6, 8))
    alpha[:, :4] = 0.0
    gas = charts.glyph_series(xs, ys, uh, 0 * uh, alpha=alpha, phase="gas", stride=1)
    met = charts.glyph_series(xs, ys, uh, 0 * uh, alpha=alpha, phase="metal", stride=1)
    allp = charts.glyph_series(xs, ys, uh, 0 * uh, alpha=alpha, stride=1)
    assert gas.n == 24 and met.n == 24 and allp.n == 48
    assert gas.vmax == 10.0 and met.vmax == 1.0
    assert all(c[0][0] < 4 for c in coords(gas)) and all(c[0][0] > 4 for c in coords(met))


def test_typical_arrow_spans_the_spacing_and_scale():
    xs, ys = grid()
    uh = np.zeros((6, 8))
    uh[2, 3] = 5.0
    g = charts.glyph_series(xs, ys, uh, 0 * uh, stride=1)
    a, b = g.series[0]["data"][0]["coords"]
    assert b[0] - a[0] == pytest.approx(0.9)                # 0.9 x spacing (1 cell) at the 95th percentile
    g2 = charts.glyph_series(xs, ys, uh, 0 * uh, stride=1, scale=2)
    a, b = g2.series[0]["data"][0]["coords"]
    assert b[0] - a[0] == pytest.approx(1.8)


def test_one_fast_cell_does_not_shrink_the_others():
    xs, ys = grid()
    uh = np.ones((6, 8))
    uh[2, 3] = 10.0                                       # a jet cell (the others stay above the 3 % cut-off)
    g = charts.glyph_series(xs, ys, uh, 0 * uh, stride=1)
    lens = [c["coords"][1][0] - c["coords"][0][0] for c in g.series[0]["data"]]
    assert np.median(lens) == pytest.approx(0.9) and max(lens) == pytest.approx(1.6)   # capped


def test_graded_centres_and_silent_and_bad_shapes():
    xs = np.array([0.5, 1.5, 3.0, 6.0])
    ys = np.array([0.5, 1.5])
    u = np.ones((2, 4))
    g = charts.glyph_series(xs, ys, u, u, stride=1)
    assert {c[0][0] for c in coords(g)} == {0.5, 1.5, 3.0, 6.0}
    assert all(s["silent"] and s["type"] == "lines" for s in g.series)
    with pytest.raises(ValueError):
        charts.glyph_series(xs, ys, np.ones((3, 4)), np.ones((3, 4)))
    with pytest.raises(ValueError):
        charts.glyph_series(xs, ys, u, u, phase="x")
    assert charts.glyph_series(xs, ys, 0 * u, 0 * u).n == 0
