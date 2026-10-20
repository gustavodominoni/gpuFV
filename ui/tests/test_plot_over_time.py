"""Plot over time: point and box series over written times, statistics, caching, cancel, CSV, chart options."""

import csv
import io
import os
import threading

import numpy as np
import pytest

from gpufv_ui.adapter import selection as sl
from gpufv_ui.adapter import timeplot as tp
from gpufv_ui.adapter.fields import StructuredGrid
from gpufv_ui.adapter.meltpool import Extent, MeltMetrics
from gpufv_ui.web import charts
from gpufv_ui.web.plot_time import time_chart_options
from test_fields import write_ascii_field


def _grid() -> StructuredGrid:                       # 4 x 3 x 5 cells of 1 mm
    xe, ye, ze = np.linspace(0, 4e-3, 5), np.linspace(0, 3e-3, 4), np.linspace(0, 5e-3, 6)
    c = lambda e: (e[:-1] + e[1:]) / 2               # noqa: E731
    return StructuredGrid(4, 3, 5, c(xe), c(ye), c(ze), "points", xe, ye, ze)


NAMES = ["0", "0.001", "0.002", "0.003"]


@pytest.fixture
def case(tmp_path):
    g = _grid()
    d = tmp_path / "case"
    for k, n in enumerate(NAMES):
        (d / n).mkdir(parents=True)
        T = np.full(g.n_cells, 300.0)
        T[tp.point_index(g, 1, 2, 3)] = 1000.0 * (k + 1)                 # the cell we follow
        T[tp.point_index(g, 2, 2, 3)] = 100.0 * k                         # its neighbour
        alpha = np.ones(g.n_cells)
        alpha[tp.point_index(g, 1, 2, 3)] = 0.0 if k == 1 else 1.0         # gas at the second time
        mb = np.full(g.n_cells, 0.25 * (k + 1))
        write_ascii_field(d / n / "Temperature", T.tolist())
        write_ascii_field(d / n / "alpha.phase1", alpha.tolist())
        if k > 0:                                                         # metalBFraction not written at t = 0
            write_ascii_field(d / n / "metalBFraction", mb.tolist())
    return d


# -- sources ------------------------------------------------------------------------------------

def test_point_index_mask_and_label():
    g = _grid()
    assert tp.point_index(g, 0, 0, 0) == 0 and tp.point_index(g, 3, 2, 4) == g.n_cells - 1
    assert tp.point_index(g, 1, 2, 3) == 1 + 4 * (2 + 3 * 3)
    m = tp.point_mask(g, 1, 2, 3)
    assert m.sum() == 1 and m[tp.point_index(g, 1, 2, 3)]
    for bad in ((4, 0, 0), (0, 3, 0), (0, 0, 5), (-1, 0, 0)):
        with pytest.raises(IndexError):
            tp.point_index(g, *bad)
    assert tp.point_label(g, 1, 2, 3) == "cell (i 1, j 2, k 3) at x = 1.5, y = 2.5, z = 3.5 mm"
    idx = StructuredGrid(2, 2, 2, np.arange(2.0), np.arange(2.0), np.arange(2.0), "indices")
    assert tp.point_label(idx, 1, 0, 1).endswith("x = 1, y = 0, z = 1 cell")


def test_point_from_plane():
    # slice column i / row j and the slider's cell along the normal -> (i, j, k) of the 3-D cell
    assert tp.point_from_plane("xy", 3, 2, 4) == (3, 2, 4)
    assert tp.point_from_plane("zy", 3, 2, 1) == (1, 2, 3)       # columns z, rows y, normal x
    assert tp.point_from_plane("zx", 3, 2, 1) == (2, 1, 3)       # columns z, rows x, normal y
    with pytest.raises(ValueError):
        tp.point_from_plane("yz", 0, 0, 0)
    # round trip against slice_plane: the clicked value is the value at (i, j, k)
    from gpufv_ui.adapter.fields import slice_plane
    g = _grid()
    v = np.arange(g.n_cells, dtype=float)
    for plane, normal in (("xy", 3), ("zy", 2), ("zx", 1)):
        sl_ = slice_plane(g, v, plane, normal)
        j, i = 1, 2
        assert sl_[j, i] == v[tp.point_index(g, *tp.point_from_plane(plane, i, j, normal))]


# -- series -------------------------------------------------------------------------------------

def test_point_series_and_gas_exclusion(case):
    g = _grid()
    vols = g.cell_volumes().reshape(-1)
    m = tp.point_mask(g, 1, 2, 3)
    s = tp.plot_over_time(case, ["Temperature", "metalBFraction"], NAMES, m, vols, None, grid=g,
                          gas_fields=["metalBFraction"], single_cell=True)
    t, mb = s
    assert t.field == "Temperature" and t.stat == "value" and t.times == [0.0, 0.001, 0.002, 0.003]
    assert t.values == [1000.0, 2000.0, 3000.0, 4000.0] and t.errors == 0
    # the ratio field: not written at t = 0 (error -> None), gas at the second time -> None, else the share
    assert mb.values == [None, None, 0.75, 1.0] and mb.errors == 1


def test_box_statistics(case):
    g = _grid()
    vols = g.cell_volumes().reshape(-1)
    m = sl.box_mask(g, sl.Box((1e-3, 2e-3, 3e-3), (3e-3, 3e-3, 4e-3)))       # cells i 1..2, j 2, k 3
    assert m.sum() == 2
    want = {"max": [1000.0, 2000.0, 3000.0, 4000.0], "min": [0.0, 100.0, 200.0, 300.0],
            "mean": [500.0, 1050.0, 1600.0, 2150.0], "wmean": [500.0, 1050.0, 1600.0, 2150.0]}
    for stat, vals in want.items():
        s, = tp.plot_over_time(case, ["Temperature"], NAMES, m, vols, None, stat=stat, grid=g)
        assert s.stat == stat and s.values == pytest.approx(vals)
    with pytest.raises(ValueError):
        tp.plot_over_time(case, ["Temperature"], NAMES, m, vols, None, stat="median", grid=g)


def test_cache_and_cancel(case):
    g = _grid()
    vols = g.cell_volumes().reshape(-1)
    m = tp.point_mask(g, 1, 2, 3)
    tp.clear_cache()
    p1 = [0]
    a = tp.plot_over_time(case, ["Temperature"], NAMES, m, vols, None, grid=g, progress=p1, single_cell=True)
    assert p1[0] == 4
    # a second request is answered from the cache without reading (time_series would fail)
    def boom(*a, **k):
        raise AssertionError("read again")
    real = tp.time_series
    tp.time_series = boom
    try:
        p2 = [0]
        b = tp.plot_over_time(case, ["Temperature"], NAMES, m, vols, None, grid=g, progress=p2, single_cell=True)
        assert b[0].values == a[0].values and p2[0] == 4
    finally:
        tp.time_series = real
    # another cell is not cached; a rewritten last time (new mtime) is read again
    c = tp.plot_over_time(case, ["Temperature"], NAMES, tp.point_mask(g, 2, 2, 3), vols, None, grid=g,
                          single_cell=True)
    assert c[0].values == [0.0, 100.0, 200.0, 300.0]
    f = case / NAMES[-1] / "Temperature"
    os.utime(f, (f.stat().st_atime, f.stat().st_mtime + 5))
    p3 = [0]
    tp.plot_over_time(case, ["Temperature"], NAMES, m, vols, None, grid=g, progress=p3, single_cell=True)
    assert p3[0] == 4
    # cancel before the first time: nothing, and nothing cached
    ev = threading.Event()
    ev.set()
    assert tp.plot_over_time(case, ["Temperature"], NAMES, m, vols, None, grid=g, cancel=ev) == []


def test_normalise():
    assert tp.normalise([1.0, 3.0, None, 2.0]) == [0.0, 1.0, None, 0.5]
    assert tp.normalise([5.0, 5.0, None]) == [0.5, 0.5, None]
    assert tp.normalise([None, None]) == [None, None] and tp.normalise([]) == []


# -- melt-pool metrics ----------------------------------------------------------------------------

def _mm(name, w, d, l, share=None, err=""):
    e = Extent(10, w, d, l, 1.0, (0, 0), (0, 0), (0, 0))
    return MeltMetrics(float(name), name, 2000.0, 100, e, None, error=err, pool_b_share=share)


def test_melt_series():
    ms = {"0.001": _mm("0.001", 1.0, 0.5, 2.0), "0.002": _mm("0.002", 1.5, 0.6, 2.5, share=0.3),
          "0.003": _mm("0.003", 0, 0, 0, err="boom")}
    s = {x.field: x for x in tp.melt_series(ms, NAMES)}
    assert set(s) == {"width", "depth", "length", "pool_b_share"}
    assert s["width"].values == [None, 1.0, 1.5, None] and s["width"].times == [0.0, 0.001, 0.002, 0.003]
    assert s["pool_b_share"].values == [None, None, 0.3, None]
    assert tp.melt_series({}, NAMES) == []
    no_b = tp.melt_series({"0.001": _mm("0.001", 1.0, 0.5, 2.0)}, NAMES)
    assert "pool_b_share" not in {x.field for x in no_b}


# -- CSV ------------------------------------------------------------------------------------------

def test_series_csv():
    a = tp.Series("Temperature", "value", [0.0, 0.001], [300.0, 1500.5])
    b = tp.Series("metalBFraction", "value", [0.0, 0.001], [None, 0.25])
    text = tp.series_csv([a, b], {"Temperature": "K"}, comment="case: cell (i 1)\nsecond line")
    lines = text.splitlines()
    assert lines[0] == "# case: cell (i 1) second line"
    rows = list(csv.reader(io.StringIO("\n".join(lines[1:]))))
    assert rows[0] == ["time [s]", "time [ms]", "Temperature [K]", "metalBFraction"]
    assert rows[1] == ["0", "0", "300", ""] and rows[2] == ["0.001", "1", "1500.5", "0.25"]
    box = tp.series_csv([tp.Series("Temperature", "max", [0.0], [1.0])], {"Temperature": "K"})
    assert box.splitlines()[0] == "time [s],time [ms],Temperature max [K]"
    assert tp.series_csv([]) == ""
    # a shorter (cancelled) series: blanks, never an error
    short = tp.series_csv([a, tp.Series("p", "value", [0.0], [1.0])])
    assert short.splitlines()[2].endswith(",1500.5,")


# -- chart options ---------------------------------------------------------------------------------

def test_time_chart_options():
    a = tp.Series("Temperature", "value", [0.0, 0.001, 0.002], [300.0, 2000.0, 1500.0])
    b = tp.Series("alpha.phase1", "value", [0.0, 0.001, 0.002], [1.0, 1.0, 0.0])
    w = tp.Series("width", "value", [0.0, 0.001, 0.002], [None, 1.0, 1.2])
    d = tp.Series("depth", "value", [0.0, 0.001, 0.002], [None, 0.5, 0.7])
    o = time_chart_options(False, [a, b, w, d], {"Temperature": "K", "alpha.phase1": "-"}, normalised=False)
    assert len(o["yAxis"]) == 3                                               # T, alpha, and one for width + depth
    assert [s["yAxisIndex"] for s in o["series"]] == [0, 1, 2, 2]
    assert [x["position"] for x in o["yAxis"]] == ["left", "right", "left"] and o["yAxis"][2]["offset"] == 58
    assert o["yAxis"][0]["name"] == "Temperature [K]" and o["yAxis"][1]["name"] == "alpha.phase1"
    assert o["series"][0]["data"][1] == [1.0, 2000.0] and o["series"][2]["data"][0] == [0.0, None]
    assert o["xAxis"]["name"] == "Simulated time [ms]"
    n = time_chart_options(True, [a, b], {}, normalised=True)
    assert len(n["yAxis"]) == 1 and n["yAxis"][0]["min"] == 0 and n["yAxis"][0]["max"] == 1
    assert [s["yAxisIndex"] for s in n["series"]] == [0, 0]
    assert n["series"][0]["data"] == [[0.0, 0.0], [1.0, 1.0], [2.0, pytest.approx(0.70588, abs=1e-4)]]
    box = time_chart_options(False, [tp.Series("Temperature", "max", [0.0], [1.0])], {}, normalised=False)
    assert box["series"][0]["name"] == "Temperature (max)"
    assert charts.multi_axis_options(False, [("a", [[0, 1]], "K", "a")], x_name="t")["grid"]["left"] == 66


def test_constant_series_gets_a_tight_axis():
    c = tp.Series("alpha.phase1", "value", [0.0, 0.001, 0.002], [1.0, 1.0, 1.0])
    o = time_chart_options(False, [c], {}, normalised=False)
    assert o["yAxis"][0]["min"] == pytest.approx(0.95) and o["yAxis"][0]["max"] == pytest.approx(1.05)
    z = time_chart_options(False, [tp.Series("u", "value", [0.0, 1.0], [0.0, 0.0])], {}, normalised=False)
    assert z["yAxis"][0]["min"] == -1e-6 and z["yAxis"][0]["max"] == 1e-6
    v = time_chart_options(False, [tp.Series("T", "value", [0.0, 1.0], [300.0, 400.0])], {}, normalised=False)
    assert "min" not in v["yAxis"][0] and "max" not in v["yAxis"][0]       # a varying series keeps ECharts' own scale
