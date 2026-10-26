"""Probes and plots: interpolation, thermal metrics, probe / line / integral series, caching, CSV."""

import csv
import io
import threading

import numpy as np
import pytest

from gpufv_ui.adapter import derived
from gpufv_ui.adapter import probes as pr
from gpufv_ui.adapter.fields import StructuredGrid
from test_fields import write_ascii_field


def _grid() -> StructuredGrid:                       # 4 x 3 x 5 cells; z graded (0.5 mm .. 2 mm), x and y 1 mm
    xe, ye = np.linspace(0, 4e-3, 5), np.linspace(0, 3e-3, 4)
    ze = np.array([0, 0.5, 1.5, 3.0, 5.0, 7.0]) * 1e-3
    c = lambda e: (e[:-1] + e[1:]) / 2               # noqa: E731
    return StructuredGrid(4, 3, 5, c(xe), c(ye), c(ze), "points", xe, ye, ze)


def _linear(g: StructuredGrid) -> np.ndarray:        # f = 10 x + 20 y + 30 z with x, y, z in mm
    zz, yy, xx = np.meshgrid(g.zc * 1e3, g.yc * 1e3, g.xc * 1e3, indexing="ij")
    return (10 * xx + 20 * yy + 30 * zz).ravel()


# -- interpolation --------------------------------------------------------------------------------

def test_trilinear_exact_for_a_linear_field_and_clamped_outside():
    g = _grid()
    f = _linear(g)
    pts = np.array([[1.3, 0.9, 2.2], [2.0, 1.5, 4.1], [3.4, 2.2, 6.0]])
    got = pr.Sampler(g, pts / 1e3).sample(f)
    assert np.allclose(got, 10 * pts[:, 0] + 20 * pts[:, 1] + 30 * pts[:, 2])
    out = pr.Sampler(g, np.array([[-5.0, -5.0, -5.0], [99.0, 99.0, 99.0]]) / 1e3).sample(f)
    assert np.isclose(out[0], f[0]) and np.isclose(out[1], f[-1])           # the corner cells' values


def test_nearest_cell_and_cell_centre_agree():
    g = _grid()
    f = np.arange(g.n_cells, dtype=float)
    x, y, z = pr.cell_centre(g, 2, 1, 3)
    assert (x, y) == (2.5, 1.5) and np.isclose(z, 4.0)
    v = pr.Sampler(g, np.array([[x, y, z], [x + 0.4, y - 0.4, z + 0.5]]) / 1e3, "nearest").sample(f)
    assert v[0] == v[1] == 2 + 4 * (1 + 3 * 3)
    assert np.isclose(pr.Sampler(g, np.array([[x, y, z]]) / 1e3).sample(f)[0], v[0])
    with pytest.raises(IndexError):
        pr.cell_centre(g, 4, 0, 0)
    with pytest.raises(ValueError):
        pr.Sampler(g, np.zeros((1, 3)), "cubic")


def test_sampler_ignores_nan_in_zero_weight_corners_and_checks_size():
    g = _grid()
    f = np.ones(g.n_cells)
    f[0] = np.nan
    x, y, z = pr.cell_centre(g, 3, 2, 4)
    assert pr.Sampler(g, np.array([[x, y, z]]) / 1e3).sample(f)[0] == 1.0
    with pytest.raises(ValueError):
        pr.Sampler(g, np.zeros((1, 3))).sample(np.ones(3))


def test_single_cell_axis():
    g = StructuredGrid(1, 1, 3, np.array([0.5e-3]), np.array([0.5e-3]), np.array([0.5e-3, 1.5e-3, 2.5e-3]), "points",
                       np.array([0, 1e-3]), np.array([0, 1e-3]), np.array([0, 1e-3, 2e-3, 3e-3]))
    v = pr.Sampler(g, np.array([[0.2, 0.9, 2.0]]) / 1e3).sample(np.array([0.0, 10.0, 20.0]))
    assert np.isclose(v[0], 15.0)


# -- geometry helpers ----------------------------------------------------------------------------------

def test_presets_and_beam_point():
    g = _grid()
    assert pr.surface_y(g) == 0.0
    assert pr.beam_point(g, 1e-3, 2.5e-3) == (1.0, 0.0, 2.5)
    assert pr.beam_point(g, None, None) == (2.0, 0.0, 3.5)
    p0, p1 = pr.preset_line("depth", g, 1e-3, 2.5e-3)
    assert p0 == (1.0, 0.0, 2.5) and p1 == (1.0, 3.0, 2.5)
    assert pr.preset_line("transverse", g, 1e-3, 2.5e-3) == ((0.0, 0.0, 2.5), (4.0, 0.0, 2.5))
    assert pr.preset_line("axis", g, 1e-3, 2.5e-3) == ((1.0, 0.0, 0.0), (1.0, 0.0, 7.0))
    with pytest.raises(ValueError):
        pr.preset_line("spiral", g, 0, 0)


def test_line_points_and_default_samples():
    pts, d = pr.line_points((0, 0, 0), (3, 4, 0), 6)
    assert pts.shape == (6, 3) and np.isclose(d[-1], 5.0) and np.allclose(pts[-1], (3, 4, 0))
    assert pr.line_points((0, 0, 0), (1, 0, 0), 1)[0].shape[0] == 2
    g = _grid()
    # along x across 4 cells: 3 interior faces -> 2 * (3 + 1)
    assert pr.default_samples(g, (0.1, 1.5, 1.0), (3.9, 1.5, 1.0)) == 8
    assert pr.default_samples(g, (1, 1, 1), (1, 1, 1)) == 2


def test_select_times():
    names = ["0", "0.001", "0.002", "0.003", "0.004"]
    assert pr.select_times(names) == names
    assert pr.select_times(names, "0.001", "0.003") == names[1:4]
    assert pr.select_times(names, "0.003", "0.001") == names[1:4]
    assert pr.select_times(names, None, None, 2) == ["0", "0.002", "0.004"]
    assert pr.select_times(names, "0", "0.003", 2) == ["0", "0.002", "0.003"]       # the last is kept
    assert pr.select_times([]) == []


# -- thermal metrics --------------------------------------------------------------------------------------

def test_thermal_metrics():
    t = [0, 1, 2, 3, 4, 5]
    v = [300, 1500, 2000, 1073, 773, 400]                  # peak at t = 2; 1073 at t = 3; 773 at t = 4
    m = pr.thermal_metrics(t, v, 1670.0)
    assert m.peak == 2000 and m.t_peak == 2
    assert np.isclose(m.t85, 1.0)
    # above 1670: rising 1500 -> 2000 crosses at 1 + 170/500 = 1.34; falling 2000 -> 1073 crosses at 2 + 330/927
    assert np.isclose(m.time_above, (2 + 330 / 927) - (1 + 170 / 500))
    assert pr.thermal_metrics(t, [300, 500, 900, 800, 600, 400], 1670.0).t85 is None       # never above 1073 K
    assert pr.thermal_metrics(t, [300, 500, 1500, 1200, 1100, 1080], 1670.0).t85 is None    # ends before 773 K
    assert pr.thermal_metrics(t, [300, 500, 900, 800, 600, 400], 1670.0).time_above == 0.0
    assert pr.thermal_metrics(t, v, None).time_above is None
    e = pr.thermal_metrics([], [], 1670.0)
    assert e.peak is None and e.t85 is None
    g = pr.thermal_metrics([0, 1, 2], [None, 1500.0, None], 1000.0)
    assert g.peak == 1500.0 and g.time_above == 0.0


# -- series over a case ---------------------------------------------------------------------------------------

NAMES = ["0", "0.001", "0.002", "0.003"]


@pytest.fixture
def case(tmp_path):
    g = _grid()
    d = tmp_path / "case"
    base = _linear(g)
    for k, n in enumerate(NAMES):
        (d / n).mkdir(parents=True)
        write_ascii_field(d / n / "Temperature", (base + 100.0 * k).tolist())
        alpha = np.where(np.arange(g.n_cells) % 2 == 0, 1.0, 0.0)             # half the cells are metal
        eps = np.where(np.arange(g.n_cells) % 4 == 0, 1.0 * (k > 0), 0.0)      # a quarter of them molten after t = 0
        write_ascii_field(d / n / "alpha.phase1", alpha.tolist())
        write_ascii_field(d / n / "epsilon1", eps.tolist())
        if k > 0:                                                              # not written at t = 0
            write_ascii_field(d / n / "Qv", np.full(g.n_cells, float(k)).tolist())
    return d


def test_probe_traces_values_skipped_times_and_cache(case, monkeypatch):
    g = _grid()
    pipe = derived.Pipeline()
    pts = [(1.3, 0.9, 2.2), (2.5, 1.5, 4.0)]
    prog = [0]
    tr, bad = pr.probe_traces(case, g, pts, ["Temperature", "Qv"], NAMES, pipe=pipe, progress=prog,
                              units_of=lambda f: {"Temperature": "K"}.get(f, ""))
    assert bad == 0 and prog[0] == len(NAMES) * 2
    byname = {t.name: t for t in tr}
    assert set(byname) == {"P1: Temperature", "P2: Temperature", "P1: Qv", "P2: Qv"}
    t1 = byname["P1: Temperature"]
    assert t1.unit == "K" and t1.x == [0.0, 0.001, 0.002, 0.003]
    assert np.allclose(t1.values, [10 * 1.3 + 20 * 0.9 + 30 * 2.2 + 100.0 * k for k in range(4)])
    q = byname["P2: Qv"]
    assert q.x == [0.001, 0.002, 0.003] and np.allclose(q.values, [1, 2, 3])        # t = 0 skipped
    # second call: everything cached, no field is read
    calls = []
    real = derived.read_values
    monkeypatch.setattr(derived, "read_values", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    pr.probe_traces(case, g, pts, ["Temperature"], NAMES, pipe=pipe)
    assert calls == []
    # a new point reads again (once per time)
    pr.probe_traces(case, g, pts + [(1.0, 1.0, 1.0)], ["Temperature"], NAMES, pipe=pipe)
    assert len(calls) == len(NAMES)
    # nearest cell gives the cell's value
    near, _ = pr.probe_traces(case, g, [pr.cell_centre(g, 1, 1, 1)], ["Temperature"], ["0"], mode="nearest", pipe=pipe)
    assert np.isclose(near[0].values[0], _linear(g)[1 + 4 * (1 + 3 * 1)])


def test_probe_cache_follows_file_changes(case):
    g = _grid()
    pipe = derived.Pipeline()
    a, _ = pr.probe_traces(case, g, [(1.5, 1.5, 3.0)], ["Temperature"], ["0.003"], pipe=pipe)
    write_ascii_field(case / "0.003" / "Temperature", np.full(g.n_cells, 7.0).tolist())
    b, _ = pr.probe_traces(case, g, [(1.5, 1.5, 3.0)], ["Temperature"], ["0.003"], pipe=pipe)
    assert np.isclose(b[0].values[0], 7.0) and not np.isclose(a[0].values[0], 7.0)


def test_probe_cancel_and_unreadable_time(case):
    g = _grid()
    pipe = derived.Pipeline()
    ev = threading.Event()
    ev.set()
    tr, _ = pr.probe_traces(case, g, [(1, 1, 1)], ["Temperature"], NAMES, pipe=pipe, cancel=ev)
    assert tr[0].x == []
    (case / "0.002" / "Temperature").write_text("garbage")
    tr, bad = pr.probe_traces(case, g, [(1, 1, 2)], ["Temperature"], NAMES, pipe=pipe)
    assert bad == 1 and tr[0].x == [0.0, 0.001, 0.003]


def test_line_traces(case):
    g = _grid()
    pipe = derived.Pipeline()
    tr, bad = pr.line_traces(case, g, (0.5, 0.5, 1.0), (3.5, 2.5, 5.0), 9, ["Temperature"], ["0", "0.002"], pipe=pipe,
                             units_of=lambda f: "K")
    assert bad == 0 and [t.name for t in tr] == ["Temperature at 0 s", "Temperature at 0.002 s"]
    pts, dist = pr.line_points((0.5, 0.5, 1.0), (3.5, 2.5, 5.0), 9)
    want = 10 * pts[:, 0] + 20 * pts[:, 1] + 30 * pts[:, 2]
    assert np.allclose(tr[0].values, want) and np.allclose(tr[0].x, dist)
    assert np.allclose(tr[1].values, want + 200.0)
    text = pr.line_csv(tr, (0.5, 0.5, 1.0), (3.5, 2.5, 5.0), comment="case")
    rows = list(csv.reader(io.StringIO(text.split("\n", 1)[1])))
    assert rows[0][:4] == ["distance [mm]", "x [mm]", "y [mm]", "z [mm]"] and len(rows) == 10
    assert np.isclose(float(rows[-1][2]), 2.5)


def test_integral_traces(case, monkeypatch):
    g = _grid()
    pipe = derived.Pipeline()
    regions = ["All cells", "Metal", "Molten metal"]
    tr, bad = pr.integral_traces(case, g, regions, ["Qv"], ["volume"], NAMES, pipe=pipe)
    assert bad == 0
    by = {t.meta["region"]: t for t in tr}
    cell_mm3 = 1.0 * 1.0 * np.diff(g.edges("z") * 1e3)                          # per z layer: 12 cells of 1 x 1 x dz
    total = float(12 * cell_mm3.sum())
    assert np.allclose(by["All cells"].values, total) and by["All cells"].unit == "mm³"
    # volume-only plots read no fields besides the region's: the Qv file is not needed at t = 0
    assert by["Metal"].x == [0.0, 0.001, 0.002, 0.003]
    mol = by["Molten metal"].values
    assert mol[0] == 0.0 and mol[1] > 0.0 and mol[1] < by["Metal"].values[1]
    # Qv is not written at t = 0: that time is skipped; the field quantities of the whole domain
    tr, _ = pr.integral_traces(case, g, ["All cells"], ["Qv"], ["integral", "mean", "min", "max"], NAMES, pipe=pipe,
                               units_of=lambda f: "W/m³")
    d = {t.meta["quantity"]: t for t in tr}
    assert d["mean"].x == [0.001, 0.002, 0.003] and np.allclose(d["mean"].values, [1, 2, 3])
    assert np.allclose(d["integral"].values, [total, 2 * total, 3 * total]) and d["integral"].unit == "W/m³·mm³"
    assert d["min"].values == [1.0, 2.0, 3.0] and d["max"].values == [1.0, 2.0, 3.0]
    assert d["mean"].name == "All cells: volume-weighted mean of Qv" and d["integral"].name == "All cells: ∫Qv dV"
    # revisiting reads nothing
    calls = []
    real = derived.read_values
    monkeypatch.setattr(derived, "read_values", lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    pr.integral_traces(case, g, ["All cells"], ["Qv"], ["integral", "mean", "min", "max"], NAMES, pipe=pipe)
    assert calls == []
    # a rewritten file is read again
    write_ascii_field(case / "0.002" / "Qv", np.full(g.n_cells, 9.0).tolist())
    tr, _ = pr.integral_traces(case, g, ["All cells"], ["Qv"], ["mean"], NAMES, pipe=pipe)
    assert np.allclose(tr[0].values, [1, 9, 3])
    with pytest.raises(derived.DerivedError):
        pr.integral_traces(case, g, ["No such region"], ["Qv"], ["mean"], NAMES, pipe=pipe)


def test_region_stats_ignores_non_finite_values():
    s = pr.region_stats(np.array([1.0, np.nan, 3.0, 5.0]), np.array([True, True, True, False]), np.array([1.0, 1, 3, 1]))
    assert s["volume"] == 5.0 and s["integral"] == 10.0 and s["mean"] == 2.5 and s["min"] == 1.0 and s["max"] == 3.0
    e = pr.region_stats(np.ones(2), np.zeros(2, bool), np.ones(2))
    assert e["volume"] == 0.0 and e["mean"] is None and e["min"] is None


def test_traces_csv_union_of_times():
    a = pr.Trace("A: T", "K", [0.0, 0.001], [1.0, 2.0])
    b = pr.Trace("A: Qv", "", [0.001, 0.002], [5.0, None])
    text = pr.traces_csv([a, b], comment="demo\nmore")
    lines = text.splitlines()
    assert lines[0] == "# demo more" and lines[1] == "time [s],time [ms],A: T [K],A: Qv"
    assert lines[2] == "0,0,1," and lines[3] == "0.001,1,2,5" and lines[4] == "0.002,2,,"
    assert pr.traces_csv([]) == ""


# -- view helpers (pure) -------------------------------------------------------------------------------------

def test_view_helpers():
    from gpufv_ui.web import views_probes as vp
    a = pr.Trace("P1: Temperature", "K", [0.0, 0.001, 0.002], [300.0, 2000.0, 1000.0], key="Temperature",
                 meta={"field": "Temperature"})
    b = pr.Trace("P1: Qv", "W/m³", [0.0, 0.001], [1.0, None], key="Qv", meta={"field": "Qv"})
    empty = pr.Trace("P1: none", "", [], [], key="none")
    o = vp.chart_options(False, [a, b, empty], x_name="Simulated time [ms]", x_scale=1e3)
    assert len(o["series"]) == 2 and len(o["yAxis"]) == 2
    assert o["series"][0]["data"][1] == [1.0, 2000.0] and o["series"][1]["data"][1] == [1.0, None]
    n = vp.chart_options(False, [a, b], x_name="t", normalised=True)
    assert len(n["yAxis"]) == 1 and max(d[1] for d in n["series"][0]["data"]) == 1.0
    html = vp.thermal_table([a, b], 1670.0)
    assert "P1: Temperature" in html and "2000" in html and "Qv" not in html and "1670" in html
    assert vp.thermal_table([b], 1670.0) == ""
    assert "Qv" in vp.summary_table([b]) and vp.summary_table([empty]) == ""
    vol = pr.Trace("Metal: region volume", "mm³", [0.0], [1.0], meta={"quantity": "volume", "region": "Metal"})
    mean = pr.Trace("Metal: mean", "K", [0.0], [1.0], meta={"quantity": "mean", "field": "Temperature"})
    assert vp.integral_axis_key(vol, False) == "Region volume" and vp.integral_axis_key(mean, False) == "Temperature"
    assert vp.integral_axis_key(mean, True) == "Metal: mean"
    assert vp.parse_floats(["1", " 2,5 ", "-3e-2"]) == [1.0, 2.5, -0.03]
    assert vp.parse_floats(["1", ""]) is None and vp.parse_floats(["nan"]) is None and vp.parse_floats(["inf"]) is None

def test_measure_series():
    from gpufv_ui.adapter import volume as vo
    from gpufv_ui.web import charts
    assert charts.measure_series({}) == []
    pend = charts.measure_series({"marks": [[1, 2]]})              # a point picked: dots only, no label
    assert [s["type"] for s in pend] == ["scatter", "scatter"] and pend[1]["data"] == [[1.0, 2.0]]
    d = charts.measure_series(vo.make_measure("dist", [[1, 2], [4, 6]]), "1: 5 mm", dark=True)
    assert [s["type"] for s in d] == ["line", "line", "scatter", "scatter", "scatter"]
    assert d[1]["data"] == [[1.0, 2.0], [4.0, 6.0]] and d[4]["data"][0]["value"] == [2.5, 4.0]
    assert d[4]["data"][0]["label"]["formatter"] == "1: 5 mm"
    both = charts.measure_labels([([0, 0], "1: R 0.3 mm"), ([0.1, 0], "2: R 0.35 mm")])
    assert len(both) == 1 and [q["label"]["formatter"] for q in both[0]["data"]] == ["1: R 0.3 mm", "2: R 0.35 mm"]
    assert charts.measure_labels([]) == []
    # two concentric radii dragged the same way: labels 3 px apart at 100 px/mm, the 2nd moves up a line;
    # one far away stays; a 3rd on the same spot goes up two lines
    items = [([0.3, 1.0], "1: R 0.3 mm (Ø 0.6 mm)"), ([0.33, 1.0], "2: R 0.33 mm (Ø 0.66 mm)"),
             ([3.0, 1.0], "3: R 3 mm (Ø 6 mm)"), ([0.31, 1.0], "4: R 0.31 mm (Ø 0.62 mm)")]
    dy = charts.label_offsets(items, 100.0)
    assert dy[0] == 0 and dy[1] == charts.LABEL_H_PX + 2 and dy[2] == 0 and dy[3] == 2 * (charts.LABEL_H_PX + 2)
    lab = charts.measure_labels(items, px_per_unit=100.0)[0]["data"]
    assert [q["label"]["offset"] for q in lab] == [[0, -d] for d in dy]
    r = charts.measure_series(vo.make_measure("arc", [[1, 0], [0, 1], [-1, 0]]), "2: R 1 mm")
    rings = [s for s in r if s["type"] == "line"]
    assert len(rings) == 4 and len(rings[1]["data"]) == 73                 # circle (closed) + radius line, 2 each
    assert r[-1]["data"][0]["value"] == [1.0, 0.0]         # label on the circle (concentric ones apart)
