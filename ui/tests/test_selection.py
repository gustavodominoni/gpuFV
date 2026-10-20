"""Selected-cell post-processing (adapter.selection) and the panel's pure helpers."""

import csv
import io
import threading

import numpy as np
import pytest

from gpufv_ui.adapter import selection as sl
from gpufv_ui.adapter.fields import StructuredGrid
from test_fields import write_ascii_field


def _grid(xe, ye, ze) -> StructuredGrid:
    xe, ye, ze = (np.asarray(e, dtype=float) for e in (xe, ye, ze))
    c = lambda e: (e[:-1] + e[1:]) / 2                 # noqa: E731
    return StructuredGrid(len(xe) - 1, len(ye) - 1, len(ze) - 1, c(xe), c(ye), c(ze), "points", xe, ye, ze)


def uniform() -> StructuredGrid:                       # 4 x 3 x 5 cells of 1 mm
    return _grid(np.linspace(0, 4e-3, 5), np.linspace(0, 3e-3, 4), np.linspace(0, 5e-3, 6))


def graded() -> StructuredGrid:                        # x: coarse - fine - fine - coarse; y graded too
    return _grid([0, 4e-3, 5e-3, 6e-3, 10e-3], [0, 1e-3, 3e-3], [0, 2e-3, 3e-3])


def brute_mask(g, box):
    m = np.zeros(g.n_cells, bool)
    for k in range(g.nz):
        for j in range(g.ny):
            for i in range(g.nx):
                c = (g.xc[i], g.yc[j], g.zc[k])
                m[i + g.nx * (j + g.ny * k)] = all(box.lo[a] - 1e-12 <= c[a] <= box.hi[a] + 1e-12 for a in range(3))
    return m


# -- boxes ------------------------------------------------------------------------------------

def test_box_from_plane_one_layer_and_depth():
    g = uniform()
    # xy: h = x, v = y, normal z; rect in any order
    b = sl.box_from_plane(g, "xy", ((2.5e-3, 0.5e-3), (0.0, 1.5e-3)), None, 2)
    assert b.lo == pytest.approx((0.5e-3, 0.0, 2e-3)) and b.hi == pytest.approx((2.5e-3, 1.5e-3, 3e-3))
    assert sl.box_cells(g, b) == (3, 2, 1)                                     # centres on the edges count
    # zy: h = z, v = y, normal x
    b = sl.box_from_plane(g, "zy", ((0.0, 5e-3), (0.0, 3e-3)), None, 3)
    assert sl.box_cells(g, b) == (1, 3, 5) and b.lo[0] == pytest.approx(3e-3) and b.hi[0] == pytest.approx(4e-3)
    # zx: h = z, v = x, normal y; a depth range over two y layers
    b = sl.box_from_plane(g, "zx", ((1e-3, 3e-3), (0.0, 4e-3)), (2.9e-3, 0.4e-3), 0)
    assert sl.box_cells(g, b) == (4, 3, 2)
    assert b.lo == pytest.approx((0.0, 0.4e-3, 1e-3)) and b.hi == pytest.approx((4e-3, 2.9e-3, 3e-3))
    # index out of range is clamped; a graded layer uses its own edges
    gg = graded()
    b = sl.box_from_plane(gg, "zy", ((0, 3e-3), (0, 3e-3)), None, 99)
    assert (b.lo[0], b.hi[0]) == pytest.approx((6e-3, 10e-3)) and sl.box_cells(gg, b) == (1, 2, 2)
    with pytest.raises(ValueError):
        sl.box_from_plane(g, "yx", ((0, 1), (0, 1)), None, 0)


def test_box_mask_order_and_inclusive_edges():
    g = uniform()
    b = sl.Box((1.5e-3, 0.5e-3, 3.5e-3), (2.5e-3, 0.5e-3, 4.5e-3))     # centres exactly on the faces
    m = sl.box_mask(g, b)
    assert m.shape == (g.n_cells,) and m.dtype == bool
    idx = [i + 4 * (j + 3 * k) for k in (3, 4) for j in (0,) for i in (1, 2)]   # x fastest, then y, then z
    assert np.flatnonzero(m).tolist() == idx
    assert np.array_equal(m, brute_mask(g, b))
    assert np.array_equal(g.as_3d(m)[3:5, 0:1, 1:3], np.ones((2, 1, 2), bool))
    assert not sl.box_mask(g, sl.Box((9, 9, 9), (10, 10, 10))).any()


# -- statistics ---------------------------------------------------------------------------------

def test_stats_against_brute_force():
    g = uniform()
    rng = np.random.default_rng(1)
    v = rng.normal(1000, 200, g.n_cells)
    v[13] = np.nan                                                             # i 1, j 0, k 1: inside
    b = sl.Box((0.6e-3, 0.0, 1e-3), (3.4e-3, 2.5e-3, 4e-3))
    m = sl.box_mask(g, b)
    vols = g.cell_volumes()
    s = sl.stats(v, m, vols, grid=g)
    ok = m & np.isfinite(v)
    assert s.cells == m.sum() and s.valid == ok.sum() == m.sum() - 1 == 2 * 3 * 3 - 1
    assert s.volume_mm3 == pytest.approx(m.sum() * 1.0)                         # 1 mm³ cells
    x = v[ok]
    assert (s.min, s.max, s.mean, s.std) == pytest.approx((x.min(), x.max(), x.mean(), x.std()))
    assert s.wmean == pytest.approx(x.mean())                                  # uniform: same as the plain mean
    i = int(np.flatnonzero(ok)[x.argmax()])
    assert s.max_at == pytest.approx((g.xc[i % 4] * 1e3, g.yc[(i // 4) % 3] * 1e3, g.zc[i // 12] * 1e3))
    a = sl.above(v, m, vols, 1100.0)
    assert a.cells == int((x > 1100).sum()) and a.volume_mm3 == pytest.approx(a.cells * 1.0)
    assert a.fraction == pytest.approx(a.cells / ok.sum())


def test_volume_weighted_on_graded_grid():
    g = graded()
    v = np.arange(g.n_cells, dtype=float)              # row 0: 0..3, row 1: 4..7 (z layer 0); +8 in layer 1
    m = np.ones(g.n_cells, bool)
    w = g.cell_volumes().ravel()
    s = sl.stats(v, m, w, grid=g)
    assert s.volume_mm3 == pytest.approx(10 * 3 * 3)                          # true volume, not n x mean
    assert s.wmean == pytest.approx((v * w).sum() / w.sum()) and s.wmean != pytest.approx(s.mean)
    assert s.wstd == pytest.approx(np.sqrt(((v - s.wmean) ** 2 * w).sum() / w.sum()))
    # the two fine cells of row 0, layer 0
    m2 = np.zeros(g.n_cells, bool)
    m2[[1, 2]] = True
    assert sl.stats(v, m2, w).volume_mm3 == pytest.approx(2 * 1 * 1 * 2)


def test_exclude_nan_and_empty():
    g = uniform()
    v = np.full(g.n_cells, 5.0)
    v[0] = 100.0
    m = np.zeros(g.n_cells, bool)
    m[:4] = True
    gas = np.zeros(g.n_cells, bool)
    gas[0] = True
    s = sl.stats(v, m, g.cell_volumes(), gas)
    assert (s.cells, s.excluded, s.max, s.volume_mm3) == (3, 1, 5.0, pytest.approx(3.0))
    # all excluded or NaN, and an empty selection: no values, no errors
    v2 = np.full(g.n_cells, np.nan)
    s = sl.stats(v2, m, g.cell_volumes(), grid=g)
    assert s.cells == 4 and s.valid == 0 and s.min is None and s.wmean is None and s.max_at is None
    e = np.zeros(g.n_cells, bool)
    s = sl.stats(v, e, g.cell_volumes(), grid=g)
    assert s.cells == 0 and s.volume_mm3 == 0 and s.mean is None
    a = sl.above(v, e, g.cell_volumes(), 1.0)
    assert a.cells == 0 and a.fraction is None
    h = sl.histogram(v, e, g.cell_volumes())
    assert h.edges.size == 0 and h.counts.size == 0
    c, p = sl.profile(g, v, e, "z")
    assert c.size == 0 and p.size == 0
    with pytest.raises(ValueError):
        sl.stats(v[:5], m, g.cell_volumes())


def test_histogram_weights():
    g = graded()
    v = np.zeros(g.n_cells)
    v[[0, 3]] = 10.0                                   # the two coarse cells of row 0 (8 grid units³ each x 1e-9)
    m = np.ones(g.n_cells, bool)
    w = g.cell_volumes().ravel()
    h = sl.histogram(v, m, w, bins=2, vol_scale=1.0)
    assert h.edges.tolist() == [0, 5, 10] and h.counts.tolist() == [g.n_cells - 2, 2]
    assert h.volume_mm3.tolist() == pytest.approx([w.sum() - w[0] - w[3], w[0] + w[3]])
    assert h.volume_mm3.sum() == pytest.approx(w.sum())
    # a constant field: one finite bin around it
    h = sl.histogram(np.ones(g.n_cells), m, w, bins=3)
    assert h.counts.sum() == g.n_cells and np.all(np.isfinite(h.edges))


def test_profile_mean_max_min():
    g = graded()
    v = np.arange(g.n_cells, dtype=float)
    m = np.ones(g.n_cells, bool)
    w = g.cell_volumes()
    c, mean = sl.profile(g, v, m, "x", "mean")
    assert c.tolist() == pytest.approx([2, 4.5, 5.5, 8])                      # mm
    v3 = g.as_3d(v)
    for i in range(4):
        assert mean[i] == pytest.approx((v3[:, :, i] * w[:, :, i]).sum() / w[:, :, i].sum())
    assert sl.profile(g, v, m, "z", "max")[1].tolist() == [7, 15]
    assert sl.profile(g, v, m, "y", "min")[1].tolist() == [0, 4]
    # rows outside the selection are dropped; a row of NaN gives NaN
    sel = sl.box_mask(g, sl.Box((0, 0, 0), (10e-3, 3e-3, 2e-3)))             # z layer 0 only
    vn = v.copy()
    vn[4:8] = np.nan                                                           # y row 1 of layer 0
    c, p = sl.profile(g, vn, sel, "y", "mean")
    assert c.tolist() == pytest.approx([0.5, 2.0]) and p[0] == pytest.approx((v[:4] * w[0, 0]).sum() / w[0, 0].sum())
    assert np.isnan(p[1])
    with pytest.raises(ValueError):
        sl.profile(g, v, m, "q")


def test_metal_temperatures(tmp_path, fix):
    (tmp_path / "constant").mkdir()
    (tmp_path / "constant" / "physicalProperties.phase1").write_bytes((fix / "physicalProperties.phase1").read_bytes())
    assert sl.metal_temperatures(tmp_path) == {"Tsolidus": 1878.0, "Tliquidus": 1933.0}
    (tmp_path / "constant" / "physicalProperties.phase1").write_text("Tsolidus [0 0 0 1 0 0 0] 1700;\n")
    assert sl.metal_temperatures(tmp_path) == {"Tsolidus": 1700.0}
    assert sl.metal_temperatures(tmp_path / "nope") == {}


# -- over time --------------------------------------------------------------------------------------

def test_time_series_on_a_tiny_case(tmp_path, cfg):
    g = uniform()
    case = tmp_path / "case"
    names = ["0", "0.001", "0.002"]
    for k, n in enumerate(names):
        d = case / n
        d.mkdir(parents=True)
        T = np.full(g.n_cells, 300.0 + 1000 * k)
        T[5] = 3000.0 + k
        alpha = np.ones(g.n_cells)
        alpha[0] = 0.0                                                         # gas cell
        write_ascii_field(d / "Temperature", T.tolist())
        write_ascii_field(d / "alpha.phase1", alpha.tolist())
    (case / "0.003").mkdir()                                                   # no field written
    m = sl.box_mask(g, sl.Box((0, 0, 0), (4e-3, 2e-3, 1e-3)))                  # cells 0..7 (y rows 0, 1 of layer 0)
    assert np.flatnonzero(m).tolist() == list(range(8))
    w = g.cell_volumes()
    prog = [0]
    pts = sl.time_series(case, "Temperature", names + ["0.003"], m, w, cfg, thresholds=(1000.0, 2000.0),
                         exclude_gas=True, grid=g, progress=prog)
    assert prog[0] == 4 and [p.time for p in pts] == [0, 0.001, 0.002, 0.003]
    assert pts[3].error and pts[3].stats is None and not any(p.error for p in pts[:3]), pts[0].error
    s0, s2 = pts[0].stats, pts[2].stats
    assert s0.cells == 7 and s0.excluded == 1 and s0.max == 3000.0 and s2.max == 3002.0 and s2.min == 2300.0
    assert s0.max_at == pytest.approx((1.5, 1.5, 0.5))
    assert [a.cells for a in pts[1].above] == [7, 1] and pts[1].above[0].volume_mm3 == pytest.approx(7.0)
    # cancel: stops before the next time, keeps the ones done
    ev = threading.Event()
    ev.set()
    assert sl.time_series(case, "Temperature", names, m, w, cfg, cancel=ev) == []


# -- the panel's pure helpers ----------------------------------------------------------------------

def test_panel_helpers():
    from gpufv_ui.web import selection_panel as sp
    assert callable(sp.selection_panel)
    g = graded()
    v = np.arange(g.n_cells, dtype=float)
    m = np.ones(g.n_cells, bool)
    w = g.cell_volumes()
    h = sl.histogram(v, m, w, bins=4)
    rows = list(csv.reader(io.StringIO(sp.histogram_csv(h, "T", "K", "mm³"))))
    assert rows[0] == ["T bin low [K]", "T bin high [K]", "volume [mm³]", "cells"] and len(rows) == 5
    assert sum(int(r[3]) for r in rows[1:]) == g.n_cells
    assert sp.csv_text(["a", "b"], [[1.0, None], [float("nan"), 2]]) == "a,b\n1,\n,2\n"
    o = sp.hist_options(True, h, field="T", unit="K", vol_unit="mm³")
    assert o["series"][0]["type"] == "bar" and len(o["xAxis"]["data"]) == 4 and ":formatter" in o["tooltip"]
    assert sum(d["cells"] for d in o["series"][0]["data"]) == g.n_cells
    c, prof = None, {}
    for k in sp.HOWS:
        c, prof[k] = sl.profile(g, v, m, "x", k)
    txt = sp.profile_csv("x", "mm", c, prof, "T", "K")
    assert txt.splitlines()[0] == "x [mm],T mean (volume-weighted) [K],T max [K],T min [K]" and len(txt.splitlines()) == 5
    po = sp.profile_options(False, c, prof, ("mean", "max"), axis="x", lunit="mm", field="T", unit="K")
    assert [s["name"] for s in po["series"]] == ["mean (volume-weighted)", "max"] and len(po["series"][0]["data"]) == 4
    s = sl.stats(v, m, w, grid=g)
    pts = [sl.TimePoint(0.001, "0.001", s, [sl.above(v, m, w, 5.0)]), sl.TimePoint(0.002, "0.002", error="x")]
    st = sp.series_csv(pts, "T", "K", "mm³").splitlines()
    assert st[0] == "# T" and "volume above 5 K [mm³]" in st[1] and len(st) == 3
    assert sp.metric_value(pts[0], "above_cells", 5.0) == 10 and sp.metric_value(pts[0], "above_vol", 6.0) is None
    so = sp.series_options(False, pts, "max", None, unit="K", vol_unit="mm³")
    assert so["series"][0]["data"] == [[1.0, 15.0]]
    assert "<table" in sp.stats_html(s, "K", "mm") and "16 cells" in sp.header_text(g, sl.Box((0, 0, 0), (1, 1, 1)), s)


def test_panel_renders_and_computes_history(tmp_path, cfg, fix):
    """The panel in NiceGUI's simulated user: every tab builds, the time history runs in the worker."""
    import asyncio
    from types import SimpleNamespace

    from nicegui import ui
    from nicegui.testing.user_simulation import user_simulation

    from gpufv_ui.web import selection_panel as sp
    g = uniform()
    case = tmp_path / "case"
    (case / "constant").mkdir(parents=True)
    (case / "constant" / "physicalProperties.phase1").write_bytes((fix / "physicalProperties.phase1").read_bytes())
    for k, n in enumerate(["0", "0.001"]):
        (case / n).mkdir()
        write_ascii_field(case / n / "Temperature", np.linspace(300, 2500 + k, g.n_cells).tolist())
        write_ascii_field(case / n / "alpha.phase1", np.ones(g.n_cells).tolist())
    ctx = SimpleNamespace(prefs={}, dark=False, cfg=cfg)
    box = sl.box_from_plane(g, "xy", ((0, 4e-3), (0, 3e-3)), None, 2)
    vals = np.linspace(300, 2501, g.n_cells)

    def root() -> None:
        sp.selection_panel(ctx, case=case, grid=g, box=box, field="Temperature", time_name="0.001", values=vals,
                           unit="K", gas_mask=np.zeros(g.n_cells, bool))

    async def go() -> None:
        async with user_simulation(root) as user:
            await user.open("/")
            await user.should_see("12 cells (4 × 3 × 1)")
            await user.should_see("Tsolidus 1878 K")
            await user.should_see("Volume-weighted histogram", retries=5)
            for t in ("Profile", "Time history"):
                user.find(t).click()
                await user.should_see({"Profile": "along z", "Time history": "Compute over all times"}[t], retries=5)
            user.find("Compute over all times").click()
            for _ in range(50):
                if sp._TS.get(sp._key(case, "Temperature", box, True)):
                    break
                await asyncio.sleep(0.1)
            thrs, pts, note = sp._TS[sp._key(case, "Temperature", box, True)]
            assert thrs == (1878.0, 1933.0) and [p.time for p in pts] == [0.0, 0.001] and not note
            assert not any(p.error for p in pts) and pts[1].stats.cells == 12
            await user.should_see("2 times", retries=10)
    asyncio.run(go())
