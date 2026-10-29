"""3-D view probes: point values, sphere / box statistics over the shown cells, beam shifts, series and CSV."""

import csv
import io

import numpy as np
import pytest

from gpufv_ui.adapter import probe3d as p3
from gpufv_ui.adapter.fields import StructuredGrid


def _grid() -> StructuredGrid:                       # 4 x 3 x 5 cells; z graded (0.5 mm .. 2 mm), x and y 1 mm
    xe, ye = np.linspace(0, 4e-3, 5), np.linspace(0, 3e-3, 4)
    ze = np.array([0, 0.5, 1.5, 3.0, 5.0, 7.0]) * 1e-3
    c = lambda e: (e[:-1] + e[1:]) / 2               # noqa: E731
    return StructuredGrid(4, 3, 5, c(xe), c(ye), c(ze), "points", xe, ye, ze)


def _linear(g: StructuredGrid) -> np.ndarray:        # f = 10 x + 20 y + 30 z with x, y, z in mm
    zz, yy, xx = np.meshgrid(g.zc * 1e3, g.yc * 1e3, g.xc * 1e3, indexing="ij")
    return (10 * xx + 20 * yy + 30 * zz).ravel()


def test_probe_validation_dict_round_trip_and_label():
    p = p3.Probe("sphere", [1, 2, 3], r=0.5, follow=True, ref_z=3.0, id=2)
    assert p3.Probe.from_dict(p.to_dict()) == p
    assert p.label() == "P2 sphere R 0.5 mm at (1, 2, 3), with the beam"
    assert p3.Probe("box", [0, 0, 0], b=[1, 1, 1], id=3).label() == "P3 box (0, 0, 0) – (1, 1, 1) mm"
    assert not p3.Probe("point", [0, 0, 0], follow=True).follow          # no beam position: stays put
    for bad in (dict(kind="line", a=[0, 0, 0]), dict(kind="point", a=[0, 0]),
                dict(kind="box", a=[0, 0, 0]), dict(kind="sphere", a=[0, 0, 0], r=0)):
        with pytest.raises(ValueError):
            p3.Probe(**bad)


def test_point_is_trilinear_and_reads_gas_too():
    g = _grid()
    f = _linear(g)
    hidden = np.ones(g.n_cells, bool)                # everything hidden: a point still reads the field
    got = p3.measure(g, p3.Probe("point", [1.3, 0.9, 2.2]), f, hidden)
    assert got["v"] == pytest.approx(10 * 1.3 + 20 * 0.9 + 30 * 2.2)
    shifted = p3.measure(g, p3.Probe("point", [1.3, 0.9, 2.2]), f, None, dz=1.0)
    assert shifted["v"] == pytest.approx(10 * 1.3 + 20 * 0.9 + 30 * 3.2)


def test_box_and_sphere_cells_stats_over_shown_cells():
    g = _grid()
    f = _linear(g)
    box = p3.Probe("box", [0, 0, 0], b=[2, 1, 1.5])               # centres x 0.5, 1.5; y 0.5; z 0.25, 1.0
    idx = p3.region_cells(g, box)
    assert len(idx) == 4
    st = p3.measure(g, box, f)
    vals = f[idx]
    w = g.cell_volumes().reshape(-1)[idx]
    assert st["n"] == 4 and st["min"] == pytest.approx(vals.min()) and st["max"] == pytest.approx(vals.max())
    assert st["mean"] == pytest.approx((vals * w).sum() / w.sum())
    hidden = np.zeros(g.n_cells, bool)
    hidden[idx[f[idx].argmax()]] = True                         # the hottest cell hidden (gas)
    st2 = p3.measure(g, box, f, hidden)
    assert st2["n"] == 3 and st2["max"] < st["max"]
    assert p3.measure(g, box, f, np.ones(g.n_cells, bool)) == {"mean": None, "min": None, "max": None, "n": 0}
    sph = p3.Probe("sphere", [1.5, 1.5, 2.25], r=0.6)             # holds only the centre (1.5, 1.5, 2.25)
    assert list(p3.region_cells(g, sph)) == [1 + 4 * (1 + 3 * 2)]
    tiny = p3.Probe("sphere", [1.4, 1.4, 2.2], r=0.01)            # smaller than a cell: the nearest cell
    assert list(p3.region_cells(g, tiny)) == [1 + 4 * (1 + 3 * 2)]
    assert len(p3.region_cells(g, p3.Probe("sphere", [2, 1.5, 3.5], r=5.0))) == g.n_cells


def test_shifts_follow_the_beam_until_laser_off():
    p = p3.Probe("point", [1, 1, 2.0], follow=True, ref_z=2.0)
    bz = lambda t: 2.0 + 100.0 * t                                # noqa: E731  mm, 0.1 m/s
    assert p3.shifts(p, [0.0, 0.01, 0.02, 0.05], bz, t_off=0.02) == pytest.approx([0, 1, 2, 2])
    assert p3.shifts(p3.Probe("point", [1, 1, 2]), [0.0], bz) is None
    assert p3.shifts(p, [0.0], lambda t: None) == [0.0]


def test_series_js_and_csv():
    g = _grid()
    f = _linear(g)
    pt = p3.Probe("point", [1.3, 0.9, 2.2], id=1)
    bx = p3.Probe("box", [0, 0, 0], b=[2, 1, 1.5], id=2)
    frames = [(0.001, f, None), (0.002, f + 100, None)]
    out = p3.series(g, [pt, bx], frames, [None, [0.0, 0.0]])
    assert out[0].values("v")[1] == pytest.approx(out[0].values("v")[0] + 100)
    assert out[1].values("mean")[1] == pytest.approx(out[1].values("mean")[0] + 100)
    js = out[1].js("#2a78d6")
    assert js["kind"] == "box" and js["colour"] == "#2a78d6" and len(js["max"]) == 2 and "v" not in js
    assert "v" in out[0].js("#000")
    rows = [r for r in csv.reader(io.StringIO(p3.csv_text(out, "T", "K"))) if r and not r[0].startswith("#")]
    assert rows[0] == ["time [s]", "time [ms]", "P1 T [K]", "P2 mean T [K]", "P2 min T [K]", "P2 max T [K]",
                       "P2 cells"]
    assert len(rows) == 3 and rows[2][6] == "4"
