"""MELTING/HS_Q_profile (gpuFV's beam power curve): shape -> points, gpuFV's linear/clamped Q(t), energy,
validation, the dictionary round trip, and the laser-off time of cooling mode."""

import math

import pytest

from gpufv_ui.adapter import cooling as co
from gpufv_ui.adapter import power_curve as pc
from gpufv_ui.adapter.foamdict import FoamDict

MELT = {"HS_Q": 1500.0, "Q_ramp_rate": 1e12, "tshift": 0.17, "HS_velocity": 0.1, "HS_lg": 0.0, "HS_a": 3e-4}


def test_shape_points_ramped_and_instant():
    assert pc.Shape(0.0, 0.005, 1500, 0.17, 0.002).points() == [(0.0, 0), (0.005, 1500), (0.17, 1500),
                                                                 (0.172, 0)]
    pts = pc.Shape(0.001, 0.0, 800, 0.1, 0.0).points()              # instant both ways: 1 µs ramps
    assert pts == [(0.001, 0), (0.001 + pc.INSTANT, 800), (0.1, 800), (0.1 + pc.INSTANT, 0)]
    assert all(b[0] > a[0] for a, b in zip(pts, pts[1:]))
    assert pc.shape_of(pts) == pc.Shape(0.001, 0.0, 800, 0.1, 0.0)
    assert pc.shape_of([(0, 0), (0.01, 100), (0.02, 50), (0.03, 0)]) is None       # custom


def test_q_at_is_linear_clamped_and_clipped():
    p = [(0.01, 200.0), (0.02, 1000.0), (0.03, -100.0)]
    assert pc.q_at(p, 0.0) == 200.0                                  # before the first point: its value
    assert pc.q_at(p, 0.015) == pytest.approx(600.0)
    assert pc.q_at(p, 0.05) == 0.0                                   # after the last: the last value, clipped
    assert pc.q_at(p, 0.029) == pytest.approx(0.0) or pc.q_at(p, 0.029) >= 0


def test_energy_of_a_trapezoid_and_clipping():
    p = pc.Shape(0.0, 0.005, 1500, 0.17, 0.002).points()
    assert pc.energy(p, 0.5) == pytest.approx(1500 * (0.17 - 0.005) + 0.5 * 1500 * (0.005 + 0.002))
    assert pc.energy(p, 0.0025) == pytest.approx(0.5 * 750 * 0.0025)  # part of the ramp up
    assert pc.energy([(0, 100.0), (1, -100.0)], 1.0) == pytest.approx(25.0)   # negative half clipped
    assert pc.energy([(0.1, 50.0), (0.2, 50.0)], 0.3) == pytest.approx(15.0)  # clamped ends hold the value


def test_validation_messages():
    assert pc.validate([(0, 0)]).errors == ["the curve needs at least 2 points"]
    c = pc.validate([(0, 0), (0.01, 5), (0.01, -1)])
    assert any("strictly increase" in e for e in c.errors) and any("< 0" in e for e in c.errors)
    w = pc.validate([(0.001, 100), (0.01, 500)], end_time=0.8, start_time=0.0).warnings
    assert any("stays at 500 W to the end" in x for x in w) and any("after the start time" in x for x in w)
    assert pc.validate(pc.Shape(0, 0.005, 1500, 0.17, 0).points(), 0.8, 0.0) == pc.Check()


def test_parse_forms_and_power_end():
    pts = [(0, 0), (0.005, 1500), (0.17, 1500), (0.172, 0)]
    assert pc.parse(pc.format_table(pts)) == ("table", pts)
    multi = "table\n(\n    (0      0)   // start\n    (0.005  1500)\n    (0.17   1500)\n    (0.172  0)\n)"
    assert pc.parse(multi) == ("table", pts)
    assert pc.parse("table 4((0 0)(0.005 1500)(0.17 1500)(0.172 0))") == ("table", pts)    # OpenFOAM's write
    assert pc.parse("{ type table; values ((0 0) (0.005 1500) (0.17 1500) (0.172 0)); }") == ("table", pts)
    assert pc.parse("constant 700") == ("constant", [(0.0, 700.0)])
    assert pc.parse("sine { amplitude 3; }")[0] == "other"
    assert pc.parse(None) is None
    assert pc.power_end(pts) == 0.172
    assert pc.power_end([(0, 10), (0.1, 0), (0.2, 0)]) == 0.1
    assert pc.power_end([(0, 10), (0.1, 0), (0.2, 5)]) is None
    assert pc.parse_csv("time [ms], Q [W]\n0, 0\n5;1500\n170\t1500\n172 0\n") == pts


FV = """FoamFile { format ascii; class dictionary; object fvSolution; }
MELTING
{
    HS_Q            1500;
    HS_Q_profile    table
    (
        (0      0)        // ramp up
        (0.005  1500)
        (0.17   1500)
        (0.172  0)
    );
    tshift          0.17;
}
"""


def test_foamdict_reads_writes_and_removes_the_entry():
    d = FoamDict(FV)
    assert pc.parse(co.profile_text(d)) == ("table", [(0, 0), (0.005, 1500), (0.17, 1500), (0.172, 0)])
    assert d.get_float("MELTING/tshift") == 0.17                     # the entries after it still parse
    new = pc.format_table(pc.Shape(0, 0.002, 1200, 0.1, 0).points())
    d.set(pc.PATH, new)
    d2 = FoamDict(d.text)
    assert pc.parse(co.profile_text(d2))[1] == pc.Shape(0, 0.002, 1200, 0.1, 0).points()
    assert d2.get_float("MELTING/HS_Q") == 1500 and d2.get_float("MELTING/tshift") == 0.17
    assert "-        (0.005  1500)" in d.diff() and "+    HS_Q_profile    table ((0 0)" in d.diff()
    assert d2.remove(pc.PATH) and d2.find(pc.PATH) is None and d2.get_float("MELTING/tshift") == 0.17
    d3 = FoamDict(FV.replace("    HS_Q_profile    table\n    (\n        (0      0)        // ramp up\n"
                             "        (0.005  1500)\n        (0.17   1500)\n        (0.172  0)\n    );\n", ""))
    d3.set(pc.PATH, new)                                             # added when missing
    assert pc.parse(co.profile_text(FoamDict(d3.text)))[0] == "table"


def test_laser_off_with_a_profile():
    z = (0.0, 0.1)                                                   # the beam leaves at ~1 s
    old = co.laser_off(MELT, 0.8, z)
    assert math.isclose(old.t_off, 0.17 + 1500 / 1e12) and "instantaneous" in old.rule
    ends = co.laser_off(MELT, 0.8, z, profile=("table", [(0, 0), (0.005, 1500), (0.1, 1500), (0.102, 0)]))
    assert ends.t_off == 0.102 and ends.rule == "power curve ends at 0.102 s"
    on = co.laser_off(MELT, 2.0, z, profile=("table", [(0, 0), (0.005, 1500)]))
    assert on.t_off == pytest.approx((0.1 + 3 * 3e-4) / 0.1) and "beam exits" in on.rule
    late = co.laser_off(MELT, 0.8, (0.0, 1.0), profile=("table", [(0, 0), (0.005, 1500)]))
    assert late.t_off is None and "remains on until endTime" in late.rule        # the beam leaves after endTime
    never = co.laser_off(MELT, 0.8, None, profile=("table", [(0, 0), (0.005, 1500)]))
    assert never.t_off is None and "does not end at 0" in never.rule
    assert co.laser_off(MELT, 0.8, z, profile=None).t_off == old.t_off
