"""adapter/volume.py: the 3-D view's filters (extra channels, threshold, contours, ruler)."""

import numpy as np
import pytest

from gpufv_ui.adapter import derived
from gpufv_ui.adapter import volume as vo
from gpufv_ui.adapter.fields import StructuredGrid


def grid(nx=4, ny=3, nz=2):
    xe, ye, ze = np.linspace(0, 4e-3, nx + 1), np.linspace(0, 3e-3, ny + 1), np.linspace(0, 2e-3, nz + 1)
    c = lambda e: 0.5 * (e[1:] + e[:-1])
    return StructuredGrid(nx, ny, nz, c(xe), c(ye), c(ze), "points", xe, ye, ze)


def write_scalar(path, values):
    vals = "\n".join(f"{v:g}" for v in values)
    path.write_text("FoamFile\n{\n    format ascii;\n    class volScalarField;\n    object " + path.name +
                    ";\n}\ndimensions [0 0 0 0 0 0 0];\ninternalField nonuniform List<scalar>\n"
                    f"{len(values)}\n(\n{vals}\n)\n;\nboundaryField\n{{\n}}\n")


def test_quantise_extra_channels_rgba():
    b = np.frombuffer(vo.quantise([0.0, 1.0, 2.0], 0.0, 2.0, hidden=[False, False, True],
                                  extra=[([10.0, 20.0, 30.0], 10.0, 20.0), None]), np.uint8).reshape(-1, 4)
    assert b[:, 0].tolist() == [1, 128, 0] and b[:, 1].tolist() == [255, 255, 0]
    assert b[:, 2].tolist() == [1, 255, 0]          # B: its own range, the same mask
    assert b[:, 3].tolist() == [0, 0, 0]            # A unused
    assert len(vo.quantise([1.0, 2.0], 1, 2, extra=[None, None])) == 4      # no extra field: RG8
    with pytest.raises(ValueError):
        vo.quantise([1.0, 2.0], 1, 2, extra=[([1.0], 0, 1)])


def test_build_volume_extra_header_and_visible():
    g = grid()
    vals = np.arange(g.n_cells, dtype=float)
    hidden = vals < 5
    vol = vo.build_volume(g, vals, vmin=0, vmax=g.n_cells - 1, hidden=hidden, extra=[None, (vals * 2, 0.0, 50.0)])
    assert vol.nch == 4 and len(vol.data) == 4 * g.n_cells and vol.visible == g.n_cells - 5
    assert vol.extra == [None, (0.0, 50.0)]
    assert vo.header(vol)["nch"] == 4
    assert vo.header(vo.build_volume(g, vals, vmin=0, vmax=1))["nch"] == 2


def test_from_unit_inverts_to_unit():
    assert vo.from_unit(0.25, 0.0, 10.0) == pytest.approx(2.5)
    assert vo.from_unit(0.5, 1.0, 1e4, log=True) == pytest.approx(100.0)
    for u in (0.0, 0.3, 1.0):
        assert vo.to_unit(vo.from_unit(u, 300.0, 2000.0), 300.0, 2000.0) == pytest.approx(u)


def test_clean_conditions_and_threshold_spec():
    rows = [{"field": "alpha.phase1", "op": ">", "value": "0.5"},
            {"field": "epsilon1", "op": "between", "value": "0.2", "value2": ""},       # no second value
            {"field": "", "op": ">", "value": "1"},                                      # no field
            {"field": "x", "op": "between", "value": " 2 ", "value2": "1"},
            {"field": "T", "op": "!=", "value": "1"}]                                     # unknown operator
    c = vo.clean_conditions(rows)
    assert c == [{"field": "alpha.phase1", "op": ">", "value": 0.5},
                 {"field": "x", "op": "between", "value": 2.0, "value2": 1.0}]
    assert vo.threshold_spec(False, "Metal", rows) is None
    assert vo.threshold_spec(True, "All cells", []) is None
    s = vo.threshold_spec(True, "All cells", rows, "any")
    assert s == {"region": None, "conditions": c, "combine": "any"}
    assert vo.threshold_spec(True, "Molten metal", [])["region"] == "Molten metal"


def test_threshold_fields_and_keep(tmp_path):
    case = tmp_path / "case"
    t = case / "0.001"
    t.mkdir(parents=True)
    n = 6
    write_scalar(t / "alpha.phase1", [1, 1, 1, 0, 0, 1])
    write_scalar(t / "epsilon1", [0, 1, 1, 1, 0, 0.2])
    pipe = derived.Pipeline()
    spec = vo.threshold_spec(True, "Metal", [{"field": "epsilon1", "op": ">", "value": "0.5"},
                                             {"field": "x", "op": ">", "value": "0"}])
    assert vo.threshold_fields(spec, pipe) == ["epsilon1", "alpha.phase1"]          # coordinates left out
    spec = vo.threshold_spec(True, "Metal", [{"field": "epsilon1", "op": ">", "value": "0.5"}])
    keep = vo.threshold_keep(case, "0.001", spec, pipe, n)
    assert keep.tolist() == [False, True, True, False, False, False]                 # metal and molten
    anyof = vo.threshold_spec(True, None, [{"field": "epsilon1", "op": ">", "value": "0.5"},
                                           {"field": "alpha.phase1", "op": "<", "value": "0.5"}], "any")
    assert vo.threshold_keep(case, "0.001", anyof, pipe, n).tolist() == [False, True, True, True, True, False]
    assert vo.threshold_keep(case, "0.001", None, pipe, n) is None


def test_contour_list_sorts_filters_and_defaults():
    unit = lambda v: (v - 300.0) / 1700.0          # a 300 .. 2000 K colour range
    rows = [{"on": True, "value": "1700", "colour": "#ff0000", "alpha": 0.5},
            {"on": True, "value": "1000", "colour": "", "alpha": None},
            {"on": False, "value": "1200"},                              # off
            {"on": True, "value": ""},                                   # no value
            {"on": True, "value": "2500"},                               # outside the range
            {"on": True, "value": "800", "colour": "red", "alpha": 3}]   # not a hex colour; opacity capped
    c = vo.contour_list(rows, unit)
    assert [round(x["u"], 4) for x in c] == [round(unit(800), 4), round(unit(1000), 4), round(unit(1700), 4)]
    assert c[0]["col"] is None and c[0]["a"] == 1.0
    assert c[1]["col"] is None and c[1]["a"] == 0.85
    assert c[2]["col"] == "#ff0000" and c[2]["a"] == 0.5
    many = [{"on": True, "value": str(400 + 100 * k)} for k in range(10)]
    assert len(vo.contour_list(many, unit)) == vo.MAX_CONTOURS


def test_parse_point_and_measure():
    assert vo.parse_point("1, 2.5, -3") == [1.0, 2.5, -3.0]
    assert vo.parse_point("(1; 2 3)") == [1.0, 2.0, 3.0]
    assert vo.parse_point("1, 2") is None and vo.parse_point("a, b, c") is None and vo.parse_point(None) is None
    m = vo.measure([0, 0, 0], [3, 4, 12])
    assert m["d"] == pytest.approx(13.0) and m["delta"] == [3.0, 4.0, 12.0]
