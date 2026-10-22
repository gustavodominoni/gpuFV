"""adapter/derived.py: temporal statistics, ddt, regions, the pipeline file and templates."""

import numpy as np
import pytest

from gpufv_ui.adapter import derived as dv

HDR = "FoamFile\n{{\n    format ascii;\n    class volScalarField;\n    object {name};\n}}\n"


def _field(path, vals):
    body = "\n".join(repr(float(v)) for v in vals)
    path.write_text(HDR.format(name=path.name) + f"internalField nonuniform List<scalar> {len(vals)}\n(\n{body}\n);\n"
                    "boundaryField {}\n")


@pytest.fixture
def case(tmp_path):
    """4 cells; T rises linearly 300 -> 1300 over t = 0 .. 1 in cell 0, falls in cell 1; uneven write times."""
    c = tmp_path / "case"
    (c / "system").mkdir(parents=True)
    times = [0.0, 0.1, 0.4, 0.5, 1.0]
    for t in times:
        d = c / (f"{t:g}")
        d.mkdir()
        _field(d / "T", [300 + 1000 * t, 1300 - 1000 * t, 500.0, 300 + 1000 * t * t])
        _field(d / "alpha.phase1", [1.0, 1.0, 0.0, 1.0])
        if t > 0:
            _field(d / "epsilon1", [1.0 if t < 0.5 else 0.0, 0.0, 0.0, 1.0])
    return c


def _item(op, **kw):
    return dv.Item(dv.new_id(), "temporal", f"T_{op}", {"source": "T", "op": op, **kw})


def test_temporal_statistics_exact_for_linear(case, tmp_path):
    pipe = dv.Pipeline()
    cache = tmp_path / "cache"
    get = lambda op, **kw: dv.temporal(case, _item(op, **kw), pipe, 4, cache=cache)
    assert np.allclose(get("max")[:3], [1300, 1300, 500])
    assert np.allclose(get("min")[:3], [300, 300, 500])
    assert np.allclose(get("time_of_max")[:3], [1.0, 0.0, 0.0])
    assert np.allclose(get("integral")[:3], [800, 800, 500])          # ∫(300 + 1000 t) dt over 0..1
    assert np.allclose(get("mean")[:3], [800, 800, 500])
    # f² by the trapezoid rule on the uneven samples: 723333 + 2e6/12 * Σh³ = 749000; minus mean² 640000
    assert get("std")[0] == pytest.approx(np.sqrt(749000 - 640000), rel=1e-6)
    # threshold 1000 K: cell 0 above from t = 0.7, cell 1 until t = 0.3 (linear crossing inside an interval)
    assert np.allclose(get("time_above", threshold=1000.0)[:3], [0.3, 0.3, 0.0])
    fa = get("first_above", threshold=1000.0)
    la = get("last_above", threshold=1000.0)
    assert fa[0] == pytest.approx(0.7) and fa[1] == pytest.approx(0.0) and np.isnan(fa[2])
    assert la[0] == pytest.approx(1.0) and la[1] == pytest.approx(0.3) and np.isnan(la[2])


def test_temporal_range_and_incremental_cache(case, tmp_path):
    pipe = dv.Pipeline()
    cache = tmp_path / "cache"
    it = _item("max", t_to=0.4)
    assert np.allclose(dv.temporal(case, it, pipe, 4, cache=cache)[:2], [700, 1300])
    it2 = _item("integral")
    seen = []
    dv.temporal(case, it2, pipe, 4, progress=lambda k, n: seen.append(k), cache=cache)
    assert seen == [1, 2, 3, 4, 5]
    # a new write: only it is read
    d = case / "1.5"
    d.mkdir()
    _field(d / "T", [1800.0, 0.0, 500.0, 0.0])
    dv._MEM.clear()
    seen.clear()
    v = dv.temporal(case, it2, pipe, 4, progress=lambda k, n: seen.append(k), cache=cache)
    assert seen == [6] and v[0] == pytest.approx(800 + 0.5 * (1300 + 1800) * 0.5)
    assert dv.temporal_status(case, it2, pipe, cache=cache) == (6, 6)
    # a rewritten file invalidates the cached pass
    _field(case / "0.1" / "T", [0.0, 0.0, 0.0, 0.0])
    dv._MEM.clear()
    seen.clear()
    dv.temporal(case, it2, pipe, 4, progress=lambda k, n: seen.append(k), cache=cache)
    assert seen == [1, 2, 3, 4, 5, 6]


def test_ddt_and_availability(case):
    pipe = dv.Pipeline([dv.Item("a", "ddt", "dTdt", {"source": "T"}),
                        dv.Item("b", "ddt", "dTdt_c", {"source": "T", "scheme": "central"})])
    assert np.allclose(dv.read_values(case, "0.4", "dTdt", pipe, 4)[:3], [1000, -1000, 0])
    assert [n for _, n in dv.times_with(case, "dTdt", pipe)] == ["0.1", "0.4", "0.5", "1"]
    assert [n for _, n in dv.times_with(case, "dTdt_c", pipe)] == ["0.1", "0.4", "0.5"]
    with pytest.raises(dv.DerivedError):
        dv.read_values(case, "0", "dTdt", pipe, 4)
    names = dv.field_names(case, "0", ["T", "alpha.phase1"], pipe)
    assert "dTdt" not in names and "dTdt" in dv.field_names(case, "0.4", ["T"], pipe)
    # derived through read_field_any, the hook every view uses
    fd = dv.read_field_any(case / "0.4" / "dTdt", pipe=pipe, n_cells=4)
    assert fd.fmt == "derived" and np.allclose(fd.scalar(4)[:2], [1000, -1000])


def test_regions(case):
    pipe = dv.Pipeline([dv.Item("r", "region", "hot metal", {"conditions": [
        {"field": "alpha.phase1", "op": ">", "value": 0.5}, {"field": "T", "op": ">=", "value": 700}]})])
    assert dv.region_mask(case, "0.4", "Molten metal", pipe, 4).tolist() == [True, False, False, True]
    assert dv.region_mask(case, "0.4", "hot metal", pipe, 4).tolist() == [True, True, False, False]
    assert dv.region_mask(case, "0.4", "All cells", pipe, 4).all()
    any_ = dv.region_mask(case, "0.4", [{"field": "T", "op": "between", "value": 400, "value2": 600},
                                        {"field": "T", "op": ">", "value": 1000}], pipe, 4, combine="any")
    assert any_.tolist() == [False, False, True, True]         # cell 3: 460 K at t = 0.4


def test_region_filter_per_time(case):
    from gpufv_ui.adapter.selection import time_series
    assert dv.outside(case, "0.4", "All cells", 4) is None and dv.region_signature(case, None) is None
    assert dv.outside(case, "0.4", "Molten metal", 4).tolist() == [False, True, True, False]
    assert "epsilon1" in dv.region_signature(case, "Molten metal")
    # each time with its own cells: cell 0 is molten while t < 0.5, cell 3 at every t > 0, cells 1 and 2 never
    pts = time_series(case, "T", ["0.1", "0.4", "0.5", "1"], np.ones(4, bool), np.ones(4), region="Molten metal")
    assert [q.stats.valid for q in pts] == [2, 2, 1, 1]
    assert pts[2].stats.max == pytest.approx(300 + 1000 * 0.25)              # only cell 3 at t = 0.5


def test_validation_and_units():
    pipe = dv.Pipeline([dv.Item("a", "temporal", "Tmax_ui", {"source": "T", "op": "max"})])
    with pytest.raises(dv.DerivedError):
        dv.validate_item(pipe, dv.Item("b", "temporal", "T", {"source": "T", "op": "max"}), ["T"])   # written name
    with pytest.raises(dv.DerivedError):
        dv.validate_item(pipe, dv.Item("b", "temporal", "Tmax_ui", {"source": "T", "op": "max"}), ["T"])
    with pytest.raises(dv.DerivedError):
        dv.validate_item(pipe, dv.Item("b", "temporal", "x1", {"source": "T", "op": "time_above"}), ["T"])
    with pytest.raises(dv.DerivedError):          # circular
        p2 = dv.Pipeline([dv.Item("a", "ddt", "A", {"source": "B"}), dv.Item("b", "ddt", "B", {"source": "T"})])
        dv.validate_item(p2, dv.Item("b", "ddt", "B", {"source": "A"}), ["T"])
    base = {"T": "K"}
    pipe.items += [dv.Item("c", "ddt", "dT", {"source": "T"}),
                   dv.Item("d", "temporal", "tl", {"source": "T", "op": "time_above", "threshold": 1600}),
                   dv.Item("e", "temporal", "iT", {"source": "T", "op": "integral"})]
    assert dv.unit("dT", pipe, base) == "K/s" and dv.unit("tl", pipe, base) == "s"
    assert dv.unit("iT", pipe, base) == "K·s" and dv.unit("Tmax_ui", pipe, base) == "K"


def test_pipeline_file_and_templates(case, tmp_path):
    root = tmp_path / "pipes"
    pipe = dv.Pipeline([dv.Item("a", "temporal", "T_max", {"source": "T", "op": "max"}),
                        dv.Item("b", "ddt", "dUdt", {"source": "U"})])
    dv.save(case, pipe, root)
    assert [i.name for i in dv.load(case, root).items] == ["T_max", "dUdt"]
    dv.save_template("weld", pipe, root / "templates")
    assert dv.templates(root / "templates") == ["weld"]
    other = dv.Pipeline()
    added, notes = dv.apply_template("weld", other, ["T"], root / "templates")
    assert added == 1 and "dUdt" in notes[0] and other.items[0].name == "T_max"
