"""Metal-B plate regions in Setup > Geometry & mesh: setFieldsDict add/remove,
cell counts per metal, plate checks, schematic kinds, case generation."""

import itertools

import numpy as np
import pytest

from gpufv_ui.adapter import geometry as geo
from gpufv_ui.adapter import meshgen
from gpufv_ui.web.schematic import domain_svg
from test_meshgen import openfoam_available, source_case, tiny

MM = geo.MM


def sf_of(fix):
    return geo.parse_setfields((fix / "setFieldsDict").read_text())


# -- setFieldsDict: add / remove / defaults ------------------------------------------

def test_render_unchanged_is_byte_identical(fix):
    sf = sf_of(fix)
    assert sf.render({b.index: (b.lo_m, b.hi_m) for b in sf.boxes}) == sf.text
    assert sf.render({}, removed=frozenset(), added=[]) == sf.text


def test_add_metal_b_round_trip(fix):
    sf = sf_of(fix)
    assert not sf.has_metal_b
    new = geo.NewRegion("B", [0.0, 0.001, -1.0], [0.0015, 0.003, 1.0])
    out = geo.parse_setfields(sf.render({b.index: (b.lo_m, b.hi_m) for b in sf.boxes}, added=[new]))
    assert [b.metal for b in out.boxes] == ["A", "B"]
    assert out.has_metal_b and out.defaults_d == {"alpha.phase1": 0.0, "alpha.metalB": 0.0}
    assert out.boxes[1].lo_m == [0.0, 0.001, -1.0] and out.boxes[1].hi_m == [0.0015, 0.003, 1.0]
    assert out.boxes[1].values_d == {"alpha.phase1": 1.0, "alpha.metalB": 1.0}
    assert out.boxes[0].values == sf.boxes[0].values            # the plate keeps its spelling


def test_add_metal_a_with_and_without_two_metals(fix):
    sf = sf_of(fix)
    new = geo.NewRegion("A", [0.0, 0.001, -1.0], [0.001, 0.003, 1.0])
    one = geo.parse_setfields(sf.render({}, added=[new]))
    assert one.boxes[1].values_d == {"alpha.phase1": 1.0} and "alpha.metalB" not in one.text
    two = geo.parse_setfields(sf.render({}, added=[new], two_metals=True))
    assert two.boxes[1].values_d == {"alpha.phase1": 1.0, "alpha.metalB": 0.0}


def test_remove_region(fix):
    sf = sf_of(fix)
    new = geo.NewRegion("A", [0.0, 0.001, -1.0], [0.001, 0.003, 1.0])
    out = geo.parse_setfields(sf.render({}, removed={0}, added=[new]))
    assert len(out.boxes) == 1 and out.boxes[0].lo_m == [0.0, 0.001, -1.0]
    none = geo.parse_setfields(sf.render({}, removed={0}))
    assert none.boxes == [] and none.defaults_d == {"alpha.phase1": 0.0}


def test_dissimilar_reference_round_trip():
    from pathlib import Path
    p = Path.home() / "gpuFV/reference/EB_3D_coarse_dissimilar_0.001/system/setFieldsDict"
    if not p.is_file():
        pytest.skip("reference case not available")
    sf = geo.parse_setfields(p.read_text())
    assert [b.metal for b in sf.boxes] == ["A", "B", "other"]       # alpha.metalB 0.5 is the joint
    assert sf.render({b.index: (b.lo_m, b.hi_m) for b in sf.boxes}) == p.read_text()
    out = geo.parse_setfields(sf.render({}, removed={1, 2}))
    assert [b.metal for b in out.boxes] == ["A"]


# -- cell counts -------------------------------------------------------------------

def brute(lo, hi, n, g, defaults, regions):
    cs = []
    for a in range(3):
        e = geo.axis_edges(lo[a], hi[a], n[a], g[a])
        cs.append((e[:-1] + e[1:]) / 2)
    out = {"alpha.phase1": 0, "alpha.metalB": 0}
    for x, y, z in itertools.product(*cs):
        v = dict(defaults)
        for vals, blo, bhi in regions:
            if all(blo[a] <= c <= bhi[a] for a, c in enumerate((x, y, z))):
                v.update(vals)
        for f in out:
            out[f] += v.get(f, 0.0) > 0.5
    return out


def test_setfields_cells_vs_brute_force():
    lo, hi, n = [-1e-3, 0.0, 0.0], [1e-3, 3e-3, 4e-3], [9, 12, 7]
    g = [1.0, 2.5, ((0.5, 3, 2.0), (0.5, 4, 0.5))]
    defaults = {"alpha.phase1": 0.0, "alpha.metalB": 0.0}
    plate = ({"alpha.phase1": 1.0}, [-85.0, 1e-3, -1.0], [85.0, 3e-3, 1.0])
    b = ({"alpha.phase1": 1.0, "alpha.metalB": 1.0}, [1e-5, 1.2e-3, -1.0], [85.0, 2.9e-3, 2.5e-3])
    a_over = ({"alpha.phase1": 1.0, "alpha.metalB": 0.0}, [0.5e-3, 1.5e-3, 1e-3], [0.8e-3, 2e-3, 2e-3])
    gas = ({"alpha.phase1": 0.0}, [0.0, 2.5e-3, 0.0], [1e-3, 3e-3, 1e-3])
    for regions in ([plate], [plate, b], [plate, b, a_over], [plate, b, a_over, gas], []):
        got = geo.setfields_cells(lo, hi, n, g, defaults, regions)
        assert got == brute(lo, hi, n, g, defaults, regions), len(regions)
    got = geo.setfields_cells(lo, hi, n, g, defaults, [plate, b])
    a_cells, b_cells = geo.metal_split(got)
    assert b_cells == got["alpha.metalB"] > 0 and a_cells + b_cells == got["alpha.phase1"]


def test_metal_b_factor():
    assert geo.metal_b_factor(True, False) == geo.METAL_B_STEP_FACTOR == 1.2
    assert geo.metal_b_factor(True, True) == 1.0         # measured on a case that has metal B
    assert geo.metal_b_factor(False, False) == 1.0


# -- checks ------------------------------------------------------------------------

LO, HI, N, G = [-1.5e-3, 0.0, 0.0], [1.5e-3, 3e-3, 6e-3], [12, 12, 24], [1.0, 1.0, 1.0]
PL_A = ("A", [-85.0, 1e-3, -1.0], [85.0, 3e-3, 1.0])
PL_B = ("B", [0.0, 1e-3, -1.0], [85.0, 3e-3, 1.0])


def texts(checks, level=None):
    return [c.text for c in checks if level is None or c.level == level]


def test_metal_checks_single_metal_is_silent():
    assert geo.metal_checks(LO, HI, N, G, [PL_A], has_props=False) == []


def test_metal_checks_b_without_props_and_props_without_b():
    out = geo.metal_checks(LO, HI, N, G, [PL_A, PL_B], has_props=False)
    assert any("no constant/physicalProperties.metalB" in t for t in texts(out, "warn"))
    out = geo.metal_checks(LO, HI, N, G, [PL_A], has_props=True)
    assert any("no region fills metal B" in t for t in texts(out, "warn"))
    ok = geo.metal_checks(LO, HI, N, G, [PL_A, PL_B], has_props=True)
    assert not texts(ok, "warn") and any(t.startswith("Metal B:") for t in texts(ok, "info"))


def test_metal_checks_thickness_step():
    thin = ("B", [0.0, 1.5e-3, -1.0], [85.0, 3e-3, 1.0])
    out = geo.metal_checks(LO, HI, N, G, [PL_A, thin], has_props=True)
    assert any("different thickness" in t for t in texts(out, "info"))


# -- schematic ---------------------------------------------------------------------

def svg(plates, view="side", **kw):
    args = dict(view=view, lo_mm=[-1.5, 0.0, 0.0], hi_mm=[1.5, 3.0, 6.0], n=N, grading=G, plates_mm=plates,
                width=430, max_height=230)
    args.update(kw)
    return domain_svg(**args)


def test_schematic_kinds_and_legend():
    a = ([-85.0, 1.0, -1.0], [85.0, 3.0, 1.0])
    b = ([0.0, 1.0, -1.0], [85.0, 3.0, 1.0], "B")
    only_a = svg([a])
    assert "var(--gf-metal)" in only_a and "var(--gf-metalB)" not in only_a and "gf-legend" not in only_a
    assert svg([(*a, "A")]) == only_a                           # (lo, hi) is metal A
    both = svg([a, b])
    assert both.index("fill:var(--gf-metal)") < both.index("fill:var(--gf-metalB)")   # drawn in order
    assert 'class="gf-legend"' in both and "metal A" in both and "metal B" in both
    sec = svg([a, b], view="section", width=260, max_height=190)
    assert "fill:var(--gf-metalB)" in sec and "gf-legend" in sec
    # taller by the legend row
    h = lambda s: float(s.split('viewBox="')[1].split('"')[0].split()[3])   # noqa: E731
    assert h(both) > h(only_a)


def test_schematic_gas_and_outside_not_drawn():
    a = ([-85.0, 1.0, -1.0], [85.0, 3.0, 1.0], "A")
    s = svg([a, ([0.0, 1.0, 0.0], [1.0, 2.0, 1.0], "gas"), ([10.0, 1.0, 0.0], [20.0, 2.0, 1.0], "B")])
    assert s.count("fill:var(--gf-metal)") == 1 and "gf-metalB" not in s and "gf-legend" not in s


# -- the page (NiceGUI's simulated user) ------------------------------------------------

def test_page_add_and_remove_regions(tmp_path, cfg, fix):
    import asyncio
    from types import SimpleNamespace

    from nicegui.testing.user_simulation import user_simulation

    from gpufv_ui.web import views_geometry as vg
    case = source_case(tmp_path / "runs", fix)
    state = SimpleNamespace(patterns=None, gpu=[])
    ctx = SimpleNamespace(case=case, cfg=cfg, prefs={}, state=state, pending={}, env_overrides={},
                          go=lambda *_: None, log=lambda *_: None)
    seen = {}

    def root() -> None:
        src = vg._source(ctx)
        page = vg.Page(ctx, src, vg._draft(ctx, src))
        page.build()
        seen["page"] = page

    async def go() -> None:
        async with user_simulation(root) as user:
            await user.open("/")
            await user.should_see("Add plate region")
            page = seen["page"]
            assert page._texts()[1] == page.sf.text and not vg._changed(page.d, page.src)
            page.add_region("B")
            # metal B defaults: the plate's box (y 1..3 mm) from HS_bg to the x-max wall
            new = page.d.added[0]
            assert new.metal == "B" and new.hi[0] == page.d.hi[0] * geo.MM and new.lo[1] == 0.001 and new.hi[1] == 0.003
            assert vg._changed(page.d, page.src) and "rgn0lo0" in page.inputs
            assert new.lo[0] == page._beam({}).bg                    # HS_bg of the fixture's fvSolution
            sf_text = page._texts()[1]
            out = geo.parse_setfields(sf_text)
            assert [b.metal for b in out.boxes] == ["A", "B"]
            regs = page._regions()
            assert [r[0] for r in regs] == ["A", "B"]
            counts = page._counts(*vg._metres(page.d), regs)
            assert counts["alpha.metalB"] > 0
            page.add_region("A")
            assert [b.metal for b in geo.parse_setfields(page._texts()[1]).boxes] == ["A", "B", "A"]
            page.drop_added(1)
            page.remove_region(0)
            assert [b.metal for b in geo.parse_setfields(page._texts()[1]).boxes] == ["B"]
            page.restore_region(0)
            assert [b.metal for b in geo.parse_setfields(page._texts()[1]).boxes] == ["A", "B"]
            # a typed box edit reaches the written file
            page.on_box(SimpleNamespace(value="0.5"), "n0", "lo", 0)
            assert geo.parse_setfields(page._texts()[1]).boxes[1].lo_m[0] == pytest.approx(0.5e-3)
    asyncio.run(go())


# -- case generation (OpenFOAM) --------------------------------------------------------

def test_generate_tiny_case_with_metal_b(tmp_path, cfg, fix):
    if not openfoam_available(cfg):
        pytest.skip("OpenFOAM (blockMesh/setFields) not available")
    src = source_case(tmp_path / "runs", fix)
    bm, sf, text, n, boxes = tiny(src)
    new = geo.NewRegion("B", [0.0, 0.001, -1.0], [bm.hi_m[0], 0.003, 1.0])
    sf_text = sf.render({b.index: (b.lo_m, b.hi_m) for b in sf.boxes}, added=[new])
    regions = [(b.values_d, b.lo_m, b.hi_m) for b in sf.boxes] + [({"alpha.phase1": 1.0, "alpha.metalB": 1.0},
                                                                    new.lo, new.hi)]
    exp = geo.setfields_cells(bm.lo_m, bm.hi_m, n, bm.grades, {"alpha.phase1": 0.0, "alpha.metalB": 0.0}, regions)
    assert 0 < exp["alpha.metalB"] < exp["alpha.phase1"]
    dest = meshgen.check_target(tmp_path / "runs", "tiny_b", cfg)
    res = meshgen.generate_case(src, dest, cfg, blockmesh_text=text, setfields_text=sf_text,
                                expected=(bm.lo_m, bm.hi_m, n, bm.grades), plate_boxes_m=boxes, note="test",
                                expected_cells=exp)
    assert res.ok, (res.message, res.log, res.tool_logs)
    assert res.field_cells == {f: (c, c) for f, c in exp.items()}
    assert (dest / "0" / "alpha.metalB").exists()
    assert np.isclose(np.array(exp["alpha.metalB"]), res.field_cells["alpha.metalB"][0])
