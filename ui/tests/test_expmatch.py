"""Experiment match (adapter/expmatch.py): contour parsing, polygon raster,
the IoU against a synthetic fusion zone, settings and cache."""

import numpy as np
import pytest

from gpufv_ui.adapter import expmatch as em
from gpufv_ui.web.views_expmatch import local_path


def test_parse_contour_formats():
    imagej = " ,Area,Mean,Min,Max,X,Y\n1,0.000,65,65,65,2.944,1.123\n2,0.000,66,66,66,3.012,1.296\n3,0,1,1,1,3.1,1.5\n"
    assert em.parse_contour(imagej).tolist() == [[2.944, 1.123], [3.012, 1.296], [3.1, 1.5]]
    euro = "X;Y\n1,5;2,25\n2;3\n3,0;1,0\n"
    assert em.parse_contour(euro).tolist() == [[1.5, 2.25], [2.0, 3.0], [3.0, 1.0]]
    tabs = "1\t2\n3\t4\n5\t6e-1\n"
    assert em.parse_contour(tabs)[2].tolist() == [5.0, 0.6]
    with pytest.raises(em.MatchError):
        em.parse_contour("X,Y\n1,2\n")


def test_normalise_and_polygon():
    p = em.normalise(np.array([[0.0, -3.0], [2.0, -3.0], [2.0, -5.0], [0.0, -5.0]]))   # negative Y: flipped
    assert p[:, 1].min() == 0 and p[:, 1].max() == 2
    assert em.poly_area(p) == pytest.approx(4.0)
    X = np.arange(0.005, 3, 0.01)
    D = np.arange(0.005, 3, 0.01)
    m = em.poly_mask(X, D, p)
    assert m.sum() * 1e-4 == pytest.approx(4.0, rel=0.02)


def _zone():
    xe = np.linspace(0, 4, 41)
    ye = np.linspace(0, 6, 61)
    f = np.zeros((3, 60, 40), dtype=bool)
    f[1, 40:60, 15:25] = True          # 1 mm wide, 2 mm deep below the surface at y = 6
    f[0, 50:60, 15:25] = True          # 1 mm deep
    return em.Zone(f, xe, ye, np.array([1.0, 2.0, 3.0]), 6.0, "0.1", "fusionZone")


EXP = np.array([[10.0, 3.0], [11.0, 3.0], [11.0, 5.0], [10.0, 5.0]])       # ImageJ style: Y down, surface at 3


def test_match_synthetic():
    z = _zone()
    r = em.match(z, EXP, align="auto", z_mode="best")
    assert r.k == 1 and r.z_mm == 2.0
    assert r.iou == pytest.approx(1.0, abs=0.03)
    assert (r.sim_width, r.sim_depth, r.sim_area) == pytest.approx((1.0, 2.0, 2.0))
    assert (r.exp_width, r.exp_depth, r.exp_area) == pytest.approx((1.0, 2.0, 2.0))
    assert set(r.scores) == {"bottom", "centroid", "bbox"}
    prof = {p[0]: p[1] for p in r.profile}
    assert prof[1.0] == pytest.approx(0.5, abs=0.03) and 3.0 not in prof      # no fused cell at z = 3
    r0 = em.match(z, EXP, align="bbox", z_mode="z", z_mm=1.1)
    assert r0.k == 0 and r0.iou == pytest.approx(0.5, abs=0.03) and r0.scores.keys() == {"bbox"}
    assert r0.exp_only == pytest.approx(1.0, abs=0.05) and r0.sim_only == pytest.approx(0.0, abs=0.05)
    assert any(p is None for p in r.sim_outline) and r.exp_outline[0] == r.exp_outline[-1]


def test_gas_below_the_plate():
    z = _zone()
    flipped = em.Zone(z.flags[:, ::-1, :].copy(), z.xe, z.ye, z.zc, 0.0, "0.1", "fusionZone", sign=-1)
    r = em.match(flipped, EXP, align="auto", z_mode="best")
    assert r.k == 1 and r.iou == pytest.approx(1.0, abs=0.03)
    assert (r.sim_width, r.sim_depth, r.sim_area) == pytest.approx((1.0, 2.0, 2.0))
    assert max(p[1] for p in r.sim_outline if p) == pytest.approx(2.0)


def test_original_surface_side(tmp_path):
    from conftest import make_case
    from gpufv_ui.adapter.fields import structured_grid
    case = make_case(tmp_path, times=("0",))
    g = structured_grid(case)
    n = g.n_cells
    y = np.broadcast_to(np.asarray(g.yc)[None, :, None], (g.nz, g.ny, g.nx)).reshape(-1)
    mid = float(np.median(g.yc))
    for sign, metal in ((1, y < mid), (-1, y > mid)):
        vals = " ".join("1" if m else "0" for m in metal)
        (case / "0" / "alpha.phase1").write_text("FoamFile{format ascii;class volScalarField;}\n"
                                                 f"internalField nonuniform List<scalar> {n} ({vals});\n"
                                                 "boundaryField{}\n")
        s, side = em.original_surface(case, g)
        assert side == sign


def test_reinforcement_is_clipped():
    z = _zone()
    z.surface = 5.0                     # the top 1 mm of the zone is above the original surface
    r = em.match(z, EXP, align="bbox", z_mode="best")
    assert r.sim_depth == pytest.approx(1.0)


def test_settings_roundtrip_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(em, "STORE", tmp_path / "store")
    monkeypatch.setattr(em, "CACHE", tmp_path / "cache.json")
    case = tmp_path / "case"
    (case / ".gpufv-ui").mkdir(parents=True)
    s = em.Settings(name="AreaZF.csv", points=EXP.tolist(), align="bottom", z_mode="best")
    em.save_settings(case, s, writable=True)
    assert em.load_settings(case).align == "bottom" and em.last_settings().name == "AreaZF.csv"
    ro = tmp_path / "readonly"
    ro.mkdir()
    em.save_settings(ro, s, writable=False)           # kept outside a read-only case
    assert not (ro / ".gpufv-ui").exists() and em.load_settings(ro).z_mode == "best"
    assert em.Settings.from_json({"align": "nonsense", "source": "x"}).align == "auto"
    assert em.cached_iou(case, {}) is None             # nothing computed (and no written time)


def test_local_path():
    assert str(local_path(r"C:\Users\me\AreaZF.csv")) == "/mnt/c/Users/me/AreaZF.csv"
    assert str(local_path(r"\\wsl.localhost\Ubuntu-26.04\home\me\a.csv")) == "/home/me/a.csv"
    assert str(local_path('"/home/me/a.csv"')) == "/home/me/a.csv"
