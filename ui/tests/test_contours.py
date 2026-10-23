"""Contour compare (adapter/contours.py): exportmeltg runs, polygon scoring, the table; and the experiment
match's choice of solidified cross-sections."""

import json

import numpy as np
import pytest

from gpufv_ui.adapter import contours as cn
from gpufv_ui.adapter import expmatch as em

EXP = np.array([[10.0, 3.0], [11.0, 3.0], [11.0, 5.0], [10.0, 5.0]])     # 1 x 2 mm, ImageJ style


def _emg_run(root, name, poly, iou=0.77):
    d = root / name
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"id": name, "name": "S1", "notes": "n", "timestamp": "2026-10-06 10:08",
                                            "settings": {"exp_csv_source": "C:/x/AreaZF.csv"},
                                            "metrics": {"jaccard_index": iou, "height_mm": 2.0, "width_mm": 1.0}}))
    lines = ["# Melted Zone Contour Coordinates", "Index,X_pixel,Y_pixel,X_mm_relative,Penetration_mm"]
    lines += [f"{k},0,0,{x:.4f},{y:.4f}" for k, (x, y) in enumerate(poly)]
    (d / cn.CONTOUR_FILE).write_text("\n".join(lines) + "\n")
    (d / "exp.csv").write_text(" ,Area,X,Y\n" + "".join(f"{k},0,{x},{y}\n" for k, (x, y) in enumerate(EXP)))
    return d


def test_analyses_and_contour(tmp_path):
    _emg_run(tmp_path, "20261006-100828_S1", [[-0.5, 0], [0.5, 0], [0.5, 2], [-0.5, 2]])
    (tmp_path / "broken").mkdir()                                 # no run.json: skipped
    a = cn.analyses(tmp_path)
    assert len(a) == 1 and a[0].iou == 0.77 and a[0].label == "2026-10-06 10:08 S1"
    assert cn.read_contour(a[0].dir / cn.CONTOUR_FILE).shape == (4, 2)
    assert cn.analyses(tmp_path / "missing") == [] and cn.analyses(None) == []
    ex = cn.exp_contours(None, None, a + a)                       # the same exp.csv twice: one entry
    assert len(ex) == 1 and "AreaZF.csv" in ex[0].label


def test_match_polygon():
    r = cn.match_polygon(np.array([[-0.5, 0], [0.5, 0], [0.5, 2], [-0.5, 2]]), EXP)
    assert r["iou"] == pytest.approx(1.0, abs=0.02)
    assert (r["depth"], r["width"], r["area"]) == pytest.approx((2.0, 1.0, 2.0))
    half = cn.match_polygon(np.array([[-0.5, 0], [0.5, 0], [0.5, 1], [-0.5, 1]]), EXP, "bbox")
    assert half["iou"] == pytest.approx(0.5, abs=0.02) and half["exp_only"] == pytest.approx(1.0, abs=0.03)
    assert half["outline"][0] == half["outline"][-1]


def test_score_and_table(tmp_path):
    d = _emg_run(tmp_path, "r1", [[-0.5, 0], [0.5, 0], [0.5, 1], [-0.5, 1]])
    it = cn.score_analysis(cn.analyses(tmp_path)[0], EXP, "auto")
    assert not it.error and it.iou == pytest.approx(0.5, abs=0.02) and it.stored_iou == 0.77
    ref = cn.Item("ref", "gpufv", "case A", [], 1.0, "bbox", {}, 2.0, 1.0, 2.0, 0.0, 0.0)
    tsv = cn.table_tsv([ref, it], 2.0, "ref").splitlines()
    head = tsv[0].split("\t")
    row = dict(zip(head, tsv[2].split("\t")))
    assert row["Depth [mm]"] == "1.000" and row["Δ Depth [mm]"] == "-1.000" and row["Stored IoU"] == "0.7700"
    bad = cn.score_analysis(cn.Analysis(d / "nope", "x", "", "", "t", None, None, None), EXP, "auto")
    assert bad.error
    own = cn.score_analysis(cn.analyses(tmp_path)[0], None, "auto")        # against its own exp.csv (= EXP)
    assert own.iou == pytest.approx(0.5, abs=0.02) and own.exp_label == "its exp.csv"
    assert own.exp_area == pytest.approx(2.0)
    none = cn.score_case(tmp_path / "no_case", None, "auto", "middle", "fusionZone", {})
    assert "no experimental contour" in none.error


def test_only_solidified_cross_sections():
    xe, ye = np.linspace(0, 4, 41), np.linspace(0, 6, 61)
    f = np.zeros((3, 60, 40), dtype=bool)
    f[:, 40:60, 15:25] = True                      # the same 1 x 2 mm zone at every z
    f[2, 40:60, 10:30] = True                      # wider at z = 3 (still molten there)
    open_ = np.zeros_like(f)
    open_[2, 50:60, 15:25] = True
    z = em.Zone(f, xe, ye, np.array([1.0, 2.0, 3.0]), 6.0, "0.1", "fusionZone", 1, open_)
    assert z.settled(0) and not z.settled(2)
    r = em.match(z, EXP, align="bbox", z_mode="middle")
    assert r.k in (0, 1) and r.settled and not r.note        # z = 3 is never picked
    assert [p[4] for p in r.profile] == [1, 1, 0]
    r = em.match(z, EXP, align="bbox", z_mode="z", z_mm=3.0)
    assert r.k == 2 and not r.settled and "not solidified" in r.note
    z.open_cells[:] = f                            # nothing has solidified: said so, still a result
    r = em.match(z, EXP, align="bbox", z_mode="middle")
    assert "No cross-section has solidified" in r.note
