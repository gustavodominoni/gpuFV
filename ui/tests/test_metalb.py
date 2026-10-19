"""Metal B (beamWeldFoam's second metal): the UI's checks against what
gpuFV reads and requires (session/beamWeldFoamMetalB.H)."""

import re
from pathlib import Path

import pytest

from gpufv_ui.adapter import metalb

A = {"Tvap": 3315.0, "Mm": 0.0479, "LatentHeatVap": 8.9e6, "dsigmadT": -2.6e-4, "sigma": 1.5}
B_FULL = {"rho": 7850.0, "nu": 7.6e-7, "cp": 820.0, "kappa": 30.0, "Tsolidus": 1768.0,
          "Tliquidus": 1798.0, "LatentHeat": 2.7e5, "beta": 1.4e-5}


def _levels(out):
    return [(d.label, d.level) for d in out]


def test_checks_complete_metal_b_is_clean():
    out = metalb.checks(B_FULL, A, sigma_a_number=True, sigma_given=False, alpha_ok=True, start="0",
                        rho_a=4500.0)
    assert not [lv for lv in _levels(out) if lv[1] == "crit"]


def test_checks_missing_and_not_positive():
    b = dict(B_FULL, rho=-1.0)
    del b["beta"]
    out = metalb.checks(b, dict(A, Mm=0.0), sigma_a_number=True, sigma_given=False, alpha_ok=False, start="0",
                        rho_a=4500.0)
    text = " ".join(d.value for d in out)
    assert "missing beta" in text
    assert "rho (metal B)" in text and "Mm (metal B)" in text and "Mm (metal A)" in text
    assert "rho (metal A)" not in text
    assert ("Start field", "crit") in _levels(out)              # gpuFV stops without alpha.metalB


def test_sigma_b_with_zero_sigma_a_is_crit():
    out = metalb.checks(dict(B_FULL, sigma=1.9), dict(A, sigma=0.0), sigma_a_number=True, sigma_given=True,
                        alpha_ok=True, start="0", rho_a=4500.0)
    assert ("Metal B surface tension", "crit") in _levels(out)
    ok = metalb.checks(dict(B_FULL, sigma=1.9), A, sigma_a_number=True, sigma_given=True, alpha_ok=True,
                       start="0", rho_a=4500.0)
    assert ("Metal B surface tension", "crit") not in _levels(ok)


def test_alpha_without_props(tmp_path):
    (tmp_path / "0").mkdir()
    (tmp_path / "constant").mkdir()
    assert metalb.alpha_without_props(tmp_path, set()) is None
    (tmp_path / "0" / metalb.ALPHA).write_text("x")
    d = metalb.alpha_without_props(tmp_path, set())
    assert d is not None and d.level == "warn" and "0/alpha.metalB" in d.help
    assert metalb.alpha_without_props(tmp_path, {metalb.PROPS}) is None          # being added
    (tmp_path / metalb.PROPS).write_text("x")
    assert metalb.alpha_without_props(tmp_path, set()) is None
    assert metalb.alpha_without_props(tmp_path, set(), props_removed=True) is not None


def test_switches_follow_gpufv():
    # gpuFV: vapour if Tvap, Mm or LatentHeatVap differ; sigma only when given
    # (metal A's a number); dsigmadT if it differs
    assert metalb.options({}, A, sigma_given=False) == []
    assert metalb.options({"Tvap": A["Tvap"]}, A, sigma_given=False) == []
    assert len(metalb.options({"Mm": 0.0558}, A, sigma_given=False)) == 1
    assert len(metalb.options({"sigma": 1.9}, A, sigma_given=True)) == 1
    assert len(metalb.options({"dsigmadT": -3.5e-4}, A, sigma_given=False)) == 1


def test_tutorial_file_has_what_gpufv_requires():
    root = Path(__file__).resolve().parents[2]
    p = root / "reference/beamWeldFoam-metalB-f6c23dc/tutorials/EB_3D_dissimilar/constant/physicalProperties.metalB"
    if not p.is_file():
        pytest.skip("PR #4 reference export not present")
    keys = set(re.findall(r"^(\w+)\s+[-+0-9.eE]+\s*;", p.read_text(encoding="latin-1"), re.M))
    assert set(metalb.REQUIRED) <= keys
