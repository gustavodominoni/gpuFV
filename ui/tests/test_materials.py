"""Setup > Materials: value splitting (only the number is edited, the
dimension prefix is kept) and the derived checks."""

from gpufv_ui.adapter import materials as mat


def test_split_value_plain_and_dimensioned():
    assert mat.split_value("1100") == ("", "1100")
    assert mat.split_value("  -4.5e-4 ") == ("", "-4.5e-4")
    assert mat.split_value("[0 2 -1 0 0 0 0] 2e-06") == ("[0 2 -1 0 0 0 0] ", "2e-06")
    assert mat.split_value("nu [0 2 -1 0 0] 2e-06") == ("nu [0 2 -1 0 0] ", "2e-06")
    assert mat.split_value("[1 -3 0 0 0 0 0]4500") == ("[1 -3 0 0 0 0 0]", "4500")
    # the pending value is the prefix as written plus the new number
    pre, _ = mat.split_value("nu [0 2 -1 0 0] 2e-06")
    assert pre + "3e-06" == "nu [0 2 -1 0 0] 3e-06"
    assert mat.to_float("nu [0 2 -1 0 0] 2e-06") == 2e-06 and mat.to_float("1.0e-5") == 1e-5


def test_split_value_non_numbers():
    for raw in (None, "", "constant", "(phase1 phase2)", "1100 1200", "uniform 300", "$cp", "1e", "nu 2e-06",
                "[0 2 -1 0 0 0 0]", "#calc \"2*3\""):
        assert mat.split_value(raw) is None, raw
        assert mat.to_float(raw) is None
    assert mat.is_number("1.5e3") and mat.is_number(" -2 ") and mat.is_number(".5")
    assert not mat.is_number("1,5") and not mat.is_number("abc") and not mat.is_number("") and not mat.is_number("1 2")


def _metal(**kw):
    m = dict(rho=4500.0, nu=2e-6, cp=1100.0, cpsolid=520.0, kappa=35.0, kappasolid=20.0, Tsolidus=1878.0,
             Tliquidus=1933.0, LatentHeat=360000.0, beta=8e-6)
    m.update(kw)
    return m


def _by_label(out):
    return {d.label: d for d in out}


def test_derived_reference_values():
    out = _by_label(mat.derived(_metal(), {"Tvap": 3560.0}))
    assert out["Melting range"].level == "" and out["Melting range"].value == "55 K (Ts 1878 K .. Tl 1933 K)"
    assert out["Thermal diffusivity, liquid"].value == f"{35 / (4500 * 1100):.3e} m²/s"
    assert out["Thermal diffusivity, solid"].value == f"{20 / (4500 * 520):.3e} m²/s"
    assert out["Prandtl number, liquid"].value == f"{2e-6 * 4500 * 1100 / 35:.4g}"
    assert out["Latent heat / cp"].value == "327.3 K"
    assert not [d for d in out.values() if d.level]           # the EB_3D_coarse metal is consistent
    assert "Vaporisation temperature" not in out


def test_derived_problems_and_missing_values():
    out = _by_label(mat.derived(_metal(Tliquidus=1800.0, nu=0.0), {"Tvap": 1700.0}))
    assert out["Melting range"].level == "crit" and out["Melting range"].value == "-78 K"
    assert out["Vaporisation temperature"].level == "crit"
    assert out["Viscosity"].level == "crit" and "positive" in out["Viscosity"].help
    # missing values are skipped; the solid diffusivity falls back to the liquid values
    out = _by_label(mat.derived({"rho": 4500.0, "cp": 1100.0, "kappa": 35.0, "Tsolidus": None}, {}))
    assert set(out) == {"Thermal diffusivity, liquid", "Thermal diffusivity, solid"}
    assert out["Thermal diffusivity, solid"].value == out["Thermal diffusivity, liquid"].value
    assert mat.derived({}, {}) == []
