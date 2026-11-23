"""The Sahoo dσ/dT model (adapter/marangoni.py) against the solver (gpuFV ce6b64e, branch marangoni-sahoo:
session/beamWeldFoamModule.H readSahoo / sahooValue / reportSahoo, beamWeldFoamMetalB.H)."""

import shutil
from pathlib import Path

import pytest

from gpufv_ui.adapter import marangoni as ma
from gpufv_ui.adapter.foamdict import DictEditError, FoamDict
from gpufv_ui.adapter.launcher import Edit, apply_edits
from gpufv_ui.web import charts

FIX = Path(__file__).parent / "fixtures"
S10 = ma.Coeffs(A=4.3e-4, GammaS=1.3e-5, k1=3.18e-3, dH=-1.662e5, activity=0.010, Tmin=1700.0)
# the solver's startup line for S10 (build/marangoni_sahoo/s10/log.gpuFVRun)
S10_LOG = [0.0002623130645, -4.342960903e-05, -0.0002413498504, -0.0003651837805, -0.0004151566149]


def test_value_matches_the_solver_report():
    for t, want in zip(ma.REPORT_T, S10_LOG):
        assert ma.value(S10, t) == pytest.approx(want, rel=1e-9)


def test_value_published_curve_and_sign_change():
    pub = [2.62, -0.43, -2.41, -3.65, -4.15]           # Sahoo 1988, S 0.010 wt%, ×1e-4
    assert [round(ma.value(S10, t) * 1e4, 2) for t in ma.REPORT_T] == pub
    assert ma.sign_change(S10) == 1968.0               # the solver: "changes sign at 1968 K"


def test_clamp_zero_activity_and_arrays():
    assert ma.value(S10, 1000.0) == ma.value(S10, S10.Tmin)          # below Tmin: the value at Tmin
    zero = ma.Coeffs(4.5e-4, 1.3e-5, 3.18e-3, -1.662e5, 0.0, 1700.0)
    assert ma.value(zero, 2500.0) == -4.5e-4                         # activity 0: exactly -A
    assert ma.sign_change(zero) is None
    arr = ma.value(S10, [1800.0, 3000.0])
    assert arr.shape == (2,) and arr[0] == ma.value(S10, 1800.0)
    neg = ma.Coeffs(4.9e-4, 1.3e-5, 3.18e-3, -1.662e5, 0.002, 1768.0)  # bboth's metal B: negative throughout
    assert ma.value(neg, 1768.0) < 0 and ma.sign_change(neg) is None


def test_errors_mirror_read_sahoo():
    assert ma.errors(S10) == []
    bad = ma.Coeffs(4.3e-4, -1e-5, -1.0, -1.662e5, -0.1, 0.0)
    out = ma.errors(bad)
    assert any("Tmin" in e for e in out) and sum("must be ≥ 0" in e for e in out) == 3
    huge = ma.Coeffs(4.3e-4, 1.3e-5, 3.18e-3, -1e7, 0.01, 1700.0)    # -dH/(R Tmin) = 707
    assert any("exp overflow" in e for e in ma.errors(huge))


def _vals(**kw):
    return {k: kw.get(k) for k in ma.COEFFS}


def test_resolve_metal_a():
    a = ma.resolve_a(None, _vals(), 1700.0)
    assert a.model == "constant" and a.model_from == "default" and a.coeffs is None
    a = ma.resolve_a("sahoo", _vals(A=4.3e-4, GammaS=1.3e-5, k1=3.18e-3, dH=-1.662e5, activity=0.01), 1700.0)
    assert a.coeffs == S10 and a.source["Tmin"] == "Tsolidus"
    a = ma.resolve_a("sahoo", _vals(A=4.3e-4, k1=3.18e-3), 1700.0)
    assert a.coeffs is None and a.missing == ["GammaS", "dH", "activity"]


def test_resolve_metal_b_inherits_like_the_solver():
    a = ma.resolve_a("sahoo", _vals(A=4.3e-4, GammaS=1.3e-5, k1=3.18e-3, dH=-1.662e5, activity=0.01), 1878.0)
    # binh: no model, no coefficients -> metal A's model and coefficients, Tmin = metal B's Tsolidus
    b = ma.resolve_b(None, _vals(), a, 1768.0)
    assert b.sahoo and b.model_from == "metal A" and b.coeffs.Tmin == 1768.0 and b.coeffs.A == 4.3e-4
    assert not ma.same(a, b)                           # the log says "(metal B)", not "the same as metal A"
    # bboth: own A and activity
    b = ma.resolve_b(None, _vals(A=4.9e-4, activity=0.002), a, 1768.0)
    assert (b.coeffs.A, b.coeffs.activity, b.coeffs.GammaS) == (4.9e-4, 0.002, 1.3e-5)
    assert b.source == {"A": "", "GammaS": "metal A", "k1": "metal A", "dH": "metal A", "activity": "",
                        "Tmin": "Tsolidus"}
    # bconst
    assert not ma.resolve_b("constant", _vals(), a, 1768.0).sahoo
    # metal A constant, metal B sahoo: nothing to inherit
    b = ma.resolve_b("sahoo", _vals(A=4.9e-4), ma.resolve_a(None, _vals(), 1878.0), 1768.0)
    assert b.coeffs is None and b.missing == ["GammaS", "k1", "dH", "activity"]
    # same Tsolidus, no overrides: the same as metal A
    assert ma.same(a, ma.resolve_b(None, _vals(), a, 1878.0))


def _levels(out):
    return [(d.label, d.level) for d in out]


def test_checks():
    a = ma.resolve_a("sahoo", _vals(A=4.3e-4, GammaS=1.3e-5, k1=3.18e-3, dH=-1.662e5, activity=0.01), 1700.0)
    out = ma.checks(a, None, dsigmadT_a=-2.4e-4, b_has_dsigmadT=False, supported=True)
    assert not [x for x in _levels(out) if x[1] == "crit"]
    info = " ".join(d.help for d in out)
    assert "+2.62" in info and "changes sign at 1968 K" in info and "dsigmadT -0.00024 not used" in \
        " ".join(d.value for d in out)
    # an older build: crit
    out = ma.checks(a, None, dsigmadT_a=None, b_has_dsigmadT=False, supported=False)
    assert ("Marangoni model", "crit") in _levels(out)
    # missing coefficient, unknown model, bad value
    miss = ma.resolve_a("sahoo", _vals(A=4.3e-4), 1700.0)
    assert ("Marangoni metal A", "crit") in _levels(ma.checks(miss, None, dsigmadT_a=None, b_has_dsigmadT=False,
                                                              supported=None))
    odd = ma.resolve_a("sahooo", _vals(), 1700.0)
    assert ma.checks(odd, None, dsigmadT_a=None, b_has_dsigmadT=False, supported=None)[0].level == "crit"
    neg = ma.resolve_a("sahoo", _vals(A=4.3e-4, GammaS=1.3e-5, k1=3.18e-3, dH=-1.662e5, activity=-1.0), 1700.0)
    assert "activity" in ma.checks(neg, None, dsigmadT_a=None, b_has_dsigmadT=False, supported=None)[0].value
    # metal B inherits the model and has a dsigmadT: warned (the solver logs it is not used)
    b = ma.resolve_b(None, _vals(), a, 1768.0)
    out = ma.checks(a, b, dsigmadT_a=None, b_has_dsigmadT=True, supported=True)
    assert ("Marangoni metal B", "warn") in _levels(out)
    # constant everywhere: nothing at all, even with an older build
    c = ma.resolve_a(None, _vals(), 1700.0)
    assert ma.checks(c, ma.resolve_b(None, _vals(), c, 1768.0), dsigmadT_a=-2.4e-4, b_has_dsigmadT=True,
                     supported=False) == []


def test_scan_log_reads_the_startup_report():
    scan = ma.scan_log(FIX / "log.sahoo")
    assert [r.metal for r in scan.reports] == ["metal A", "metal B"]
    a, b = scan.reports
    assert a.params == {"A": 4.3e-4, "GammaS": 1.3e-5, "k1": 3.18e-3, "dH": -166200.0, "activity": 0.01,
                        "Tmin": 1878.0}
    assert a.temps == list(ma.REPORT_T) and a.values[0] == 0.0001360100157
    assert (a.sign, a.change_at) == ("positive", 1968.0)
    assert (b.sign, b.change_at) == ("negative", None)
    assert len(scan.unused) == 2 and scan.unused[1].startswith("metal B's dsigmadT -0.00035")
    # the UI's formula gives the logged values from the logged coefficients
    for r in scan.reports:
        c = ma.report_coeffs(r)
        for t, v in zip(r.temps, r.values):
            assert ma.value(c, t) == pytest.approx(v, rel=1e-9)
    assert ma.scan_log(FIX / "no-such-log").reports == []


def test_foamdict_creates_the_sahoo_block_only():
    d = FoamDict((FIX / "phaseProperties").read_text())
    d.set("dsigmadTModel", "sahoo")
    d.set("sahooCoeffs/A", "4.3e-4")
    d.set("sahooCoeffs/activity", "0.010")
    assert d.get("sahooCoeffs/A") == "4.3e-4" and d.get("sahooCoeffs/activity") == "0.010"
    assert d.text.count("sahooCoeffs") == 1 and d.text.rstrip().endswith("// ************************************"
                                                                          "************************************* //")
    with pytest.raises(DictEditError):
        d.set("otherCoeffs/A", "1")                    # any other missing block is still an error


def test_apply_edits_writes_what_the_solver_reads(tmp_path):
    (tmp_path / "constant").mkdir()
    shutil.copy(FIX / "phaseProperties", tmp_path / "constant" / "phaseProperties")
    edits = [Edit("constant/phaseProperties", "dsigmadTModel", "sahoo")] + \
        [Edit("constant/phaseProperties", f"sahooCoeffs/{k}", v) for k, v in ma.START.items()]
    apply_edits(tmp_path, edits)
    d = FoamDict.from_file(tmp_path / "constant" / "phaseProperties")
    assert d.get("dsigmadTModel") == "sahoo" and d.get("dsigmadT") == "-4.5e-4"
    got = {k: d.get_float(f"sahooCoeffs/{k}") for k in ma.REQUIRED}
    a = ma.resolve_a(d.get("dsigmadTModel"), got, 1700.0)
    assert a.coeffs == S10
    # removing the model line again (a pending None) leaves the block, which the constant model ignores
    apply_edits(tmp_path, [Edit("constant/phaseProperties", "dsigmadTModel", None)])
    assert FoamDict.from_file(tmp_path / "constant" / "phaseProperties").get("dsigmadTModel") is None


def test_build_supports(tmp_path):
    env = tmp_path / "etc" / "env.sh"
    env.parent.mkdir()
    env.write_text("")
    assert ma.build_supports(env) is None
    lib = tmp_path / "platforms" / "linux64GccDPInt32Opt" / "lib" / "libgpuFVSession.so"
    lib.parent.mkdir(parents=True)
    lib.write_bytes(b"\0ELF...readSahoo...")
    assert ma.build_supports(env) is False
    lib.write_bytes(b"\0ELF...dsigmadTModel\0...")
    assert ma.build_supports(env) is True                 # a rebuilt library (new size/mtime) is read again


def test_curve_and_zero_centred_range():
    pts = ma.curve(S10, 1500.0, 3500.0, 10.0)
    assert pts[0][0] == 1500.0 and pts[-1][0] == 3500.0 and pts[0][1] == pytest.approx(ma.value(S10, 1700) * 1e4)
    assert charts.shown_range("dsigmadT", -4e-4, 2e-4) == (-4e-4, 4e-4)
    assert charts.shown_range("dsigmadT", -4e-4, -1e-4) == (-4e-4, -1e-4)   # one sign: the data range
    assert charts.shown_range("T", -1.0, 2.0) == (-1.0, 2.0)
