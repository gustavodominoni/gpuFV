"""The ray-tracing heat source (gpuFV laser-rays): MELTING HS_model and the ray keys (read, summary, staged edits,
validation, mesh and start checks, build support) and the absorbed-power log lines (plain and gzipped logs, active-
window segments, incremental reads)."""

import gzip
from pathlib import Path

from gpufv_ui.adapter import heat_model as hm
from gpufv_ui.adapter import launcher as la
from gpufv_ui.adapter.foamdict import FoamDict

FV = "FoamFile { object fvSolution; }\nMELTING\n{\n    HS_Q 1000;\n    HS_velocity 0.1;\n%s}\n"


def _case(tmp: Path, melting: str = "", *, blocks: int = 1) -> Path:
    c = tmp / "case"
    (c / "system").mkdir(parents=True)
    (c / "system" / "fvSolution").write_text(FV % melting)
    hexes = "\n".join("    hex (0 1 2 3 4 5 6 7) (10 10 100) simpleGrading (1 1 1)" for _ in range(blocks))
    (c / "system" / "blockMeshDict").write_text(
        "FoamFile { object blockMeshDict; }\nconvertToMeters 0.001;\nvertices\n(\n    (0 0 0)\n    (1 0 0)\n"
        "    (1 1 0)\n    (0 1 0)\n    (0 0 10)\n    (1 0 10)\n    (1 1 10)\n    (0 1 10)\n);\n"
        f"blocks\n(\n{hexes}\n);\n")
    return c


def _fv(c: Path) -> FoamDict:
    return FoamDict.from_file(c / "system" / "fvSolution")


def test_read_and_summary(tmp_path):
    c = _case(tmp_path, "    HS_model rayTracing;\n    HS_fresnelEpsilon 0.3;\n")
    m = hm.read(_fv(c))
    assert m.rays and m.absorption == "fresnel" and m.value("HS_fresnelEpsilon") == 0.3
    assert m.value("HS_rayMaxReflections") == 20 and m.params["HS_raySpacing"] is None
    assert hm.summary(m) == "rays, Fresnel ε 0.3" and hm.case_summary(c) == "rays, Fresnel ε 0.3"
    # pending edits over the file; None removes
    p = {(hm.FILE, hm.ABSORPTION): "constant", (hm.FILE, "MELTING/HS_absorptivity"): "0.4"}
    assert hm.summary(hm.read(_fv(c), p)) == "rays, constant A 0.4"
    assert hm.summary(hm.read(_fv(c), {(hm.FILE, hm.MODEL): None})) == "column"
    assert hm.summary(hm.read(None)) == "column"
    assert hm.summary(hm.Model(model="beam")) == "beam (unknown)"
    assert hm.case_summary(tmp_path / "nothing") == ""


def test_edits_write_text_and_remove_what_is_empty(tmp_path):
    fv = _fv(_case(tmp_path, "    HS_model rayTracing;\n    HS_raySpacing 0.03;\n    HS_absorptivity 0.5;\n"))
    params = {k: "" for k in (*hm.PARAMS, *hm.ADVANCED)} | {"HS_fresnelEpsilon": "0.30", "HS_absorptivity": "0.9"}
    e = hm.edits("rayTracing", "fresnel", params, fv)
    # the text as typed (no rounding); HS_raySpacing emptied -> removed; HS_absorptivity (constant only) untouched
    assert e == {hm.MODEL: "rayTracing", hm.ABSORPTION: "fresnel", "MELTING/HS_fresnelEpsilon": "0.30",
                 "MELTING/HS_raySpacing": None}
    e = hm.edits("rayTracing", "constant", params, fv)
    assert e["MELTING/HS_absorptivity"] == "0.9" and "MELTING/HS_fresnelEpsilon" not in e
    # column: HS_model and the ray keys the file has are removed (column is gpuFV's default)
    assert hm.edits("column", "fresnel", params, fv) == {hm.MODEL: None, "MELTING/HS_raySpacing": None,
                                                         "MELTING/HS_absorptivity": None}
    assert hm.edits("column", "fresnel", params, None) == {}


def test_validate():
    ok = {"HS_fresnelEpsilon": "0.3", "HS_rayMaxReflections": "20", "HS_rayReportInterval": "0"}
    assert hm.validate("fresnel", ok) == []
    errs = hm.validate("fresnel", {"HS_fresnelEpsilon": "-1", "HS_rayMaxReflections": "2.5",
                                   "HS_rayMinPower": "1", "HS_raySpacing": "x", "HS_absorptivity": "7"})
    assert len(errs) == 4 and not any("HS_absorptivity" in e for e in errs)     # constant only: not checked
    assert hm.validate("constant", {"HS_absorptivity": "0"}) == ["HS_absorptivity: 0 < A <= 1"]
    assert hm.validate("lambert", {}) == ["HS_rayAbsorption: 'lambert' is not fresnel or constant"]
    assert hm.validate("fresnel", {"HS_rayPathSpacing": "0"}) == []                    # 0: no ray paths
    assert hm.validate("fresnel", {"HS_rayPathSpacing": "-0.1"}) == ["HS_rayPathSpacing: must be >= 0 (0: no ray "
                                                                       "paths)"]


def test_recoil_pressure_factor(tmp_path):
    c = _case(tmp_path, "    HS_model rayTracing;\n    HS_fresnelEpsilon 0.3;\n    pVapFactor 0.27;\n")
    fv = _fv(c)
    assert hm.read(fv).pvap_value == 0.27 and hm.case_summary(c) == "rays, Fresnel ε 0.3, pVap 0.27"
    assert hm.summary(hm.read(fv, {(hm.FILE, hm.PVAP): "0.54"})) == "rays, Fresnel ε 0.3"     # the default
    assert hm.summary(hm.read(None, {(hm.FILE, hm.PVAP): "0.3"})) == "column, pVap 0.3"
    # written as typed; emptied: removed when the file has it; bad values refused
    assert hm.pvap_edit("0.270", fv) == ({hm.PVAP: "0.270"}, "")
    assert hm.pvap_edit(" ", fv) == ({hm.PVAP: None}, "") and hm.pvap_edit("", None) == ({}, "")
    assert hm.pvap_edit("-1", fv)[1] == "pVapFactor: must be >= 0" and "not a number" in hm.pvap_edit("x", fv)[1]
    # switching to column keeps it (any model)
    assert hm.PVAP not in hm.edits("column", "fresnel", {}, fv)


def test_mesh_and_start_checks(tmp_path):
    assert hm.start_check(_case(tmp_path / "a")) == ""                       # column: no mesh requirement
    assert hm.start_check(_case(tmp_path / "b", blocks=2)) == ""
    rays = "    HS_model rayTracing;\n"
    assert hm.start_check(_case(tmp_path / "c", rays)) == ""
    assert "2 blocks" in hm.start_check(_case(tmp_path / "d", rays, blocks=2))
    assert "not column or rayTracing" in hm.start_check(_case(tmp_path / "e", "    HS_model beam;\n"))
    assert "not fresnel or constant" in hm.start_check(
        _case(tmp_path / "f", rays + "    HS_rayAbsorption lambert;\n"))
    c = _case(tmp_path / "g", rays)
    (c / "system" / "blockMeshDict").unlink()
    assert "single-block" in hm.start_check(c)
    assert hm.start_check(tmp_path / "nothing") == ""


def test_start_is_refused_for_a_ray_case_on_several_blocks(tmp_path, monkeypatch):
    c = _case(tmp_path, "    HS_model rayTracing;\n", blocks=2)
    monkeypatch.setattr(la, "readonly_reason", lambda case, cfg: "")
    monkeypatch.setattr(la, "_run_sh", lambda case, cfg: c / "system" / "fvSolution")    # exists
    assert "single-block" in la.check_can_start(c, cfg=None, procs={})


def test_support_by_snapshot_or_current_build(tmp_path, monkeypatch):
    seen = []

    def anc(repo, a, b):
        seen.append(b)
        return b != "1234567"
    monkeypatch.setattr(hm, "_ancestor", anc)
    c = _case(tmp_path)
    assert hm.support(c, tmp_path)[0] and seen[-1] == "HEAD"
    (c / "gpufv-binaries").mkdir()
    (c / "gpufv-binaries" / "commit.txt").write_text("1234567 some commit\n")
    ok, why = hm.support(c, tmp_path)
    assert not ok and "predate ray tracing" in why and seen[-1] == "1234567"
    ok, why = hm.support(c, tmp_path, commit=hm.PVAP_COMMIT, what="pVapFactor")
    assert not ok and "predate pVapFactor (gpuFV fc14ed8" in why


LINE = "gpuFV: beam rays at t = {t}: {q} W in 31417 rays: absorbed {a} W, escaped {e} W, lost 0 W\n"
START = ("gpuFV: laser heat source by ray tracing on the 28 x 46 x 113 cell lattice from y = 0: rays every 0.02 w "
         "within 2 w, up to 20 reflections, Fresnel absorptivity, epsilon 0.3\n")


def test_parse_lines():
    data = (START + "Time = 0.001\n" + LINE.format(t="0.0009301691419", q=1000, a="303.3083716", e="696.6916284")
            + LINE.format(t="1e-3", q=0, a=0, e=0)).encode()
    r = hm.parse(data)
    assert [x.t for x in r] == [0.0009301691419, 0.001] and r[0].rays == 31417
    assert abs(r[0].absorbed_share - 0.3033083716) < 1e-12 and r[1].absorbed_share is None
    assert hm.start_line(data).startswith("on the 28 x 46 x 113") and hm.start_line(b"nothing") is None


def test_case_reports_merge_segments_and_read_on(tmp_path):
    c = _case(tmp_path)
    # the case's own log (from t = 0), a gzipped segment from 0.002 and a plain one from 0.003
    (c / "log.gpuFVRun").write_text(START + "".join(LINE.format(t=t, q=1000, a=300, e=700)
                                                    for t in ("0.001", "0.002", "0.0025")))
    w1 = c / "activeWindow" / "w_0.002"
    w2 = c / "activeWindow" / "w_0.003"
    w1.mkdir(parents=True)
    w2.mkdir()
    with gzip.open(w1 / "log.gpuFVRun.gz", "wt") as f:
        f.write("".join(LINE.format(t=t, q=1000, a=400, e=600) for t in ("0.0024", "0.003", "0.0035")))
    (w2 / "log.gpuFVRun").write_text(LINE.format(t="0.0031", q=1000, a=500, e=500) + "gpuFV: beam rays at t = 0.0")
    got = hm.case_reports(c)
    # the case log up to 0.002 (0.0025 replaced by w_0.002), w_0.002 up to 0.003; the partial last line waits
    assert [(r.t, r.absorbed) for r in got.reports] == [(0.001, 300), (0.002, 300), (0.0024, 400), (0.003, 400),
                                                        (0.0031, 500)]
    assert got.logs == 3 and got.start.endswith("epsilon 0.3")
    with open(w2 / "log.gpuFVRun", "a") as f:                   # the running segment writes on
        f.write("04: 1000 W in 3 rays: absorbed 550 W, escaped 450 W, lost 0 W\n")
    assert [(r.t, r.absorbed) for r in hm.case_reports(c).reports][-2:] == [(0.0031, 500), (0.004, 550)]
    (w2 / "log.gpuFVRun").write_text(LINE.format(t="0.0032", q=1000, a=1, e=999))     # a new run's log
    assert hm.case_reports(c).reports[-1].t == 0.0032 and len(hm.case_reports(c).reports) == 5


SPLIT = "gpuFV: beam rays escaped: launch side {a} W, far side direct {b} W, far side reflected 100 W, sides 50 W{x}\n"
BAND = "; far side direct within 5e-05 m about x = 0.0015 120 W"
METAL_B = "; absorbed in metal B 90.5 W"
EPS = "gpuFV: ray absorptivity epsilon A 0.3, epsilon B 0.2 (metal B blend)\n"


def test_parse_the_escaped_split_from_e2fc2d2():
    """The split line goes with the report line before it; the band and the metal B parts are optional."""
    data = (LINE.format(t="0.001", q=1000, a=300, e=700) + SPLIT.format(a=50, b=500, x="")
            + LINE.format(t="0.002", q=1000, a=400, e=600) + "Time = 0.002\n"
            + SPLIT.format(a=40, b=410, x=BAND + METAL_B)
            + LINE.format(t="0.003", q=1000, a=400, e=600)).encode()      # an older gpuFV / not yet written
    r = hm.parse(data)
    assert [x.t for x in r] == [0.001, 0.002, 0.003]
    s = r[0].split
    assert (s.launch_side, s.far_direct, s.far_reflected, s.sides) == (50, 500, 100, 50)
    assert s.far_direct_band is None and s.absorbed_b is None
    s = r[1].split
    assert (s.band_width, s.band_x, s.far_direct_band, s.absorbed_b) == (5e-5, 0.0015, 120, 90.5)
    assert r[2].split is None
    assert hm.parse(SPLIT.format(a=1, b=2, x="").encode()) == []                       # no report to go with
    assert hm.parse(b"gpuFV: beam rays escaped: launch side 1 W, far side") == []


def test_split_read_after_its_report_and_the_eps_line(tmp_path):
    """The UI can read the log between the report line and its split line: the split still goes with the report."""
    c = _case(tmp_path)
    log = c / "log.gpuFVRun"
    log.write_text(START + EPS + LINE.format(t="0.001", q=1000, a=300, e=700))
    got = hm.case_reports(c)
    assert got.reports[0].split is None and not got.has_split
    assert got.eps == "ray absorptivity epsilon A 0.3, epsilon B 0.2 (metal B blend)"
    with open(log, "a") as f:
        f.write(SPLIT.format(a=50, b=500, x=METAL_B))
    got = hm.case_reports(c)
    assert got.has_split and got.reports[0].split.absorbed_b == 90.5 and len(got.reports) == 1
    assert hm.eps_line(b"gpuFV: HS_fresnelEpsilonB 0.2 is not used (no metal B)\n") == \
        "HS_fresnelEpsilonB 0.2 is not used (no metal B)"


def test_metal_b_epsilon_and_report_band_keys(tmp_path):
    c = _case(tmp_path, "    HS_model rayTracing;\n    HS_fresnelEpsilon 0.3;\n")
    m = hm.read(_fv(c))
    assert m.value(hm.EPS_B) == 0.3 and hm.summary(m) == "rays, Fresnel ε 0.3"       # default: metal A's ε
    m = hm.read(_fv(c), {(hm.FILE, f"MELTING/{hm.EPS_B}"): "0.2"})
    assert m.value(hm.EPS_B) == 0.2 and hm.summary(m) == "rays, Fresnel ε 0.3, ε B 0.2"
    assert m.value("HS_rayReportBand") == 0.0
    assert hm.validate("fresnel", {hm.EPS_B: "-0.1", "HS_rayReportBand": "-1"}) == \
        [f"{hm.EPS_B}: must be >= 0", "HS_rayReportBand: must be >= 0 (0: not reported)"]
    assert hm.validate("fresnel", {hm.EPS_B: "0", "HS_rayReportBand": "5e-5"}) == []
    assert hm.validate("constant", {hm.EPS_B: "-1"}) == []                               # Fresnel only
    params = {hm.EPS_B: "0.2", "HS_rayReportBand": "5e-5"}
    e = hm.edits("rayTracing", "fresnel", params, _fv(c))
    assert e[f"MELTING/{hm.EPS_B}"] == "0.2" and e["MELTING/HS_rayReportBand"] == "5e-5"
    assert f"MELTING/{hm.EPS_B}" not in hm.edits("rayTracing", "constant", params, _fv(c))   # left as it is
