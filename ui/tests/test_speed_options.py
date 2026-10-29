"""gpuFV's MELTING speed options (solidSurfaceTension/Marangoni, solidMode): reading, the pending edits of the
Solution controls switches, validation, the recommendation, the solid-mode log line and the binaries check."""

import subprocess

from gpufv_ui.adapter import speed_options as so
from gpufv_ui.adapter.foamdict import FoamDict

FV = """FoamFile { format ascii; class dictionary; object fvSolution; }
MELTING
{
    HS_Q            1500;
    solidSurfaceTension no;
}
"""


def test_read_with_pending_and_switch_words():
    d = FoamDict(FV)
    o = so.read(d)
    assert not o.liquid_surface_only and o.surface_mixed and not o.solid_mode
    o = so.read(d, {(so.FILE, "MELTING/solidSurfaceMarangoni"): "off", (so.FILE, so.SOLID): "on",
                    (so.FILE, "MELTING/solidModeMaxDeltaT"): "5e-5"})
    assert o.liquid_surface_only and not o.surface_mixed and o.solid_mode and so.max_delta_t(o) == 5e-5
    assert so.max_delta_t(so.read(None)) == 1e-4
    assert so.is_yes("yes") and so.is_yes("off") is False and so.is_yes(None) is None and so.is_yes("0.5") is None


def test_edits_for_the_switches():
    d = FoamDict(FV)
    assert so.surface_edits(True, d) == {k: "no" for k in so.SURFACE_KEYS}
    assert so.surface_edits(False, d) == {"MELTING/solidSurfaceTension": None}      # only what the file has
    e = so.solid_edits(True, {"solidModeStart": "", "solidModeMargin": "30", "solidModeMaxDeltaT": None,
                              "solidModeCheckInterval": ""}, d)
    assert e == {so.SOLID: "yes", "MELTING/solidModeMargin": "30"}
    d2 = FoamDict(FV.replace("HS_Q            1500;", "HS_Q 1500; solidMode yes; solidModeMargin 30;"))
    assert so.solid_edits(False, {}, d2) == {so.SOLID: None, "MELTING/solidModeMargin": None}
    # an emptied value removes the file's entry (gpuFV's default applies)
    assert so.solid_edits(True, {"solidModeMargin": ""}, d2) == {so.SOLID: "yes", "MELTING/solidModeMargin": None}
    d2.set(so.SOLID, "no")
    assert FoamDict(d2.text).get(so.SOLID) == "no"


def test_validation_and_recommendation():
    assert so.validate_params({"solidModeCheckInterval": "2.5", "solidModeMaxDeltaT": "0", "solidModeMargin": "-1",
                               "solidModeStart": "x"}) == [
        "solidModeCheckInterval: a whole number of steps >= 1", "solidModeMaxDeltaT: must be > 0",
        "solidModeMargin: must be >= 0", "solidModeStart: 'x' is not a number"]
    assert so.validate_params({"solidModeStart": "", "solidModeCheckInterval": "100"}) == []
    off = so.Options()
    assert "longer than the laser-on time" in so.recommendation(0.375, 0.8, off)
    assert so.recommendation(0.5, 0.8, off) == ""                                 # cooling 0.3 s < 0.5 s on
    assert so.recommendation(0.375, 0.8, so.Options(liquid_surface_only=True, solid_mode=True)) == ""
    assert so.recommendation(None, 0.8, off) == ""


def test_solid_mode_log_line():
    log = (b"Time = 0.3\n...\ngpuFV: solid mode from t = 0.41234 s (metal peak T 1650 K, TSolidus 1723 K): "
           b"energy equation only, maxDeltaT 0.0001\nTime = 0.4124\n")
    assert so.entered_at(log) == 0.41234 and so.entered_at(b"Time = 1\n") is None


def test_binaries_support(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    g = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True)  # noqa
    g("init", "-q")
    g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "old")
    old = g("rev-parse", "--short", "HEAD").stdout.strip()
    g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "solid mode")
    new = g("rev-parse", "--short", "HEAD").stdout.strip()
    case = tmp_path / "case"
    case.mkdir()
    assert so.support(case, repo, metal_b=False)[0]                               # no snapshot: current build
    (case / "gpufv-binaries").mkdir()
    (case / "gpufv-binaries" / "commit.txt").write_text(f"{old} old\n")
    so_commit = so.SOLID_COMMIT
    try:
        so.SOLID_COMMIT = new
        ok, why = so.support(case, repo, metal_b=False)
        assert not ok and "predate solid mode" in why
        (case / "gpufv-binaries" / "commit.txt").write_text(f"{new} solid\n")
        assert so.support(case, repo, metal_b=False)[0]
    finally:
        so.SOLID_COMMIT = so_commit
    assert not so.support(case, tmp_path / "nowhere", metal_b=True)[0]             # git fails: not assumed
