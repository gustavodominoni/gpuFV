"""Setup › Heat source: the power mode read from the file or from a pending edit (views_setup._curve_state)."""

from types import SimpleNamespace

from gpufv_ui.adapter import power_curve as pc
from gpufv_ui.adapter.foamdict import FoamDict
from gpufv_ui.web.views_setup import _curve_state

FV = """FoamFile { format ascii; class dictionary; object fvSolution; }
MELTING
{
    HS_Q            1500;
    Q_ramp_rate     1e9;
    tshift          0.17;
%s
}
"""
MULTI = """    HS_Q_profile    table
    (
        (0      0)        // ramp up
        (0.005  1500)
        (0.17   1500)
        (0.172  0)
    );"""


def _ctx(tmp_path, entry: str, pending=None):
    (tmp_path / "system").mkdir(exist_ok=True)
    (tmp_path / "system" / "fvSolution").write_text(FV % entry)
    return SimpleNamespace(case=tmp_path, pending=dict(pending or {}))


def test_mode_from_file_multiline_table(tmp_path):
    mode, pts, _ = _curve_state(_ctx(tmp_path, MULTI))
    assert mode == "curve" and pts == [(0.0, 0.0), (0.005, 1500.0), (0.17, 1500.0), (0.172, 0.0)]


def test_mode_without_entry_and_with_other_function1(tmp_path):
    assert _curve_state(_ctx(tmp_path, ""))[0] == "const"
    mode, pts, text = _curve_state(_ctx(tmp_path, "    HS_Q_profile    sine 1 2 3;"))
    assert mode == "other" and pts == [] and text.startswith("sine")


def test_pending_edit_wins_and_removal_means_const(tmp_path):
    key = (pc.FILE, pc.PATH)
    ctx = _ctx(tmp_path, MULTI, {key: None})
    assert _curve_state(ctx)[0] == "const"
    ctx.pending[key] = pc.format_table([(0, 0), (0.01, 900), (0.02, 0)])
    assert _curve_state(ctx)[:2] == ("curve", [(0.0, 0.0), (0.01, 900.0), (0.02, 0.0)])


def test_written_table_replaces_the_multiline_entry(tmp_path):
    """What the page stages is a single-line value FoamDict writes in place of the multi-line one."""
    _ctx(tmp_path, MULTI)
    d = FoamDict.from_file(tmp_path / "system" / "fvSolution")
    d.set(pc.PATH, pc.format_table([(0, 0), (0.002, 800), (0.1, 0)]))
    d2 = FoamDict(d.text)
    assert pc.parse(d2.get(pc.PATH)) == ("table", [(0.0, 0.0), (0.002, 800.0), (0.1, 0.0)])
    assert d2.get_float("MELTING/tshift") == 0.17
