"""Clearing time directories (adapter/timeclean.py): the choice, the plan, the
removal, and undoing cooling-mode actions of removed times."""

import pytest

from conftest import make_case
from gpufv_ui.adapter import cooling as co
from gpufv_ui.adapter import timeclean as tc
from gpufv_ui.adapter.fields import time_dirs
from gpufv_ui.adapter.foamdict import FoamDict

NAMES = ["0", "0.001", "0.002", "0.003", "0.004", "0.005"]


def test_choose_modes():
    assert tc.choose(NAMES, "results") == NAMES[1:]
    assert tc.choose(NAMES, "between") == NAMES[1:-1]
    assert tc.choose(NAMES, "after", after="0.002") == ["0.003", "0.004", "0.005"]
    assert tc.choose(NAMES, "after", after="0") == NAMES[1:]
    assert tc.choose(NAMES, "thin", every=2) == ["0.001", "0.003"]          # keeps 0, 0.002, 0.004 and the latest
    assert tc.choose(NAMES, "thin", every=3) == ["0.001", "0.002", "0.004"]
    assert tc.choose(["0"], "results") == []                                # the initial time is never removed
    with pytest.raises(tc.ClearError):
        tc.choose(NAMES, "after")
    with pytest.raises(tc.ClearError):
        tc.choose(NAMES, "everything")


def test_plan_and_execute(tmp_path, cfg):
    case = make_case(tmp_path / "runs", times=tuple(NAMES))
    (case / "processor0" / "0.004").mkdir(parents=True)
    (case / "processor0" / "0.004" / "U").write_text("x" * 100)
    (case / "processor0" / "0.001").mkdir()
    pl = tc.plan(case, cfg, "after", after="0.003")
    assert pl.remove == ["0.004", "0.005"] and pl.keep_latest == "0.003" and pl.proc_dirs == 1
    assert pl.nbytes >= 100 and not pl.refuse and not pl.history
    log = tc.execute(pl, cfg)
    assert [n for _, n in time_dirs(case)] == ["0", "0.001", "0.002", "0.003"]
    assert not (case / "processor0" / "0.004").exists() and (case / "processor0" / "0.001").exists()
    assert "latest kept 0.003" in log[-1]
    assert "[clear]" in (case / "log.run").read_text()
    # a plan made for other times is checked against the case again
    with pytest.raises(tc.ClearError):
        tc.execute(tc.Plan(case, ["0.005"], ["0"]), cfg)
    with pytest.raises(tc.ClearError):
        tc.execute(tc.Plan(case, ["0"], []), cfg)


def test_results_with_history(tmp_path, cfg):
    case = make_case(tmp_path / "runs", times=tuple(NAMES[:3]))
    (case / "log.gpuFVRun").write_text("Time = 0.001\n")
    (case / "gpuFV" / "runs" / "20261022-1").mkdir(parents=True)
    (case / "gpuFV" / "runs" / "20261022-1" / "events.jsonl").write_text("{}\n")
    (case / "gpuFV" / "status.json").write_text("{}")
    assert tc.plan(case, cfg, "results").history == []          # only when asked
    pl = tc.plan(case, cfg, "results", history=True)
    assert {p.name for p in pl.history} == {"log.gpuFVRun", "status.json", "20261022-1"}
    tc.execute(pl, cfg)
    assert [n for _, n in time_dirs(case)] == ["0"]
    assert not (case / "log.gpuFVRun").exists() and (case / "gpuFV" / "runs").is_dir()
    assert not any((case / "gpuFV" / "runs").iterdir())


def _cooled(case, *, edited_since: bool = False):
    """A run cooling mode sped up at t = 0.003 (maxDeltaT 4e-7 -> 2e-06)."""
    cdp = case / "system" / "controlDict"
    cd = FoamDict.from_file(cdp)
    old = cd.get("maxDeltaT")
    cd.set("maxDeltaT", "5e-6" if edited_since else "2e-06")
    cd.save()
    st = co.State(enabled=True, allow_restart=True, phase="solid", checked_time="0.005", solid_since=0.003)
    st.actions.append(co.Action("c1-1", ["speedup"], 0.003, "solid", "done", 1.0, 2.0, "0.003",
                                changes=[{"path": "maxDeltaT", "old": old, "new": "2e-06"}]))
    co.save(case, st)
    return old


def test_rewind_undoes_cooling(tmp_path, cfg):
    case = make_case(tmp_path / "runs", times=tuple(NAMES))
    old = _cooled(case)
    # keeping 0.003 keeps the action (it was decided on 0.003's data)
    pl = tc.plan(case, cfg, "after", after="0.003")
    assert pl.stale == [] and pl.reverts == []
    pl = tc.plan(case, cfg, "after", after="0.002")
    assert [a.id for a in pl.stale] == ["c1-1"]
    assert [(r.path, r.now, r.to, r.ok) for r in pl.reverts] == [("maxDeltaT", "2e-06", old, True)]
    log = tc.execute(pl, cfg)
    assert FoamDict.from_file(case / "system" / "controlDict").get("maxDeltaT") == old
    assert any(p.name.startswith("system_controlDict.") for p in (case / ".gpufv-ui" / "backups").iterdir())
    st = co.load(case)
    assert st.actions == [] and st.solid_since is None and st.phase == "" and st.checked_time == ""
    assert st.enabled and st.allow_restart                     # the settings stay
    assert any("cooling mode undone" in line for line in log)


def test_rewind_keeps_a_value_changed_since(tmp_path, cfg):
    case = make_case(tmp_path / "runs", times=tuple(NAMES))
    _cooled(case, edited_since=True)
    pl = tc.plan(case, cfg, "after", after="0.001")
    assert [(r.now, r.ok) for r in pl.reverts] == [("5e-6", False)]
    tc.execute(pl, cfg)
    assert FoamDict.from_file(case / "system" / "controlDict").get("maxDeltaT") == "5e-6"
    assert co.load(case).actions == []


def test_open_cooling_action_refuses(tmp_path, cfg):
    case = make_case(tmp_path / "runs", times=tuple(NAMES))
    _cooled(case)
    st = co.load(case)
    st.actions.append(co.Action("c2-1", ["coarse"], 0.004, "x", "stop_sent", 3.0, 3.0, "0.004"))
    co.save(case, st)
    pl = tc.plan(case, cfg, "after", after="0.001")
    assert "cooling mode" in pl.refuse
    with pytest.raises(tc.ClearError):
        tc.execute(pl, cfg)
    assert len(time_dirs(case)) == len(NAMES)
