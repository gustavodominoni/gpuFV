"""Cooling mode: adapter/cooling.py (pure logic) and services/cooling.py (the
watcher, with a fake process table, launcher and command file)."""

import json
from pathlib import Path

import numpy as np
import pytest

from gpufv_ui.adapter import cooling as co
from gpufv_ui.adapter.events import StepEvent
from gpufv_ui.adapter.foamdict import FoamDict
from gpufv_ui.adapter.launcher import ActionResult
from gpufv_ui.adapter.processes import SolverProcess
from gpufv_ui.services.cooling import CoolingWatcher, Effects

MELT = {"HS_Q": 4000.0, "Q_ramp_rate": 1e9, "tshift": 0.095, "HS_velocity": 0.06666667, "HS_lg": 0.002,
        "HS_a": 0.3e-3}

# -- t_off -------------------------------------------------------------------------------


def test_laser_off_ramp():
    lo = co.laser_off(MELT, 0.8, (0.0, 0.02))
    assert lo.t_off == pytest.approx(0.095 + 4000 / 1e9)
    assert "ramp" in lo.rule


def test_laser_off_instant_cut():
    lo = co.laser_off(MELT | {"Q_ramp_rate": 1e30}, 0.8, (0.0, 0.02))
    assert lo.t_off == pytest.approx(0.095)
    assert "cut" in lo.rule


def test_laser_off_beam_leaves_first():
    # an 8 mm domain: the beam (from z = 2 mm at 66.7 mm/s) is 3 HS_a past z max at (8.9 - 2) / 66.7 s
    lo = co.laser_off(MELT | {"tshift": 0.5}, 0.8, (0.0, 0.008))
    assert lo.t_off == pytest.approx((0.008 + 3 * 0.3e-3 - 0.002) / 0.06666667)
    assert "exits" in lo.rule
    # backwards travel leaves through z min
    lo = co.laser_off(MELT | {"tshift": 0.5, "HS_velocity": -0.1, "HS_lg": 0.004}, 0.8, (0.0, 0.008))
    assert lo.t_off == pytest.approx((0.004 + 0.0009) / 0.1)


def test_laser_off_none_when_on_until_end():
    lo = co.laser_off(MELT | {"tshift": 0.8}, 0.8, (0.0, 0.1))
    assert lo.t_off is None and "endTime" in lo.rule
    lo = co.laser_off(MELT | {"Q_ramp_rate": 0.0, "HS_velocity": 0.0}, 0.8, (0.0, 0.1))
    assert lo.t_off is None and "never ramped down" in lo.rule
    assert co.laser_off({}, 0.8, None).t_off is None


# -- phase detection -------------------------------------------------------------------------


def test_classify_metal_only():
    alpha = np.array([1.0, 1.0, 0.0, 0.6])
    eps = np.array([0.9, 0.0, 1.0, 0.2])     # the gas cell's epsilon1 is not molten metal
    T = np.array([1900.0, 1500.0, 3000.0, 1000.0])
    n, peak, mask = co.classify(alpha, eps, T)
    assert n == 1 and peak == 1900.0 and mask.tolist() == [True, False, False, False]
    n, peak, _ = co.classify(alpha, np.zeros(4), np.array(300.0))   # uniform T broadcasts
    assert n == 0 and peak == 300.0


def _c(t, molten, peak):
    return co.Check(t, co.fmt(t), molten, peak)


def test_decide_phases():
    s = co.Settings(peak_T=800.0, coarse_write=0.05)
    lo = co.LaserOff(0.1, "ramp")
    assert co.decide(s, lo, _c(0.05, 10, 2500), True, set(), None)[0] == "laser_on"
    assert co.decide(s, lo, _c(0.12, 3, 1900), True, set(), None)[:2] == ("liquid", [])
    assert co.decide(s, lo, _c(0.13, 0, 1500), False, set(), None)[:2] == ("liquid", [])   # epsilon not quiet
    assert co.decide(s, lo, _c(0.13, 0, 1500), True, set(), None)[1] == ["speedup"]
    # both due at the same write: one restart (combine) or the speed-up first
    assert co.decide(s, lo, _c(0.13, 0, 700), True, set(), None)[1] == ["speedup", "coarse"]
    s2 = co.Settings(peak_T=800.0, coarse_write=0.05, combine=False)
    assert co.decide(s2, lo, _c(0.13, 0, 700), True, set(), None)[1] == ["speedup"]
    assert co.decide(s, lo, _c(0.2, 0, 900), True, {"speedup"}, 0.13)[:2] == ("solid", [])
    assert co.decide(s, lo, _c(0.2, 0, 790), True, {"speedup"}, 0.13)[:2] == ("solid", ["coarse"])
    s3 = co.Settings(peak_T=None, after_solid_s=0.05, coarse_write=0.05)
    assert co.decide(s3, lo, _c(0.17, 0, 900), True, {"speedup"}, 0.13)[1] == []
    assert co.decide(s3, lo, _c(0.18, 0, 900), True, {"speedup"}, 0.13)[1] == ["coarse"]
    assert co.decide(s, lo, _c(0.3, 0, 400), True, {"speedup", "coarse"}, 0.13)[:2] == ("cooling", [])
    assert co.decide(s, co.LaserOff(None, "no"), _c(0.3, 0, 400), True, set(), None)[0] == "off"


def test_time_trigger_after_laser_off():
    s = co.Settings(after_laser_off_s=0.05, coarse_write=None)
    lo = co.LaserOff(0.18, "ramp")
    hot = co.Check(0.229, "0.229", molten_cells=900, metal_peak_T=1900.0, solidus=1773.3, liquid_cells=12)
    assert co.decide(s, lo, hot, True, set(), None)[:2] == ("liquid", [])
    hot.time = 0.230                                       # still molten: the time decides
    _, acts, why = co.decide(s, lo, hot, True, set(), None)
    assert acts == ["speedup"] and "0.05 s after laser off (t_off 0.18 s)" in why
    assert co.timed_switch(s, lo, hot) and not co.timed_switch(s, lo, co.Check(0.229, "0.229"))
    # None: only solidification, as before
    off = co.Settings(after_laser_off_s=None, coarse_write=None)
    assert co.decide(off, lo, hot, True, set(), None)[1] == []
    cold = co.Check(0.23, "0.23", molten_cells=900, metal_peak_T=1100.0, solidus=1773.3, liquid_cells=0)
    _, acts, why = co.decide(off, lo, cold, True, set(), None)
    assert acts == ["speedup"] and why.startswith("solidified: metal peak T 1100 K < 1773.3 K")
    # the switch with after_solid_s = 0 and combine: one action with both changes
    both = co.Settings(after_laser_off_s=0.05, after_solid_s=0.0, peak_T=None, coarse_write=0.05, combine=True)
    assert co.decide(both, lo, hot, True, set(), None)[1] == ["speedup", "coarse"]
    assert co.decide(both, lo, hot, True, set(), 0.23)[1] == ["speedup", "coarse"]


def test_solid_is_metal_peak_T_below_solidus(tmp_path):
    case = tmp_path / "case"
    (case / "constant").mkdir(parents=True)
    (case / "constant" / "physicalProperties.phase1").write_text("Tsolidus 1773;\nTliquidus 1805;\n")
    d = case / "0.3"
    d.mkdir()
    # metal, cold part-gas interface cells (epsilon1 1 like the gas), gas
    _field(d / "alpha.phase1", [1.0, 0.55, 0.55, 0.0])
    _field(d / "epsilon1", [0.0, 1.0, 1.0, 1.0])
    _field(d / "Temperature", [1000.0, 1100.0, 1100.0, 2500.0])
    c = co.check_time(case, "0.3")
    assert c.molten_cells == 2 and c.liquid_cells == 0 and c.solidus == 1773.0 and co.is_solid(c, True)
    assert not co.is_solid(c, False)                       # eps_check (opt-in) still gates when asked
    assert co.check_time(case, "0.3", margin=700.0).liquid_cells == 2      # 1100 K >= 1773 - 700
    _field(d / "Temperature", [1800.0, 1100.0, 1100.0, 2500.0])           # one metal cell above Tsolidus
    c = co.check_time(case, "0.3")
    assert c.liquid_cells == 1 and not co.is_solid(c, True)
    assert "1800 K >= 1773 K" in co.decide(co.Settings(after_laser_off_s=None), co.LaserOff(0.1, ""), c, True,
                                            set(), None)[2]
    assert not co.Settings().eps_check
    # metal B: its cells use its own Tsolidus
    (case / "constant" / "physicalProperties.metalB").write_text("Tsolidus 1600;\n")
    _field(d / "Temperature", [1700.0, 1100.0, 1100.0, 2500.0])
    _field(d / "alpha.metalB", [0.0, 0.0, 0.0, 0.0])
    assert co.check_time(case, "0.3").liquid_cells == 0
    _field(d / "alpha.metalB", [1.0, 0.0, 0.0, 0.0])
    c = co.check_time(case, "0.3")
    assert c.liquid_cells == 1 and c.solidus == 1600.0
    # no Tsolidus: the molten count decides, as before
    assert co.check_time(tmp_path / "none", "0.3").error
    c = co.Check(0.3, "0.3", molten_cells=0, metal_peak_T=1000.0)
    assert co.is_solid(c, True) and not co.is_solid(co.Check(0.3, "0.3", molten_cells=1), True)


def test_settings_json_with_and_without_new_keys(tmp_path):
    st = co.State(settings=co.Settings(after_laser_off_s=0.0, solid_margin_K=20.0, eps_check=True, after_solid_s=0.0))
    co.save(tmp_path, st)
    assert co.load(tmp_path).settings == st.settings
    st.settings.after_laser_off_s = None
    co.save(tmp_path, st)
    assert co.load(tmp_path).settings.after_laser_off_s is None
    # a cooling.json written before these keys existed: the defaults
    old = {k: v for k, v in co.Settings().to_json().items() if k not in ("after_laser_off_s", "solid_margin_K")}
    (tmp_path / ".gpufv-ui" / "cooling.json").write_text(json.dumps({"enabled": True, "settings": old | {
        "eps_check": True}}))
    s = co.load(tmp_path).settings
    assert s.after_laser_off_s == 0.05 and s.solid_margin_K == 0.0 and s.eps_check
    bad = co.Settings.from_json({"after_laser_off_s": -1, "solid_margin_K": "x"})
    assert bad.after_laser_off_s == 0.05 and bad.solid_margin_K == 0.0


def test_eps_quiet():
    def ev(n):
        return StepEvent(0.0, None, None, None, None, None, eps_iterations=n)
    assert co.eps_quiet([ev(1)] * 50, 50, 2)[0]
    assert not co.eps_quiet([ev(1)] * 49 + [ev(3)], 50, 2)[0]
    assert not co.eps_quiet([ev(1)] * 10, 50, 2)[0]           # not enough steps yet
    ok, note = co.eps_quiet([StepEvent(0.0, None, None, None, None, None)] * 5, 50, 2)
    assert ok and "skipped" in note


# -- alignment and edits ------------------------------------------------------------------------


def test_align_interval():
    assert co.align_interval(0.8, 0.05) == pytest.approx(0.05)
    assert co.align_interval(0.105, 0.05) == pytest.approx(0.0525)      # 2 intervals
    assert co.align_interval(0.004, 0.001) == pytest.approx(0.001)
    assert co.align_interval(0.03, 0.05) == pytest.approx(0.03)         # at least one interval
    assert co.align_interval(None, 0.05) == 0.05


CD = """FoamFile
{
    format      ascii;
    class       dictionary;
    object      controlDict;
}
application     foamRun;
startFrom       latestTime;
endTime         0.105; // end
writeControl    adjustableRunTime;
writeInterval   1e-3;
maxCo           0.2;
maxDeltaT       4e-7;   // keep comment
runTimeModifiable yes;
"""


def test_planned_changes_text_edit():
    cd = FoamDict(CD)
    ch, notes = co.planned_changes(cd, ["speedup", "coarse"], co.Settings())
    assert [(c.path, c.old, c.new) for c in ch] == [("maxDeltaT", "4e-7", "2e-06"), ("writeInterval", "1e-3", "0.0525")]
    assert any("0.0525" in n for n in notes)
    co.apply_changes(cd, ch)
    assert "maxDeltaT       2e-06;   // keep comment" in cd.text and "endTime         0.105; // end" in cd.text
    # never lowers a value
    ch, notes = co.planned_changes(FoamDict(CD.replace("4e-7", "5e-6")), ["speedup"], co.Settings())
    assert ch == [] and "already" in notes[0]
    ch, notes = co.planned_changes(FoamDict(CD.replace("adjustableRunTime", "timeStep")), ["coarse"], co.Settings())
    assert ch == [] and "timeStep" in notes[0]


def test_state_roundtrip_and_tolerant(tmp_path):
    st = co.State(enabled=True, allow_restart=True, settings=co.Settings(peak_T=None, max_delta_t=3e-6))
    st.actions.append(co.Action("c1", ["speedup"], 0.1, "r", "done", 1.0, 2.0))
    co.save(tmp_path, st)
    back = co.load(tmp_path)
    assert back.enabled and back.settings.peak_T is None and back.settings.max_delta_t == 3e-6
    assert back.applied() == {"speedup"} and back.open_action() is None
    (tmp_path / ".gpufv-ui" / "cooling.json").write_text('{"enabled": true, "settings": {"max_delta_t": -1}, '
                                                         '"actions": [{"id": "x", "kinds": [], "sim_time": 0, '
                                                         '"reason": "", "step": "stopped", "created": 0, '
                                                         '"updated": 0, "unknown": 1}]}')
    bad = co.load(tmp_path)
    assert bad.settings.max_delta_t == 2e-6 and bad.open_action().id == "x" and bad.holds_gpu()


def test_eta_and_steps():
    st = co.State(enabled=True, settings=co.Settings(max_delta_t=2e-6))
    st.set_laser(co.LaserOff(0.1, "ramp", velocity=0.1, radius=0.25e-3))
    # 4 HS_a / v = 10 ms of dwell: switch at 0.11 s
    e = co.eta(st, t=0.05, end=0.5, sim_rate=1e-4, delta_t=4e-7, s_per_step=0.04)
    assert e.t_switch == pytest.approx(0.11)
    want = (0.11 - 0.05) / 1e-4 + (0.5 - 0.11) / 2e-6 * 0.04 + co.RESTART_SECONDS
    assert e.seconds == pytest.approx(want)
    st.actions.append(co.Action("c1", ["speedup"], 0.12, "", "done", 0, 0))
    assert co.eta(st, t=0.2, end=0.5, sim_rate=1e-4, delta_t=2e-6, s_per_step=0.04) is None   # measured already
    n, t_sw = co.cooled_steps(co.State(enabled=True, settings=st.settings, velocity=0.1),
                              co.LaserOff(0.1, "ramp", velocity=0.1, radius=0.25e-3), 0.5, 4e-7)
    assert t_sw == pytest.approx(0.11) and n == pytest.approx(0.11 / 4e-7 + 0.39 / 2e-6)
    assert co.cooled_steps(co.State(enabled=False), co.LaserOff(0.1, ""), 0.5, 4e-7) is None
    # the set time after laser off, when it comes before the expected solidification
    early = co.Settings(max_delta_t=2e-6, after_laser_off_s=0.004)
    st2 = co.State(enabled=True, settings=early)
    st2.set_laser(co.LaserOff(0.1, "ramp", velocity=0.1, radius=0.25e-3))
    assert co.eta(st2, t=0.05, end=0.5, sim_rate=1e-4, delta_t=4e-7, s_per_step=0.04).t_switch == pytest.approx(0.104)
    assert co.cooled_steps(st2, co.LaserOff(0.1, "ramp", velocity=0.1, radius=0.25e-3), 0.5, 4e-7)[1] == \
        pytest.approx(0.104)
    assert co.saving(st2, FoamDict(CD.replace("0.105", "0.5")), 0.04).t_switch == pytest.approx(0.104)


# -- the watcher ---------------------------------------------------------------------------

HDR = "FoamFile\n{{\n    format ascii;\n    class volScalarField;\n    object {name};\n}}\n"


def _field(path: Path, vals):
    body = "\n".join(str(v) for v in vals)
    path.write_text(HDR.format(name=path.name) + f"internalField nonuniform List<scalar> {len(vals)}\n(\n{body}\n);\n"
                    "boundaryField {}\n")


def _write_time(case: Path, name: str, molten: int, peak: float, extra: bool = True):
    d = case / name
    (d / "uniform").mkdir(parents=True)
    (d / "uniform" / "time").write_text("value " + name + ";\n")
    n = 8
    alpha = [1.0] * 6 + [0.0] * 2
    eps = [1.0] * molten + [0.0] * (n - molten)
    T = [peak] + [500.0] * 5 + [2000.0] * 2           # the gas is hotter than the metal: not counted
    _field(d / "alpha.phase1", alpha)
    _field(d / "epsilon1", eps)
    _field(d / "Temperature", T)
    for f in ("U", "p_rgh") + (("phi",) if extra else ()):
        _field(d / f, [0.0] * n)


FVS = "FoamFile\n{\n    format ascii;\n    class dictionary;\n    object fvSolution;\n}\n" \
      "MELTING\n{\n    HS_Q 4000;\n    Q_ramp_rate 1e9;\n    tshift 0.0005;\n    HS_velocity 0;\n    HS_lg 0.002;\n" \
      "    HS_a 0.3e-3;\n}\n"


class Fake:
    """Process table, launcher, command file and gpuFV status of one case."""

    def __init__(self, case: Path):
        self.case = case
        self.now = 1000.0
        self.procs: dict[Path, SolverProcess] = {case.resolve(): SolverProcess(111, 1, case, ("gpuFVRun",), "gpuFVRun",
                                                                               None)}
        self.alive_pids = {111}
        self.starts = 0
        self.start_ok = True
        self.commands: list[str] = []
        self.finished_reason: str | None = None
        self.status_data: dict = {"run_id": "run1", "steps_done": 5000, "state": "running"}

    def effects(self) -> Effects:
        def start(case):
            self.starts += 1
            return ActionResult("resume", [], self.start_ok, "resumed" if self.start_ok else "boom", ok=self.start_ok)

        def command(case, cid):
            self.commands.append(cid)
            p = case / "gpuFV" / "commands.jsonl"
            with open(p, "a") as f:
                f.write(json.dumps({"id": cid, "command": "stop", "args": {"write": True}}) + "\n")
            return ActionResult("stop", [], True, "sent")

        class S:
            def __init__(s, d):
                s.data = d
                s.state = d.get("state", "")
                s.pid = None

            def get(s, k, default=None):
                return s.data.get(k, default)

        steps = [StepEvent(0.0, None, None, None, None, None, eps_iterations=1)] * 60
        return Effects(procs=lambda: dict(self.procs), start=start, command=command,
                       status=lambda case: S(self.status_data),
                       step_events=lambda case, n: steps,
                       last_events=lambda case: ([{"type": "run_finished", "reason": self.finished_reason}]
                                                 if self.finished_reason else []),
                       alive=lambda pid: pid in self.alive_pids, clock=lambda: self.now)


@pytest.fixture
def setup(tmp_path, cfg):
    case = tmp_path / "runs" / "cool"
    (case / "system").mkdir(parents=True)
    (case / "gpuFV").mkdir()
    (case / "system" / "controlDict").write_text(CD.replace("0.105", "0.004"))
    (case / "system" / "fvSolution").write_text(FVS)
    (case / "log.run").write_text("start ...\n")
    st = co.State(enabled=True, allow_restart=True,           # the maxDeltaT path (solid mode: test_speed_options)
                  settings=co.Settings(eps_steps=50, peak_T=800.0, coarse_write=0.002, combine=True,
                                       solid_mode=False))
    co.save(case, st)
    cfg.dry_run = False
    fake = Fake(case)
    msgs: list[tuple[str, str]] = []
    w = CoolingWatcher(cfg, lambda lvl, txt: msgs.append((lvl, txt)), fake.effects())
    return case, cfg, fake, w, msgs


def _cd(case):
    return FoamDict.from_file(case / "system" / "controlDict")


def test_watcher_full_flow_and_no_double_action(setup):
    case, cfg, fake, w, msgs = setup
    _write_time(case, "0.0004", 3, 2500.0)
    assert w.tick_case(case).phase == "laser_on"
    _write_time(case, "0.0006", 2, 1900.0)
    assert w.tick_case(case).phase == "liquid"
    _write_time(case, "0.0008", 0, 1200.0)          # solid, metal still above 800 K: speed-up only
    st = w.tick_case(case)
    a = st.open_action()
    assert a.step == "stop_sent" and a.kinds == ["speedup"] and fake.commands == [a.command_id]
    assert w.holds_gpu()
    # a UI restart (new watcher, same files; back in dry-run mode): nothing sent twice, and the action
    # begun in live mode is finished
    cfg.dry_run = True
    w2 = CoolingWatcher(cfg, lambda *x: None, fake.effects())
    fake.now += 30
    assert w2.tick_case(case).open_action().step == "stop_sent" and len(fake.commands) == 1
    # the process exits after writing a complete time
    fake.procs.clear()
    fake.alive_pids.clear()
    fake.finished_reason = "stopped"
    _write_time(case, "0.00081", 0, 1190.0)
    st = w2.tick_case(case)
    a = st.open_action()
    assert a.step == "resume_sent" and fake.starts == 1 and a.stopped_time == "0.00081"
    assert _cd(case).get("maxDeltaT") == "2e-06"
    assert (case / a.backup / "controlDict").read_text().count("4e-7") == 1
    origin = json.loads((case / ".gpufv-ui" / "origin.json").read_text())
    assert origin["edits"][-1]["path"] == "maxDeltaT" and origin["edits"][-1]["sim_time"] == 0.0008
    # another restart before the new process shows up: no second start
    w3 = CoolingWatcher(cfg, lambda *x: None, fake.effects())
    fake.now += 20
    assert w3.tick_case(case).open_action().step == "resume_sent" and fake.starts == 1
    fake.procs[case.resolve()] = SolverProcess(222, 1, case, ("gpuFVRun",), "gpuFVRun", None)
    fake.alive_pids.add(222)
    fake.status_data = {"run_id": "run2", "steps_done": 3, "state": "running"}
    assert w3.tick_case(case).open_action().step == "resumed"
    fake.status_data["steps_done"] = 25
    st = w3.tick_case(case)
    assert st.open_action() is None and st.phase == "solid" and st.applied() == {"speedup"}
    assert not w3.holds_gpu()
    log = (case / "log.run").read_text()
    assert log.count("[cooling]") >= 4 and "stopping PID 111" in log and "resumed as PID 222" in log
    # then the coarse writes, once the metal is below 800 K (a new action: live mode again); runTimeModifiable is
    # on, so it goes into the running case: no stop, no restart
    cfg.dry_run = False
    _write_time(case, "0.001", 0, 700.0)
    st = w3.tick_case(case)
    a = st.actions[-1]
    assert st.open_action() is None and a.step == "done" and a.kinds == ["coarse"]
    assert a.changes[0]["path"] == "writeInterval" and a.changes[0]["new"] == "0.002"
    assert _cd(case).get("writeInterval") == "0.002" and (case / a.backup / "controlDict").is_file()
    assert len(fake.commands) == 1 and fake.starts == 1 and st.phase == "cooling"


def test_watcher_time_trigger_sets_switch_time(setup):
    case, cfg, fake, w, msgs = setup
    (case / "constant").mkdir()
    (case / "constant" / "physicalProperties.phase1").write_text("Tsolidus 1773;\n")
    st = co.load(case)
    st.settings = co.Settings(after_laser_off_s=0.0002, after_solid_s=0.0, peak_T=None, coarse_write=0.002,
                              combine=True, solid_mode=False)
    co.save(case, st)
    _write_time(case, "0.0006", 3, 2500.0)              # laser off at 0.000504 s: not yet 0.0002 s later
    st = w.tick_case(case)
    assert st.phase == "liquid" and st.solid_since is None and fake.commands == []
    _write_time(case, "0.0008", 3, 2500.0)              # still molten, but the time has passed
    st = w.tick_case(case)
    a = st.open_action()
    assert st.solid_since == 0.0008 and a.kinds == ["speedup", "coarse"] and "after laser off" in a.reason
    assert [ch["path"] for ch in a.changes] == ["maxDeltaT", "writeInterval"] and len(fake.commands) == 1


def test_resume_failure_restores_and_does_not_retry(setup):
    case, cfg, fake, w, msgs = setup
    _write_time(case, "0.0006", 0, 1200.0)
    w.tick_case(case)
    fake.procs.clear()
    fake.alive_pids.clear()
    fake.finished_reason = "stopped"
    _write_time(case, "0.00061", 0, 1190.0)
    assert w.tick_case(case).open_action().step == "resume_sent"
    assert _cd(case).get("maxDeltaT") == "2e-06"
    fake.now += co.RESUME_TIMEOUT + 1                 # it never appears
    st = w.tick_case(case)
    assert st.phase == "failed" and st.actions[-1].step == "failed" and "restored" in st.actions[-1].error
    assert _cd(case).get("maxDeltaT") == "4e-7"
    assert any(lvl == "error" for lvl, _ in msgs)
    _write_time(case, "0.0007", 0, 1100.0)
    fake.now += 100
    w.tick_case(case)
    assert fake.starts == 1 and len(fake.commands) == 1


def test_start_error_restores(setup):
    case, cfg, fake, w, msgs = setup
    fake.start_ok = False
    _write_time(case, "0.0006", 0, 1200.0)
    w.tick_case(case)
    fake.procs.clear()
    fake.alive_pids.clear()
    fake.finished_reason = "stopped"
    _write_time(case, "0.00061", 0, 1190.0)
    st = w.tick_case(case)
    assert st.phase == "failed" and _cd(case).get("maxDeltaT") == "4e-7" and fake.starts == 1


def test_incomplete_stop_write_is_not_resumed(setup):
    case, cfg, fake, w, msgs = setup
    _write_time(case, "0.0006", 0, 1200.0)
    w.tick_case(case)
    fake.procs.clear()
    fake.alive_pids.clear()
    fake.finished_reason = "stopped"
    _write_time(case, "0.00061", 0, 1190.0, extra=False)    # phi missing
    st = w.tick_case(case)
    assert st.phase == "failed" and "phi" in st.actions[-1].error
    assert fake.starts == 0 and _cd(case).get("maxDeltaT") == "4e-7"


def test_crash_instead_of_stop(setup):
    case, cfg, fake, w, msgs = setup
    _write_time(case, "0.0006", 0, 1200.0)
    w.tick_case(case)
    fake.procs.clear()
    fake.alive_pids.clear()
    st = w.tick_case(case)                              # no run_finished event
    assert st.phase == "failed" and fake.starts == 0


def test_watch_only_and_dry_run_do_nothing(setup):
    case, cfg, fake, w, msgs = setup
    st = co.load(case)
    st.allow_restart = False
    co.save(case, st)
    _write_time(case, "0.0006", 0, 1200.0)
    st = w.tick_case(case)
    assert fake.commands == [] and st.open_action() is None and "not allowed" in st.note
    st.allow_restart = True
    st.checked_time = ""
    co.save(case, st)
    cfg.dry_run = True
    st = w.tick_case(case)
    assert fake.commands == [] and "dry run" in st.note


def test_disabled_and_not_running_do_nothing(setup):
    case, cfg, fake, w, msgs = setup
    _write_time(case, "0.0006", 0, 1200.0)
    fake.procs.clear()
    st = w.tick_case(case)
    assert fake.commands == [] and st.checked_time == ""
    st.enabled = False
    co.save(case, st)
    fake.procs[case.resolve()] = SolverProcess(111, 1, case, ("gpuFVRun",), "gpuFVRun", None)
    w.tick_case(case)
    assert fake.commands == []


def test_second_watcher_skips_while_locked(setup):
    import fcntl
    case, cfg, fake, w, msgs = setup
    _write_time(case, "0.0006", 0, 1200.0)
    with open(case / ".gpufv-ui" / "cooling.lock", "a") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)      # another UI server is in its tick
        assert w.tick_case(case) is None and fake.commands == []
    assert w.tick_case(case).open_action().step == "stop_sent" and len(fake.commands) == 1


def test_nothing_to_change_needs_no_restart(setup):
    case, cfg, fake, w, msgs = setup
    (case / "system" / "controlDict").write_text(CD.replace("0.105", "0.004").replace("4e-7", "5e-6"))
    _write_time(case, "0.0006", 0, 1200.0)
    st = w.tick_case(case)
    assert fake.commands == [] and st.applied() == {"speedup"} and st.phase == "solid"


def test_watcher_solid_mode_in_file_no_restart(setup):
    """solidMode yes in fvSolution: gpuFV switches by itself; the watcher only waits for its log line, takes the
    switch time from it and then coarsens the writes live (runTimeModifiable)."""
    case, cfg, fake, w, msgs = setup
    (case / "system" / "fvSolution").write_text(FVS.replace("HS_a 0.3e-3;", "HS_a 0.3e-3;\n    solidMode yes;"))
    st = co.load(case)
    st.settings.solid_mode = True
    co.save(case, st)
    _write_time(case, "0.0008", 0, 1200.0)            # solid by the UI's test, but gpuFV has not switched yet
    st = w.tick_case(case)
    assert st.phase == "liquid" and st.open_action() is None
    assert fake.commands == [] and st.solid_since is None and st.actions == []
    lo = co.laser_off_case(case)
    c = co.check_time(case, "0.0008")
    assert co.decide(st.settings, lo, c, True, set(), None, solid_mode_on=True)[2].startswith(
        "waiting for gpuFV's solid mode")
    (case / "log.gpuFVRun").write_text("Time = 0.00085\ngpuFV: solid mode from t = 0.00085 s (metal peak T 1100 K, "
                                       "TSolidus 1773 K): energy equation only, maxDeltaT 0.0001\n")
    _write_time(case, "0.0009", 0, 1100.0)
    st = w.tick_case(case)
    assert st.solid_since == 0.00085 and st.phase == "solid" and fake.commands == []
    _write_time(case, "0.001", 0, 700.0)              # below peak_T: the coarse writes, live
    st = w.tick_case(case)
    assert st.phase == "cooling" and fake.commands == [] and fake.starts == 0
    assert _cd(case).get("writeInterval") == "0.002"


def test_watcher_restart_writes_solid_mode(setup):
    """A running case without solidMode: the speed-up restart writes solidMode yes into fvSolution (backed up)
    instead of maxDeltaT; a failed resume restores fvSolution."""
    case, cfg, fake, w, msgs = setup
    st = co.load(case)
    st.settings.solid_mode = True
    co.save(case, st)
    _write_time(case, "0.0008", 0, 1200.0)
    a = w.tick_case(case).open_action()
    assert a.kinds == ["speedup"] and a.changes == [{"path": "MELTING/solidMode", "old": None, "new": "yes",
                                                     "file": "system/fvSolution"}]
    fake.procs.clear()
    fake.alive_pids.clear()
    fake.finished_reason = "stopped"
    _write_time(case, "0.00081", 0, 1190.0)
    a = w.tick_case(case).open_action()
    assert a.step == "resume_sent"
    assert FoamDict.from_file(case / "system" / "fvSolution").get("MELTING/solidMode") == "yes"
    assert _cd(case).get("maxDeltaT") == "4e-7"                       # controlDict untouched
    assert "solidMode" not in (case / a.backup / "fvSolution").read_text()
    fake.now += co.RESUME_TIMEOUT + 1
    st = w.tick_case(case)
    assert st.phase == "failed" and "fvSolution restored" in st.actions[-1].error
    assert FoamDict.from_file(case / "system" / "fvSolution").get("MELTING/solidMode") is None


def test_solid_mode_eta_and_restarts(tmp_path):
    st = co.State(enabled=True, settings=co.Settings(max_delta_t=2e-6))
    st.set_laser(co.LaserOff(0.1, "ramp", velocity=0.1, radius=0.25e-3))
    plain = co.eta(st, t=0.05, end=0.5, sim_rate=1e-4, delta_t=4e-7, s_per_step=0.04)
    solid = co.eta(st, t=0.05, end=0.5, sim_rate=1e-4, delta_t=4e-7, s_per_step=0.04, solid_dt=1e-4,
                   solid_in_file=True)
    assert solid.seconds < plain.seconds and "solid mode" in solid.note and "0 restarts" in solid.note
    assert co.restarts(st.settings, True) == 0 and co.restarts(st.settings) == 1
    n_solid = co.cooled_steps(st, co.LaserOff(0.1, "ramp", velocity=0.1, radius=0.25e-3), 0.5, 4e-7, 1e-4)[0]
    assert n_solid == pytest.approx(0.11 / 4e-7 + 0.39 / 1e-4)
    case = tmp_path / "c"
    (case / "system").mkdir(parents=True)
    (case / "system" / "fvSolution").write_text(FVS)
    assert co.solid_eta_args(case) == {}
    (case / "system" / "fvSolution").write_text(FVS.replace("HS_a 0.3e-3;", "HS_a 0.3e-3; solidMode on; "
                                                            "solidModeMaxDeltaT 5e-5;"))
    assert co.solid_eta_args(case) == {"solid_dt": 5e-5, "solid_in_file": True}


def test_enable_solid_mode_before_start(tmp_path):
    case = tmp_path / "c"
    (case / "system").mkdir(parents=True)
    (case / "system" / "fvSolution").write_text(FVS)
    msg = co.enable_solid_mode(case, tmp_path)                  # no binaries snapshot: the current build
    assert "solidMode yes written" in msg
    assert FoamDict.from_file(case / "system" / "fvSolution").get("MELTING/solidMode") == "yes"
    assert co.enable_solid_mode(case, tmp_path) == ""           # already set: left alone
    (case / "system" / "fvSolution").write_text(FVS.replace("HS_a 0.3e-3;", "HS_a 0.3e-3; solidMode no;"))
    assert co.enable_solid_mode(case, tmp_path) == ""           # the user's 'no' stays

def test_watcher_stands_down_for_active_window_runs(setup):
    case, cfg, fake, w, msgs = setup
    (case / "activeWindow").mkdir()
    _write_time(case, "0.0008", 0, 1200.0)
    st = w.tick_case(case)
    assert fake.commands == [] and st.actions == [] and any("active-window" in t for _, t in msgs)