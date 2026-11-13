"""Active-window runs (tools/active_window.py): log/plan parsing, requirements, the dry-run plan on a temporary
copy (nothing written into the case), the ETA over the planned parts, the stop steps, process mapping."""

from pathlib import Path

import pytest

from gpufv_ui.adapter import active_window as aw
from gpufv_ui.adapter import launcher as la
from gpufv_ui.adapter.processes import SolverProcess, case_key

DRIVER = Path.home() / "gpuFV" / "tools" / "active_window.py"

LOG = """11:10:59 case /r/c: 450 slabs of 66.7 um to z 30.000 mm; beam z = 2.500 mm + 0.06666667 m/s * t, laser off 0.37502 s, endTime 0.8 s; margin 4.00 mm, chunk 3.00 mm
11:10:59 segment 1: t 0 -> 0.045 s, window 143 of 450 slabs (32%, z to 9.533 mm), beam at 2.500 mm
11:12:39 case /r/c: 450 slabs of 66.7 um to z 30.000 mm; beam z = 2.500 mm + 0.06666667 m/s * t, laser off 0.37502 s, endTime 0.8 s; margin 4.00 mm, chunk 3.00 mm
11:12:39 segment 1: t 0 -> 0.045 s, window 143 of 450 slabs (32%, z to 9.533 mm), beam at 2.500 mm
resized /r/c/activeWindow/src_0 (450 slabs) -> /r/c/activeWindow/w_0 (143 slabs, z end 9.533333333) at t = 0
13:40:02 segment 1: 61234 steps in 8800 s
13:40:31 segment 1: latest write 0.045 grown to /r/c; 44 more in the background
13:40:31 segment 2: t 0.045 -> 0.09 s, window 188 of 450 slabs (42%, z to 12.533 mm), beam at 5.500 mm
"""


def test_parse_takes_the_last_run_and_its_parts():
    p = aw.parse(LOG)
    assert (p.nz, p.dz_um, p.z_max_mm, p.t_off, p.end_time, p.margin_mm, p.chunk_mm) == \
        (450, 66.7, 30.0, 0.37502, 0.8, 4.0, 3.0)
    assert [(g.n, g.t0, g.t1, g.nw) for g in p.segments] == [(1, 0.0, 0.045, 143), (2, 0.045, 0.09, 188)]
    s1 = p.segments[0]
    assert (s1.steps, s1.wall_s, s1.grown, round(s1.share, 3)) == (61234, 8800.0, "0.045", 0.318)
    assert p.last_kind == "segment" and not p.end_reached and p.current().n == 2
    full = aw.parse("t = 0.3: the window would reach the plate's end: the full case runs to 0.425 s\n"
                    "t = 0.425: the window would reach the plate's end: the full case runs to 0.8 s\n"
                    "endTime reached (0.8)")
    assert [(g.full, g.t0, g.t1) for g in full.segments] == [(True, 0.3, 0.425), (True, 0.425, 0.8)]
    assert full.end_reached and full.last_kind == "end"
    assert aw.parse(LOG + "13:41:00 segment 2: 10 steps in 3 s\n").last_kind == "steps"


def test_eta_sums_the_parts_scaled_by_cells():
    p = aw.Plan(nz=100, segments=[aw.Segment(1, 0.0, 1.0, 20, 100), aw.Segment(2, 1.0, 2.0, 40, 100),
                                  aw.Segment(0, 2.0, 3.0, 100, 100, full=True)])
    # now in segment 1 at t = 0.5 with 0.01 simulated s per wall s: 50 s + 1 s * 2 x / 0.01 + 1 s * 5 x / 0.01
    assert aw.eta_seconds(p, 0.5, 0.01, 20) == pytest.approx(50 + 200 + 500)
    assert aw.running_part(p, 1.5, full=False).n == 2 and aw.running_part(p, 2.5, full=True).full
    assert aw.eta_seconds(p, 0.5, 0.0, 20) is None and aw.eta_seconds(aw.Plan(), 0.5, 0.01, 20) is None


def test_stop_steps_lose_no_segment():
    step = aw.stop_step
    # a segment runs: stop it, then wait while it writes and the driver grows the write back
    assert step(driver_alive=True, solver="window", solver_dir="w_0", sent_to=None, last_kind="segment") == "command"
    assert step(driver_alive=True, solver="window", solver_dir="w_0", sent_to="w_0", last_kind="segment") == "wait"
    assert step(driver_alive=True, solver=None, solver_dir=None, sent_to="w_0", last_kind="steps") == "wait"
    assert step(driver_alive=True, solver=None, solver_dir=None, sent_to="w_0", last_kind="grown") == "kill_driver"
    # the driver got to the next segment meanwhile: stop that one too
    assert step(driver_alive=True, solver="window", solver_dir="w_0.045", sent_to="w_0", last_kind="segment") \
        == "command"
    # the full plate: the driver first (it would start the case again)
    assert step(driver_alive=True, solver="full", solver_dir="c", sent_to=None, last_kind="full") \
        == "kill_driver_command"
    assert step(driver_alive=False, solver="full", solver_dir="c", sent_to="c", last_kind="full") == "done"
    assert step(driver_alive=False, solver=None, solver_dir=None, sent_to=None, last_kind="grown") == "done"


def _case(tmp: Path, *, blocks: int = 1, v: float = 0.1) -> Path:
    c = tmp / "case"
    (c / "system").mkdir(parents=True)
    (c / "0").mkdir()
    (c / "system" / "controlDict").write_text(
        "FoamFile { object controlDict; }\nstartFrom latestTime;\nendTime 0.05;\nwriteInterval 0.001;\n"
        "writeFormat binary;\n")
    (c / "system" / "fvSolution").write_text(
        "FoamFile { object fvSolution; }\nMELTING\n{\n    HS_Q 1000;\n    Q_ramp_rate 1e12;\n    tshift 0.03;\n"
        f"    HS_lg 0.001;\n    HS_velocity {v};\n}}\n")
    hexes = "\n".join("    hex (0 1 2 3 4 5 6 7) (10 10 100) simpleGrading (1 1 1)" for _ in range(blocks))
    (c / "system" / "blockMeshDict").write_text(
        "FoamFile { object blockMeshDict; }\nconvertToMeters 0.001;\nvertices\n(\n    (0 0 0)\n    (1 0 0)\n"
        "    (1 1 0)\n    (0 1 0)\n    (0 0 0)\n    (1 0 10)\n    (1 1 10)\n    (0 1 10)\n);\n"
        f"blocks\n(\n{hexes}\n);\n")
    return c


def test_requirements(tmp_path):
    assert aw.requirements(_case(tmp_path)) == ""
    assert "2 blocks" in aw.requirements(_case(tmp_path / "b", blocks=2))
    assert "+z" in aw.requirements(_case(tmp_path / "v", v=-0.1))
    assert "blockMeshDict" in aw.requirements(tmp_path / "nothing")


@pytest.mark.skipif(not DRIVER.is_file(), reason="gpuFV tools/active_window.py not present")
def test_dry_run_plan_on_a_copy_writes_nothing(tmp_path):
    c = _case(tmp_path)
    before = sorted(p.relative_to(c) for p in c.rglob("*"))
    plan, out = aw.plan_case(c, DRIVER, aw.Options(0.002, 0.002, 0.0, 0.05))
    assert sorted(p.relative_to(c) for p in c.rglob("*")) == before        # no activeWindow/ in the case
    assert str(c) in out and plan.nz == 100 and plan.end_time == 0.05
    # the laser goes off (0.03 s) before the window reaches the plate's end: the last segment runs to endTime
    assert [(g.n, g.nw, g.full) for g in plan.segments] == [(1, 50, False), (2, 70, False)]
    assert plan.segments[0].t0 == 0.0 and plan.segments[-1].t1 == pytest.approx(0.05)
    assert all(a.t1 == pytest.approx(b.t0) for a, b in zip(plan.segments, plan.segments[1:]))
    # a fast beam reaches the end: then the full plate runs
    fast = _case(tmp_path / "fast", v=0.5)
    plan2, _ = aw.plan_case(fast, DRIVER, aw.Options(0.002, 0.002, 0.0, 0.05))
    assert plan2.segments[-1].full and plan2.segments[-1].t1 == pytest.approx(0.05)
    assert all(not g.full for g in plan2.segments[:-1])


def test_options_round_trips_and_script(tmp_path):
    o = aw.Options.from_argv(["python3", "-I", "x/active_window.py", "/c", "--margin", "0.005", "--chunk=0.002",
                              "--cool-write", "0.05"])
    assert (o.margin, o.chunk, o.cool_write, o.cool_after) == (0.005, 0.002, 0.05, 0.05)
    assert aw.Options.from_argv(["python3", "active_window.py", "/c"]).cool_write == 0.0   # the driver's default
    assert aw.Options.from_json(o.to_json()) == o
    c = _case(tmp_path)
    aw.save_options(c, o)
    assert aw.load_options(c) == o
    s = aw.render_script(c, Path("/g/tools/active_window.py"), o, Path("/g/etc/env.sh"), "today")
    assert "--margin 0.005 --chunk 0.002 --cool-write 0.05 --cool-after 0.05 --env /g/etc/env.sh" in s
    assert f">> {aw.OUT} 2>&1" in s and "log.run" not in s       # a SIGTERM'd driver must not mark the run failed


def test_window_processes_count_for_the_full_case(tmp_path):
    c = _case(tmp_path)
    w = c / "activeWindow" / "w_0.045"
    (w / "system").mkdir(parents=True)
    p = SolverProcess(10, 1, w, ("gpuFVRun", "-case", "."), "gpuFVRun", None)
    assert p.window and not p.is_driver and case_key(p) == c.resolve()
    d = SolverProcess(11, 1, c, ("python3", "active_window.py", str(c)), "active_window.py", None)
    assert d.is_driver and case_key(d) == c.resolve()
    assert aw.full_case_of(w) == c and aw.full_case_of(c) is None
    (w / "log.gpuFVRun").write_text("Time = 0.05\n")
    assert aw.has_solver_log(c) and aw.follow_dir(c) == w
    assert aw.console_log(c, "log.gpuFVRun") == c / "log.gpuFVRun"          # not an active-window case yet
    (c / "activeWindow" / aw.LOG).write_text("")
    assert aw.console_log(c, "log.gpuFVRun") == w / "log.gpuFVRun"
    assert aw.console_log(c, "log.run") == c / "activeWindow" / aw.LOG


def test_solver_log_of_a_segment_being_prepared(tmp_path):
    """The driver has started (log.activeWindow, current) but the first segment's gpuFVRun has not written its log
    yet (the segment is still being converted and meshed): no solver log, until the segment's appears."""
    from gpufv_ui.adapter.cases import has_solver_log
    c = _case(tmp_path)
    w = c / "activeWindow" / "w_0.04"
    (w / "system").mkdir(parents=True)
    (c / "activeWindow" / aw.LOG).write_text("11:25:05 segment 1: t 0.04 -> 0.07 s\n")
    (c / "activeWindow" / "current").write_text(f"{w}\n")
    assert aw.is_active(c) and not has_solver_log(c)
    (w / "log.gpuFVRun").write_text("Time = 0.04\n")
    assert has_solver_log(c) and aw.console_log(c, "log.gpuFVRun") == w / "log.gpuFVRun"
    plain = _case(tmp_path / "plain")
    assert not has_solver_log(plain)
    (plain / "log.gpuFVRun").write_text("")
    assert has_solver_log(plain)


def test_stop_tick_order(tmp_path, monkeypatch):
    """A segment runs: the stop goes to its command file; once its write is grown back the driver is stopped."""
    c = _case(tmp_path)
    w = c / "activeWindow" / "w_0"
    (w / "gpuFV").mkdir(parents=True)
    (c / "activeWindow" / aw.LOG).write_text(LOG)
    seg = SolverProcess(10, 1, w, ("gpuFVRun",), "gpuFVRun", None)
    drv = SolverProcess(11, 1, c, ("python3", "active_window.py", str(c)), "active_window.py", None)
    state = {"solver": seg, "driver": drv, "killed": []}
    monkeypatch.setattr(la, "_aw_solver", lambda case, cfg: state["solver"])
    monkeypatch.setattr(la, "driver_for", lambda case: state["driver"])
    monkeypatch.setattr(la, "_kill_driver", lambda d: state["killed"].append(d.pid) or [str(d.pid)])

    class Cfg:
        def get(self, k, default=None):
            return default
    aw.save_stop(c, {"requested": 0, "sent_to": None, "steps": []})
    la.aw_stop_tick(c, Cfg())
    assert (w / "gpuFV" / "commands.jsonl").read_text().count('"stop"') == 1 and not state["killed"]
    la.aw_stop_tick(c, Cfg())                                    # still writing: nothing more
    assert (w / "gpuFV" / "commands.jsonl").read_text().count('"stop"') == 1
    state["solver"] = None
    with open(c / "activeWindow" / aw.LOG, "a") as f:
        f.write("13:50:00 segment 2: 100 steps in 20 s\n")
    la.aw_stop_tick(c, Cfg())                                    # growing the write back: wait
    assert not state["killed"]
    with open(c / "activeWindow" / aw.LOG, "a") as f:
        f.write("13:50:09 segment 2: latest write 0.05 grown to /r/c; 0 more in the background\n")
    la.aw_stop_tick(c, Cfg())
    assert state["killed"] == [11]
    state["driver"] = None
    la.aw_stop_tick(c, Cfg())
    assert aw.load_stop(c)["done"] and la.aw_stop_tick(c, Cfg()) is None


def test_parse_the_newer_driver_lines():
    """From da1d1b7 the grow lines name the folder (w_<t0>) and a stop ends with "stopped on request"."""
    p = aw.parse(LOG + "14:00:00 segment 2: 900 steps in 200 s\n"
                       "14:00:20 w_0.045: latest write 0.06 grown to /r/c; 14 more in the background\n"
                       "14:00:21 stopped on request at t = 0.06\n")
    assert p.segments[1].grown == "0.06" and p.segments[0].grown == "0.045"
    assert p.stopped_at == 0.06 and p.last_kind == "stopped" and not p.end_reached
    assert aw.parse(LOG + "14:00:20 w_0.045: all 15 writes grown to /r/c\n").last_kind == "segment"


EARLY = ("14:00:21 ended early at t = 0.06: segment 2 did not reach 0.09 s and no stop was requested through the "
         "driver (see /r/c/activeWindow/w_0.045/log.gpuFVRun)\n")
FAILED = ("14:00:21 solver failed: failed (5): /r/c/gpufv-binaries/run.sh > log.gpuFVRun 2>&1 in "
          "/r/c/activeWindow/w_0.045\n")


def test_parse_the_driver_end_lines_from_b87864f():
    """The driver's other ends: a part that ended before its planned end without a stop, and a solver failure
    (both end states: the background grow line after them changes nothing)."""
    p = aw.parse(LOG + EARLY + "14:00:30 w_0.045: all 3 writes grown to /r/c\n")
    assert p.last_kind == "early" and p.early_at == 0.06 and "did not reach 0.09 s" in p.why
    assert not p.end_reached and p.stopped_at is None and p.failed is None
    p = aw.parse(LOG + FAILED)
    assert p.last_kind == "failed" and p.failed.startswith("failed (5)") and p.why == p.failed
    assert aw.parse(LOG + FAILED + LOG).last_kind == "segment"          # Resume: a new run
    assert aw.stop_step(driver_alive=False, solver=None, solver_dir=None, sent_to=None, last_kind="failed") == "done"


def test_case_status_of_the_driver_ends(tmp_path, cfg):
    import os
    from gpufv_ui.adapter import cases as cs
    from gpufv_ui.adapter.logparse import LogPatterns
    from conftest import make_case
    p = LogPatterns(cfg.get("log.patterns"), cfg.get("log.header"))
    c = make_case(tmp_path / "runs", "c")
    W, w = c / aw.WORK_DIR, c / aw.WORK_DIR / "w_0.045"
    w.mkdir(parents=True)
    (w / "log.gpuFVRun").write_text("Time = 0.06s\nExecutionTime = 1 s  ClockTime = 1 s\n")
    (W / aw.LOG).write_text(LOG + EARLY)
    st = cs.case_status(c, cfg, {}, p, end_time=0.8)
    assert st.state == "stopped" and "ended early at t = 0.06 s" in st.detail and st.log_time == 0.06
    (W / aw.LOG).write_text(LOG + FAILED)
    st = cs.case_status(c, cfg, {}, p, end_time=0.8)
    assert st.state == "failed" and "solver failed: failed (5)" in st.detail
    with open(w / "log.gpuFVRun", "a") as f:                              # the solver's own reason is shown
        f.write("gpuFVRun: step failed (code 5): diverged at t = 0.060100: non-finite residual solving for T\n")
    st = cs.case_status(c, cfg, {}, p, end_time=0.8)
    assert st.state == "failed" and "diverged at t = 0.060100" in st.detail
    # a failure the driver writes only to its stdout (the UI's start script records the exit code)
    (W / aw.LOG).write_text(LOG)
    (w / "log.gpuFVRun").write_text("Time = 0.06s\n")
    (c / aw.OUT).write_text("start 2026-11-13 10:00:00, latest time 0.045\nsegment 2 wrote nothing (see x)\n"
                            "exit 1 2026-11-13 10:05:00\n")
    assert aw.out_exit(c) == (1, "segment 2 wrote nothing (see x)")
    st = cs.case_status(c, cfg, {}, p, end_time=0.8)
    assert st.state == "failed" and "exit 1: segment 2 wrote nothing" in st.detail
    with open(c / aw.OUT, "a") as f:
        f.write("start 2026-11-13 11:00:00, latest time 0.045\n")              # started again: runs
    assert aw.out_exit(c) == (None, "")
    (c / aw.OUT).write_text("start x\nexit 143 2026-11-13 10:05:00\n")       # killed (a stop): not a failure
    assert cs.case_status(c, cfg, {}, p, end_time=0.8).state == "stopped"
    (c / aw.OUT).write_text("start x\nexit 1 2026-11-13 10:05:00\n")
    old = (W / aw.LOG).stat().st_mtime - 60                                 # a later terminal run logged after it
    os.utime(c / aw.OUT, (old, old))
    assert aw.out_exit(c) == (None, "")


class _Cfg:
    gpufv_root = DRIVER.parent.parent

    def get(self, k, default=None):
        return default


@pytest.mark.skipif(not DRIVER.is_file(), reason="gpuFV tools/active_window.py not present")
def test_newer_driver_stops_itself(tmp_path):
    """driver.pid alive: Stop runs the driver's --stop (the flag, and stop (write) to the folder in 'current');
    the console follows 'current'."""
    import os
    import subprocess
    import sys
    c = _case(tmp_path)
    W = c / "activeWindow"
    w, old = W / "w_0.045", W / "w_0"
    for d in (w / "gpuFV", old):
        d.mkdir(parents=True)
    (W / aw.LOG).write_text(LOG)
    (old / "log.gpuFVRun").write_text("x")              # newer than w's: without 'current' it would be followed
    assert aw.driver_pid(c) is None and aw.current_dir(c) is None
    (W / aw.PID_FILE).write_text("999999999\n")         # no such process: a driver that was killed
    assert aw.driver_pid(c) is None
    (W / aw.PID_FILE).write_text(f"{os.getpid()}\n")    # a live process that is not the driver (a reused PID)
    assert aw.driver_pid(c) is None
    stand_in = tmp_path / "bin" / "active_window.py"   # a driver stand-in: active_window.py <case>, relative path
    stand_in.parent.mkdir()
    stand_in.write_text("import time\ntime.sleep(60)\n")
    proc = subprocess.Popen([sys.executable, str(stand_in), "case", "--margin", "0.004"], cwd=str(tmp_path))
    try:
        (W / aw.PID_FILE).write_text(f"{proc.pid}\n")
        (W / aw.CURRENT).write_text(f"{w}\n")
        assert aw.driver_pid(c) == proc.pid and aw.follow_dir(c) == w
        assert aw.driver_pid(_case(tmp_path / "other")) is None          # not this case's driver
        (tmp_path / "other" / "case" / "activeWindow").mkdir()
        (tmp_path / "other" / "case" / "activeWindow" / aw.PID_FILE).write_text(f"{proc.pid}\n")
        assert aw.driver_pid(tmp_path / "other" / "case") is None
        _stop_checks(c, w, W)
    finally:
        proc.kill()
        proc.wait()


def _stop_checks(c: Path, w: Path, W: Path) -> None:
    assert la.aw_stop_commands(c, _Cfg(), after_segment=True)[0].endswith(f"{c} --stop --after-segment")
    r = la.aw_stop(c, _Cfg(), dry_run=True)
    assert r.ok and not r.executed and aw.stop_request(c) is None
    r = la.aw_stop(c, _Cfg(), dry_run=False)
    assert r.ok and r.executed and aw.stop_request(c) == "now" and aw.load_stop(c) is None
    assert (w / "gpuFV" / "commands.jsonl").read_text().count('"stop"') == 1
    (W / aw.STOP_FLAG).unlink()
    r = la.aw_stop(c, _Cfg(), dry_run=False, after_segment=True)
    assert r.ok and aw.stop_request(c) == "segment"
    assert (w / "gpuFV" / "commands.jsonl").read_text().count('"stop"') == 1     # it runs on to its end


def test_segment_results_point_to_the_window(tmp_path):
    """The full case's Results notice: the newest segment's writes after the full case's latest time."""
    case = tmp_path / "c"
    (case / "system").mkdir(parents=True)
    (case / "system" / "controlDict").write_text("endTime 0.8;\n")
    (case / "0").mkdir()
    w = case / "activeWindow" / "w_0"
    for t in ("0", "0.001", "0.002"):
        (w / t).mkdir(parents=True)
    assert aw.segment_results(case) is None                      # no driver log: not an active-window case
    (case / "activeWindow" / "log.activeWindow").write_text(
        "11:12:39 segment 1: t 0 -> 0.045 s, window 143 of 450 slabs (32%, z to 9.533 mm), beam at 2.500 mm\n")
    r = aw.segment_results(case)
    assert r.window == w and r.times == ["0.001", "0.002"] and r.segment.t1 == 0.045 and r.segment.z_end_mm == 9.533
    assert aw.full_case_of(w) == case
    (case / "0.002").mkdir()                                     # grown back: nothing left to point to
    assert aw.segment_results(case) is None