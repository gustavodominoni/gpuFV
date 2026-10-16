"""gpuFV's UI hooks (from 2026-10-16): per-step solves in the step events,
<case>/gpuFV/status.json, process/binaries/options in run.json, and their
readers here. Older runs (none of these) keep working."""

import json
import os
import socket
import time
from pathlib import Path

from gpufv_ui.adapter import cases as cs
from gpufv_ui.adapter import events as ev
from gpufv_ui.adapter.logparse import LogPatterns
from gpufv_ui.adapter.processes import process_from_record

STEP = {
    "schema": "gpufv.event/1", "seq": 9, "type": "step", "wall_time": 1760600000.5, "time_index": 12,
    "time": 2.4e-6, "delta_t": 2e-7, "steps_done": 12, "wall_step": 0.09, "seconds_per_step": 0.1,
    "eta_seconds": 100.0,
    "solver": {
        "courant_max": 0.18, "alpha_courant_max": 0.09, "cumulative_continuity_error": 1e-12,
        "solves": {
            "p_rgh": {"solver": "GAMG", "n": 3, "iterations": 21,
                      "first": {"initial": 0.5, "final": 1e-13, "iterations": 9},
                      "last": {"initial": 0.002, "final": 1e-13, "iterations": 5}},
            "Temperature": {"solver": "PBiCGStab", "n": 4, "iterations": 12,
                            "first": {"initial": 3e-4, "final": 1e-13, "iterations": 4},
                            "last": {"initial": 1e-9, "final": 1e-14, "iterations": 2}},
            "alpha.phase1": {"solver": "smoothSolver", "n": 3, "iterations": 3,
                             "first": {"initial": 1e-5, "final": 1e-12, "iterations": 1},
                             "last": {"initial": 2e-6, "final": 1e-12, "iterations": 1}},
        },
        "epsilon1": {"iterations": 4, "mean_residual": 1e-8, "max_residual": 2e-6},
        "phase1": {"volume_fraction": 0.4, "min": 0.0, "max": 1.0},
    },
}


def test_step_event_residuals():
    s = ev.StepEvent.from_json(STEP)
    assert s.has_residuals and s.courant_max == 0.18
    assert s.initial == {"p_rgh": 0.5, "Temperature": 3e-4, "alpha.phase1": 1e-5}
    assert s.final_initial["p_rgh"] == 0.002 and s.iterations["p_rgh"] == 21
    assert (s.eps_iterations, s.eps_max, s.eps_mean) == (4, 2e-6, 1e-8)
    assert (s.vol_fraction, s.alpha_min, s.alpha_max) == (0.4, 0.0, 1.0)
    # an older event (no solves) and malformed parts
    old = ev.StepEvent.from_json({"type": "step", "time": 1e-6, "solver": {"courant_max": 0.1}})
    assert not old.has_residuals and old.eps_max is None
    bad = ev.StepEvent.from_json({"type": "step", "time": 1e-6, "solver": {"solves": {"p": 3, "q": {"first": 1}},
                                                                            "epsilon1": "x"}})
    assert bad.initial == {} and bad.eps_iterations is None


def test_sampling_reads_big_step_events(tmp_path):
    p = tmp_path / "events.jsonl"
    with open(p, "w") as f:
        for k in range(200):
            e = dict(STEP, seq=k + 1, time=(k + 1) * 2e-7, steps_done=k + 1, time_index=k + 1)
            f.write(json.dumps(e) + "\n")
    got = ev.sample_step_events(p, 20)
    assert len(got) >= 15 and all(g.has_residuals for g in got)


def write_status(case: Path, **kw) -> Path:
    d = {"schema": "gpufv.status/1", "updated": "2026-10-16T10:00:00", "state": "running", "pid": 999999,
         "host": socket.gethostname(), "run_id": "20261016-100000", "case": str(case), "time": 1e-3,
         "steps_done": 10, "interval_seconds": 5, "seconds_per_step_average": 0.09}
    d.update(kw)
    p = case / "gpuFV" / "status.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d))
    return p


def test_read_status_and_staleness(tmp_path, cfg):
    case = tmp_path / "c"
    assert ev.read_status(case, cfg) is None
    p = write_status(case)
    st = ev.read_status(case, cfg)
    assert st.state == "running" and st.pid == 999999 and st.interval == 5 and not st.stale
    old = time.time() - 3600
    os.utime(p, (old, old))
    assert ev.read_status(case, cfg).stale
    write_status(case, state="finished")
    os.utime(p, (old, old))
    assert not ev.read_status(case, cfg).stale              # a finished run is never stale
    p.write_text('{"schema": "other"}')
    assert ev.read_status(case, cfg) is None
    p.write_text("not json")
    assert ev.read_status(case, cfg) is None


def test_process_from_record(tmp_path):
    me = os.getpid()
    cwd = Path.cwd()                                        # this process has no -case: its case is its cwd
    assert process_from_record(cwd, me, None).pid == me
    assert process_from_record(cwd, me, socket.gethostname()).pid == me
    assert process_from_record(cwd, me, "another-host") is None
    assert process_from_record(tmp_path, me, None) is None  # another case
    assert process_from_record(cwd, 999999999, None) is None
    assert process_from_record(cwd, None, None) is None


def test_case_status_with_status_file(tmp_path, cfg):
    case = tmp_path / "runs" / "r"
    (case / "system").mkdir(parents=True)
    (case / "system" / "controlDict").write_text("endTime 0.1;\n")
    (case / "0").mkdir()
    (case / "log.gpuFVRun").write_text("Starting time loop\n\nTime = 1e-06\n\n")
    pats = LogPatterns(cfg.get("log.patterns", {}), cfg.get("log.header", {}))
    # gpuFV says running, but its PID is gone: stopped, and the detail says why
    p = write_status(case)
    old = time.time() - 600
    os.utime(p, (old, old))
    st = cs.case_status(case, cfg, {}, pats, 0.1)
    assert st.state == "stopped" and "status.json still says running" in st.detail


def test_effective_options():
    man = {"options": {"env": {"GPUFV_FP32_KERNELS": "0"}, "resolved": {"mesh_backend": "structured",
                                                                        "structured_block": [45, 45, 180],
                                                                        "fp32_kernels": 0},
                       "session": {"max_steps": -1, "write_at_end": False}},
           "binaries": {"executable": "/x/gpuFVRun", "git": "abc1234"},
           "process": {"pid": 42, "host": "h", "command_line": ["gpuFVRun", "-case", "."]}}
    eo = ev.effective_options(man)
    assert eo["env GPUFV_FP32_KERNELS"] == "0" and eo["resolved structured_block"] == "45 x 45 x 180"
    assert eo["session write_at_end"] == "false" and eo["binary git"] == "abc1234"
    assert eo["process"] == "PID 42 on h" and eo["command line"] == "gpuFVRun -case ."
    assert ev.effective_options({"engine": {}}) == {} and ev.effective_options(None) == {}
