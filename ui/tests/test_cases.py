import shutil
import time

from gpufv_ui.adapter import cases as cs
from gpufv_ui.adapter.logparse import LogPatterns
from gpufv_ui.adapter.processes import SolverProcess, find_solver_processes
from gpufv_ui.services.monitor import RunMonitor

from conftest import make_case


def pats(cfg):
    return LogPatterns(cfg.get("log.patterns"), cfg.get("log.header"))


def test_discovery_and_readonly(tmp_path, cfg):
    a = make_case(tmp_path / "runs", "a")
    b = make_case(tmp_path / "runs" / "sweep1", "b")
    make_case(tmp_path / "ref", "refcase")
    (tmp_path / "runs" / "notacase").mkdir()
    found = {p.name: r.label for p, r in cs.discover(cfg)}
    assert found == {"a": "runs", "b": "runs", "refcase": "ref"}
    assert cs.readonly_reason(a, cfg) == ""
    assert "reference" in cs.readonly_reason(tmp_path / "ref" / "refcase", cfg)
    assert "running" in cs.readonly_reason(b, cfg, running=True)
    assert "protected" in cs.readonly_reason(tmp_path / "protected" / "x", cfg)


def test_status_detection(tmp_path, cfg, fix):
    p = pats(cfg)
    c = make_case(tmp_path / "runs", "c")
    assert cs.case_status(c, cfg, {}, p).state == "new"
    (c / "log.blockMesh").write_text("blockMesh output\n")       # a case made by Geometry & mesh
    assert cs.case_status(c, cfg, {}, p).state == "new"
    (c / "log.interFoam").write_text("another solver\n")
    assert cs.case_status(c, cfg, {}, p).state == "nolog"
    (c / "log.interFoam").unlink()
    shutil.copy(fix / "log_excerpt.log", c / "log.gpuFVRun")
    st = cs.case_status(c, cfg, {}, p, end_time=0.12)
    assert st.state == "stopped" and "no end marker" in st.detail and st.log_time > 0.001
    proc = SolverProcess(99, 1, c, ("gpuFVRun",), "gpuFVRun", time.time())
    assert cs.case_status(c, cfg, {c.resolve(): proc}, p).state == "running"
    with open(c / "log.gpuFVRun", "a") as f:
        f.write("\nInterrupted: stopping at the next step and writing\ngpuFV: 10 steps, 1.0 s stepping\nEnd\n")
    assert cs.case_status(c, cfg, {}, p, end_time=0.12).state == "stopped"
    with open(c / "log.gpuFVRun", "a") as f:
        f.write("\n--> FOAM FATAL ERROR: boom\n")
    st = cs.case_status(c, cfg, {}, p)
    assert st.state == "failed" and "FATAL" in st.detail
    d = make_case(tmp_path / "runs", "d")
    (d / "log.gpuFVRun").write_text("Time = 0.12s\nExecutionTime = 1 s  ClockTime = 1 s\nEnd\n")
    assert cs.case_status(d, cfg, {}, p, end_time=0.12).state == "finished"
    (d / "log.run").write_text("start x\nexit 1 2026-10-14 12:00:00, latest time 0\n")
    assert cs.case_status(d, cfg, {}, p, end_time=0.12).state == "failed"
    info = cs.case_info(d, cfg, {}, p)
    assert info.end_time == 0.12 and info.write_interval == 1e-3 and info.times == [(0.0, "0")]


def test_process_scan_does_not_crash(cfg):
    assert isinstance(find_solver_processes(cfg), list)


def test_monitor_on_a_growing_log(tmp_path, cfg, fix):
    c = make_case(tmp_path / "runs", "m")
    text = (fix / "log_excerpt.log").read_text().split("\n")
    log = c / "log.gpuFVRun"
    cut = len(text) // 2
    log.write_text("\n".join(text[:cut]) + "\n")
    # the excerpt jumps from step 1 to the end of the run: keep the window
    # inside its contiguous part
    cfg.data["monitor"]["rate_window_steps"] = 20
    mon = RunMonitor(c, cfg, pats(cfg))
    mon.poll()
    n1 = len(mon.snapshot())
    with open(log, "a") as f:
        f.write("\n".join(text[cut:]) + "\n")
    mon.poll()
    steps = mon.snapshot()
    assert n1 < len(steps) == 31
    for _ in range(50):                     # the background history scan
        if mon.index_base is not None:
            break
        time.sleep(0.05)
    st = mon.stats()
    assert st.end_time == 0.12 and st.time == steps[-1].time and 0 < st.progress < 0.1
    assert st.step == 31 and st.step_exact
    assert st.recent_s_per_step and 0.01 < st.recent_s_per_step < 5
    assert st.sim_rate and st.eta_s and st.eta_s > 0
    # average over the process: (last - first ExecutionTime) / steps between
    want = (steps[-1].exec_time - steps[0].exec_time) / 30
    assert abs(st.avg_s_per_step - want) < 1e-9 and "ExecutionTime" in st.avg_source


def test_unsupported_files(tmp_path, cfg):
    c = make_case(tmp_path / "runs", "two_metals")
    assert cs.unsupported_files(c, cfg) == []
    # phase9-metalB: gpuFV supports the second metal, so no warning
    (c / "constant" / "physicalProperties.metalB").write_text("rho 7800;\n")
    assert cs.unsupported_files(c, cfg) == []
