import os
import subprocess
from pathlib import Path

import pytest

from gpufv_ui.adapter import launcher as la
from gpufv_ui.adapter.foamdict import FoamDict
from gpufv_ui.adapter.processes import SolverProcess
from gpufv_ui.services.runqueue import RunQueue
from gpufv_ui.services.sweep import SweepAxis, case_names, create_sweep, grid, parse_values

from conftest import make_case


def test_create_run_copies_edits_and_writes_run_sh(tmp_path, cfg, fix):
    src = make_case(tmp_path / "src", times=("0", "0.005", "0.01"))
    dest = tmp_path / "runs" / "new1"
    log = la.create_run(src, dest, cfg, start_time="0.005",
                        edits=[la.Edit("system/fvSolution", "MELTING/HS_Q", "750.0"),
                               la.Edit("system/controlDict", "endTime", "0.06")],
                        env={"GPUFV_FP32_KERNELS": "0"})
    assert (dest / "0.005").is_dir() and not (dest / "0.01").exists() and not (dest / "0").exists()
    fv = FoamDict.from_file(dest / "system" / "fvSolution")
    assert fv.get("MELTING/HS_Q") == "750.0"
    assert fv.get("MELTING/HS_velocity") == "0.04166666"       # untouched
    # every other byte of the source is kept
    a = (src / "system" / "fvSolution").read_bytes()
    assert (dest / "system" / "fvSolution").read_bytes() == a.replace(b"HS_Q 700.0;", b"HS_Q 750.0;")
    run_sh = (dest / "run.sh").read_text()
    assert "export GPUFV_FP32_KERNELS=0" in run_sh
    assert "-case . -solver beamWeldFoam" in run_sh and "gpufv-binaries" in run_sh
    assert os.access(dest / "run.sh", os.X_OK)
    assert (dest / "new1.foam").exists() and (dest / ".gpufv-ui" / "origin.json").exists()
    assert any("edited system/fvSolution" in x for x in log)
    assert la.env_from_run_sh(dest, cfg) == {"GPUFV_FP32_KERNELS": "0"}
    # the script is valid bash
    r = subprocess.run(["bash", "-n", str(dest / "run.sh")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_create_run_refuses_protected_and_existing(tmp_path, cfg):
    src = make_case(tmp_path / "src")
    with pytest.raises(la.LaunchError):
        la.create_run(src, tmp_path / "protected" / "x", cfg)
    with pytest.raises(la.LaunchError):
        la.create_run(src, tmp_path / "ref" / "x", cfg)       # read-only root
    (tmp_path / "runs" / "dup").mkdir(parents=True)
    with pytest.raises(la.LaunchError):
        la.create_run(src, tmp_path / "runs" / "dup", cfg)
    with pytest.raises(la.LaunchError):
        la.create_run(src, tmp_path / "runs" / "y", cfg, start_time="9.9")
    with pytest.raises(la.LaunchError):
        la.create_run(src, tmp_path / "runs" / "z", cfg, edits=[la.Edit("system/fvSolution", "MELTING/HS_Q", "1;x")])
    assert not (tmp_path / "runs" / "z").exists()             # rolled back


def test_dry_run_prints_and_executes_nothing(tmp_path, cfg, monkeypatch):
    src = make_case(tmp_path / "src")
    dest = tmp_path / "runs" / "r"
    la.create_run(src, dest, cfg)
    monkeypatch.setattr(la, "processes_by_case", lambda c: {})
    called = []
    monkeypatch.setattr(la.subprocess, "Popen", lambda *a, **k: called.append(a))
    monkeypatch.setattr(la.os, "kill", lambda *a: called.append(a))
    res = la.start(dest, cfg, dry_run=True)
    assert res.ok and not res.executed and not called
    assert any("Start-Process" in c for c in res.commands) and any("setsid nohup" in c for c in res.commands)
    proc = SolverProcess(4242, 1, dest, ("gpuFVRun",), "gpuFVRun", None)
    res = la.stop(dest, cfg, proc, dry_run=True)
    assert res.ok and not res.executed and res.commands == [
        "kill -INT 4242    # gpuFVRun stops at the next step and writes the fields"]
    (dest / "gpuFV").mkdir()
    res = la.send_command(dest, cfg, "write", dry_run=True)
    assert res.ok and not res.executed and not (dest / "gpuFV" / "commands.jsonl").exists()
    assert not called


def test_windows_launch_passes_the_script_to_bash(tmp_path, cfg):
    # Start-Process joins -ArgumentList unquoted and wsl.exe gives the line
    # after -- to the shell: the shell-quoted script must be one element
    # after bash -l ("-lc","bash <script>" started an idle shell instead)
    case = tmp_path / "runs" / "LasSim_1(test) it's"
    argv, _ = la.launch_commands(case, cfg)
    ps = argv[-1]
    q = la.shlex.quote(str(case / "run.sh")).replace("'", "''")
    assert f"'--','bash','-l','{q}' -WindowStyle Hidden" in ps and "-lc" not in ps


def test_start_refused_while_another_run_uses_the_gpu(tmp_path, cfg, monkeypatch):
    src = make_case(tmp_path / "src")
    dest = tmp_path / "runs" / "r"
    la.create_run(src, dest, cfg)
    other = SolverProcess(1, 1, Path("/x"), ("gpuFVRun",), "gpuFVRun", None)
    monkeypatch.setattr(la, "processes_by_case", lambda c: {Path("/x"): other})
    res = la.start(dest, cfg, dry_run=True)
    assert not res.ok and "another" in res.message


def test_queue_one_gpu(tmp_path, cfg, monkeypatch):
    src = make_case(tmp_path / "src")
    dest = tmp_path / "runs" / "q1"
    la.create_run(src, dest, cfg)
    monkeypatch.setattr(la, "processes_by_case", lambda c: {})
    q = RunQueue(tmp_path / "queue.json")
    q.add(dest)
    assert q.tick(cfg, {}, dry_run=True) is None          # auto-start is off by default
    q.set_auto_start(True)
    busy = {Path("/x"): SolverProcess(1, 1, Path("/x"), ("gpuFVRun",), "gpuFVRun", None)}
    assert q.tick(cfg, busy, dry_run=True) is None        # GPU busy
    res = q.tick(cfg, {}, dry_run=True)
    assert res is not None and "would start" in res.message and q.queued()
    assert q.tick(cfg, {}, dry_run=True) is None          # reported once
    assert RunQueue(tmp_path / "queue.json").auto_start   # persisted


def test_sweep(tmp_path, cfg):
    src = make_case(tmp_path / "src")
    q = cfg.setting("HS_Q")
    v = cfg.setting("HS_velocity")
    axes = [SweepAxis(q, parse_values("600, 700")), SweepAxis(v, parse_values("0.04166666 0.05"))]
    pts = grid(axes)
    assert len(pts) == 4 and pts[1] == {"HS_Q": "600", "HS_velocity": "0.05"}
    assert case_names("s", axes, pts)[0] == "s_01_HS_Q600_HS_velocity0.04166666"
    with pytest.raises(ValueError):
        parse_values("1, abc")
    sweep_dir, created = create_sweep(src, "latest", "s", axes, cfg, tmp_path / "runs")
    assert len(created) == 4 and (sweep_dir / "sweep.json").exists()
    fv = FoamDict.from_file(created[0] / "system" / "fvSolution")
    assert fv.get("MELTING/HS_velocity") == "0.04166666" and fv.get("MELTING/HS_Q") == "600"
