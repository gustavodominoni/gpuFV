"""nvidia-smi sampling: never waits on a hung call, one call at a time, a pause after a hang, opt-out (adapter/gpu.py;
the workstation's nvidia-smi hung in D state under WSL on 11-14)."""

import subprocess
import time

from gpufv_ui.adapter import gpu

CSV = "NVIDIA GeForce RTX 2080 Ti, 37, 1024, 11264, 80.5, 55, 1350, 7000, P2, 538.92"


def _fake(tmp_path, body: str):
    p = tmp_path / "nvidia-smi"
    p.write_text("#!/bin/bash\n" + body + "\n")
    p.chmod(0o755)
    return str(p)


def test_a_normal_sample(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu, "_FLIGHT", gpu._Flight())
    monkeypatch.setattr(gpu, "find_nvidia_smi", lambda: _fake(tmp_path, f"echo '{CSV}'"))
    g = gpu.query_gpu()
    assert g.ok and g.mem_total == 11264 and g.driver == "538.92" and not gpu.busy()
    monkeypatch.setattr(gpu, "find_nvidia_smi", lambda: _fake(tmp_path, "echo 'NVML failed' >&2; exit 9"))
    assert gpu.query_gpu().error == "NVML failed" and not gpu.busy()


def test_a_hung_call_is_not_waited_for_nor_repeated(tmp_path, monkeypatch):
    """A process that cannot be killed (D state; here kill() does nothing): the call returns at its deadline, no new
    nvidia-smi starts while it runs, and once it returns the polling pauses."""
    monkeypatch.setattr(gpu, "_FLIGHT", gpu._Flight())
    exe = _fake(tmp_path, f"echo started >> {tmp_path}/calls; sleep 2; echo '{CSV}'")
    monkeypatch.setattr(gpu, "find_nvidia_smi", lambda: exe)
    monkeypatch.setattr(subprocess.Popen, "kill", lambda self: None)
    t0 = time.time()
    g = gpu.query_gpu(timeout=0.3)
    assert time.time() - t0 < 1.5 and "did not answer in 0.3 s" in g.error
    g = gpu.query_gpu(timeout=0.3)                          # still running: no second process, no wait
    assert "has not returned" in g.error and gpu.busy()
    assert (tmp_path / "calls").read_text().count("started") == 1
    deadline = time.time() + 10
    while gpu._FLIGHT.proc.poll() is None and time.time() < deadline:
        time.sleep(0.1)
    g = gpu.query_gpu(timeout=0.3)                          # it returned: a pause, still no new call
    assert "polling paused" in g.error and gpu.busy()
    assert (tmp_path / "calls").read_text().count("started") == 1
    gpu._FLIGHT.pause_until = 0.0                           # the pause is over
    monkeypatch.setattr(gpu, "find_nvidia_smi", lambda: _fake(tmp_path, f"echo '{CSV}'"))
    assert gpu.query_gpu().ok


def test_poll_period_env_override(monkeypatch):
    monkeypatch.delenv("GPUFV_UI_GPU_POLL", raising=False)
    assert gpu.poll_period(15.0) == 15.0
    monkeypatch.setenv("GPUFV_UI_GPU_POLL", "0")
    assert gpu.poll_period(15.0) == 0.0
    monkeypatch.setenv("GPUFV_UI_GPU_POLL", "60")
    assert gpu.poll_period(15.0) == 60.0
    monkeypatch.setenv("GPUFV_UI_GPU_POLL", "x")
    assert gpu.poll_period(15.0) == 15.0


def test_run_sh_does_not_wait_for_nvidia_smi():
    from gpufv_ui.adapter import launcher as la
    calls = [s for s in la.RUN_SH.splitlines() if "nvidia-smi --query" in s]
    assert len(calls) == 1 and calls[0].startswith("( nvidia-smi") and calls[0].rstrip().endswith("& )")
