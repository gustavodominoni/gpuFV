"""GPU telemetry through `nvidia-smi --query-gpu` (read-only queries).

Under WSL nvidia-smi can hang in the kernel (uninterruptible D state, wchan dxgglobal_acquire_process_adapter_lock;
seen on the workstation 11-14, once as a solver exited, for ~1.5 h). Such a process cannot be killed, and waiting for
it blocks the caller, so: a call never waits past its deadline (the process is left to finish by itself), only one
call is in flight at a time (no new one while an earlier one has not returned), and after a hang the polling pauses
(HANG_PAUSE_S) before it calls again. GPUFV_UI_GPU_POLL=0 in the environment (or server.gpu_poll_seconds = 0) turns
the polling off."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass

HANG_PAUSE_S = 600.0     # no call this long after a call that did not answer in time has returned

QUERY_FIELDS = (
    "name", "utilization.gpu", "memory.used", "memory.total", "power.draw", "temperature.gpu",
    "clocks.sm", "clocks.mem", "pstate", "driver_version",
)


@dataclass
class GpuSample:
    t: float
    name: str = ""
    util: float | None = None          # %
    mem_used: float | None = None      # MiB
    mem_total: float | None = None     # MiB
    power: float | None = None         # W
    temp: float | None = None          # degC
    sm_clock: float | None = None      # MHz
    mem_clock: float | None = None     # MHz
    pstate: str = ""
    driver: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error


def _num(s: str) -> float | None:
    s = s.strip()
    try:
        return float(s)
    except ValueError:
        return None   # "[N/A]", "[Not Supported]"


def find_nvidia_smi() -> str | None:
    wsl = "/usr/lib/wsl/lib/nvidia-smi"
    return shutil.which("nvidia-smi") or (wsl if os.path.exists(wsl) else None)


def parse_csv_line(line: str, t: float | None = None) -> GpuSample:
    parts = [p.strip() for p in line.split(",")]
    parts += [""] * (len(QUERY_FIELDS) - len(parts))
    return GpuSample(
        t=t if t is not None else time.time(), name=parts[0], util=_num(parts[1]), mem_used=_num(parts[2]),
        mem_total=_num(parts[3]), power=_num(parts[4]), temp=_num(parts[5]), sm_clock=_num(parts[6]),
        mem_clock=_num(parts[7]), pstate=parts[8], driver=parts[9],
    )


def poll_period(configured: float) -> float:
    """The polling period: GPUFV_UI_GPU_POLL (seconds; 0 = off) over the configured one; <= 0 means off."""
    v = os.environ.get("GPUFV_UI_GPU_POLL", "").strip()
    if v:
        try:
            return float(v)
        except ValueError:
            pass
    return configured


class _Flight:
    """The nvidia-smi call in flight (one at a time) and the pause after a hang."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.since = 0.0
        self.timed_out = False       # the call in flight missed its deadline
        self.pause_until = 0.0

    def check(self, now: float) -> str:
        """'' when a new call may start, else why not (call with the lock held)."""
        p = self.proc
        if p is not None:
            if p.poll() is None:
                return (f"nvidia-smi has not returned for {now - self.since:.0f} s (stuck in the GPU driver?): no new "
                        f"call until it does")
            if self.timed_out:       # a hang just ended: let the driver settle
                self.pause_until = now + HANG_PAUSE_S
            self.proc, self.timed_out = None, False
        if now < self.pause_until:
            return (f"nvidia-smi hung earlier; GPU polling paused for {self.pause_until - now:.0f} s more "
                    f"(GPUFV_UI_GPU_POLL=0 turns it off)")
        return ""


_FLIGHT = _Flight()


def busy() -> bool:
    """A call is in flight, or the polling is paused after a hang."""
    with _FLIGHT.lock:
        return bool(_FLIGHT.check(time.time()))


def query_gpu(timeout: float = 5.0) -> GpuSample:
    """One sample. Returns within about `timeout` seconds whatever nvidia-smi does (see the module doc)."""
    exe = find_nvidia_smi()
    now = time.time()
    if not exe:
        return GpuSample(now, error="nvidia-smi not found")
    f = _FLIGHT
    with f.lock:
        why = f.check(now)
        if why:
            return GpuSample(now, error=why)
        try:
            p = subprocess.Popen([exe, f"--query-gpu={','.join(QUERY_FIELDS)}", "--format=csv,noheader,nounits"],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                 start_new_session=True)
        except OSError as e:
            return GpuSample(now, error=str(e))
        f.proc, f.since, f.timed_out = p, now, False
    try:
        out, err = p.communicate(timeout=timeout)   # waits on the pipes with a deadline, not on the process
    except subprocess.TimeoutExpired:
        with f.lock:
            if f.proc is p:
                f.timed_out = True
        try:
            p.kill()                 # no effect while it is in D state; never waited for here
        except OSError:
            pass
        return GpuSample(now, error=f"nvidia-smi did not answer in {timeout:g} s (stuck in the GPU driver?)")
    with f.lock:
        if f.proc is p:
            f.proc = None
    if p.returncode != 0 or not out.strip():
        return GpuSample(now, error=(err or out).strip()[:200] or f"exit {p.returncode}")
    return parse_csv_line(out.strip().splitlines()[0], now)
