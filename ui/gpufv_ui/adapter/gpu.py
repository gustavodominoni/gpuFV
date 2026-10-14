"""GPU telemetry through `nvidia-smi --query-gpu` (read-only queries)."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass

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


def query_gpu(timeout: float = 5.0) -> GpuSample:
    exe = find_nvidia_smi()
    now = time.time()
    if not exe:
        return GpuSample(now, error="nvidia-smi not found")
    try:
        r = subprocess.run(
            [exe, f"--query-gpu={','.join(QUERY_FIELDS)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return GpuSample(now, error=str(e))
    if r.returncode != 0 or not r.stdout.strip():
        return GpuSample(now, error=(r.stderr or r.stdout).strip()[:200] or f"exit {r.returncode}")
    return parse_csv_line(r.stdout.strip().splitlines()[0], now)
