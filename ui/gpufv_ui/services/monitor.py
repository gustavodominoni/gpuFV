"""Live run monitor: tails the solver log incrementally and keeps the series
the dashboard plots, plus progress, true rates and ETA.

Rates are never gpuFV's moving-average "s/step":
  * average s/step: from step timestamps (events.jsonl wall_time and
    steps_done) or, without events, from ExecutionTime of the first and last
    step of the current process divided by the steps between them (the
    whole-log step count comes from a fast marker scan);
  * recent s/step and simulated-time rate: ExecutionTime over the last
    `rate_window_steps` steps; the ETA divides the remaining simulated time
    by that simulated-time rate (the time step changes during a run, so
    steps x s/step would mislead).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from ..adapter import active_window as aw
from ..adapter import cooling as co
from ..adapter import events as ev
from ..adapter.cases import controldict_summary
from ..adapter.fields import time_dirs
from ..adapter.processes import driver_for
from ..adapter.logparse import (LogParser, LogPatterns, LogTail, StepRecord, read_chunk_at, sample_steps,
                                scan_markers)
from ..config import Config


@dataclass
class OverviewPoint:
    time: float
    index: int | None
    delta_t: float | None
    s_per_step: float | None
    co_max: float | None
    ico_max: float | None
    # initial residuals per field: first and final solve of the step (from
    # gpuFV's step events when they carry them, else from the log's recent
    # steps); empty for older runs' event samples
    initial: dict[str, float] = field(default_factory=dict)
    final_initial: dict[str, float] = field(default_factory=dict)
    eps_max: float | None = None


@dataclass
class RunStats:
    time: float | None = None
    end_time: float | None = None
    progress: float | None = None
    step: int | None = None             # absolute step number of the last step
    step_exact: bool = False            # False: counted from the tail only
    delta_t: float | None = None
    co_max: float | None = None
    ico_max: float | None = None
    avg_s_per_step: float | None = None
    avg_source: str = ""
    recent_s_per_step: float | None = None
    recent_window: int = 0
    sim_rate: float | None = None       # simulated seconds per wall second (recent window)
    avg_sim_rate: float | None = None
    eta_s: float | None = None
    finish_at: float | None = None
    eta_plain_s: float | None = None    # without cooling mode (set when cooling mode changes the ETA)
    eta_note: str = ""
    cooling_phase: str = ""             # adapter/cooling.py PHASES key; "" when cooling mode is off
    cooling_note: str = ""
    exec_time: float | None = None      # ExecutionTime of the last step (s since process start)
    log_mtime: float | None = None
    log_size: int = 0
    events_session: str = ""
    notes: list[str] = field(default_factory=list)
    # active-window runs: the part running ("segment 2: 143 of 450 slabs (32 %), z to 9.533 mm" or "full plate"),
    # the window's z end [mm] (None: the full plate), the parts logged so far, how the ETA was summed
    aw_window: str = ""
    aw_z_end_mm: float | None = None
    aw_parts: list[aw.Segment] = field(default_factory=list)
    aw_note: str = ""


class RunMonitor:
    def __init__(self, case: Path, cfg: Config, patterns: LogPatterns) -> None:
        self.case = case
        self.cfg = cfg
        self.patterns = patterns
        self.log_path = case / str(cfg.get("files.log", "log.gpuFVRun"))
        mon = cfg.get("monitor", {})
        self.tail = LogTail(self.log_path, int(mon.get("initial_tail_bytes", 6_000_000)))
        self.recent: deque[StepRecord] = deque(maxlen=int(mon.get("recent_steps", 4000)))
        self.window = int(mon.get("rate_window_steps", 500))
        self.n_overview = int(mon.get("overview_points", 600))
        self.lock = threading.Lock()
        self.parser = LogParser(patterns, first_index=1)   # indices relative to the tail start
        self.index_base: int | None = None                  # steps before the tail start
        self.scan_started = False
        self.overview: list[OverviewPoint] = []
        self.overview_at = 0.0
        self.events: ev.EventsSummary | None = None
        self.events_at = 0.0
        self.status: ev.StatusFile | None = None        # gpuFV/status.json (gpuFV from 2026-10-16)
        self.recent_events: list[ev.StepEvent] = []
        self.seg_first_exec: float | None = None   # first ExecutionTime of the current process
        self.seg_first_abs: int | None = None
        self.seg_first_rel: int | None = None
        self._loop_starts_seen = 0
        self.end_time: float | None = None
        self.end_time_at = 0.0
        self.cooling: co.State | None = None            # .gpufv-ui/cooling.json (re-read with endTime)
        self.last_access = time.time()
        self.last_poll = 0.0
        self.error = ""
        self.resets = 0
        # active-window runs (tools/active_window.py): src is the folder whose log and gpuFV/ records are followed
        # (the running segment <case>/activeWindow/w_<t>, or the case once the full plate runs); aw_log: the
        # driver's log of the current run; aw_plan: its --dry-run plan from the case's latest time (the ETA)
        self.src = case
        self.aw_log: aw.Plan | None = None
        self.aw_plan: aw.Plan | None = None
        self.aw_key: tuple | None = None
        self.aw_at = 0.0
        self.aw_error = ""

    # -- polling (worker thread) -------------------------------------------------
    def touch(self) -> None:
        self.last_access = time.time()

    def poll(self) -> None:
        try:
            self._poll()
            self.error = ""
        except Exception as e:  # never let a parser problem kill the poller
            self.error = f"{type(e).__name__}: {e}"

    def _follow(self, src: Path) -> None:
        """Follow another folder's log (the next segment of an active-window run, or the full case)."""
        self.src = src
        self.log_path = src / str(self.cfg.get("files.log", "log.gpuFVRun"))
        self.tail = LogTail(self.log_path, int(self.cfg.get("monitor", {}).get("initial_tail_bytes", 6_000_000)))
        self._reset()
        with self.lock:
            self.overview = []
        self.events_at = 0.0

    def _poll_window(self, now: float) -> None:
        """Active-window run: the folder to follow, the driver's log, and (when the case's latest time changed)
        the plan of the rest of the run from the driver's dry run."""
        fd = aw.follow_dir(self.case, self.log_path.name)
        if fd != self.src:
            self._follow(fd)
        if now - self.aw_at < 15:
            return
        self.aw_at = now
        self.aw_log = aw.parse(aw.read_log(self.case))
        if self.aw_log.end_time:
            self.end_time = self.aw_log.end_time       # the driver lowers endTime while the full plate runs
        drv = driver_for(self.case)
        opts = (aw.Options.from_argv(drv.cmdline) if drv is not None else
                aw.load_options(self.case) or aw.options_from_plan(self.aw_log))
        times = time_dirs(self.case)
        key = (times[-1][1] if times else "", tuple(opts.args()))
        if key != self.aw_key:
            self.aw_key = key
            try:
                self.aw_plan, _ = aw.plan_case(self.case, aw.driver_path(self.cfg.gpufv_root), opts)
                self.aw_error = ""
            except (RuntimeError, OSError) as e:
                self.aw_plan, self.aw_error = None, str(e)

    def _poll(self) -> None:
        now = time.time()
        if now - self.end_time_at > 30:
            cd = controldict_summary(self.case)
            try:
                self.end_time = float((cd.get("endTime") or "").split()[0])
            except (ValueError, IndexError):
                pass
            if self.aw_log is not None and self.aw_log.end_time:
                self.end_time = self.aw_log.end_time
            self.cooling = co.load(self.case)
            self.end_time_at = now
        if aw.is_active(self.case):
            self._poll_window(now)
        resets_before = self.tail.resets
        lines = self.tail.read_new()
        if self.tail.resets != resets_before:
            self._reset()
        if lines:
            steps = self.parser.feed(lines)
            with self.lock:
                for s in steps:
                    if s.segment != self._loop_starts_seen:
                        # a (re)started process inside the tail: a new rate segment
                        self._loop_starts_seen = s.segment
                        self.seg_first_exec = self.seg_first_rel = self.seg_first_abs = None
                    if self.seg_first_exec is None and s.exec_time is not None:
                        self.seg_first_exec = s.exec_time
                        self.seg_first_rel = s.index
                    self.recent.append(s)
        if not self.scan_started and self.tail.offset is not None:
            self.scan_started = True
            self.overview_at = now
            threading.Thread(target=self._background_history, name=f"scan-{self.case.name}", daemon=True).start()
        if now - self.events_at > 10:
            self.events_at = now
            self.status = ev.read_status(self.src, self.cfg)
            sess = ev.latest_session(self.src, self.cfg)
            self.events = ev.summarize(sess, self.cfg) if sess else None
            if self.events and not self.recent:
                lasts = ev.last_events(ev.events_path(sess, self.cfg), 128 << 10)
                self.recent_events = [s for s in (ev.StepEvent.from_json(e) for e in lasts if e.get("type") == "step")
                                      if s]
        if now - self.overview_at > 600 and self.scan_started:
            self.overview_at = now
            threading.Thread(target=self._sample_overview, daemon=True).start()
        self.last_poll = now

    def _reset(self) -> None:
        with self.lock:
            self.recent.clear()
            self.parser = LogParser(self.patterns, first_index=1)
            self.index_base = None
            self.scan_started = False
            self.seg_first_exec = self.seg_first_abs = self.seg_first_rel = None
            self._loop_starts_seen = 0
            self.resets += 1

    def _background_history(self) -> None:
        """Whole-log step count and the current process's first step (once)."""
        start = self.tail.start_offset
        markers = self.cfg.get("log.markers", {})
        step_m = str(markers.get("step", "\nTime = ")).encode()
        loop_m = str(markers.get("loop_start", "\nStarting time loop")).encode()
        try:
            if start > 0:
                scan = scan_markers(self.log_path, start, step_m, loop_m)
                base = scan.steps
                if scan.loop_offsets and self.parser.loop_starts == 0:
                    off, before = scan.loop_offsets[-1]
                    p = LogParser(self.patterns, first_index=before + 1)
                    first = next((s for s in p.feed(read_chunk_at(self.log_path, off, 256 << 10))
                                  if s.exec_time is not None), None)
                    if first is not None:
                        with self.lock:
                            if self._loop_starts_seen == 0:   # no restart seen in the tail since
                                self.seg_first_exec = first.exec_time
                                self.seg_first_abs = first.index
                                self.seg_first_rel = None
            else:
                base = 0
            with self.lock:
                self.index_base = base
        except OSError as e:
            self.error = f"history scan: {e}"
        self._sample_overview()

    def _sample_overview(self) -> None:
        pts: list[OverviewPoint] = []
        sess = ev.latest_session(self.src, self.cfg)
        epath = ev.events_path(sess, self.cfg) if sess else None
        try:
            if epath is not None and epath.exists():
                samples = ev.sample_step_events(epath, self.n_overview)
                prev = None
                for s in samples:
                    sps = None
                    if prev is not None and s.wall_time and prev.wall_time and s.steps_done and prev.steps_done:
                        dn = s.steps_done - prev.steps_done
                        sps = (s.wall_time - prev.wall_time) / dn if dn > 0 else None
                    pts.append(OverviewPoint(s.time, s.time_index, s.delta_t, sps, s.courant_max,
                                             s.alpha_courant_max, dict(s.initial), dict(s.final_initial), s.eps_max))
                    prev = s
            else:
                end = self.tail.start_offset or self.tail.size()
                for s in sample_steps(self.log_path, self.n_overview, self.patterns, end=end):
                    pts.append(OverviewPoint(s.time, None, s.delta_t, s.wall_step, s.co_max, s.ico_max))
        except OSError as e:
            self.error = f"overview: {e}"
        with self.lock:
            self.overview = pts

    # -- reading (UI thread) -----------------------------------------------------
    def abs_index(self, s: StepRecord) -> int | None:
        if s.index is None:
            return None
        return s.index + self.index_base if self.index_base is not None else s.index

    def snapshot(self) -> list[StepRecord]:
        with self.lock:
            return list(self.recent)

    def stats(self) -> RunStats:
        st = RunStats(end_time=self.end_time, log_size=self.tail.size())
        try:
            st.log_mtime = self.log_path.stat().st_mtime
        except OSError:
            pass
        with self.lock:
            recent = list(self.recent)[-(self.window + 1):]
            last = self.recent[-1] if self.recent else None
            seg_exec, seg_abs, seg_rel = self.seg_first_exec, self.seg_first_abs, self.seg_first_rel
        evs = self.events
        if evs is not None:
            st.events_session = evs.run_id
        if last is not None:
            st.time, st.delta_t, st.co_max, st.ico_max = last.time, last.delta_t, last.co_max, last.ico_max
            st.exec_time = last.exec_time
            st.step = self.abs_index(last)
            st.step_exact = self.index_base is not None
        elif evs is not None and evs.last_step is not None:
            ls = evs.last_step
            st.time, st.delta_t, st.co_max, st.ico_max = ls.time, ls.delta_t, ls.courant_max, ls.alpha_courant_max
            st.step, st.step_exact = ls.time_index, True
        if evs is not None and evs.last_step is not None and evs.last_step.time_index is not None:
            # gpuFV's own step counter is exact when its events are current
            if st.time is not None and abs(evs.last_step.time - st.time) <= max(1e-12, 1e-6 * st.time):
                st.step, st.step_exact = evs.last_step.time_index, True
        if st.end_time is None and evs is not None:
            st.end_time = evs.end_time
        if st.time is not None and st.end_time:
            st.progress = max(0.0, min(1.0, st.time / st.end_time))

        # average s/step over the current process
        if evs is not None and evs.avg_seconds_per_step is not None:
            st.avg_s_per_step, st.avg_source = evs.avg_seconds_per_step, "events.jsonl wall_time"
        elif last is not None and last.exec_time is not None and seg_exec is not None:
            first_abs = seg_abs if seg_abs is not None else (
                seg_rel + self.index_base if (seg_rel is not None and self.index_base is not None) else None)
            last_abs = self.abs_index(last)
            if first_abs is not None and last_abs is not None and last_abs > first_abs:
                st.avg_s_per_step = (last.exec_time - seg_exec) / (last_abs - first_abs)
                st.avg_source = "log ExecutionTime / step count"
        stf = self.status
        if st.avg_s_per_step is None and stf is not None:
            v = stf.get("seconds_per_step_average")
            if isinstance(v, (int, float)) and v > 0:
                st.avg_s_per_step, st.avg_source = float(v), "gpuFV status.json (wall time / steps of this run)"
        if stf is not None and stf.stale:
            st.notes.append(f"gpuFV's status.json says '{stf.state}' but was last written {stf.age / 60:.0f} min ago "
                            f"(PID {stf.pid}): the solver may have ended without finishing.")
        # recent window
        timed = [s for s in recent if s.exec_time is not None]
        if len(timed) >= 3:
            # stay within one process (ExecutionTime restarts at a resume)
            k = len(timed) - 1
            while k > 0 and timed[k - 1].exec_time <= timed[k].exec_time:
                k -= 1
            win = timed[k:]
            if len(win) >= 3:
                dw = win[-1].exec_time - win[0].exec_time
                if dw > 0:
                    st.recent_s_per_step = dw / (len(win) - 1)
                    st.recent_window = len(win) - 1
                    st.sim_rate = (win[-1].time - win[0].time) / dw
        elif len(self.recent_events) >= 3:
            a, b = self.recent_events[0], self.recent_events[-1]
            if a.wall_time and b.wall_time and a.steps_done is not None and b.steps_done is not None \
                    and b.steps_done > a.steps_done:
                dw = b.wall_time - a.wall_time
                st.recent_s_per_step = dw / (b.steps_done - a.steps_done)
                st.recent_window = b.steps_done - a.steps_done
                st.sim_rate = (b.time - a.time) / dw if dw > 0 else None
        if evs is not None and evs.first_step and evs.last_step and evs.first_step.wall_time and evs.last_step.wall_time:
            dw = evs.last_step.wall_time - evs.first_step.wall_time
            if dw > 0:
                st.avg_sim_rate = (evs.last_step.time - evs.first_step.time) / dw
        if st.sim_rate and st.sim_rate > 0 and st.time is not None and st.end_time:
            st.eta_s = max(0.0, (st.end_time - st.time) / st.sim_rate)
            st.finish_at = time.time() + st.eta_s
        cool = self.cooling
        if cool is not None and cool.enabled:
            st.cooling_phase, st.cooling_note = cool.phase or "", cool.note
            # the run will speed up once solid: the ETA counts the larger time step from then on
            ce = co.eta(cool, t=st.time, end=st.end_time, sim_rate=st.sim_rate, delta_t=st.delta_t,
                        s_per_step=st.recent_s_per_step, **co.solid_eta_args(self.case))
            if ce is not None and ce.seconds is not None:
                st.eta_plain_s, st.eta_note = st.eta_s, ce.note
                st.eta_s = ce.seconds
                st.finish_at = time.time() + ce.seconds
        if self.aw_log is not None:
            self._window_stats(st)
        if self.error:
            st.notes.append(self.error)
        return st

    def _window_stats(self, st: RunStats) -> None:
        """Active-window run: the part running, the parts so far, and the ETA summed over the planned parts."""
        log, plan = self.aw_log, self.aw_plan
        full = self.src == self.case
        cur = aw.running_part(plan, st.time, full) if plan is not None else None
        if cur is None and log is not None and log.segments:
            cur = log.segments[-1]
        if cur is not None:
            st.aw_window = ("full plate" if cur.full else
                            f"segment {cur.n}: {cur.nw} of {cur.nz} slabs ({100 * cur.share:.0f} %)"
                            + (f", z to {cur.z_end_mm:.3f} mm" if cur.z_end_mm is not None else ""))
            st.aw_z_end_mm = None if cur.full else cur.z_end_mm
        st.aw_parts = list(log.segments) if log is not None else []
        if plan is not None and cur is not None and st.sim_rate and st.time is not None:
            e = aw.eta_seconds(plan, st.time, st.sim_rate, cur.nw)
            if e is not None:
                left = sum(1 for g in plan.segments if g.t1 > st.time)
                st.eta_s, st.finish_at = e, time.time() + e
                st.aw_note = (f"active window: summed over the {left} planned part{'s' if left != 1 else ''} left "
                              f"(the driver's dry run); s/step in proportion to the window's cells, the time step "
                              f"as now")
        elif self.aw_error:
            st.notes.append(f"active window plan: {self.aw_error}")

    def overview_points(self) -> list[OverviewPoint]:
        """Whole-run samples followed by the (decimated) recent steps."""
        with self.lock:
            pts = list(self.overview)
            recent = list(self.recent)
        t0 = recent[0].time if recent else None
        out = [p for p in pts if t0 is None or p.time < t0]
        if recent:
            stride = max(1, len(recent) // 400)
            for s in recent[::stride]:
                out.append(OverviewPoint(s.time, self.abs_index(s), s.delta_t, s.wall_step, s.co_max, s.ico_max,
                                         {f: v[0].initial for f, v in s.solves.items() if v and v[0].initial is not None},
                                         {f: v[-1].initial for f, v in s.solves.items()
                                          if v and v[-1].initial is not None}, s.eps_max))
        return out

    def has_overview_residuals(self) -> bool:
        """The whole-run samples carry residuals (gpuFV's step events)."""
        with self.lock:
            return any(p.initial for p in self.overview)


class MonitorRegistry:
    def __init__(self, cfg: Config, patterns: LogPatterns) -> None:
        self.cfg = cfg
        self.patterns = patterns
        self.monitors: dict[str, RunMonitor] = {}
        self.lock = threading.Lock()

    def get(self, case: Path) -> RunMonitor:
        key = str(case.resolve())
        with self.lock:
            m = self.monitors.get(key)
            if m is None:
                m = RunMonitor(Path(key), self.cfg, self.patterns)
                self.monitors[key] = m
        m.touch()
        return m

    def poll_active(self, idle_seconds: float = 90.0, drop_seconds: float = 900.0) -> None:
        now = time.time()
        with self.lock:
            items = list(self.monitors.items())
        for key, m in items:
            if now - m.last_access > drop_seconds:
                with self.lock:
                    self.monitors.pop(key, None)
                continue
            if now - m.last_access <= idle_seconds:
                m.poll()
