"""The cooling-mode watcher: one tick per case every ~20 s from the server's
background loop, with or without a browser.

It acts only on cases whose .gpufv-ui/cooling.json says enabled (and, to stop
a process, allow_restart), and only while that case's solver runs. Each
action goes through persisted steps, saved before the side effect they
stand for, so a UI restart carries on where it was and never repeats one:

  stop_sent    'stop' (write) sent through gpuFV's command file; waiting for
               the process to exit
  stopped      the stop wrote a complete time directory
  edited       controlDict backed up to .gpufv-ui/cooling-<stamp>/ and edited
               as text
  resume_sent  run.sh started again (same binaries snapshot, same options)
  resumed      the new process is there; done after CONFIRM_STEPS steps
  done | failed | cancelled

A failed resume restores the backup and shows an error; nothing is retried.
"""

from __future__ import annotations

import fcntl
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..adapter import cooling as co
from ..adapter import events as ev
from ..adapter import launcher as la
from ..adapter import speed_options as so
from ..adapter.foamdict import DictEditError, FoamDict
from ..adapter.processes import SolverProcess, pid_alive, process_from_record, processes_by_case
from ..config import Config

STOP_RESEND_AFTER = 120.0      # no acknowledgement and not in the command file: append it again
STOP_WARN_AFTER = 1200.0       # still running this long after the stop: say so (keeps waiting)
CONFIRM_FALLBACK = 600.0       # resumed process alive this long without status.json steps: done


@dataclass
class Effects:
    """Everything the watcher does to the outside world (fakes in tests)."""
    procs: Callable[[], dict[Path, SolverProcess]]
    start: Callable[[Path], la.ActionResult]
    command: Callable[[Path, str], la.ActionResult]        # (case, command id): stop with write
    status: Callable[[Path], ev.StatusFile | None]
    step_events: Callable[[Path, int], list[ev.StepEvent]]
    last_events: Callable[[Path], list[dict]]
    alive: Callable[[int], bool] = pid_alive
    clock: Callable[[], float] = time.time


def default_effects(cfg: Config) -> Effects:
    # Live always: dry-run mode keeps the watcher from STARTING an action (CoolingWatcher._check), but an
    # action begun in live mode is finished after a UI restart (which comes back in dry-run by default):
    # a run stopped by cooling mode is always resumed
    def start(case: Path) -> la.ActionResult:
        return la.start(case, cfg, dry_run=False, resume=True)

    def command(case: Path, cid: str) -> la.ActionResult:
        return la.send_command(case, cfg, "stop", {"write": True}, dry_run=False, cid=cid)

    def tail(case: Path, nbytes: int) -> list[dict]:
        sess = ev.latest_session(case, cfg)
        return ev.last_events(ev.events_path(sess, cfg), nbytes) if sess else []

    def steps(case: Path, n: int) -> list[ev.StepEvent]:
        out = [ev.StepEvent.from_json(e) for e in tail(case, max(64 << 10, (n + 10) * 4096))
               if e.get("type") == "step"]
        return [s for s in out if s]

    return Effects(procs=lambda: processes_by_case(cfg), start=start, command=command,
                   status=lambda case: ev.read_status(case, cfg), step_events=steps,
                   last_events=lambda case: tail(case, 256 << 10))


@dataclass
class CoolingWatcher:
    cfg: Config
    notify: Callable[[str, str], None]                 # (level, text): the UI messages
    effects: Effects | None = None
    held: set[str] = field(default_factory=set)        # cases whose action holds the GPU
    _warned: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.effects is None:
            self.effects = default_effects(self.cfg)

    # -- public -------------------------------------------------------------------
    def holds_gpu(self) -> bool:
        """An action is between its stop and its resume: the run queue waits."""
        return bool(self.held)

    def tick(self, cases: list[Path]) -> None:
        procs = self.effects.procs()
        for case in cases:
            if not co.state_path(case).is_file():
                self.held.discard(str(case))
                continue
            try:
                self.tick_case(case, procs)
            except Exception as e:          # one case must not stop the others
                self.notify("error", f"{case.name}: cooling mode: {type(e).__name__}: {e}")

    def tick_case(self, case: Path, procs: dict[Path, SolverProcess] | None = None) -> co.State | None:
        # one watcher at a time per case (a second UI server skips the tick)
        try:
            lock = open(case / co.UI_DIR / "cooling.lock", "a")
        except OSError:
            return None
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return None
            return self._tick_locked(case, procs)
        finally:
            lock.close()

    def _tick_locked(self, case: Path, procs: dict[Path, SolverProcess] | None) -> co.State | None:
        st = co.load(case)
        if st is None or not st.enabled:
            self.held.discard(str(case))
            return st
        procs = self.effects.procs() if procs is None else procs
        act = st.open_action()
        if act is None and (case / "activeWindow").is_dir():
            # an active-window run (tools/active_window.py): its solver runs in activeWindow/w_*, the driver
            # restarts it per segment and coarsens the writes itself (--cool-write); a stop or restart from here
            # would hit the wrong process
            self._once(case, st, "active-window", "info", "not used for active-window runs: the driver sets the "
                                                           "cooling writes (--cool-write), solid mode is in fvSolution")
            self.held.discard(str(case))
            return st
        proc = self._proc(case, procs)
        before = json.dumps(st.to_json(), sort_keys=True, default=str)
        if act is not None:
            self._advance(case, st, act, proc)
        else:
            self._check(case, st, proc)
        if st.holds_gpu():
            self.held.add(str(case))
        else:
            self.held.discard(str(case))
        if json.dumps(st.to_json(), sort_keys=True, default=str) != before:
            co.save(case, st)
        return st

    # -- helpers -------------------------------------------------------------------
    def _proc(self, case: Path, procs: dict[Path, SolverProcess]) -> SolverProcess | None:
        try:
            key = case.resolve()
        except OSError:
            key = case
        p = procs.get(key)
        if p is None:
            s = self.effects.status(case)
            if s is not None and s.state == "running" and s.pid:
                p = process_from_record(case, s.pid, s.get("host"))
        return p

    def _log(self, case: Path, st: co.State, level: str, text: str, sim_time: float | None = None) -> None:
        st.note = text
        self.notify(level, f"{case.name}: cooling mode: {text}")
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.effects.clock()))
        t = f" t={sim_time:.6g}" if sim_time is not None else ""
        try:
            with open(case / str(self.cfg.get("files.launcher_log", "log.run")), "a") as f:
                f.write(f"[cooling] {stamp}{t} {level}: {text}\n")
        except OSError:
            pass

    def _once(self, case: Path, st: co.State, key: str, level: str, text: str) -> None:
        k = f"{case}|{key}"
        if k not in self._warned:
            self._warned.add(k)
            self._log(case, st, level, text)

    def _set_phase(self, st: co.State) -> None:
        applied = st.applied()
        st.phase = "cooling" if "coarse" in applied else ("solid" if "speedup" in applied else st.phase)

    # -- checking written times -------------------------------------------------------
    def _check(self, case: Path, st: co.State, proc: SolverProcess | None) -> None:
        if st.phase in ("finished", "failed"):
            return
        latest = co.latest_time(case)
        if latest is None:
            return
        t, name = latest
        lo = co.laser_off_case(case)
        st.set_laser(lo)
        if proc is None:
            end = lo.end_time
            if end is not None and t >= end * (1 - 1e-9):
                st.phase = "finished"
                self._log(case, st, "info", f"the run reached endTime {co.fmt(end)} s", t)
            return
        if name == st.checked_time:
            return
        if lo.t_off is None:
            st.phase, st.checked_time = "off", name
            return
        s = st.settings
        if t < lo.t_off - 1e-12:
            st.phase, st.checked_time = "laser_on", name
            return
        c = co.check_time(case, name, self.cfg.get("meltpool", {}), s.solid_margin_K)
        if c.error:
            self._once(case, st, f"read-{name}", "warning", f"could not read {name}/: {c.error} (tried again later)")
            return
        eps_ok, eps_note = co.eps_quiet(self.effects.step_events(case, s.eps_steps), s.eps_steps,
                                        s.eps_max_iterations)
        if not s.eps_check:
            eps_ok, eps_note = True, f"{eps_note} (not required)"
        # gpuFV's solid mode on in the case: it switches by itself (its log says when), no speed-up restart
        try:
            fv = FoamDict.from_file(case / so.FILE)
        except OSError:
            fv = None
        solid_on = so.read(fv).solid_mode
        entered = co.solid_mode_entered(case, str(self.cfg.get("files.log", "log.gpuFVRun"))) if solid_on else None
        # the switch time: solidification or the set time after laser off, whichever is first (with solid mode:
        # when gpuFV entered it)
        if st.solid_since is None:
            if solid_on:
                st.solid_since = entered
            elif co.is_solid(c, eps_ok) or co.timed_switch(s, lo, c):
                st.solid_since = c.time
        phase, actions, reason = co.decide(s, lo, c, eps_ok, st.applied(), st.solid_since, solid_mode_on=solid_on,
                                           entered=entered)
        st.phase, st.checked_time, st.last_check = phase, name, c.to_json() | {"eps": eps_note}
        self._set_phase(st)
        if not actions:
            return
        cd = co.controldict(case)
        solid_ok = False
        if "speedup" in actions and s.solid_mode:
            metal_b = (case / "constant" / "physicalProperties.metalB").is_file()
            solid_ok, why = so.support(case, Path(str(self.cfg.get("gpufv.root", "~/gpuFV"))).expanduser(),
                                       metal_b=metal_b,
                                       snapshot_dir=str(self.cfg.get("gpufv.snapshot_dir", "gpufv-binaries")))
            if not solid_ok:
                self._once(case, st, f"nosolid-{name}", "info", f"solid mode not used: {why}; raising maxDeltaT")
        changes, notes = co.planned_changes(cd, actions, s, fv=fv, solid_ok=solid_ok)
        now = self.effects.clock()
        aid = f"c{len(st.actions) + 1}-{int(now)}"
        if changes and actions == ["coarse"] and co.live_write_ok(cd):
            self._live_coarse(case, st, co.Action(aid, actions, c.time, reason, "edited", now, now, name,
                                                  changes=[ch.__dict__ for ch in changes], notes=notes))
            return
        if not changes:
            st.actions.append(co.Action(aid, actions, c.time, reason, "done", now, now, name, notes=notes))
            self._set_phase(st)
            self._log(case, st, "info", f"{reason}: {'; '.join(notes) or 'nothing to change'}", c.time)
            return
        what = ", ".join(f"{ch.path} {ch.old} -> {ch.new}" for ch in changes)
        if not st.allow_restart:
            self._once(case, st, f"ask-{'+'.join(actions)}", "warning",
                       f"{reason}: would stop, set {what} and resume, but restarts of this run are not allowed "
                       f"(Setup > Run settings > Cooling mode)")
            return
        if self.cfg.dry_run:
            self._once(case, st, f"dry-{'+'.join(actions)}", "info",
                       f"dry run: {reason}: would stop, set {what} and resume")
            return
        s_ = self.effects.status(case)
        a = co.Action(aid, actions, c.time, reason, "stop_sent", now, now, name, command_id=f"cooling-{aid}",
                      pid=proc.pid, run_id=str(s_.get("run_id", "")) if s_ else "",
                      changes=[ch.__dict__ for ch in changes], notes=notes)
        st.actions.append(a)
        co.save(case, st)                      # the step before its side effect
        res = self.effects.command(case, a.command_id)
        if not res.ok:
            self._fail(case, st, a, f"could not send the stop: {res.message}", restore=False)
            return
        self._log(case, st, "info", f"{reason}: stopping PID {proc.pid} to set {what}", c.time)

    # -- advancing an action ---------------------------------------------------------------
    def _advance(self, case: Path, st: co.State, a: co.Action, proc: SolverProcess | None) -> None:
        now = self.effects.clock()
        if a.step == "stop_sent":
            if a.pid and self.effects.alive(a.pid):
                if now - a.updated > STOP_RESEND_AFTER and not self._stop_seen(case, a):
                    a.updated = now
                    self.effects.command(case, a.command_id)
                    self._log(case, st, "warning", f"the stop was not found in the command file: sent again")
                elif now - a.created > STOP_WARN_AFTER:
                    self._once(case, st, f"slow-{a.id}", "warning",
                               f"PID {a.pid} still runs {int(now - a.created)} s after the stop: waiting")
                return
            self._after_stop(case, st, a)
            if a.step != "stopped":
                return
        if a.step == "stopped":
            self._edit(case, st, a)
            if a.step != "edited":
                return
        if a.step == "edited":
            self._resume(case, st, a)
            return
        if a.step == "resume_sent":
            if proc is not None and proc.pid != a.pid:
                a.step, a.new_pid, a.updated = "resumed", proc.pid, now
                self._log(case, st, "info", f"resumed as PID {proc.pid}")
            elif a.resume_at is not None and now - a.resume_at > co.RESUME_TIMEOUT:
                self._fail(case, st, a, f"the resumed run did not start within {co.RESUME_TIMEOUT:.0f} s")
            return
        if a.step == "resumed":
            s = self.effects.status(case)
            new_run = s is not None and str(s.get("run_id", "")) not in ("", a.run_id)
            steps = s.get("steps_done") if s else None
            if new_run and isinstance(steps, (int, float)) and steps >= co.CONFIRM_STEPS:
                self._done(case, st, a, f"resumed run {s.get('run_id')} is past {co.CONFIRM_STEPS} steps")
            elif proc is None or (a.new_pid and not self.effects.alive(a.new_pid)):
                self._fail(case, st, a, "the resumed run exited before making "
                                        f"{co.CONFIRM_STEPS} steps (see {self.cfg.get('files.log')})")
            elif now - a.updated > CONFIRM_FALLBACK:
                self._done(case, st, a, f"PID {a.new_pid} has been running for {int(now - a.updated)} s")

    def _stop_seen(self, case: Path, a: co.Action) -> bool:
        try:
            if a.command_id in (case / str(self.cfg.get("files.command_file", "gpuFV/commands.jsonl"))).read_text():
                return True
        except OSError:
            pass
        return any(e.get("type") == "command" and e.get("id") == a.command_id for e in self.effects.last_events(case))

    def _after_stop(self, case: Path, st: co.State, a: co.Action) -> None:
        finished = [e for e in self.effects.last_events(case) if e.get("type") == "run_finished"]
        reason = finished[-1].get("reason") if finished else None
        if reason == "end_time":
            a.step, a.updated = "cancelled", self.effects.clock()
            st.phase = "finished"
            self._log(case, st, "info", "the run reached endTime before the stop: nothing changed")
            return
        if reason != "stopped":
            self._fail(case, st, a, f"gpuFV exited without a clean stop (run_finished: {reason or 'none'}): "
                                    "controlDict not changed, not resumed", restore=False)
            return
        latest = co.latest_time(case)
        if latest is None or latest[0] < a.sim_time - 1e-12:
            self._fail(case, st, a, "the stop wrote no time directory: not resumed", restore=False)
            return
        why = co.complete_write(case, latest[1], a.trigger_name)
        if why:
            self._fail(case, st, a, f"the stop did not write a complete time directory ({why}): not resumed",
                       restore=False)
            return
        a.step, a.stopped_time, a.updated = "stopped", latest[1], self.effects.clock()
        self._log(case, st, "info", f"stopped; {latest[1]}/ written and complete", latest[0])

    def _files(self, a: co.Action) -> list[str]:
        """The dictionaries an action edits (controlDict, and fvSolution for solidMode)."""
        return sorted({ch.get("file", "system/controlDict") for ch in a.changes})

    def _write_changes(self, case: Path, a: co.Action) -> None:
        """Backs every edited dictionary up to .gpufv-ui/cooling-<stamp>-<id>/ and edits it as text."""
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(self.effects.clock()))
        bdir = case / co.UI_DIR / f"cooling-{stamp}-{a.id}"
        bdir.mkdir(parents=True, exist_ok=True)
        for f in self._files(a):
            shutil.copy2(case / f, bdir / Path(f).name)
        a.backup = str(bdir.relative_to(case))
        for f in self._files(a):
            d = FoamDict.from_file(case / f)
            co.apply_changes(d, [co.DictChange(**ch) for ch in a.changes])
            d.save()

    def _edit(self, case: Path, st: co.State, a: co.Action) -> None:
        now = self.effects.clock()
        try:
            self._write_changes(case, a)
        except (OSError, DictEditError) as e:
            self._fail(case, st, a, f"{' / '.join(Path(f).name for f in self._files(a))} edit failed: {e}",
                       restore=bool(a.backup))
            return
        a.step, a.updated = "edited", now
        self._record_origin(case, a)
        what = ", ".join(f"{ch['path']} {ch['new']}" for ch in a.changes)
        self._log(case, st, "info", f"{' / '.join(Path(f).name for f in self._files(a))}: {what} "
                                    f"(backup {a.backup}/)", a.sim_time)

    def _live_coarse(self, case: Path, st: co.State, a: co.Action) -> None:
        """The coarse writeInterval without a restart: gpuFV re-reads controlDict every step with
        runTimeModifiable on (Time::run()), so the running process takes it at its next step."""
        what = ", ".join(f"{ch['path']} {ch['old']} -> {ch['new']}" for ch in a.changes)
        if self.cfg.dry_run:
            self._once(case, st, f"dry-live-{a.trigger_name}", "info",
                       f"dry run: {a.reason}: would set {what} in the running case (no restart)")
            return
        st.actions.append(a)
        try:
            self._write_changes(case, a)
        except (OSError, DictEditError) as e:
            self._fail(case, st, a, f"controlDict edit failed: {e}", restore=bool(a.backup))
            return
        self._record_origin(case, a)
        self._done(case, st, a, f"{what} in the running case (runTimeModifiable: no restart; backup {a.backup}/)")

    def _resume(self, case: Path, st: co.State, a: co.Action) -> None:
        procs = self.effects.procs()
        other = next((p for k, p in procs.items() if str(k) != str(case.resolve())), None)
        if other is not None:
            self._once(case, st, f"gpu-{a.id}", "warning",
                       f"waiting for the GPU (PID {other.pid}, {other.case}) to resume")
            return
        a.step, a.resume_at, a.updated = "resume_sent", self.effects.clock(), self.effects.clock()
        co.save(case, st)                      # the step before its side effect
        res = self.effects.start(case)
        if not res.ok or not res.executed:
            self._fail(case, st, a, f"resume failed: {res.message}")
            return
        self._log(case, st, "info", "resuming with run.sh (same binaries snapshot)")

    def _done(self, case: Path, st: co.State, a: co.Action, why: str) -> None:
        a.step, a.updated = "done", self.effects.clock()
        self._set_phase(st)
        self._log(case, st, "info", f"{' + '.join(a.kinds)} applied: {why}")

    def _fail(self, case: Path, st: co.State, a: co.Action, why: str, restore: bool = True) -> None:
        a.step, a.error, a.updated = "failed", why, self.effects.clock()
        st.phase = "failed"
        if restore and a.backup:
            for f in self._files(a):
                name = Path(f).name
                try:
                    cur = case / f
                    if (case / a.backup / name).is_file():
                        shutil.copy2(cur, case / a.backup / f"{name}.cooling-edited")
                        shutil.copy2(case / a.backup / name, cur)
                        why += f"; {name} restored from {a.backup}/"
                except OSError as e:
                    why += f"; restoring {name} FAILED: {e}"
        a.error = why
        self._log(case, st, "error", why + ". Cooling mode does not retry: resume by hand (Run > Resume).")

    def _record_origin(self, case: Path, a: co.Action) -> None:
        p = case / co.UI_DIR / "origin.json"
        try:
            meta = json.loads(p.read_text())
        except (OSError, ValueError):
            meta = {}
        if not isinstance(meta, dict):
            meta = {}
        at = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.effects.clock()))
        meta.setdefault("edits", [])
        for ch in a.changes:
            meta["edits"].append({"file": ch.get("file", "system/controlDict"), "path": ch["path"], "value": ch["new"],
                                  "by": "cooling mode", "sim_time": a.sim_time, "at": at, "action": a.id})
        try:
            p.write_text(json.dumps(meta, indent=2))
        except OSError:
            pass
