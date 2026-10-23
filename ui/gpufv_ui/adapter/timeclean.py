"""Clearing written time directories (Run > Clear time steps): which ones a
choice removes, how much space that frees, and the removal itself.

The first time (the initial conditions) is never removed; processor*/<time>
copies go with their time. Cooling-mode actions triggered after the kept
latest time are forgotten and their controlDict changes undone (only where
the value is still the one cooling mode set), so the watcher decides again
when the run passes that time a second time."""

from __future__ import annotations

import fcntl
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import cooling as co
from .fields import time_dirs
from .foamdict import FoamDict

MODES = {
    "after": "Everything after a chosen time (a resume continues from it)",
    "between": "Intermediate times (keep the initial and the latest: a resume still works)",
    "thin": "Thin out (keep every n-th, the initial and the latest)",
    "results": "All results (keep only the initial time: start over)",
}
HISTORY = ("files.log", "files.status", "files.session_dir")     # config keys: what 'clear the run history' removes
CONTROL_DICT = "system/controlDict"


class ClearError(ValueError):
    pass


def choose(names: list[str], mode: str, *, after: str | None = None, every: int = 2) -> list[str]:
    """The time directories (names, ascending as given) that `mode` removes; never the first."""
    if len(names) < 2:
        return []
    rest = names[1:]
    if mode == "results":
        return rest
    if mode == "between":
        return rest[:-1]
    if mode == "after":
        if after is None:
            raise ClearError("no time chosen")
        t = float(after)
        return [n for n in rest if float(n) > t * (1 + 1e-12)]
    if mode == "thin":
        k = max(2, int(every))
        return [n for i, n in enumerate(rest[:-1], 1) if i % k]
    raise ClearError(f"unknown mode {mode!r}")


def tree_bytes(p: Path) -> int:
    """Apparent size of a directory tree (symlinks not followed)."""
    total = 0
    stack = [str(p)]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                        else:
                            total += e.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
        except OSError:
            pass
    return total


def targets(case: Path, name: str) -> list[Path]:
    """The directories of one time: <case>/<name> and processor*/<name>."""
    out = [case / name]
    out += sorted(p for p in case.glob(f"processor[0-9]*/{name}") if p.is_dir() or p.is_symlink())
    return out


@dataclass
class Revert:
    path: str                 # controlDict entry
    now: str | None           # its current value
    to: str | None            # the value before cooling mode changed it (None: cooling mode added it)
    ok: bool                  # still the value cooling mode set: reverted
    why: str                  # which action(s)


@dataclass
class Plan:
    case: Path
    remove: list[str]
    keep: list[str]
    nbytes: int = 0
    proc_dirs: int = 0                                   # processor*/<time> directories among them
    history: list[Path] = field(default_factory=list)    # run-history files and folders removed too
    stale: list[co.Action] = field(default_factory=list)  # cooling-mode actions forgotten
    reverts: list[Revert] = field(default_factory=list)
    refuse: str = ""                                     # why nothing may be removed now

    @property
    def keep_latest(self) -> str | None:
        return self.keep[-1] if self.keep else None


def _same(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return a is b
    try:
        return abs(float(a.split()[0]) - float(b.split()[0])) <= 1e-12 * max(abs(float(b.split()[0])), 1e-300)
    except (ValueError, IndexError):
        return a.strip() == b.strip()


def cooling_reverts(case: Path, keep_t: float) -> tuple[list[co.Action], list[Revert], str]:
    """Cooling-mode actions triggered after keep_t, the controlDict reverts that
    undo the finished ones, and why nothing may be done now ('' if it may)."""
    st = co.load(case)
    if st is None:
        return [], [], ""
    if st.open_action() is not None:
        return [], [], "cooling mode is in the middle of a stop/resume of this case: wait for it to finish"
    stale = [a for a in st.actions if a.sim_time > keep_t * (1 + 1e-12)]
    done = sorted((a for a in stale if a.step == "done" and a.changes), key=lambda a: a.created)
    if not done:
        return stale, [], ""
    try:
        cd = FoamDict.from_file(case / CONTROL_DICT)
    except OSError as e:
        return stale, [], f"cannot read {CONTROL_DICT}: {e}"
    first: dict[str, str | None] = {}
    last: dict[str, str] = {}
    who: dict[str, list[str]] = {}
    for a in done:
        for ch in a.changes:
            p = str(ch.get("path", ""))
            if not p:
                continue
            first.setdefault(p, ch.get("old"))
            last[p] = str(ch.get("new"))
            who.setdefault(p, []).append(f"t = {co.fmt(a.sim_time)} s ({' + '.join(a.kinds)})")
    out = []
    for p, to in first.items():
        now = cd.get(p)
        out.append(Revert(p, now, to, _same(now, last[p]), ", ".join(who[p])))
    return stale, out, ""


def plan(case: Path, cfg, mode: str, *, after: str | None = None, every: int = 2, history: bool = False,
         sizes: bool = True) -> Plan:
    names = [n for _, n in time_dirs(case)]
    remove = choose(names, mode, after=after, every=every)
    gone = set(remove)
    keep = [n for n in names if n not in gone]
    pl = Plan(case, remove, keep)
    if history and mode == "results":
        for k in HISTORY:
            v = cfg.get(k)
            if not v:
                continue
            p = case / str(v)
            if p.is_dir() and not p.is_symlink():
                pl.history += sorted(p.iterdir())
            elif p.exists() or p.is_symlink():
                pl.history.append(p)
    if remove and keep:
        pl.stale, pl.reverts, pl.refuse = cooling_reverts(case, float(keep[-1]))
    if sizes:
        for n in remove:
            for i, p in enumerate(targets(case, n)):
                pl.nbytes += 0 if p.is_symlink() else tree_bytes(p)
                pl.proc_dirs += i > 0
        for p in pl.history:
            pl.nbytes += tree_bytes(p) if p.is_dir() and not p.is_symlink() else (
                p.lstat().st_size if p.exists() or p.is_symlink() else 0)
    return pl


def _rm(p: Path) -> None:
    if p.is_symlink() or not p.is_dir():
        p.unlink()
    else:
        shutil.rmtree(p)


def _inside(case: Path, p: Path) -> bool:
    try:
        p.parent.resolve().relative_to(case.resolve())
        return True
    except (OSError, ValueError):
        return False


def execute(pl: Plan, cfg) -> list[str]:
    """Removes what the plan lists (newest first, so an interruption leaves a
    shorter run, not a hole), undoes the stale cooling actions, and returns log
    lines. The plan is checked again against the case as it is now."""
    case = pl.case
    if pl.refuse:
        raise ClearError(pl.refuse)
    names = [n for _, n in time_dirs(case)]
    if not names:
        raise ClearError("the case has no time directory")
    bad = [n for n in pl.remove if n not in names or n == names[0]]
    if bad:
        raise ClearError(f"not removed: {', '.join(bad[:5])} (not a time directory of the case, or the initial one)")
    for p in pl.history:
        if not _inside(case, p):
            raise ClearError(f"{p} is outside the case: not removed")
    log: list[str] = []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if pl.reverts:
        todo = [r for r in pl.reverts if r.ok]
        if todo:
            cdp = case / CONTROL_DICT
            bdir = case / ".gpufv-ui" / "backups"
            bdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cdp, bdir / f"system_controlDict.{stamp}")
            cd = FoamDict.from_file(cdp)
            for r in todo:
                if r.to is None:
                    cd.remove(r.path)
                else:
                    cd.set(r.path, r.to)
            cd.save()
            log.append(f"controlDict: {', '.join(f'{r.path} {r.now} -> {r.to if r.to is not None else 'removed'}' for r in todo)}"
                       f" (cooling mode undone; backup .gpufv-ui/backups/system_controlDict.{stamp})")
        for r in pl.reverts:
            if not r.ok:
                log.append(f"controlDict: {r.path} left at {r.now} (changed since cooling mode set it)")
    for n in sorted(pl.remove, key=float, reverse=True):
        for p in targets(case, n):
            _rm(p)
    if pl.remove:
        log.append(f"removed {len(pl.remove)} time director{'y' if len(pl.remove) == 1 else 'ies'} "
                   f"({pl.remove[0]} .. {pl.remove[-1]})" + (f" and {pl.proc_dirs} processor copies" if pl.proc_dirs
                                                               else "") + f"; latest kept {pl.keep_latest}")
    for p in pl.history:
        _rm(p)
    if pl.history:
        log.append(f"removed the run history: {', '.join(str(p.relative_to(case)) for p in pl.history[:6])}"
                   + (f" and {len(pl.history) - 6} more" if len(pl.history) > 6 else ""))
    if co.state_path(case).is_file() and pl.remove:
        log += _reset_cooling(case, pl)
    try:
        with open(case / str(cfg.get("files.launcher_log", "log.run")), "a") as f:
            for line in log:
                f.write(f"[clear] {time.strftime('%Y-%m-%d %H:%M:%S')} {line}\n")
    except OSError:
        pass
    return log


def _reset_cooling(case: Path, pl: Plan) -> list[str]:
    """Forgets the stale actions and the checks of removed times (under the watcher's lock)."""
    keep_t = float(pl.keep_latest) if pl.keep_latest else 0.0
    ids = {a.id for a in pl.stale}
    with open(case / co.UI_DIR / "cooling.lock", "a") as lock:
        for _ in range(50):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                time.sleep(0.1)
        else:
            return ["cooling mode state not reset: its watcher kept the lock (it checks again by itself)"]
        st = co.load(case)
        if st is None:
            return []
        st.actions = [a for a in st.actions if a.id not in ids]
        if st.solid_since is not None and st.solid_since > keep_t * (1 + 1e-12):
            st.solid_since = None
        st.phase, st.checked_time, st.last_check = "", "", None
        applied = st.applied()
        if "coarse" in applied:
            st.phase = "cooling"
        elif "speedup" in applied:
            st.phase = "solid"
        st.note = (f"time directories cleared (latest kept {pl.keep_latest})"
                   + (f": {len(ids)} action(s) forgotten" if ids else ""))
        co.save(case, st)
    return [f"cooling mode: {st.note}"]
