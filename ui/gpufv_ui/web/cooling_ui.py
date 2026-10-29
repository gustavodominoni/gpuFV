"""Cooling-mode widgets: the Setup › Run settings group and the panel of the
Start/Resume dialog (adapter/cooling.py has the logic, services/cooling.py
the watcher)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from nicegui import ui

from ..adapter import cooling as co
from ..adapter import events as ev
from ..config import Config
from .common import DASH, button, confirm, fdur, fnum, kv, text_input


def measured_s_per_step(case: Path, cfg: Config) -> float | None:
    s = ev.read_status(case, cfg)
    v = s.get("seconds_per_step_average") if s else None
    return float(v) if isinstance(v, (int, float)) and v > 0 else None


def summary_rows(case: Path, cfg: Config, st: co.State, lo: co.LaserOff) -> list[tuple[str, str]]:
    s = st.settings
    rows: list[tuple[str, str]] = [("Laser switch-off", f"t = {fnum(lo.t_off)} s ({lo.rule})" if lo.t_off is not None
                                    else f"{DASH} ({lo.rule})")]
    if lo.t_off is None:
        return rows
    ts_a, ts_b = co.solidus_values(case)
    margin = f" − {s.solid_margin_K:g} K" if s.solid_margin_K else ""
    if ts_a is None:
        solid = "No molten metal cells (alpha.phase1 > 0.5 and epsilon1 > 0.5): no Tsolidus in physicalProperties.phase1"
    else:
        ts = f"Tsolidus {ts_a:g} K" + (f" (metal B: {ts_b:g} K)" if ts_b is not None else "")
        solid = f"Peak temperature of the metal cells (alpha.phase1 > 0.5) below {ts}{margin}"
    solid += (f", and at most {s.eps_max_iterations} ε-loop iterations per step over the last {s.eps_steps} steps"
              if s.eps_check else "")
    rows.append(("Solidification criterion", solid))
    if s.after_laser_off_s is not None:
        rows.append(("Time-step switch", f"At solidification or at t = {lo.t_off + s.after_laser_off_s:.4g} s "
                                         f"(laser off + {co.fmt(s.after_laser_off_s)} s), whichever comes first"))
    else:
        rows.append(("Time-step switch", "At solidification"))
    solid_file = bool(co.solid_eta_args(case))
    if solid_file:
        rows.append(("Action", "None: gpuFV's solid mode is on (MELTING solidMode yes) and switches to the energy "
                               "equation alone by itself, without a restart"))
    elif s.solid_mode:
        rows.append(("Action", "Stop, set MELTING solidMode yes (gpuFV's solid mode: energy equation alone once the "
                               f"metal is solid), resume; maxDeltaT = {co.fmt(s.max_delta_t)} s instead when the "
                               "case's binaries predate solid mode. A run started with cooling mode gets solidMode "
                               "yes at its start: no restart"))
    else:
        rows.append(("Action", f"Stop, set maxDeltaT = {co.fmt(s.max_delta_t)} s, resume"))
    done = [f"peak metal temperature below {s.peak_T:g} K"] if s.peak_T is not None else []
    if s.after_solid_s is not None:
        done.append(f"{co.fmt(s.after_solid_s)} s after the time-step switch")
    if s.coarse_write is not None:
        try:
            end = co.controldict(case).get_float("endTime")
        except OSError:
            end = None
        wi = co.align_interval(end, s.coarse_write)
        try:
            live = co.live_write_ok(co.controldict(case))
        except OSError:
            live = False
        crit = " or ".join(done) or "none set (write interval is not changed)"
        rows.append(("End of thermally relevant period", crit[:1].upper() + crit[1:]))
        rows.append(("Action", f"Set writeInterval = {co.fmt(wi)} s"
                     + (f" (adjusted from {co.fmt(s.coarse_write)} s so that endTime {co.fmt(end)} s remains a write "
                        f"time)" if abs(wi - s.coarse_write) > 1e-12 * s.coarse_write else "")
                     + ("; in the running case without a restart (runTimeModifiable yes: gpuFV re-reads "
                        "controlDict every step)" if live else "")
                     + ("; applied in the same restart as the time-step change when both are due at the same write"
                        if s.combine and not solid_file else "")))
    try:
        cd = co.controldict(case)
        tmp = co.State(settings=s, solid_since=st.solid_since, last_check=st.last_check)
        tmp.set_laser(lo)
        sv = co.saving(tmp, cd, measured_s_per_step(case, cfg))
    except OSError:
        sv = None
    if sv is not None and sv.t_switch is not None:
        steps = (f"{sv.steps_before:,.0f} → {sv.steps_after:,.0f} time steps" if sv.steps_before else
                 f"{sv.steps_after:,.0f} time steps")
        secs = f"≈ {fdur(sv.seconds)} saved" if sv.seconds else "time per step not yet measured"
        writes = (f"; writes {sv.writes_before:,.0f} → {sv.writes_after:,.0f}"
                  if sv.writes_before and sv.writes_after is not None else "")
        rows.append(("Estimated saving", f"From the expected switch at t ≈ {sv.t_switch:.4g} s to endTime: "
                                         f"{steps} at the Δt limit ({secs}){writes}. Indicative only: the Courant "
                                         f"limit may keep Δt below maxDeltaT."))
    return rows


def settings_form(s: co.Settings) -> Callable[[], co.Settings]:
    """Inputs for the settings; returns a reader (raises ValueError on bad input)."""
    def num_in(label: str, value: float | int | None, unit: str, tip: str) -> ui.input:
        ui.label(label).classes("lbl")
        i = text_input("" if value is None else (co.fmt(value) if isinstance(value, float) else str(value)))
        i.tooltip(tip)
        ui.label(unit).classes("unit")
        ui.label("").classes("orig")
        return i

    with ui.element("div").classes("gf-form"):
        mdt = num_in("maxDeltaT after the switch", s.max_delta_t, "s",
                     "controlDict maxDeltaT applied once the metal has solidified or the time below has passed")
        alo = num_in("Activate after laser off +", s.after_laser_off_s, "s",
                     "Switch the time step this long after the laser goes off even if the metal is not solid yet "
                     "(whichever comes first). Leave empty to wait for solidification only")
        mg = num_in("Solidus margin", s.solid_margin_K, "K",
                    "Solid: peak temperature of the metal cells below Tsolidus minus this")
        ui.label("ε-loop convergence").classes("lbl")
        eps_cb = ui.checkbox("Also required for solidification", value=s.eps_check).props("dense")
        ui.label("").classes("unit")
        ui.label("").classes("orig")
        n_in = num_in("Steps evaluated", s.eps_steps, "steps", "Taken from gpuFV's step events (events.jsonl)")
        it_in = num_in("Max. ε iterations per step", s.eps_max_iterations, "iterations",
                       "ε-loop iterations allowed per time step")
        pk = num_in("Peak metal temperature threshold", s.peak_T, "K", "Leave empty to disable")
        aft = num_in("Alternative: time after the switch", s.after_solid_s, "s", "Leave empty to disable")
        cw = num_in("Coarse writeInterval", s.coarse_write, "s",
                    "Leave empty to keep the current write interval; adjusted so that endTime remains a write time")
        ui.label("Combined restart").classes("lbl")
        comb = ui.checkbox("Apply both changes in one restart when due together", value=s.combine).props("dense")
        ui.label("").classes("unit")
        ui.label("").classes("orig")
        ui.label("Speed-up by").classes("lbl")
        sm = ui.checkbox("gpuFV's solid mode (recommended): energy equation alone once solid", value=s.solid_mode)\
            .props("dense").tooltip("A run started with cooling mode gets MELTING solidMode yes: gpuFV switches by "
                                    "itself, no restart. A running case without it: the restart writes solidMode yes "
                                    "instead of raising maxDeltaT (the Courant limit of the gas often kept Δt low "
                                    "anyway). Off: maxDeltaT as before")
        ui.label("").classes("unit")
        ui.label("").classes("orig")

    def opt(i: ui.input) -> float | None:
        v = (i.value or "").strip()
        if not v:
            return None
        x = float(v)
        if x <= 0:
            raise ValueError(f"{v}: must be greater than 0")
        return x

    def opt0(i: ui.input) -> float | None:
        v = (i.value or "").strip()
        if not v:
            return None
        x = float(v)
        if x < 0:
            raise ValueError(f"{v}: must not be negative")
        return x

    def read() -> co.Settings:
        m = opt(mdt)
        if m is None:
            raise ValueError("maxDeltaT after the switch is required")
        return co.Settings(max_delta_t=m, eps_check=bool(eps_cb.value), eps_steps=int(opt(n_in) or 0),
                           eps_max_iterations=int(float(it_in.value or 0)), peak_T=opt(pk), after_solid_s=opt0(aft),
                           coarse_write=opt(cw), combine=bool(comb.value), after_laser_off_s=opt0(alo),
                           solid_margin_K=opt0(mg) or 0.0, solid_mode=bool(sm.value))
    return read


def cooling_group(case: Path, cfg: Config, running: bool, readonly: str, log: Callable[[str, str], None]) -> None:
    """Setup › Run settings › Cooling mode."""
    lo = co.laser_off_case(case)
    st = co.load(case) or co.State()
    st.set_laser(lo)
    ui.label("Optional, per run. With gpuFV's solid mode (the default), a run started with cooling mode gets "
             "MELTING solidMode yes and switches to the energy equation alone by itself once the metal is solid: no "
             "restart. Otherwise, once the laser is off and the melt pool has solidified, or a set time after the "
             "laser goes off (whichever comes first), the run is stopped, solidMode (or a larger maxDeltaT) is set "
             "and the run is resumed. Later the write interval is coarsened, in the running case when controlDict "
             "has runTimeModifiable yes. "
             "The UI server does this even with no browser open. Every action is logged in log.run and Messages, "
             "and controlDict is backed up before each change.").classes("gf-note")
    kv(summary_rows(case, cfg, st, lo))
    if lo.t_off is None:
        ui.label(f"Not available for this case: {lo.rule}.").classes("gf-note st-warn")
        return
    if readonly:
        ui.label(f"Not editable: the case is {readonly}.").classes("gf-note st-warn")
        return
    if cfg.dry_run:
        ui.label("Dry-run mode: cooling mode only logs the actions it would take and does not stop or resume runs. "
                 "An action already started in live mode is completed. Switch to LIVE to enable it.")\
            .classes("gf-note st-warn")
    busy = st.open_action()
    read = settings_form(st.settings)
    with ui.row().classes("items-center").style("gap:8px"):
        on = ui.switch("Enable cooling mode", value=st.enabled).props("dense")
        restart = ui.checkbox("Allow stop and resume of the running process", value=st.allow_restart).props("dense")
        restart.set_visibility(running)

        async def save() -> None:
            if busy is not None:
                ui.notify(f"An action is in progress (step: {busy.step}). Try again once it has completed.",
                          type="warning")
                return
            try:
                s = read()
            except ValueError as e:
                ui.notify(f"Cooling mode: {e}", type="negative")
                return
            cur = co.load(case) or co.State()
            allow = bool(restart.value) if running else True
            if running and allow and not cur.allow_restart and on.value:
                if not await confirm("Allow restarts of the running simulation",
                                     f"{case.name} is currently running without cooling mode. If you allow this, "
                                     "the UI will stop the run (writing the current fields) once the metal has "
                                     "solidified, update controlDict and resume the run. The same applies to the "
                                     "write-interval change.", ok_label="Allow", danger=True):
                    return
            cur.enabled, cur.allow_restart, cur.settings = bool(on.value), allow and bool(on.value), s
            cur.set_laser(lo)
            if cur.phase in ("failed", "finished"):
                cur.phase, cur.checked_time = "", ""
            co.save(case, cur)
            log("info", f"{case.name}: cooling mode {'enabled' if cur.enabled else 'disabled'}"
                        + ("" if cur.allow_restart or not cur.enabled else " (monitoring only, no restarts)"))
            ui.notify("Cooling mode settings saved", type="positive")
        button("Save", save, icon="save", primary=True)
    if busy is not None:
        ui.label(f"Action in progress: {' + '.join(busy.kinds)} (step: {busy.step}).").classes("gf-note st-warn")


def start_panel(case: Path, cfg: Config, holder: dict) -> None:
    """The Start/Resume dialog's cooling switch; holder['on'] is read after OK."""
    lo = co.laser_off_case(case)
    st = co.load(case) or co.State()
    st.set_laser(lo)
    holder["lo"], holder["state"], holder["cfg"] = lo, st, cfg
    with ui.element("div").classes("gf-group").style("margin-top:8px"):
        with ui.element("div").classes("gf-group-title"):
            ui.icon("ac_unit").style("font-size:14px")
            ui.label("Cooling mode")
        with ui.element("div").classes("gf-group-body"):
            sw = ui.switch("Accelerate the cooling phase (automatic stop, controlDict update and resume)",
                           value=st.enabled and lo.t_off is not None).props("dense")
            holder["on"] = sw.value
            sw.on_value_change(lambda e: holder.__setitem__("on", bool(e.value)))
            if lo.t_off is None:
                sw.disable()
                ui.label(f"Not available: {lo.rule}.").classes("gf-note")
            kv(summary_rows(case, cfg, st, lo))
            ui.label("Settings: Setup › Run settings › Cooling mode.").classes("gf-muted")


def apply_start_choice(case: Path, holder: dict) -> str:
    """After OK in the Start/Resume dialog: save the switch. Returns a log line or ''."""
    lo: co.LaserOff | None = holder.get("lo")
    st: co.State | None = holder.get("state")
    if lo is None or st is None:
        return ""
    on = bool(holder.get("on")) and lo.t_off is not None
    if on == st.enabled and (not on or st.allow_restart) and st.phase not in ("failed", "finished"):
        return ""
    if not on and not co.state_path(case).is_file():
        return ""
    st.enabled = on
    st.allow_restart = on                  # this start is ours: its restarts are allowed
    if st.phase in ("failed", "finished"):
        st.phase, st.checked_time = "", ""
    co.save(case, st)
    extra = ""
    cfg: Config | None = holder.get("cfg")
    if on and st.settings.solid_mode and cfg is not None:
        # before the start: gpuFV's solid mode in fvSolution, so the speed-up needs no restart
        extra = co.enable_solid_mode(case, Path(str(cfg.get("gpufv.root", "~/gpuFV"))).expanduser(),
                                     str(cfg.get("gpufv.snapshot_dir", "gpufv-binaries")))
    return f"{case.name}: cooling mode {'enabled' if on else 'disabled'} for this run" + (f"; {extra}" if extra else "")
