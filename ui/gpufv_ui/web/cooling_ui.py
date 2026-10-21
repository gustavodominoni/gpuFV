"""Cooling-mode widgets: the Setup > Run settings group and the panel of the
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
    rows: list[tuple[str, str]] = [("Laser off", f"{fnum(lo.t_off)} s: {lo.rule}" if lo.t_off is not None
                                    else f"{DASH} ({lo.rule})")]
    if lo.t_off is None:
        return rows
    solid = ("no molten metal cells (alpha.phase1 > 0.5 and epsilon1 > 0.5)"
             + (f" and ≤ {s.eps_max_iterations} epsilon iterations for {s.eps_steps} steps" if s.eps_check else ""))
    rows.append(("Solidified when", solid))
    rows.append(("Then", f"stop, maxDeltaT {co.fmt(s.max_delta_t)} s, resume"))
    done = [f"metal peak T < {s.peak_T:g} K"] if s.peak_T is not None else []
    if s.after_solid_s is not None:
        done.append(f"{co.fmt(s.after_solid_s)} s after solidification")
    if s.coarse_write is not None:
        try:
            cd = co.controldict(case)
            end = cd.get_float("endTime")
        except OSError:
            cd, end = None, None
        wi = co.align_interval(end, s.coarse_write)
        rows.append(("Important part done", " or ".join(done) or "never (no criterion)"))
        rows.append(("Then", f"writeInterval {co.fmt(wi)} s"
                     + (f" (adjusted from {co.fmt(s.coarse_write)} s: endTime {co.fmt(end)} s stays a write time)"
                        if abs(wi - s.coarse_write) > 1e-12 * s.coarse_write else "")
                     + ("; together with the time step when both are due at once" if s.combine else "")))
    try:
        cd = co.controldict(case)
        tmp = co.State(settings=s, solid_since=st.solid_since, last_check=st.last_check)
        tmp.set_laser(lo)
        sv = co.saving(tmp, cd, measured_s_per_step(case, cfg))
    except OSError:
        sv = None
    if sv is not None and sv.t_switch is not None:
        steps = (f"{sv.steps_before:,.0f} -> {sv.steps_after:,.0f} steps" if sv.steps_before else
                 f"{sv.steps_after:,.0f} steps")
        secs = f"≈ {fdur(sv.seconds)} saved" if sv.seconds else "s/step not measured yet"
        writes = (f"; writes {sv.writes_before:,.0f} -> {sv.writes_after:,.0f}"
                  if sv.writes_before and sv.writes_after is not None else "")
        rows.append(("Estimate", f"from t ≈ {sv.t_switch:.4g} s (expected solidification) to endTime: {steps} "
                                 f"at the Δt limit, {secs}{writes}. Rough: the Courant limit can keep Δt lower."))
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
        mdt = num_in("maxDeltaT once solid", s.max_delta_t, "s", "controlDict maxDeltaT after solidification")
        ui.label("Quiet epsilon loops").classes("lbl")
        eps_cb = ui.checkbox("also required", value=s.eps_check).props("dense")
        ui.label("").classes("unit")
        ui.label("").classes("orig")
        n_in = num_in("... over the last", s.eps_steps, "steps", "Step events of gpuFV (events.jsonl)")
        it_in = num_in("... at most", s.eps_max_iterations, "iterations", "epsilon-loop iterations per step")
        pk = num_in("Important part done: metal peak T below", s.peak_T, "K", "empty: not used")
        aft = num_in("... or after solidification", s.after_solid_s, "s", "empty: not used")
        cw = num_in("Coarse writeInterval", s.coarse_write, "s",
                    "empty: writes unchanged; adjusted so that endTime stays a write time")
        ui.label("One restart").classes("lbl")
        comb = ui.checkbox("when both are due at the same write", value=s.combine).props("dense")
        ui.label("").classes("unit")
        ui.label("").classes("orig")

    def opt(i: ui.input) -> float | None:
        v = (i.value or "").strip()
        if not v:
            return None
        x = float(v)
        if x <= 0:
            raise ValueError(f"{v}: must be > 0")
        return x

    def read() -> co.Settings:
        m = opt(mdt)
        if m is None:
            raise ValueError("maxDeltaT once solid is required")
        return co.Settings(max_delta_t=m, eps_check=bool(eps_cb.value), eps_steps=int(opt(n_in) or 0),
                           eps_max_iterations=int(float(it_in.value or 0)), peak_T=opt(pk), after_solid_s=opt(aft),
                           coarse_write=opt(cw), combine=bool(comb.value))
    return read


def cooling_group(case: Path, cfg: Config, running: bool, readonly: str, log: Callable[[str, str], None]) -> None:
    """Setup > Run settings > Cooling mode."""
    lo = co.laser_off_case(case)
    st = co.load(case) or co.State()
    st.set_laser(lo)
    ui.label("Opt-in per run. After the laser is off and the metal has solidified, the UI stops the run, raises "
             "maxDeltaT and resumes it; once the important part is over it makes the writes coarse the same way. "
             "The UI server does this with or without a browser; each step is logged in log.run and Messages, "
             "the settings applied go to .gpufv-ui/origin.json, controlDict is backed up first.").classes("gf-note")
    kv(summary_rows(case, cfg, st, lo))
    if lo.t_off is None:
        ui.label(f"Not available for this case: {lo.rule}.").classes("gf-note st-warn")
        return
    if cfg.dry_run:
        ui.label("DRY-RUN mode: cooling mode only logs what it would do and starts no stop/resume (an action "
                 "begun in live mode is still finished). Switch to LIVE for it to act.").classes("gf-note st-warn")
    if readonly:
        ui.label(f"Not editable: the case is {readonly}.").classes("gf-note st-warn")
        return
    busy = st.open_action()
    read = settings_form(st.settings)
    with ui.row().classes("items-center").style("gap:8px"):
        on = ui.switch("Cooling mode on", value=st.enabled).props("dense")
        restart = ui.checkbox("may stop and resume the running process", value=st.allow_restart).props("dense")
        restart.set_visibility(running)

        async def save() -> None:
            if busy is not None:
                ui.notify(f"An action is in progress ({busy.step}): try again when it is done", type="warning")
                return
            try:
                s = read()
            except ValueError as e:
                ui.notify(f"Cooling mode: {e}", type="negative")
                return
            cur = co.load(case) or co.State()
            allow = bool(restart.value) if running else True
            if running and allow and not cur.allow_restart and on.value:
                if not await confirm("Allow restarts of the running run",
                                     f"{case.name} is running now without cooling mode. With this, the UI will "
                                     "STOP it (fields written) when the metal has solidified, edit controlDict and "
                                     "resume it, and again for the coarse writes.", ok_label="Allow", danger=True):
                    return
            cur.enabled, cur.allow_restart, cur.settings = bool(on.value), allow and bool(on.value), s
            cur.set_laser(lo)
            if cur.phase in ("failed", "finished"):
                cur.phase, cur.checked_time = "", ""
            co.save(case, cur)
            log("info", f"{case.name}: cooling mode {'on' if cur.enabled else 'off'}"
                        + ("" if cur.allow_restart or not cur.enabled else " (watch only: no restarts)"))
            ui.notify("Cooling mode saved", type="positive")
        button("Save cooling mode", save, icon="save", primary=True)
    if busy is not None:
        ui.label(f"Action in progress: {' + '.join(busy.kinds)}, step {busy.step}.").classes("gf-note st-warn")


def start_panel(case: Path, cfg: Config, holder: dict) -> None:
    """The Start/Resume dialog's cooling switch; holder['on'] is read after OK."""
    lo = co.laser_off_case(case)
    st = co.load(case) or co.State()
    st.set_laser(lo)
    holder["lo"], holder["state"] = lo, st
    with ui.element("div").classes("gf-group").style("margin-top:8px"):
        with ui.element("div").classes("gf-group-title"):
            ui.icon("ac_unit").style("font-size:14px")
            ui.label("Cooling mode")
        with ui.element("div").classes("gf-group-body"):
            sw = ui.switch("Speed up the cooling phase (stop / edit controlDict / resume automatically)",
                           value=st.enabled and lo.t_off is not None).props("dense")
            holder["on"] = sw.value
            sw.on_value_change(lambda e: holder.__setitem__("on", bool(e.value)))
            if lo.t_off is None:
                sw.disable()
                ui.label(f"Not available: {lo.rule}.").classes("gf-note")
            kv(summary_rows(case, cfg, st, lo))
            ui.label("Settings: Setup > Run settings > Cooling mode.").classes("gf-muted")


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
    return f"{case.name}: cooling mode {'on' if on else 'off'} for this run"
