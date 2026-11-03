"""The application frame: title bar with menus and case selector, toolbar,
outline tree (left), workspace (centre), properties (right), docked console
(bottom) and status bar. One Shell per browser tab."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from nicegui import run, ui

import nicegui

from .. import __version__
from ..adapter import active_window as aw
from ..adapter import cooling as co
from ..adapter.fields import structured_grid
from ..adapter.logparse import read_tail_lines
from ..config import RUNTIME_DIR
from . import actions
from .common import (DASH, esc, fage, fbytes, fclock, fdur, fnum, fpct, fsci, fsim, kv, status_html, win_path)
from .context import Ctx


@dataclass
class View:
    key: str
    group: str
    title: str
    icon: str
    render: Callable[[Ctx], None]


OUTLINE: list[tuple[str, str, list[str]]] = [
    ("Case", "folder_open", ["overview"]),
    ("Setup", "tune", ["general", "geometry", "materials", "heat_source", "boundaries", "controls", "run_settings"]),
    ("Solution", "play_circle_outline", ["run", "queue", "sweep"]),
    ("Monitors", "monitor_heart", ["dashboard", "residuals", "reports", "absorption", "gpu"]),
    ("Results", "insights", ["meltpool", "compare_ref", "expmatch", "contours", "preview", "view3d", "probes", "pipeline", "paraview"]),
    ("Workspace", "dns", ["runs", "history", "logs", "health"]),
]

VIEWS: dict[str, View] = {}

# Keyboard: Ctrl+K (palette) and Ctrl+S (save settings) everywhere; the rest only when not typing in a field and
# no dialog is open. Space / arrows / Home / End press the visible player bar's buttons (2-D playback, 3-D view);
# the other keys go to Shell.on_key.
KEYS_JS = r"""
(() => { if (window.__gfKeys) return; window.__gfKeys = true;
  const typing = e => { const t = e.target; const tag = ((t && t.tagName) || '').toLowerCase();
    return tag === 'input' || tag === 'textarea' || tag === 'select' || (t && t.isContentEditable); };
  const bar = () => [...document.querySelectorAll('.gf-main .gfp-bar')].find(b => b.offsetParent !== null);
  const press = (b, title) => { const x = b && [...b.querySelectorAll('button')].find(e => e.title === title);
    if (x) x.click(); return !!x; };
  const PLAY = {' ': 'Play / pause', ArrowLeft: 'Step back', ArrowRight: 'Step forward', Home: 'First frame',
                End: 'Last frame'};
  document.addEventListener('keydown', e => {
    const k = (e.key || '').toLowerCase();
    if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && (k === 'k' || k === 's')) {
      e.preventDefault(); emitEvent('gf_key', {key: k === 'k' ? 'palette' : 'save'}); return; }
    if (e.ctrlKey || e.metaKey || e.altKey || typing(e) || document.querySelector('.q-dialog')) return;
    if (PLAY[e.key]) { if (press(bar(), PLAY[e.key])) e.preventDefault(); return; }
    // the 3-D view's picking (M ruler, I probe, Esc stop): only while its canvas shows
    if (k === 'm' || k === 'i' || e.key === 'Escape') {
      const cv = document.querySelector('canvas.gf-v3');
      if (cv && cv.offsetParent !== null) {
        e.preventDefault(); emitEvent('gfv_key', {key: e.key === 'Escape' ? 'esc' : k, cid: cv.id}); }
      return; }
    if (/^[0-9rtcpq?]$/.test(e.key)) { e.preventDefault(); emitEvent('gf_key', {key: e.key}); }
  });
})();
"""
SHORTCUTS = [("Ctrl+K", "Command palette: go to any view or run an action (type to filter, ↑ ↓ Enter)"),
             ("1 … 9, 0", "The toolbar's view shortcuts, left to right"),
             ("Space", "Play / pause (3-D view, Field preview playback)"),
             ("← →", "Step back / forward one written time"), ("Home  End", "First / last frame"),
             ("R", "Refresh"), ("T", "Light / dark theme"), ("C", "Show / hide the console"),
             ("P", "Show / hide the properties"), ("Q", "Add the case to the run queue"),
             ("M", "3-D view: pick ruler points by clicking, on / off"),
             ("I", "3-D view: place probes by clicking, on / off"),
             ("Esc, right-click", "3-D view: stop picking (drops a half-picked measurement or box)"),
             ("Ctrl+S", "Review and save the pending setting changes"), ("?", "This list")]

# the toolbar's view shortcuts until the user picks others (toolbar ... menu; kept in the browser's user storage)
TOOLBAR_DEFAULT = ["geometry", "heat_source", "run_settings", "dashboard", "residuals", "meltpool", "expmatch",
                   "preview", "view3d", "probes", "pipeline"]


def register(key: str, group: str, title: str, icon: str) -> Callable[[Callable[[Ctx], None]], Callable[[Ctx], None]]:
    def deco(fn: Callable[[Ctx], None]) -> Callable[[Ctx], None]:
        VIEWS[key] = View(key, group, title, icon, fn)
        return fn
    return deco


class Shell:
    def __init__(self, ctx: Ctx, dark_mode: ui.dark_mode) -> None:
        self.ctx = ctx
        ctx.shell = self
        self.dark_mode = dark_mode
        self.tick_count = 0
        self.console_sig: tuple = ()
        self.console_follow = True
        self.console_filter = ""
        self.console_errors_only = False
        self.messages_seq = -1
        self.case_options: dict[str, str] = {}
        self.show_console = True
        self.show_props = True
        self.tb_keys = list(TOOLBAR_DEFAULT)
        try:
            from nicegui import app
            saved = app.storage.user.get("toolbar_views")
            if isinstance(saved, list):
                self.tb_keys = [str(k) for k in saved]
        except Exception:
            pass
        self._build()

    # ------------------------------------------------------------------ frame
    def _build(self) -> None:
        with ui.header().classes("gf-header column no-wrap"):
            self._titlebar()
            self._toolbar()
        with ui.element("div").classes("gf-main"):
            with ui.splitter(value=230, limits=(160, 420)).props("unit=px").classes("w-full h-full") as self.split_left:
                with self.split_left.before:
                    self._outline_pane()
                with self.split_left.after:
                    with ui.splitter(horizontal=True, reverse=True, value=200, limits=(26, 600))\
                            .props("unit=px").classes("w-full h-full") as self.split_bottom:
                        with self.split_bottom.before:
                            with ui.splitter(reverse=True, value=270, limits=(0, 480)).props("unit=px")\
                                    .classes("w-full h-full") as self.split_right:
                                with self.split_right.before:
                                    self._workspace_pane()
                                with self.split_right.after:
                                    self._props_pane()
                        with self.split_bottom.after:
                            self._console_pane()
        with ui.footer().classes("gf-footer"):
            self.statusbar = ui.html("", sanitize=False).classes("w-full")
        ui.timer(float(self.ctx.cfg.get("server.refresh_seconds", 3.0)), self.tick)
        ui.add_body_html(f"<script>{KEYS_JS}</script>")
        ui.on("gf_key", self.on_key)

    # ------------------------------------------------------------- title bar
    def _titlebar(self) -> None:
        ctx = self.ctx
        with ui.row().classes("gf-titlebar w-full"):
            ui.html('<div class="gf-brand"><div class="mark"></div>gpuFV <span class="sub">Simulation workspace</span>'
                    '</div>', sanitize=False)
            self._menu("File", [
                ("New run from this case...", "add_circle_outline", lambda: actions.new_run_dialog(ctx)),
                ("Runs & cases", "folder_copy", lambda: self.show("runs")),
                ("Run report...", "summarize", lambda: actions.run_report(ctx)),
                None,
                ("Open in ParaView", "view_in_ar", lambda: actions.open_paraview(ctx)),
                ("Show folder in Explorer", "folder", lambda: actions.open_explorer(ctx)),
                ("Copy Windows path", "content_copy", lambda: actions.copy_path(ctx, True)),
                ("Copy WSL path", "content_copy", lambda: actions.copy_path(ctx, False)),
            ])
            self._menu("Run", [
                ("Start", "play_arrow", lambda: actions.start(ctx)),
                ("Resume (latest time)", "redo", lambda: actions.start(ctx, resume=True)),
                ("Stop (write and exit)...", "stop", lambda: actions.stop(ctx)),
                ("Write fields now", "save", lambda: actions.command(ctx, "write", "Write fields now")),
                ("Clear time steps...", "delete_sweep", lambda: actions.clear_times(ctx)),
                None,
                ("Add to queue", "queue", lambda: actions.queue_add(ctx)),
                ("Queue...", "list", lambda: self.show("queue")),
                ("Parameter sweep...", "grid_on", lambda: self.show("sweep")),
            ])
            self._menu("View", [
                ("Light / dark theme", "contrast", self.toggle_theme),
                ("Show / hide the console", "terminal", self.toggle_console),
                ("Show / hide the properties", "view_sidebar", self.toggle_props),
                None,
                ("Run progress", "speed", lambda: self.show("dashboard")),
                ("Residuals", "show_chart", lambda: self.show("residuals")),
                ("Logs", "article", lambda: self.show("logs")),
                ("Refresh now", "refresh", self.refresh_now),
            ])
            self._menu("Help", [
                ("Command palette (Ctrl+K)", "search", self.palette),
                ("Keyboard shortcuts (?)", "keyboard", self.shortcuts_help),
                None,
                ("About gpuFV UI", "info", self.about),
                ("System check", "health_and_safety", lambda: self.show("health")),
            ])
            self.case_select = ui.select({}, value=None, with_input=True, on_change=self._on_case_select)\
                .props('dense borderless options-dense hide-bottom-space popup-content-class="gf-case-popup"')\
                .classes("gf-casebox").tooltip("Current case (type to filter)")
            self.title_status = ui.html("", sanitize=False).classes("q-ml-sm")
            ui.space()
            self.mode_chip = ui.html("", sanitize=False).on("click", lambda: actions.toggle_dry_run(ctx))
            ui.button(icon="search", on_click=self.palette).props("flat dense size=sm").classes("gf-menu-btn")\
                .tooltip("Command palette (Ctrl+K) · ? for the keyboard shortcuts")
            ui.button(icon="contrast", on_click=self.toggle_theme).props("flat dense size=sm")\
                .classes("gf-menu-btn").tooltip("Light / dark theme")

    def _menu(self, label: str, items: list[tuple[str, str, Callable] | None]) -> None:
        with ui.button(label).props("flat dense no-caps").classes("gf-menu-btn"):
            with ui.menu().props("square"):
                for it in items:
                    if it is None:
                        ui.separator()
                        continue
                    text, icon, fn = it
                    with ui.menu_item(on_click=fn):
                        with ui.row().classes("items-center no-wrap").style("gap:8px"):
                            ui.icon(icon)
                            ui.label(text)

    @staticmethod
    def _tb(icon: str, tip: str, fn: Callable, cls: str = "", text: str | None = None) -> ui.button:
        b = ui.button(text or "", icon=icon, on_click=fn).props("flat dense no-caps").classes(f"gf-tb {cls}"
                                                                                      + (" lbl" if text else ""))
        b.tooltip(tip)
        return b

    def _toolbar(self) -> None:
        ctx = self.ctx
        tb = self._tb
        with ui.row().classes("gf-toolbar w-full"):
            tb("refresh", "Refresh (cases, status, logs)", self.refresh_now)
            tb("add_circle_outline", "New run from this case...", lambda: actions.new_run_dialog(ctx))
            tb("folder_copy", "Runs & cases", lambda: self.show("runs"))
            ui.element("div").classes("sep")
            self.btn_start = tb("play_arrow", "Start the run in the background", lambda: actions.start(ctx), "go",
                                text="Start")
            self.btn_resume = tb("redo", "Resume from the latest written time", lambda: actions.start(ctx, True), "go",
                                 text="Resume")
            self.btn_stop = tb("stop", "Stop the run: gpuFV writes the fields, then exits", lambda: actions.stop(ctx),
                               "danger", text="Stop")
            self.btn_write = tb("save", "Write the fields now (the run continues)",
                                lambda: actions.command(ctx, "write", "Write fields now"))
            self.btn_queue = tb("queue", "Add this case to the run queue", lambda: actions.queue_add(ctx))
            self.btn_clear = tb("delete_sweep", "Clear time steps... (deletes written time folders; asks first)",
                                lambda: actions.clear_times(ctx), "warn")
            ui.element("div").classes("sep")
            self.tb_views = ui.row().classes("items-center no-wrap").style("gap:1px")
            ui.element("div").classes("sep")
            tb("summarize", "Run report... (one printable page for this case)", lambda: actions.run_report(ctx))
            tb("open_in_new", "Open in ParaView", lambda: actions.open_paraview(ctx))
            tb("folder", "Show the case folder in Windows Explorer", lambda: actions.open_explorer(ctx))
            with tb("more_horiz", "Choose the view shortcuts shown in this toolbar", lambda: None):
                with ui.menu().props("square").classes("gf-tb-menu"):
                    self._toolbar_menu()
            ui.space()
            self.pending_label = ui.html("", sanitize=False)
        self._render_shortcuts()

    def _toolbar_menu(self) -> None:
        ui.label("View shortcuts in the toolbar").classes("gf-muted q-px-sm q-pt-xs")
        self.tb_checks: dict[str, ui.checkbox] = {}
        for group, _, keys in OUTLINE:
            ui.label(group).classes("gf-props-sec q-px-sm")
            for k in keys:
                v = VIEWS.get(k)
                if v is None:
                    continue
                with ui.row().classes("items-center no-wrap q-px-sm").style("gap:6px"):
                    self.tb_checks[k] = ui.checkbox(value=k in self.tb_keys,
                                                    on_change=lambda e, key=k: self._set_shortcut(key, e.value))\
                        .props("dense")
                    ui.icon(v.icon).style("font-size:16px")
                    ui.label(v.title)
        ui.separator()
        with ui.menu_item(on_click=self._reset_shortcuts):
            with ui.row().classes("items-center no-wrap").style("gap:8px"):
                ui.icon("restart_alt")
                ui.label("Default shortcuts")

    def _render_shortcuts(self) -> None:
        """The view buttons of the toolbar, in outline order, a separator between groups."""
        self.tb_views.clear()
        self.tb_view_btns: dict[str, ui.button] = {}
        with self.tb_views:
            last = None
            for group, _, keys in OUTLINE:
                for k in keys:
                    v = VIEWS.get(k)
                    if v is None or k not in self.tb_keys:
                        continue
                    if last is not None and last != group:
                        ui.element("div").classes("sep")
                    last = group
                    b = self._tb(v.icon, f"{v.group} › {v.title}", lambda key=k: self.show(key),
                                 "on" if k == self.ctx.view else "")
                    self.tb_view_btns[k] = b

    def _save_shortcuts(self) -> None:
        try:
            from nicegui import app
            app.storage.user["toolbar_views"] = list(self.tb_keys)
        except Exception:
            pass
        self._render_shortcuts()

    def _set_shortcut(self, key: str, on: bool) -> None:
        if on and key not in self.tb_keys:
            self.tb_keys.append(key)
        elif not on and key in self.tb_keys:
            self.tb_keys.remove(key)
        self._save_shortcuts()

    def _reset_shortcuts(self) -> None:
        self.tb_keys = list(TOOLBAR_DEFAULT)
        for k, cb in self.tb_checks.items():
            cb.set_value(k in self.tb_keys)    # (its handler saves again: same list)
        self._save_shortcuts()

    # ---------------------------------------------------------------- panes
    def _outline_pane(self) -> None:
        with ui.element("div").classes("gf-pane"):
            with ui.element("div").classes("gf-pane-head"):
                ui.icon("account_tree")
                ui.label("Outline")
            with ui.element("div").classes("gf-pane-body"):
                self.tree = ui.element("div").classes("gf-tree")
        self._render_tree()

    def _render_tree(self) -> None:
        self.tree.clear()
        self.node_els: dict[str, ui.element] = {}
        collapsed = self.ctx.prefs.setdefault("collapsed", set())
        with self.tree:
            for group, icon, keys in OUTLINE:
                is_open = group not in collapsed
                with ui.element("div").classes("gf-node group").on("click", lambda g=group: self._toggle_group(g)):
                    ui.icon("expand_more" if is_open else "chevron_right").classes("caret")
                    ui.icon(icon)
                    ui.label(group)
                if not is_open:
                    continue
                for k in keys:
                    v = VIEWS.get(k)
                    if v is None:
                        continue
                    el = ui.element("div").classes("gf-node leaf" + (" sel" if k == self.ctx.view else ""))
                    el.on("click", lambda key=k: self.show(key))
                    with el:
                        ui.icon(v.icon)
                        ui.label(v.title)
                    self.node_els[k] = el

    def _toggle_group(self, group: str) -> None:
        c = self.ctx.prefs.setdefault("collapsed", set())
        c.symmetric_difference_update({group})
        self._render_tree()

    def _workspace_pane(self) -> None:
        with ui.element("div").classes("gf-pane"):
            with ui.element("div").classes("gf-pane-head"):
                self.ws_icon = ui.icon("speed")
                self.ws_title = ui.html("", sanitize=False).classes("gf-crumb")
                ui.space()
                self.ws_tools = ui.row().classes("items-center no-wrap").style("gap:4px")
            self.workspace = ui.element("div").classes("gf-pane-body")

    def _props_pane(self) -> None:
        with ui.element("div").classes("gf-pane"):
            with ui.element("div").classes("gf-pane-head"):
                ui.icon("list_alt")
                ui.label("Properties")
            self.props_body = ui.element("div").classes("gf-pane-body gf-props")

    def _console_pane(self) -> None:
        with ui.element("div").classes("gf-pane"):
            with ui.element("div").classes("gf-pane-head").style("padding:0 4px 0 0"):
                with ui.tabs(value="log", on_change=lambda e: self._on_console_tab()).props("dense inline-label no-caps")\
                        .classes("gf-tabs").style("border:0;min-height:25px") as self.console_tabs:
                    ui.tab("log", label="Solver log", icon="terminal")
                    ui.tab("launcher", label="Launcher log", icon="description")
                    ui.tab("messages", label="Messages", icon="forum")
                ui.space()
                self.console_filter_in = ui.input(placeholder="Filter...", on_change=self._on_console_filter)\
                    .props("dense borderless clearable").classes("gf-input").style("width:180px")
                ui.checkbox("Errors and warnings only", on_change=self._on_errors_only).props("dense")\
                    .style("font-weight:400;font-size:11.5px")
                self.follow_cb = ui.checkbox("Follow", value=True, on_change=self._on_follow).props("dense")\
                    .style("font-weight:400;font-size:11.5px")
                ui.button(icon="open_in_full", on_click=lambda: self.show("logs")).props("flat dense size=sm")\
                    .classes("gf-tb").tooltip("Open the full log viewer")
            self.console = ui.html("", sanitize=False).classes("gf-console")

    # ---------------------------------------------------------------- navigation
    def show(self, view: str) -> None:
        if view not in VIEWS:
            return
        self.ctx.view = view
        self.ctx.tick_hooks.clear()
        for k, el in getattr(self, "node_els", {}).items():
            el.classes(add="sel") if k == view else el.classes(remove="sel")
        for k, b in getattr(self, "tb_view_btns", {}).items():
            b.classes(add="on") if k == view else b.classes(remove="on")
        v = VIEWS[view]
        self.ws_icon.name = v.icon
        self.ws_title.content = f'<span class="dim">{esc(v.group)} &rsaquo; </span>{esc(v.title)}'
        self.ws_tools.clear()
        self.workspace.clear()
        with self.workspace:
            if v.group == "Results":
                self._segment_notice()
            try:
                v.render(self.ctx)
            except Exception as e:  # a broken view must not take the frame down
                with ui.element("div").classes("gf-ws"):
                    ui.label(f"This view failed: {type(e).__name__}: {e}").classes("st-crit")
                self.ctx.log("error", f"view {view}: {type(e).__name__}: {e}")
        self.refresh_pending()

    def _segment_notice(self) -> None:
        """Results of an active-window run: the running segment writes into activeWindow/w_<t> and its writes reach
        the full case only when the segment completes. A notice with a link between the two."""
        case = self.ctx.case
        if case is None:
            return
        try:
            full = aw.full_case_of(case)
            if full is not None:
                seg = next((s for s in aw.parse(aw.read_log(full)).segments
                            if not s.full and abs(s.t0 - float(case.name[2:])) < 1e-12), None)
                text = (f"Segment results of the active-window run {full.name}. The domain is truncated at the "
                        f"window boundary" + (f" (z = {seg.z_end_mm:.3f} mm)" if seg and seg.z_end_mm else "")
                        + "; the full case receives these results, extended to the whole plate, when the segment "
                        + (f"completes at t = {fnum(seg.t1)} s." if seg else "completes."))
                target, label, icon = full, "Return to the full case", "arrow_back"
            else:
                r = aw.segment_results(case)
                if r is None:
                    return
                seg = r.segment
                n = len(r.times)
                span = r.times[0] if n == 1 else f"{r.times[0]} – {r.times[-1]}"
                text = ("Active-window run: the current segment"
                        + (f" ({seg.label}, t = {fnum(seg.t0)} – {fnum(seg.t1)} s, window to z = {seg.z_end_mm:.3f} mm)"
                           if seg and seg.z_end_mm else "")
                        + f" stores its results in activeWindow/{r.window.name} ({n} written time{'s' if n != 1 else ''}, "
                        f"{span} s). They are transferred to this case, extended to the whole plate, when the "
                        + (f"segment completes at t = {fnum(seg.t1)} s." if seg else "segment completes."))
                target, label, icon = r.window, "Open the current segment", "open_in_new"
        except (OSError, ValueError):
            return
        with ui.element("div").classes("gf-banner").style("margin:6px 10px 0"):
            ui.icon("info").classes("st-run")
            ui.label(text).style("min-width:0;overflow-wrap:anywhere")
            ui.space()
            from .common import button
            button(label, lambda t=target: self.set_case(t), icon=icon,
                   tip=str(target.relative_to(target.parents[1]) if target.name.startswith("w_") else target))

    def tools(self) -> ui.row:
        """The workspace header's tool area (views add buttons here)."""
        return self.ws_tools

    def set_case(self, path: Path | None) -> None:
        self.ctx.case = path
        self.ctx.pending.clear()
        self.console_sig = ()
        self._sync_case_options(force=True)
        self.case_select.value = str(path) if path else None
        self.refresh_header()
        self.refresh_props()
        self.show(self.ctx.view)
        self._status_bar()
        # first console content with the page (a 2 MB tail read at most)
        coro = self._update_console(sync=True)
        try:
            coro.send(None)
        except StopIteration:
            pass
        finally:
            coro.close()

    def _on_case_select(self, e) -> None:
        if e.value and e.value != (str(self.ctx.case) if self.ctx.case else None):
            if self.ctx.pending:
                ui.notify(f"{len(self.ctx.pending)} pending setting change(s) discarded", type="warning")
            self.set_case(Path(e.value))

    def _sync_case_options(self, force: bool = False) -> None:
        opts: dict[str, str] = {}
        for c in self.ctx.state.cases:
            root = c.root.label if c.root else "other"
            opts[str(c.path)] = f"{c.display_name}   ·  {c.status.label}  ·  {root}"
        if self.ctx.case and str(self.ctx.case) not in opts:
            full = aw.full_case_of(self.ctx.case)          # an active-window segment: named after its run
            opts[str(self.ctx.case)] = (f"{full.name} › {self.ctx.case.name} (segment)" if full is not None
                                        else self.ctx.case.name)
        if force or opts != self.case_options:
            self.case_options = opts
            self.case_select.set_options(opts, value=str(self.ctx.case) if self.ctx.case else None)

    # ---------------------------------------------------------------- refreshers
    def refresh_header(self) -> None:
        info = self.ctx.info
        self.title_status.content = f'<span class="gf-title-chip">{status_html(info.status if info else None)}</span>'
        dry = self.ctx.cfg.dry_run
        self.mode_chip.content = (
            '<span class="gf-title-chip gf-dry" title="Actions only print their commands. Click to go live.">'
            'DRY-RUN</span>' if dry else
            '<span class="gf-title-chip gf-live" title="Actions are executed. Click for dry-run.">LIVE</span>')
        running = info is not None and info.status.state == "running"
        writable = self.ctx.case is not None and not self.ctx.readonly_reason()
        has_run_sh = self.ctx.case is not None and (self.ctx.case / str(self.ctx.cfg.get("files.run_script"))).exists()
        gpu_busy = bool(self.ctx.state.procs)
        has_results = info is not None and len(info.times) > 1
        for b, en in ((self.btn_start, writable and has_run_sh and not gpu_busy and not running),
                      (self.btn_resume, writable and has_run_sh and not gpu_busy and not running),
                      (self.btn_stop, running), (self.btn_write, running),
                      (self.btn_queue, has_run_sh and not running),
                      (self.btn_clear, writable and has_results and not running)):
            b.enable() if en else b.disable()

    def refresh_pending(self) -> None:
        n = len(self.ctx.pending)
        self.pending_label.content = (f'<span class="gf-title-chip" style="background:var(--gf-warn-bg);'
                                      f'color:var(--gf-warn);border-color:var(--gf-warn)">{n} pending setting '
                                      f'change{"s" if n != 1 else ""}</span>') if n else ""

    def refresh_props(self) -> None:
        ctx = self.ctx
        self.props_body.clear()
        with self.props_body:
            info = ctx.info
            if info is None:
                ui.label("No case selected").classes("gf-muted q-pa-sm")
                return
            ro = ctx.readonly_reason()
            ui.html('<div class="gf-props-sec">Case</div>', sanitize=False)
            # one line per value (full text in the tooltip); the paths in full are on Case > Overview
            kv([("Name", info.name), ("Folder", str(info.path)),
                ("Root", info.root.label if info.root else DASH),
                ("Access", "read-only: " + ro if ro else "writable")])
            ui.html('<div class="gf-props-sec">Run</div>', sanitize=False)
            proc = ctx.proc
            rows = [("Status", info.status.label + (f": {info.status.detail}" if info.status.detail else ""))]
            if proc:
                rows += [("PID", str(proc.pid)), ("Process age", fdur(proc.elapsed)),
                         ("Started", fclock(proc.started))]
            snap = info.path / str(ctx.cfg.get("gpufv.snapshot_dir")) / "commit.txt"
            try:
                commit = snap.read_text().strip()
                rows.append(("Binaries", f"gpuFV {commit.split()[0]}" if commit else DASH, commit))
            except OSError:
                rows.append(("Binaries", "no snapshot"))
            mon = ctx.monitor()
            if mon and mon.events:
                rows.append(("Session", mon.events.run_id))
            rows.append(("Last activity", fage(info.last_activity)))
            kv(rows)
            ui.html('<div class="gf-props-sec">Time</div>', sanitize=False)
            kv([("End time", f"{fnum(info.end_time)} s"), ("Write interval", f"{fnum(info.write_interval)} s"),
                ("Written times", f"{len(info.times)} (latest {fnum(info.latest_time)} s)" if info.times else "0"),
                ("Start from", info.start_from or DASH)])
            cool = co.load(info.path)
            if cool is not None and (cool.enabled or cool.actions):
                ui.html('<div class="gf-props-sec">Cooling mode</div>', sanitize=False)
                rows = [("State", ("Enabled" if cool.enabled else "Disabled")
                         + ("" if cool.allow_restart or not cool.enabled else " (monitoring only, no restarts)")),
                        ("Phase", co.PHASES.get(cool.phase, cool.phase)),
                        ("Laser switch-off", f"{fnum(cool.t_off)} s" if cool.t_off is not None
                         else cool.t_off_rule or DASH)]
                if cool.solid_since is not None:
                    rows.append(("Time-step switch at", f"{fnum(cool.solid_since)} s"))
                for a in cool.actions[-4:]:
                    rows.append((f"t {fnum(a.sim_time)} s", f"{' + '.join(a.kinds)}: {a.step}"
                                 + (f" ({a.error})" if a.error else "")))
                if cool.note:
                    rows.append(("Last event", cool.note))
                kv(rows)
            g = structured_grid(info.path)
            if g is not None:
                ui.html('<div class="gf-props-sec">Mesh</div>', sanitize=False)
                rows = [("Block", f"{g.nx} x {g.ny} x {g.nz} cells"), ("Cells", f"{g.n_cells:,}")]

                def mm(v: float) -> str:
                    return f"{round(v * 1e3, 6) + 0.0:.3f}"
                if g.source != "indices":
                    sizes = []
                    for a in "xyz":
                        e = g.edges(a)
                        rows.append((f"{a} range", f"{mm(e[0])} .. {mm(e[-1])} mm"))
                        d = np.abs(np.diff(e)) * 1e6
                        sizes.append(f"{d.min():.1f}" if d.max() - d.min() <= 1e-6 * d.max()
                                     else f"{d.min():.1f}..{d.max():.1f}")      # graded axis: smallest..largest
                    rows.append(("Cell size", " x ".join(sizes) + " µm"))
                kv(rows)

    def _status_bar(self) -> None:
        ctx = self.ctx
        info = ctx.info
        cells = [f'<span class="cell">{status_html(info.status if info else None)}</span>']
        mon = ctx.monitor() if info and info.has_log else None
        if mon is not None:
            st = mon.stats()
            cells.append(f'<span class="cell">t <b>{fsim(st.time)}</b>&nbsp;/ {fsim(st.end_time)}'
                         f'&nbsp;({fpct(st.progress)})</span>')
            cells.append(f'<span class="cell">step <b>{st.step if st.step is not None else DASH}</b></span>')
            cells.append(f'<span class="cell">Δt {fsci(st.delta_t)} s</span>')
            cells.append(f'<span class="cell" title="recent window / process average">'
                         f'<b>{fnum(st.recent_s_per_step, 3)}</b>&nbsp;s/step&nbsp;(avg {fnum(st.avg_s_per_step, 3)})'
                         f'</span>')
            if info and info.status.state in ("running", "replay"):
                tip = (f' title="{esc(st.eta_note)}; without it {fdur(st.eta_plain_s)}"' if st.eta_note else "")
                cells.append(f'<span class="cell"{tip}>ETA <b>{fdur(st.eta_s)}</b>&nbsp;→ {fclock(st.finish_at)}'
                             f'{"&nbsp;❄" if st.eta_note else ""}</span>')
            if st.cooling_phase:
                cls = {"failed": "st-crit", "solid": "st-ok", "cooling": "st-ok"}.get(st.cooling_phase, "")
                cells.append(f'<span class="cell {cls}" title="{esc(st.cooling_note or "Cooling mode")}">'
                             f'Cooling mode: {esc(co.PHASES.get(st.cooling_phase, st.cooling_phase))}</span>')
        g = ctx.state.gpu[-1] if ctx.state.gpu else None
        if g is not None and g.ok:
            mem = f"{(g.mem_used or 0) / 1024:.1f}/{(g.mem_total or 0) / 1024:.1f} GiB"
            cells.append(f'<span class="cell"><i class="q-icon material-icons">memory</i>GPU {fnum(g.util, 3)} % · '
                         f'{fnum(g.temp, 3)} °C · {fnum(g.power, 3)} W · {mem}</span>')
        elif g is not None:
            cells.append('<span class="cell st-warn">GPU not available</span>')
        cells.append(f'<span class="cell">{"DRY-RUN" if ctx.cfg.dry_run else "LIVE"}</span>')
        q = len(ctx.state.queue.queued())
        if q:
            cells.append(f'<span class="cell">queue {q}{" (auto)" if ctx.state.queue.auto_start else ""}</span>')
        cells.append(f'<span class="cell">gpuFV {esc(ctx.state.git_commit or DASH)}</span>')
        self.statusbar.content = '<div class="row gf-statusbar">' + "".join(cells) + "</div>"

    # ---------------------------------------------------------------- console
    def _on_console_tab(self) -> None:
        self.console_sig = ()
        self.messages_seq = -1
        ui.timer(0.05, self._update_console, once=True)

    def _on_console_filter(self, e) -> None:
        self.console_filter = (e.value or "").strip()
        self.console_sig = ()
        self.messages_seq = -1

    def _on_errors_only(self, e) -> None:
        self.console_errors_only = bool(e.value)
        self.console_sig = ()
        self.messages_seq = -1

    def _on_follow(self, e) -> None:
        self.console_follow = bool(e.value)

    async def _update_console(self, sync: bool = False) -> None:
        tab = self.console_tabs.value
        ctx = self.ctx
        lines: list[str] = []
        if tab == "messages":
            msgs = list(ctx.state.messages)
            last = msgs[-1].seq if msgs else 0
            if last == self.messages_seq:
                return
            self.messages_seq = last
            out = []
            for m in msgs[-300:]:
                if self.console_errors_only and m.level not in ("error", "warning"):
                    continue
                if self.console_filter and self.console_filter.lower() not in m.text.lower():
                    continue
                ts = time.strftime("%H:%M:%S", time.localtime(m.t))
                cls = {"error": "err", "warning": "warn", "command": "cmd"}.get(m.level, "")
                text = esc(f"{ts}  {m.text}" if m.level != "command" else f"{ts}  $ {m.text}")
                out.append(f'<span class="{cls}">{text}</span>' if cls else text)
            self.console.content = "\n".join(out) or '<span class="gf-muted">No messages yet.</span>'
        else:
            if ctx.case is None:
                self.console.content = '<span class="gf-muted">No case selected.</span>'
                return
            name = ctx.cfg.get("files.log") if tab == "log" else ctx.cfg.get("files.launcher_log")
            path = aw.console_log(ctx.case, str(name), str(ctx.cfg.get("files.log")))
            try:
                st = path.stat()
                sig = (str(path), st.st_size, st.st_mtime, self.console_filter, self.console_errors_only)
            except OSError:
                self.console.content = f'<span class="gf-muted">{esc(str(path))} does not exist (yet).</span>'
                self.console_sig = ()
                return
            if sig == self.console_sig:
                return
            self.console_sig = sig
            n = int(ctx.cfg.get("monitor.console_lines", 400))
            want = n * (8 if (self.console_filter or self.console_errors_only) else 1)
            nbytes = min(4 << 20, want * 160)     # solver log lines are about 100 characters
            if sync:
                lines = read_tail_lines(path, want, nbytes)
            else:
                lines = await run.io_bound(read_tail_lines, path, want, nbytes)
            pats = ctx.state.patterns
            out = []
            flt = self.console_filter.lower()
            for line in lines:
                is_err = pats.m("error", line) is not None
                is_warn = not is_err and pats.m("warning", line) is not None
                if self.console_errors_only and not (is_err or is_warn):
                    continue
                if flt and flt not in line.lower():
                    continue
                t = esc(line)
                if flt:
                    t = re.sub(re.escape(esc(self.console_filter)), lambda m: f'<span class="hit">{m.group(0)}</span>',
                               t, flags=re.I)
                if is_err:
                    t = f'<span class="err">{t}</span>'
                elif is_warn:
                    t = f'<span class="warn">{t}</span>'
                elif line.startswith("Time = "):
                    t = f'<span class="time">{t}</span>'
                out.append(t)
            out = out[-n:]
            self.console.content = "\n".join(out) if out else '<span class="gf-muted">No matching lines.</span>'
        if self.console_follow and not sync:
            ui.run_javascript(f"setTimeout(() => {{ const e=document.getElementById('c{self.console.id}'); "
                              f"if (e) e.scrollTop = e.scrollHeight; }}, 60);")

    # ---------------------------------------------------------------- periodic
    async def tick(self) -> None:
        self.tick_count += 1
        ctx = self.ctx
        if self.tick_count % 5 == 1:
            self._sync_case_options()
        self.refresh_header()
        self._status_bar()
        if self.show_console:
            await self._update_console()
        if self.tick_count % 10 == 0:
            self.refresh_props()
        for fn in list(ctx.tick_hooks):
            try:
                r = fn()
                if hasattr(r, "__await__"):
                    await r
            except Exception as e:
                ctx.log("error", f"refresh {ctx.view}: {type(e).__name__}: {e}")
                ctx.tick_hooks.remove(fn)
        self._notices()

    def _notices(self) -> None:
        for n in list(self.ctx.state.notices):
            if n.seq <= self.ctx.last_notice:
                continue
            self.ctx.last_notice = n.seq
            ui.notify(n.text, type="negative" if n.state == "failed" else "positive", close_button=True, timeout=0)
            body = n.text.replace("'", " ").replace("\\", "/")
            ui.run_javascript(
                "if (window.Notification) { const show = () => new Notification('gpuFV', {body: '" + body + "'});"
                " if (Notification.permission === 'granted') show();"
                " else if (Notification.permission !== 'denied') Notification.requestPermission().then(p => {"
                " if (p === 'granted') show(); }); }")

    # ---------------------------------------------------------------- toggles
    def toggle_theme(self) -> None:
        self.ctx.dark = not self.ctx.dark
        self.dark_mode.value = self.ctx.dark
        try:
            from nicegui import app
            app.storage.user["dark"] = self.ctx.dark
        except Exception:
            pass
        self.show(self.ctx.view)   # charts take the theme's colours

    def toggle_console(self) -> None:
        self.show_console = not self.show_console
        self.split_bottom.value = 200 if self.show_console else 0

    def toggle_props(self) -> None:
        self.show_props = not self.show_props
        self.split_right.value = 270 if self.show_props else 0

    async def refresh_now(self) -> None:
        await run.io_bound(self.ctx.state.refresh_cases)
        self.console_sig = ()
        self._sync_case_options(force=True)
        self.refresh_header()
        self.refresh_props()
        self.show(self.ctx.view)
        ui.notify("Refreshed")

    # ---------------------------------------------------------------- keyboard
    async def on_key(self, e) -> None:
        key = str((e.args or {}).get("key", ""))
        ctx = self.ctx
        if key == "palette":
            self.palette()
        elif key == "save":
            if ctx.pending:
                await actions.review_and_save(ctx)
            else:
                ui.notify("No pending setting changes")
        elif key.isdigit():
            n = (int(key) - 1) % 10
            keys = [k for k in self.tb_view_btns]
            if n < len(keys):
                self.show(keys[n])
        elif key == "r":
            await self.refresh_now()
        elif key == "t":
            self.toggle_theme()
        elif key == "c":
            self.toggle_console()
        elif key == "p":
            self.toggle_props()
        elif key == "q":
            await actions.queue_add(ctx)
        elif key == "?":
            self.shortcuts_help()

    def _commands(self) -> list[tuple[str, str, Callable, str]]:
        """(text, icon, action, hint) of everything the palette offers: the views, then the actions."""
        ctx = self.ctx
        num = {k: str((i + 1) % 10) for i, k in enumerate(list(getattr(self, "tb_view_btns", {}))[:10])}
        out: list[tuple[str, str, Callable, str]] = []
        for group, _, keys in OUTLINE:
            for k in keys:
                v = VIEWS.get(k)
                if v is not None:
                    out.append((f"{v.group} › {v.title}", v.icon, lambda key=k: self.show(key), num.get(k, "")))
        out += [
            ("Start the run", "play_arrow", lambda: actions.start(ctx), ""),
            ("Resume from the latest time", "redo", lambda: actions.start(ctx, resume=True), ""),
            ("Stop the run (write and exit)", "stop", lambda: actions.stop(ctx), ""),
            ("Write fields now", "save", lambda: actions.command(ctx, "write", "Write fields now"), ""),
            ("Add to the run queue", "queue", lambda: actions.queue_add(ctx), "Q"),
            ("Clear time steps...", "delete_sweep", lambda: actions.clear_times(ctx), ""),
            ("New run from this case...", "add_circle_outline", lambda: actions.new_run_dialog(ctx), ""),
            ("Run report...", "summarize", lambda: actions.run_report(ctx), ""),
            ("Save the pending setting changes", "task_alt", lambda: actions.review_and_save(ctx), "Ctrl+S"),
            ("Open in ParaView", "open_in_new", lambda: actions.open_paraview(ctx), ""),
            ("Show the case folder in Explorer", "folder", lambda: actions.open_explorer(ctx), ""),
            ("Copy the Windows path", "content_copy", lambda: actions.copy_path(ctx, True), ""),
            ("Copy the WSL path", "content_copy", lambda: actions.copy_path(ctx, False), ""),
            ("Refresh", "refresh", self.refresh_now, "R"),
            ("Light / dark theme", "contrast", self.toggle_theme, "T"),
            ("Show / hide the console", "terminal", self.toggle_console, "C"),
            ("Show / hide the properties", "view_sidebar", self.toggle_props, "P"),
            ("Keyboard shortcuts", "keyboard", self.shortcuts_help, "?"),
        ]
        return out

    def palette(self) -> None:
        if getattr(self, "_palette_open", False):
            return
        self._palette_open = True
        items = self._commands()
        st = {"shown": [], "sel": 0}
        with ui.dialog().props("position=top") as dlg, ui.card().classes("gf-dialog gf-palette").style("width:600px"):
            inp = ui.input(placeholder="Go to a view or run an action...").props("dense outlined autofocus clearable")\
                .classes("w-full gf-input")
            lst = ui.element("div").classes("gf-palette-list")

        async def run_it(fn: Callable) -> None:
            dlg.close()
            r = fn()
            if hasattr(r, "__await__"):
                await r

        def render() -> None:
            words = (inp.value or "").lower().split()
            st["shown"] = [it for it in items if all(w in it[0].lower() for w in words)][:16]
            st["sel"] = min(st["sel"], max(len(st["shown"]) - 1, 0))
            lst.clear()
            with lst:
                if not st["shown"]:
                    ui.label("Nothing matches.").classes("gf-muted q-pa-sm")
                for k, (text, icon, fn, hint) in enumerate(st["shown"]):
                    with ui.element("div").classes("gf-pal-item" + (" sel" if k == st["sel"] else ""))\
                            .on("click", lambda fn=fn: run_it(fn)):
                        ui.icon(icon)
                        ui.label(text)
                        ui.space()
                        if hint:
                            ui.html(f"<kbd>{esc(hint)}</kbd>", sanitize=False)

        def move(d: int) -> None:
            if st["shown"]:
                st["sel"] = (st["sel"] + d) % len(st["shown"])
                render()

        async def enter() -> None:
            if st["shown"]:
                await run_it(st["shown"][st["sel"]][2])

        inp.on_value_change(lambda _: (st.__setitem__("sel", 0), render()))
        inp.on("keydown.down.prevent", lambda: move(1))
        inp.on("keydown.up.prevent", lambda: move(-1))
        inp.on("keydown.enter", enter)
        dlg.on("hide", lambda: (setattr(self, "_palette_open", False), dlg.clear()))
        render()
        dlg.open()

    def shortcuts_help(self) -> None:
        with ui.dialog() as dlg, ui.card().classes("gf-dialog").style("width:520px"):
            with ui.element("div").classes("gf-dialog-head"):
                ui.icon("keyboard").classes("st-run")
                ui.label("Keyboard shortcuts")
            with ui.element("div").classes("gf-dialog-body"):
                ui.html("<table class='gf-plain'>" + "".join(
                    f"<tr><td style='white-space:nowrap'><kbd>{esc(k)}</kbd></td><td>{esc(t)}</td></tr>"
                    for k, t in SHORTCUTS) + "</table>", sanitize=False)
                ui.label("Single keys work when no text field has the focus and no dialog is open.")\
                    .classes("gf-muted")
            with ui.element("div").classes("gf-dialog-foot"):
                ui.button("Close", on_click=dlg.close).props("flat dense no-caps").classes("gf-btn flat")
        dlg.on("hide", dlg.clear)
        dlg.open()

    def about(self) -> None:
        ctx = self.ctx
        rows = [("gpuFV commit", ctx.state.git_commit or DASH), ("gpuFV root", str(ctx.cfg.gpufv_root)),
                ("gpuFV UI", __version__), ("NiceGUI", nicegui.__version__),
                ("Configuration", str(ctx.cfg.path)), ("Runtime files", str(RUNTIME_DIR)),
                ("Launch mode", ("DRY RUN" if ctx.cfg.dry_run else "live") + f", {ctx.cfg.get('launch.mode')}"),
                ("UI server up", fdur(time.time() - ctx.state.started))]
        with ui.dialog() as dlg, ui.card().classes("gf-dialog").style("width:560px"):
            with ui.element("div").classes("gf-dialog-head"):
                ui.icon("info").classes("st-run")
                ui.label("About gpuFV UI")
            with ui.element("div").classes("gf-dialog-body"):
                ui.label("A local front end for gpuFV, the CUDA port of beamWeldFoam. It drives gpuFV only through "
                         "case files, logs and command lines; gpuFV keeps working from the terminal exactly as "
                         "before.").classes("gf-note")
                kv(rows)
            with ui.element("div").classes("gf-dialog-foot"):
                ui.button("Close", on_click=dlg.close).props("flat dense no-caps").classes("gf-btn flat")
        dlg.open()
