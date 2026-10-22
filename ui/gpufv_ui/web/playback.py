"""Time playback of the Field preview slice, and saved views.

Playback: "Preload" reads the slice at every chosen time (adapter.frames.slice_frames, progress + cancel), the browser
fetches them once as a Float32Array and plays them client-side (static/playback.js swaps the ECharts series data on
a timer: no server round trip per frame). Saved views: named presets in <case>/gpuFV/ui_views.json (or ui/.runtime/
views/ for read-only cases): adapter.views_store. Both are written so a later 3-D view reuses the controller, the
frame cache and the view format (a view has a "kind" and, for 3-D, a camera)."""

from __future__ import annotations

import json
import secrets
import threading
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from fastapi.responses import Response
from nicegui import app, run, ui

from ..adapter import frames as fr
from ..adapter.fields import StructuredGrid
from ..adapter.views_store import ViewError, ViewStore
from .common import banner, button, confirm, fbytes, group, plural, text_input
from .context import Ctx

STATIC = Path(__file__).parent / "static"
app.add_static_files("/gpufv_static", str(STATIC))
_FRAMES: OrderedDict[str, bytes] = OrderedDict()        # download token -> float32 frames (the last few)
KEY = "pv"                                              # controller key of the Field preview
_LOADER = ("if (!window.gpufvPlay) { await new Promise((ok, err) => { const s = document.createElement('script'); "
           "s.src = '/gpufv_static/playback.js?v=%d'; s.onload = ok; s.onerror = err; document.head.append(s); }); } "
           "return true;")


@app.get("/gpufv_frames/{token}")
def frames_download(token: str) -> Response:
    data = _FRAMES.get(token)
    if data is None:
        raise HTTPException(404, "unknown or expired frame set")
    return Response(data, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


def _stash(data: bytes) -> str:
    tok = secrets.token_urlsafe(12)
    _FRAMES[tok] = data
    while len(_FRAMES) > 3:
        _FRAMES.popitem(last=False)
    return tok


def controls_html(key: str = KEY) -> str:
    """Transport buttons, slider and time label: plain DOM driven by the JS controller (no server round trip)."""
    def b(icon: str, js: str, tip: str, bid: str = "") -> str:
        return (f"<button class='gfp-btn' title='{tip}' {('id=' + bid) if bid else ''} onclick=\"{js}\">"
                f"<i class='q-icon notranslate material-icons'>{icon}</i></button>")
    return ("<div class='gfp-bar'>"
            + b("first_page", f"gpufvPlay.first('{key}')", "First frame")
            + b("skip_previous", f"gpufvPlay.step('{key}',-1)", "Step back")
            + f"<button class='gfp-btn' title='Play / pause' onclick=\"gpufvPlay.toggle('{key}')\">"
              f"<i class='q-icon notranslate material-icons' id='gfp-pi-{key}'>play_arrow</i>"
              f"<span id='gfp-p-{key}' style='display:none'></span></button>"
            + b("skip_next", f"gpufvPlay.step('{key}',1)", "Step forward")
            + b("last_page", f"gpufvPlay.last('{key}')", "Last frame")
            + f"<input type='range' id='gfp-s-{key}' min='0' max='1' value='0' step='1' style='flex:1' "
              f"oninput=\"gpufvPlay.seek('{key}', this.value)\"/>"
              f"<span class='tlabel' id='gfp-t-{key}'></span></div>")


class Playback:
    """The playback panel. The preview calls on_chart(...) after each draw."""

    def __init__(self, ctx: Ctx, *, case: Path, grid: StructuredGrid, tnames: list[str], scale: float,
                 get_view: Callable[[], dict[str, Any]], beam_of: Callable[[str], float | None],
                 on_frame: Callable[[str], None], mode_3d: bool = False) -> None:
        self.ctx, self.case, self.grid, self.tnames, self.scale = ctx, case, grid, tnames, scale
        self.get_view, self.beam_of, self.on_frame = get_view, beam_of, on_frame
        self.fs: fr.FrameSet | None = None
        self.key: tuple | None = None            # (field, plane, index, range): what the loaded frames are of
        self.run: dict[str, Any] | None = None
        self.geo: dict[str, Any] = {}
        self.ready = False
        p = ctx.prefs
        with group("Playback", "play_circle", classes="w-full"):
            with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
                ui.label("From").classes("gf-muted")
                self.t0 = ui.select(tnames, value=p.get("pb_from") if p.get("pb_from") in tnames else tnames[0])\
                    .props("dense outlined options-dense").classes("gf-input").style("width:110px")
                ui.label("to").classes("gf-muted")
                self.t1 = ui.select(tnames, value=p.get("pb_to") if p.get("pb_to") in tnames else tnames[-1])\
                    .props("dense outlined options-dense").classes("gf-input").style("width:110px")
                ui.label("every").classes("gf-muted")
                self.every = ui.number(value=int(p.get("pb_every", 1)), min=1, max=1000, step=1, precision=0)\
                    .props("dense outlined").classes("gf-input").style("width:70px")
                ui.label("time(s)").classes("gf-muted")
                self.go = button("Preload frames", icon="download", primary=True,
                                 tip="Reads the current field, plane and slice at every chosen time (cached); then "
                                     "play runs in the browser")
                self.stop = button("Cancel", icon="stop", tip="Stop after the current time")
                self.status = ui.label("").classes("gf-muted")
            self.bar = ui.element("div").classes("gf-progress w-full").style("display:none")
            with self.bar:
                self.fill = ui.element("div")
            self.controls = ui.element("div").classes("gf-play w-full")
            with self.controls:
                ui.html(controls_html(), sanitize=False)
                with ui.row().classes("items-center no-wrap").style("gap:10px;flex-wrap:wrap"):
                    ui.label("Speed [frames/s]").classes("gf-muted")
                    self.fps = ui.slider(min=1, max=30, step=1, value=int(p.get("pb_fps", 10)))\
                        .props("dense label").style("width:160px")
                    self.loop = ui.switch("Loop", value=bool(p.get("pb_loop", True))).props("dense")
                    self.auto = ui.switch("Colour range per frame", value=bool(p.get("pb_auto"))).props("dense")\
                        .tooltip("Off (default): one fixed range over all frames, so frames compare")
                    button("PNG", lambda: self.js(f"gpufvPlay.png('{KEY}', '{case.name}_frame.png')"), icon="image",
                           tip="Picture of the frame on screen")
                    self.webm = button("WebM", self.record, icon="movie",
                                       tip="Records the animation once, first to last frame (the browser's recorder)")
            self.controls.set_visibility(False)
            self.note = ui.label("").classes("gf-note")
        self.go.on_click(self.preload)
        self.stop.on_click(self.cancel)
        self.stop.disable()
        self.fps.on_value_change(lambda e: (p.__setitem__("pb_fps", int(e.value)), self.js(
            f"gpufvPlay.setFps('{KEY}', {int(e.value)})")))
        self.loop.on_value_change(lambda e: (p.__setitem__("pb_loop", bool(e.value)), self.js(
            f"gpufvPlay.setLoop('{KEY}', {str(bool(e.value)).lower()})")))
        self.auto.on_value_change(lambda e: (p.__setitem__("pb_auto", bool(e.value)), self.js(
            f"gpufvPlay.setAuto('{KEY}', {str(bool(e.value)).lower()})")))
        ui.on("gfp_paused", self.paused)
        ui.timer(0.4, self.poll)

    # -- helpers ---------------------------------------------------------------------------
    def js(self, code: str) -> None:
        ui.run_javascript(code)

    def settings(self) -> dict[str, Any]:
        """The playback part of a saved view."""
        return {"from": self.t0.value, "to": self.t1.value, "every": int(self.every.value or 1),
                "fps": int(self.fps.value), "loop": bool(self.loop.value), "auto_range": bool(self.auto.value)}

    def apply(self, d: dict[str, Any] | None) -> None:
        d = d or {}
        if d.get("from") in self.tnames:
            self.t0.value = d["from"]
        if d.get("to") in self.tnames:
            self.t1.value = d["to"]
        self.every.value = int(d.get("every", 1) or 1)
        self.fps.value = int(d.get("fps", 10) or 10)
        self.loop.value = bool(d.get("loop", True))
        self.auto.value = bool(d.get("auto_range", False))

    def chosen(self) -> list[str]:
        return fr.select_times(self.tnames, self.t0.value, self.t1.value, int(self.every.value or 1))

    def poll(self) -> None:
        r = self.run
        if r is not None:
            self.status.text = f"reading {r['progress'][0]} / {r['total']}..."
            self.fill.style(f"width:{100 * r['progress'][0] / max(r['total'], 1):.0f}%")

    def paused(self, e) -> None:
        a = e.args if isinstance(e.args, dict) else {}
        if a.get("key") != KEY or self.fs is None:
            return
        try:
            self.on_frame(self.fs.names[int(a["frame"])])
        except (KeyError, IndexError, TypeError, ValueError):
            pass

    # -- preload ----------------------------------------------------------------------------
    async def preload(self) -> None:
        if self.run is not None:
            return
        v = self.get_view()
        if not v.get("field"):
            ui.notify("No field to play", type="warning")
            return
        names = self.chosen()
        if not names:
            ui.notify("No time in that range", type="warning")
            return
        he, ve = len(v["geo"]["xe"]) - 1, len(v["geo"]["ye"]) - 1
        if fr.frame_bytes(len(names), ve, he) > fr.MAX_BYTES:
            stride = fr.plan_stride(len(names), ve, he)
            self.every.value = max(int(self.every.value or 1), 1) * stride
            names = self.chosen()
            ui.notify(f"{fbytes(fr.frame_bytes(len(names) * stride, ve, he))} of frames is too much for the "
                      f"browser: using every {self.every.value}. time instead (or choose a shorter range).",
                      type="warning")
        p = self.ctx.prefs
        p.update(pb_from=self.t0.value, pb_to=self.t1.value, pb_every=int(self.every.value or 1))
        self.run = {"cancel": threading.Event(), "progress": [0], "total": len(names)}
        self.go.disable()
        self.stop.enable()
        self.bar.style("display:block")
        self.poll()
        try:
            await ui.run_javascript(_LOADER % 1, timeout=15)
            fs = await run.io_bound(fr.slice_frames, self.case, self.grid, v["field"], v["plane"], v["index"],
                                    names, cancel=self.run["cancel"], progress=self.run["progress"],
                                    region=v.get("region"))
            if fs.cancelled or not len(fs.names):
                self.status.text = "cancelled"
                return
            lo, hi = fs.vmin, fs.vmax
            rng = v.get("range")
            vmin, vmax = (float(rng[0]), float(rng[1])) if rng else (lo if lo is not None else 0.0,
                                                                     hi if hi is not None else 1.0)
            if not vmax > vmin:
                vmax = vmin + (abs(vmin) * 1e-6 or 1e-12)
            g = v["geo"]
            beam = None
            if v["plane"] != "xy":
                bs = [self.beam_of(n) for n in fs.names]
                beam = [None if b is None else b * self.scale for b in bs] if any(b is not None for b in bs) else None
            cfg = {"url": f"/gpufv_frames/{_stash(fs.to_bytes())}", "n": len(fs.names), "rows": ve, "cols": he,
                   "times": [t * 1e3 for t in fs.times], "xs": g["xs"], "ys": g["ys"], "xe": g["xe"], "ye": g["ye"],
                   "vmin": vmin, "vmax": vmax, "auto": bool(self.auto.value), "fps": int(self.fps.value),
                   "loop": bool(self.loop.value), "beam": beam, "vlim": [g["ye"][0], g["ye"][-1]]}
            await ui.run_javascript(f"return await gpufvPlay.load({json.dumps(KEY)}, {json.dumps(cfg)});",
                                    timeout=60)
            self.fs, self.key, self.ready = fs, self.view_key(v), True
            self.controls.set_visibility(True)
            bad = len(fs.errors)
            self.status.text = (f"{plural(len(fs.names), 'frame')} ({fbytes(fs.nbytes)}) · colours "
                                f"{'per frame' if self.auto.value else f'{vmin:.5g} … {vmax:.5g}'}"
                                + (f" · region {v['region']} (each frame's own cells)" if v.get("region") else "")
                                + (f" · {bad} unreadable time(s) shown empty" if bad else ""))
            self.note.text = ""
            self.js(f"gpufvPlay.bind({json.dumps(KEY)}, {v['el_id']}, 0)")
        except Exception as e:      # reading / transfer problems must not break the preview
            self.status.text = f"failed: {type(e).__name__}: {e}"
        finally:
            self.run = None
            self.bar.style("display:none")
            self.go.enable()
            self.stop.disable()

    def cancel(self) -> None:
        if self.run is not None:
            self.run["cancel"].set()

    @staticmethod
    def view_key(v: dict[str, Any]) -> tuple:
        rng = v.get("range")
        return (v["field"], v["plane"], int(v["index"]), tuple(rng) if rng else None, v.get("region"))

    async def record(self) -> None:
        self.status.text = "recording..."
        r = await ui.run_javascript(f"return await gpufvPlay.record('{KEY}', '{self.case.name}_animation.webm');",
                                    timeout=600)
        self.status.text = "WebM saved" if r == "ok" else f"WebM: {r}"

    # -- called by the preview after each draw ------------------------------------------------
    def on_chart(self, v: dict[str, Any]) -> None:
        """v = get_view() of the chart that was just drawn (with its element id): keep the frames in sync."""
        if not self.ready or self.fs is None:
            return
        if self.view_key(v) != self.key:
            self.js(f"gpufvPlay.unload('{KEY}')")
            self.ready, self.fs = False, None
            self.controls.set_visibility(False)
            self.status.text = ""
            self.note.text = "The field, plane, slice, colour range or region changed: preload the frames again."
            return
        t = v.get("time")
        frame = self.fs.names.index(t) if t in self.fs.names else None
        self.js(f"gpufvPlay.bind('{KEY}', {v['el_id']}, {json.dumps(frame)})")


# -- saved views ----------------------------------------------------------------------------

def views_bar(ctx: Ctx, store: ViewStore, *, capture: Callable[[], dict[str, Any]],
              restore: Callable[[dict[str, Any]], None], initial: str | None = None) -> None:
    """Dropdown of the case's views with Save / Rename / Delete; choosing one restores it."""
    sel_name: list[str | None] = [initial]
    with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
        ui.icon("bookmarks").style("font-size:16px")
        ui.label("Views").classes("gf-muted")
        sel = ui.select(store.names(), value=None, with_input=False, clearable=True)\
            .props("dense outlined options-dense").classes("gf-input").style("width:210px")
        save = button("Save view", icon="bookmark_add", tip="Saves the field, plane, slice, colours, zoom, selection "
                      "and playback settings under a name")
        ren = button("Rename", icon="edit", tip="Rename the chosen view")
        dele = button("Delete", icon="delete", tip="Delete the chosen view")
        link = button("Link", icon="link", tip="Copy the deep link of the chosen view (&v=<name>)")
        where = ui.label("").classes("gf-muted").style("font-size:10.5px")

    def refresh(value: str | None = None) -> None:
        names = store.names()
        sel.set_options(names, value=value if value in names else None)
        ok = sel.value is not None
        for b in (ren, dele, link):
            b.set_enabled(ok)
        where.text = f"stored in {store.path}"

    async def ask(title: str, default: str = "") -> str | None:
        with ui.dialog() as dlg, ui.card().classes("gf-dialog"):
            with ui.element("div").classes("gf-dialog-head"):
                ui.icon("bookmark").classes("st-run")
                ui.label(title)
            with ui.element("div").classes("gf-dialog-body"):
                inp = text_input(default, placeholder="name")
            with ui.element("div").classes("gf-dialog-foot"):
                button("Cancel", lambda: dlg.submit(None))
                button("OK", lambda: dlg.submit(inp.value), primary=True)
        inp.on("keydown.enter", lambda: dlg.submit(inp.value))
        r = await dlg
        dlg.clear()
        return r

    async def do_save() -> None:
        name = await ask("Save view as", sel.value or "")
        if name is None:
            return
        try:
            n = store.save(name, capture())
        except (ViewError, OSError) as e:
            ui.notify(str(e), type="warning")
            return
        ui.notify(f"View '{n}' saved", type="positive")
        refresh(n)

    async def do_rename() -> None:
        old = sel.value
        new = await ask("Rename view", old or "")
        if new is None or old is None:
            return
        try:
            n = store.rename(old, new)
        except (ViewError, OSError) as e:
            ui.notify(str(e), type="warning")
            return
        refresh(n)

    async def do_delete() -> None:
        old = sel.value
        if old is None or not await confirm("Delete view", f"Delete the view '{old}'?", ok_label="Delete", danger=True):
            return
        try:
            store.delete(old)
        except (ViewError, OSError) as e:
            ui.notify(str(e), type="warning")
            return
        refresh(None)

    def on_pick(e) -> None:
        for b in (ren, dele, link):
            b.set_enabled(e.value is not None)
        if e.value is None:
            return
        v = store.get(e.value)
        if v is None:
            ui.notify("That view is gone", type="warning")
            refresh(None)
            return
        restore(v)

    def copy_link() -> None:
        from urllib.parse import quote
        ui.run_javascript(f"navigator.clipboard.writeText(location.origin + '/?view=preview&case=' + "
                          f"encodeURIComponent({json.dumps(str(store.case))}) + '&v=' + "
                          f"encodeURIComponent({json.dumps(sel.value or '')}))")
        ui.notify("Link copied")

    save.on_click(do_save)
    ren.on_click(do_rename)
    dele.on_click(do_delete)
    link.on_click(copy_link)
    sel.on_value_change(on_pick)
    refresh(initial)
