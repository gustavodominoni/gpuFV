"""Results > 3-D view: volume rendering of one scalar field ("X-ray" style), plain WebGL2 (static/gf_volume.js).

The server builds the RG8 volume (adapter/volume.py) and serves the bytes on a GET route (not the websocket); the
browser ray-marches it. Opacity, mode, colours and the camera change in the browser only; field, time, colour range
and "hide gas" rebuild the volume. Outlines (domain, plate regions A/B, the Field preview's selection and slice, the
beam) are drawn as lines, so they show even at opacity 0."""

from __future__ import annotations

import json
import secrets
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import HTTPException
from fastapi.responses import Response
from nicegui import app, run, ui

from ..adapter import derived
from ..adapter import streamlines as stl
from ..adapter import vectors
from ..adapter import volume as vo
from ..adapter.fields import FieldFormatError, read_field, scalar_fields_in, structured_grid, time_dirs
from . import charts
from .common import banner, button, fbytes, group, text_input
from .context import Ctx
from .shell import register
from .theme import COLORMAPS, colormap_name
from .views_results import UNITS

STATIC = Path(__file__).parent / "static"
app.add_static_files("/gpufv_vol", str(STATIC))
_VOL: OrderedDict[str, bytes] = OrderedDict()           # download token -> RG8 volume (the last few)
_LOADER = ("if (!window.gfVolume) { await new Promise((ok, err) => { const s = document.createElement('script'); "
           "s.src = '/gpufv_vol/gf_volume.js?v=%d'; s.onload = ok; s.onerror = err; document.head.append(s); }); } "
           "return window.gfVolume.ok();")
MODES = {0: "Blend", 1: "Maximum (X-ray)", 2: "Average (weighted)"}
TEMP_FIELDS = {"T", "Temperature", "Tmax", "TSolidus", "TLiquidus"}      # Ts / Tl iso buttons
GAS_3D = 0.5                                            # alpha.phase1 below this: gas, transparent with "Hide gas"
SEEDS = {"beam": "Near the beam (± 0.5 mm)", "fast": "Fastest cells (whole phase)",
         "selection": "Selection box (Field preview)", "uniform": "Uniform random"}


LINE_KEYS = {"domain": "Domain", "plates": "Plates", "selection": "Selection", "slice": "Slice", "beam": "Beam"}


@app.get("/gpufv_volume/{token}")
def volume_download(token: str) -> Response:
    data = _VOL.get(token)
    if data is None:
        raise HTTPException(404, "unknown or expired volume")
    return Response(data, media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


def _stash(data: bytes) -> str:
    tok = secrets.token_urlsafe(12)
    _VOL[tok] = data
    while len(_VOL) > 3:
        _VOL.popitem(last=False)
    return tok


def transport_html(cid: str) -> str:
    """Play/step buttons, slider and time label of the 3-D playback (plain DOM, driven by gf_volume.js)."""
    def b(icon: str, js: str, tip: str, inner: str = "") -> str:
        return (f"<button class='gfp-btn' title='{tip}' onclick=\"{js}\">"
                f"<i class='q-icon notranslate material-icons' {inner}>{icon}</i></button>")
    return ("<div class='gfp-bar'>"
            + b("first_page", f"gfVolume.seek('{cid}', 0)", "First frame")
            + b("skip_previous", f"gfVolume.step('{cid}', -1)", "Step back")
            + b("play_arrow", f"gfVolume.toggle('{cid}')", "Play / pause", f"id='gfv-p-{cid}'")
            + b("skip_next", f"gfVolume.step('{cid}', 1)", "Step forward")
            + b("last_page", f"gfVolume.seek('{cid}', 1e9)", "Last frame")
            + f"<input type='range' id='gfv-s-{cid}' min='0' max='1' value='0' step='1' style='flex:1' "
              f"oninput=\"gfVolume.seek('{cid}', this.value)\"/>"
              f"<span class='tlabel' id='gfv-t-{cid}'></span></div>")


def _tok_value(t: Any) -> float:
    v = t.value
    return float(v() if callable(v) else v)


def plate_lines(case: Path, lo: tuple, hi: tuple, scale: float) -> list[dict[str, Any]]:
    """setFieldsDict box regions (metal A / B) clipped to the domain, as line boxes in mm."""
    from ..adapter.geometry import read_setfields
    try:
        sf = read_setfields(case)
    except Exception:            # an unreadable dict only loses the outline
        return []
    out = []
    for b in sf.boxes if sf else []:
        kind = getattr(b, "metal", "other")
        if kind not in ("A", "B"):
            continue
        try:
            c = vo.clip_box([_tok_value(t) * scale for t in b.lo], [_tok_value(t) * scale for t in b.hi], lo, hi)
        except (TypeError, ValueError, AttributeError):
            continue
        if c:
            out.append({"lo": c[0], "hi": c[1], "key": "plates", "alpha": 0.95,
                        "colour": "#5b7aa3" if kind == "A" else "#b8893a"})
    return out


@register("view3d", "Results", "3-D view", "3d_rotation")
def view3d(ctx: Ctx) -> None:
    if ctx.case is None:
        with ui.element("div").classes("gf-ws"):
            banner("No case selected.")
        return
    case = ctx.case
    g = structured_grid(case)
    times = time_dirs(case)
    p = ctx.prefs
    with ui.element("div").classes("gf-ws-fill").style("height:100%;min-height:560px;overflow:hidden"):
        if g is None:
            banner("The 3-D view needs a single-block structured mesh: not available for this case.", "info")
            return
        if not times:
            banner("No written time directory.", "info")
            return
        tnames = [n for _, n in times]
        if p.get("v3_case") != str(case):
            p.update(v3_case=str(case), v3_time=tnames[-1], v3_field=None, v3_range=None)
        scale = 1e3 if g.source != "indices" else 1.0
        flip = ctx.cfg.get("preview.depth_axis", "y")
        with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
            ui.label("Time [s]")
            t_sel = ui.select(tnames, value=p.get("v3_time") if p.get("v3_time") in tnames else tnames[-1])\
                .props("dense outlined options-dense").classes("gf-input").style("width:120px")
            ui.label("Field")
            f_sel = ui.select([], value=None).props("dense outlined options-dense").classes("gf-input")\
                .style("width:150px")
            ui.label("Colours")
            cm_sel = ui.select(list(COLORMAPS), value=colormap_name(p.get("v3_cmap") or "Inferno"))\
                .props("dense outlined options-dense").classes("gf-input").style("width:120px")
            mode_tg = ui.toggle(MODES, value=int(p.get("v3_mode", 0)) if p.get("v3_mode") in MODES else 0)\
                .props("dense no-caps unelevated size=sm toggle-color=primary").style("font-size:11px")\
                .tooltip("Blend: opacity follows the value (low faint, high opaque). Maximum: the highest value "
                         "along each ray, like an X-ray image (the lowest with Invert). Average: the mean along the "
                         "ray of what the opacity curve shows (window, contrast and Invert apply), so the region you "
                         "highlight sets the colour. Slices and surfaces sit at their depth in every mode: in "
                         "Maximum one shows where nothing hotter lies in front of it (with Invert: nothing colder), "
                         "in Average the mean of the stretch in front covers it.")
            gas_sw = ui.switch("Hide gas", value=bool(p.get("v3_gas", True))).props("dense")\
                .tooltip("Cells with alpha.phase1 < 0.5 are transparent")
        # the canvas fills the page height; every control is in the right column, which scrolls on its own
        with ui.row().classes("w-full no-wrap items-stretch").style("gap:6px;flex:1;min-height:0"):
            with ui.element("div").style("flex:1;min-width:0;min-height:0;display:flex;flex-direction:column;gap:4px"):
                with ui.element("div").classes("gf-chart-box").style("flex:1;min-height:380px;position:relative"):
                    canvas = ui.element("canvas").style("position:absolute;inset:0;width:100%;height:100%;"
                                                        "display:block;cursor:grab;touch-action:none")
                    msg = ui.label("").classes("gf-muted").style("position:absolute;left:10px;top:8px;"
                                                                 "font-size:11px;pointer-events:none")
                left_slot = ui.element("div").classes("w-full")          # the playback bar goes here
                info = ui.label("").classes("gf-muted").style("font-size:11px")
            cid = f"c{canvas.id}"
            with ui.element("div").style("width:320px;flex-shrink:0;display:flex;flex-direction:column;gap:6px;"
                                         "overflow-y:auto;min-height:0;padding-right:2px"):
                with ui.element("div").classes("gf-group"):
                    with ui.element("div").classes("gf-group-title"):
                        ui.icon("opacity").style("font-size:14px")
                        ui.label("Opacity")
                    with ui.element("div").classes("gf-group-body").style("display:flex;flex-direction:column;gap:3px"):
                        def sl(label: str, key: str, lo: float, hi: float, step: float, val: float, tip: str):
                            ui.label(label).classes("gf-muted").style("font-size:11px")
                            s = ui.slider(min=lo, max=hi, step=step, value=float(p.get(key, val)))\
                                .props("dense label").tooltip(tip)
                            return s
                        # the opacities hold for a layer 2 cells thick: a 0.1 floor already fogs a pool 20 cells
                        # across, so the range is small (a value saved with the old 0..0.3 range is capped)
                        p.update(v3_min=min(float(p.get("v3_min", 0.01)), 0.1))
                        min_op = sl("Min opacity (low values)", "v3_min", 0.0, 0.1, 0.002, 0.01,
                                    "Opacity of the lowest value: small but not 0, so the outline of the data shows")
                        zero_sw = ui.switch("Min opacity 0", value=bool(p.get("v3_zero"))).props("dense")\
                            .tooltip("Low values fully transparent")
                        inv_sw = ui.switch("Invert (low values opaque)", value=bool(p.get("v3_inv"))).props("dense")\
                            .tooltip("Swaps the opacity ramp, to find the low values (e.g. a cold spot). In Maximum "
                                     "mode it shows the minimum along each ray instead.")
                        max_op = sl("Max opacity (high values)", "v3_max", 0.05, 1.0, 0.01, 0.9,
                                    "Opacity of the highest value")
                        gamma = sl("Contrast", "v3_gamma", 0.2, 6.0, 0.1, 1.0,
                                   "Ramp exponent: higher = only the top of the range stands out")
                        p.update(v3_dens=min(float(p.get("v3_dens", 0.0)), 1.0))
                        dens = sl("Density (log)", "v3_dens", -2.0, 1.0, 0.05, 0.0,
                                  "Scales the opacity per unit length (10^x). At 0 an opacity holds for a layer 2 "
                                  "cells thick, so a melt pool a few dozen cells across shows solid colour; lower "
                                  "it to see deeper inside")
                        ui.label("Window (values outside: transparent)").classes("gf-muted").style("font-size:11px")
                        with ui.row().classes("no-wrap").style("gap:4px"):
                            wlo_in = text_input(str(p.get("v3_wlo") or ""), placeholder="low")
                            whi_in = text_input(str(p.get("v3_whi") or ""), placeholder="high")
                with ui.element("div").classes("gf-group"):
                    with ui.element("div").classes("gf-group-title"):
                        ui.icon("layers").style("font-size:14px")
                        ui.label("Surfaces")
                    with ui.element("div").classes("gf-group-body").style("display:flex;flex-direction:column;gap:3px"):
                        iso_sw = ui.switch("Iso-surface of the field", value=bool(p.get("v3_iso_on"))).props("dense")\
                            .tooltip("A shaded surface where the field equals the value (e.g. T = Tsolidus: the "
                                     "melt-pool shell). Changes stay in the browser.")
                        with ui.row().classes("no-wrap items-center").style("gap:4px"):
                            iso_in = text_input(str(p.get("v3_iso") or ""), placeholder="value")
                            ts_btn = button("Ts", tip="Solidus temperature of metal A (physicalProperties.phase1)")
                            tl_btn = button("Tl", tip="Liquidus temperature of metal A")
                        iso_a = ui.slider(min=0.05, max=1.0, step=0.05, value=float(p.get("v3_iso_a", 0.85)))\
                            .props("dense label").tooltip("Opacity of the iso-surface")
                        if_sw = ui.switch("Metal surface (interface)", value=bool(p.get("v3_if_on"))).props("dense")\
                            .tooltip("The metal/gas interface (alpha.phase1 = 0.5), needs Hide gas")
                        if_a = ui.slider(min=0.05, max=1.0, step=0.05, value=float(p.get("v3_if_a", 0.3)))\
                            .props("dense label").tooltip("Opacity of the interface")
                with ui.element("div").classes("gf-group"):
                    with ui.element("div").classes("gf-group-title"):
                        ui.icon("content_cut").style("font-size:14px")
                        ui.label("Clip")
                    with ui.element("div").classes("gf-group-body").style("display:flex;flex-direction:column;gap:3px"):
                        # one cutting plane per axis, any of them on at once (a box cut-out with two or three)
                        saved = p.get("v3_clips") if isinstance(p.get("v3_clips"), dict) else {}
                        clips: dict[str, tuple[Any, Any, Any, Any]] = {}
                        for a in "xyz":
                            c = saved.get(a) or ({"on": True, "keep": p.get("v3_clip_keep", "above"),
                                                  "pos": p.get("v3_clip_pos", 0.5)} if p.get("v3_clip_ax") == a else {})
                            with ui.row().classes("no-wrap items-center").style("gap:6px"):
                                c_on = ui.switch(a, value=bool(c.get("on"))).props("dense")\
                                    .tooltip(f"Cut the block with a plane normal to {a}")
                                c_keep = ui.toggle({"above": "keep ≥", "below": "keep ≤"},
                                                   value=c.get("keep") if c.get("keep") in ("above", "below") else "above")\
                                    .props("dense no-caps unelevated size=sm toggle-color=primary").style("font-size:11px")
                                c_lbl = ui.label("").classes("gf-mono").style("font-size:11px")
                            c_pos = ui.slider(min=0.0, max=1.0, step=0.005, value=float(c.get("pos", 0.5)))\
                                .props("dense").tooltip(f"Position of the {a} cut")
                            clips[a] = (c_on, c_keep, c_pos, c_lbl)
                with ui.element("div").classes("gf-group"):
                    with ui.element("div").classes("gf-group-title"):
                        ui.icon("view_agenda").style("font-size:14px")
                        ui.label("Slices")
                    with ui.element("div").classes("gf-group-body").style("display:flex;flex-direction:column;gap:3px"):
                        saved = p.get("v3_slices") if isinstance(p.get("v3_slices"), dict) else {}
                        slices: dict[str, tuple[Any, Any, Any]] = {}
                        for a in "xyz":
                            c = saved.get(a) or {}
                            with ui.row().classes("no-wrap items-center").style("gap:6px"):
                                s_on = ui.switch(a, value=bool(c.get("on"))).props("dense")\
                                    .tooltip(f"A plane normal to {a} coloured by the field (like ParaView's Slice); "
                                             "the clips do not cut it, gas stays transparent with Hide gas")
                                s_lbl = ui.label("").classes("gf-mono").style("font-size:11px")
                            s_pos = ui.slider(min=0.0, max=1.0, step=0.005, value=float(c.get("pos", 0.5)))\
                                .props("dense").tooltip(f"Position of the {a} slice")
                            slices[a] = (s_on, s_pos, s_lbl)
                        ui.label("Slice opacity").classes("gf-muted").style("font-size:11px")
                        sl_a = ui.slider(min=0.1, max=1.0, step=0.05, value=float(p.get("v3_sl_a", 1.0)))\
                            .props("dense label")
                        ui.label("Show volume off (View): only the slices.").classes("gf-muted")\
                            .style("font-size:10.5px")
                with ui.element("div").classes("gf-group"):
                    with ui.element("div").classes("gf-group-title"):
                        ui.icon("palette").style("font-size:14px")
                        ui.label("Colour range")
                    with ui.element("div").classes("gf-group-body").style("display:flex;flex-direction:column;gap:4px"):
                        with ui.row().classes("no-wrap").style("gap:4px"):
                            vmin_in = text_input("", placeholder="data min")
                            vmax_in = text_input("", placeholder="data max")
                        with ui.row().classes("no-wrap").style("gap:4px"):
                            apply_btn = button("Apply", icon="check", tip="Rebuild with this range (Enter too)")
                            reset_btn = button("Data range", icon="restart_alt", tip="Min/max of the visible cells")
                        log_sw = ui.switch("Log scale", value=bool(p.get("v3_log"))).props("dense")\
                            .tooltip("Colours (and the opacity curve) spread over log10 of the value: for fields "
                                     "spanning decades (velocity, pressure, a ratio). A low end <= 0 is raised to the "
                                     f"smallest positive value, at most {vo.LOG_DECADES} decades below the top.")
                        cbar = ui.html("", sanitize=False)
                with ui.element("div").classes("gf-group"):
                    with ui.element("div").classes("gf-group-title"):
                        ui.icon("videocam").style("font-size:14px")
                        ui.label("View")
                    with ui.element("div").classes("gf-group-body").style("display:flex;flex-direction:column;gap:4px"):
                        with ui.row().classes("no-wrap").style("gap:3px;flex-wrap:wrap"):
                            for name, lbl in (("iso", "Iso"), ("front", "x-y"), ("side", "z-y"), ("top", "Top")):
                                button(lbl, (lambda n=name: js(f"gfVolume.preset('{cid}', '{n}')")),
                                       tip={"iso": "Reset to the iso view", "front": "Look along z (cross-section)",
                                            "side": "Look along x (side)", "top": "Look down onto the surface"}[name])
                        shows = {}
                        s_vol = ui.switch("Show volume", value=bool(p.get("v3_s_vol", True))).props("dense")\
                            .tooltip("Off: only the slices, streamlines and outlines")
                        for k, lbl in LINE_KEYS.items():
                            shows[k] = ui.switch(lbl, value=bool(p.get(f"v3_show_{k}", True))).props("dense")
                        button("PNG", lambda: js(f"gfVolume.png('{cid}', '{case.name}_3d.png')"), icon="image",
                               tip="Picture of the view")
                        ui.label("Drag: rotate · right-drag or Shift-drag: pan · wheel: zoom. "
                                 "The depth axis (y) points down, like Field preview.")\
                            .classes("gf-muted").style("font-size:10.5px")
                with group("Streamlines (Stream Tracer)", "air", classes="w-full"):
                    with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
                        ui.label("Vector").classes("gf-muted")
                        s_vec = ui.select([], value=None).props("dense outlined options-dense").classes("gf-input")\
                            .style("width:110px")
                        ui.label("Seeds").classes("gf-muted")
                        s_seed = ui.select(SEEDS, value=p.get("v3_s_seed", "beam") if p.get("v3_s_seed") in SEEDS else "beam")\
                            .props("dense outlined options-dense").classes("gf-input").style("width:230px")\
                            .tooltip("Where the lines start: random cells of the phase, more where the flow is fast, near "
                                     "the beam (the vapour plume out of the keyhole), anywhere in the phase, in the Field "
                                     "preview's selection box, or uniformly")
                        s_n = ui.number(value=int(p.get("v3_s_n", 400)), min=10, max=5000, step=50, precision=0)\
                            .props("dense outlined").classes("gf-input").style("width:80px").tooltip("Number of seeds")
                        s_phase = ui.toggle({"gas": "Gas", "metal": "Metal", "all": "Both"},
                                            value=p.get("v3_s_phase", "gas") if p.get("v3_s_phase") in ("gas", "metal", "all")
                                            else "gas").props("dense no-caps unelevated size=sm toggle-color=primary")\
                            .style("font-size:11px").tooltip("Lines stay in this phase (they stop at alpha.phase1 = 0.5)")
                        ui.label("Colour by").classes("gf-muted")
                        s_col = ui.toggle({"speed": "Speed", "field": "Volume field"}, value=p.get("v3_s_col", "speed"))\
                            .props("dense no-caps unelevated size=sm toggle-color=primary").style("font-size:11px")
                        s_cm = ui.select(list(COLORMAPS), value=colormap_name(p.get("v3_s_cm") or "Viridis"))\
                            .props("dense outlined options-dense").classes("gf-input").style("width:110px")
                        s_go = button("Trace", icon="timeline", primary=True,
                                      tip="Integrates the streamlines at this time (both directions from each seed)")
                        s_clear = button("Clear", icon="clear", tip="Remove the streamlines")
                    with ui.row().classes("items-center no-wrap").style("gap:10px;flex-wrap:wrap"):
                        s_anim = ui.switch("Animate", value=bool(p.get("v3_s_anim", True))).props("dense")\
                            .tooltip("Dashes move along the lines at the flow's relative speed")
                        ui.label("Speed").classes("gf-muted")
                        s_aspeed = ui.slider(min=0.1, max=4.0, step=0.1, value=float(p.get("v3_s_aspeed", 1.0)))\
                            .props("dense label").style("width:120px")
                        ui.label("Opacity").classes("gf-muted")
                        s_alpha = ui.slider(min=0.1, max=1.0, step=0.05, value=float(p.get("v3_s_alpha", 0.85)))\
                            .props("dense label").style("width:120px")
                        s_cbar = ui.html("", sanitize=False).style("width:260px")
                    s_status = ui.label("").classes("gf-muted").style("overflow-wrap:anywhere")
                with group("Play over time", "play_circle", classes="w-full"):
                    with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
                        ui.label("From").classes("gf-muted")
                        pt0 = ui.select(tnames, value=p.get("v3_from") if p.get("v3_from") in tnames else tnames[0])\
                            .props("dense outlined options-dense").classes("gf-input").style("width:110px")
                        ui.label("to").classes("gf-muted")
                        pt1 = ui.select(tnames, value=p.get("v3_to") if p.get("v3_to") in tnames else tnames[-1])\
                            .props("dense outlined options-dense").classes("gf-input").style("width:110px")
                        ui.label("every").classes("gf-muted")
                        pevery = ui.number(value=int(p.get("v3_every", 1)), min=1, max=1000, step=1, precision=0)\
                            .props("dense outlined").classes("gf-input").style("width:70px")
                        ui.label("time(s)").classes("gf-muted")
                        pgo = button("Preload frames", icon="download", primary=True,
                                     tip="Builds the volume at every chosen time with one colour range, downloads them once; "
                                         "then playback runs in the browser")
                        pstop = button("Cancel", icon="stop", tip="Stop after the current time")
                        pstatus = ui.label("").classes("gf-muted").style("overflow-wrap:anywhere")
                    pbar = ui.element("div").classes("gf-progress w-full").style("display:none")
                    with pbar:
                        pfill = ui.element("div")
                    pctl = ui.element("div").classes("gf-play w-full")
                    with pctl:
                        ui.html(transport_html(cid), sanitize=False)
                        with ui.row().classes("items-center no-wrap").style("gap:10px;flex-wrap:wrap"):
                            ui.label("Speed [frames/s]").classes("gf-muted")
                            pfps = ui.slider(min=1, max=30, step=1, value=int(p.get("v3_fps", 5))).props("dense label")\
                                .style("width:160px")
                            ploop = ui.switch("Loop", value=bool(p.get("v3_loop", True))).props("dense")
                    pctl.set_visibility(False)
        pctl.move(left_slot)

    state: dict[str, Any] = {"loaded": False, "vrange": None, "log": False, "gen": 0, "player": False}
    prog = {"done": 0, "total": 0, "busy": False, "cancel": threading.Event()}

    def js(code: str) -> None:
        ui.run_javascript(code)

    def fields_for(tname: str) -> list[str]:
        fl = scalar_fields_in(case / tname)
        pref = [f for f in ctx.cfg.get("preview.fields", []) if f in fl]
        # plus the derived fields of the case's pipeline (Results > Filters & pipeline) available at this time
        return derived.field_names(case, tname, pref + [f for f in fl if f not in pref])

    def num(s: Any) -> float | None:
        try:
            v = float(str(s).strip())
            return v if np.isfinite(v) else None
        except ValueError:
            return None

    def opts() -> dict[str, Any]:
        vr = state["vrange"] or (0.0, 1.0)

        def unit(v: float) -> float:             # a value -> its place in the colour range (log or linear)
            return float(vo.to_unit(v, vr[0], vr[1], state["log"]))
        wlo, whi = num(wlo_in.value), num(whi_in.value)
        p["v3_inv"] = bool(inv_sw.value)
        o = {"mode": int(mode_tg.value or 0), "invert": bool(inv_sw.value),
             "minOp": 0.0 if zero_sw.value else float(min_op.value),
             "maxOp": float(max_op.value), "gamma": float(gamma.value), "density": float(10 ** float(dens.value)),
             "wlo": 0.0 if wlo is None else min(max(unit(wlo), 0.0), 1.0),
             "whi": 1.0 if whi is None else min(max(unit(whi), 0.0), 1.0),
             "stops": COLORMAPS[cm_sel.value], "show": {k: bool(s.value) for k, s in shows.items()}}
        iso = num(iso_in.value)
        o.update(isoOn=bool(iso_sw.value) and iso is not None, isoU=-1.0 if iso is None else unit(iso),
                 isoA=float(iso_a.value), ifaceOn=bool(if_sw.value), ifaceA=float(if_a.value))
        def along(a: str, f: float) -> float:      # slider fraction -> position along the axis (display units)
            e = g.edges(a) * scale
            return float(e[0] + f * (e[-1] - e[0]))
        o["clips"], o["slices"] = [], []
        for a, (c_on, c_keep, c_pos, c_lbl) in clips.items():
            cv = along(a, float(c_pos.value))
            c_lbl.text = f"{a} = {cv:.4g} mm" if c_on.value else ""
            if c_on.value:
                o["clips"].append({"axis": a, "value": cv, "keep": c_keep.value})
        for a, (s_on, s_pos, s_lbl) in slices.items():
            sv = along(a, float(s_pos.value))
            s_lbl.text = f"{a} = {sv:.4g} mm" if s_on.value else ""
            if s_on.value:
                o["slices"].append({"axis": a, "value": sv})
        o["sliceA"] = float(sl_a.value)
        p.update(v3_clips={a: {"on": bool(c[0].value), "keep": c[1].value, "pos": float(c[2].value)}
                           for a, c in clips.items()},
                 v3_slices={a: {"on": bool(s[0].value), "pos": float(s[1].value)} for a, s in slices.items()},
                 v3_sl_a=float(sl_a.value), v3_clip_ax="")
        o.update(volume=bool(s_vol.value), salpha=float(s_alpha.value), animate=bool(s_anim.value),
                 aspeed=float(s_aspeed.value), sstops=COLORMAPS[s_cm.value])
        p.update(v3_s_vol=bool(s_vol.value), v3_s_alpha=float(s_alpha.value), v3_s_anim=bool(s_anim.value),
                 v3_s_aspeed=float(s_aspeed.value), v3_s_cm=s_cm.value)
        p.update(v3_iso_on=bool(iso_sw.value), v3_iso=iso_in.value, v3_iso_a=float(iso_a.value),
                 v3_if_on=bool(if_sw.value), v3_if_a=float(if_a.value))
        p.update(v3_mode=o["mode"], v3_min=float(min_op.value), v3_zero=bool(zero_sw.value), v3_max=o["maxOp"],
                 v3_gamma=o["gamma"], v3_dens=float(dens.value), v3_wlo=wlo_in.value, v3_whi=whi_in.value,
                 v3_cmap=cm_sel.value, **{f"v3_show_{k}": bool(s.value) for k, s in shows.items()})
        return o

    def colourbar(vr: tuple[float, float], unit: str) -> None:
        stops = COLORMAPS[cm_sel.value]
        grad = ", ".join(f"{c} {100 * i / (len(stops) - 1):.0f}%" for i, c in enumerate(stops))
        cbar.content = (f"<div style='height:12px;border-radius:2px;background:linear-gradient(90deg, {grad})'></div>"
                        f"<div style='display:flex;justify-content:space-between;font-size:11px' class='gf-muted'>"
                        f"<span>{vr[0]:.5g}</span><span>{unit}{' (log)' if state['log'] else ''}</span>"
                        f"<span>{vr[1]:.5g}</span></div>")

    def push_opts(_=None) -> None:
        if state["loaded"]:
            js(f"gfVolume.set('{cid}', {json.dumps(opts())})")
        if state["vrange"]:
            colourbar(state["vrange"], state.get("unit", ""))

    def overlay_lines(vol: vo.Volume, tname: str) -> list[dict[str, Any]]:
        lo, hi = vol.lo, vol.hi
        lines = [{"lo": list(lo), "hi": list(hi), "key": "domain", "colour": "--gf-muted", "fallback": "#7b7f86",
                  "alpha": 0.8}]
        lines += plate_lines(case, lo, hi, scale)
        # the Field preview's slice plane and selection box (same case only)
        if p.get("pv_case") == str(case) and p.get("pv_index") is not None:
            pl = p.get("pv_plane", "xy")
            ax = {"xy": 2, "zy": 0, "zx": 1}.get(pl)
            cs = {0: g.xc, 1: g.yc, 2: g.zc}.get(ax)
            if ax is not None and int(p["pv_index"]) < len(cs):
                c = float(cs[int(p["pv_index"])]) * scale
                a, b = list(lo), list(hi)
                a[ax] = b[ax] = c
                lines.append({"lo": a, "hi": b, "key": "slice", "colour": "--gf-beam", "fallback": "#eb6834",
                              "alpha": 0.9})
            bx = pv_box()
            if bx is not None:
                c2 = vo.clip_box([v * scale for v in bx.lo], [v * scale for v in bx.hi], lo, hi)
                if c2:
                    lines.append({"lo": c2[0], "hi": c2[1], "key": "selection", "colour": "--gf-accent",
                                  "fallback": "#2a78d6", "alpha": 1.0})
        bz = beam_z(tname)
        if bz is not None and lo[2] <= bz <= hi[2]:
            bx_ = beam_x()
            x = bx_ if bx_ is not None and lo[0] <= bx_ <= hi[0] else 0.5 * (lo[0] + hi[0])
            lines.append({"lo": [x, lo[1], bz], "hi": [x, hi[1], bz], "key": "beam", "colour": "--gf-beam",
                          "fallback": "#eb6834", "alpha": 1.0})
        return lines

    def pv_box():
        """The Field preview's selection as a selection.Box [m] (same case), or None."""
        sel = p.get("pv_sel")
        if not sel or p.get("pv_case") != str(case):
            return None
        try:
            from ..adapter.selection import box_from_plane
            pl = p.get("pv_plane", "xy")
            n = charts.PLANE_AXES[pl][2]
            return box_from_plane(g, pl, charts.sel_rect(sel, pl), None if sel.get("layer") else tuple(sel[n]),
                                  int(p.get("pv_index") or 0))
        except Exception:            # a stale selection is ignored
            return None

    def _fv(key: str) -> float | None:
        from ..adapter.foamdict import FoamDict
        try:
            d = FoamDict.from_file(case / "system" / "fvSolution")
        except OSError:
            return None
        k = ctx.cfg.get(key)
        return d.get_float(k) if k else None

    def beam_z(tname: str) -> float | None:
        v, lg = _fv("preview.beam_velocity_key"), _fv("preview.beam_offset_key")
        return None if v is None or lg is None else (v * float(tname) + lg) * scale

    def beam_x() -> float | None:
        x = _fv("preview.beam_x_key")
        return None if x is None else x * scale

    def read_masked(tname: str, field: str, hide: bool):
        """(values, hidden cells or None, note) of one time."""
        raw = derived.read_field_any(case / tname / field, n_cells=g.n_cells).scalar(g.n_cells)
        if raw.size != g.n_cells:
            raise ValueError(f"field size {raw.size} differs from the mesh ({g.n_cells} cells)")
        hidden, note = None, ""
        if hide or charts.is_ratio_field(field):
            try:
                a = read_field(case / tname / "alpha.phase1").scalar(g.n_cells)
                # metal where alpha.phase1 >= 0.5 (Field preview's 1e-6 masks ratio fields only in pure gas)
                hidden = charts.gas_cells(a, GAS_3D) if a.size == g.n_cells else None
            except (OSError, FieldFormatError, ValueError) as e:
                note = f" alpha.phase1 not readable ({e}): gas not hidden."
        return raw, hidden, note

    def build(tname: str, field: str, hide: bool, rng: list[float] | None, log: bool):
        t0 = time.perf_counter()
        raw, hidden, note = read_masked(tname, field, hide)
        vis = raw if hidden is None else raw[~hidden]
        dmin, dmax = charts.data_range(vis)
        vmin, vmax = (float(rng[0]), float(rng[1])) if rng else (dmin, dmax)
        vol = vo.build_volume(g, raw, vmin=vmin, vmax=vmax, hidden=hidden, scale=scale, flip=flip, log=log)
        return vol, (dmin, dmax), time.perf_counter() - t0, note

    async def load() -> None:
        state["gen"] += 1
        mine = state["gen"]
        field, tname = f_sel.value, t_sel.value
        p.update(v3_time=tname, v3_field=field, v3_gas=bool(gas_sw.value))
        if state["player"]:                 # a single time replaces the loaded frames
            state["player"] = False
            pctl.set_visibility(False)
            pstatus.text = ""
            js(f"window.gfVolume && gfVolume.stop('{cid}')")
        if not field:
            msg.text = "No scalar field in this time directory."
            return
        try:
            ok = await ui.run_javascript(_LOADER % int(time.time() // 60), timeout=15)
        except Exception as e:              # the script did not load
            msg.text = f"Could not load the 3-D viewer: {e}"
            return
        if not ok:
            msg.text = "This browser has no WebGL2: the 3-D view cannot be shown."
            return
        msg.text = f"Reading {field} at t = {tname} s ..."
        try:
            vol, drange, secs, note = await run.io_bound(build, tname, field, bool(gas_sw.value), p.get("v3_range"),
                                                         bool(log_sw.value))
        except (OSError, FieldFormatError, ValueError) as e:
            msg.text = f"Not available: {e}"
            return
        if mine != state["gen"]:
            return
        state["vrange"] = (vol.vmin, vol.vmax)
        state["log"] = vol.log
        state["unit"] = derived.unit(field, derived.load(case), UNITS)
        vmin_in.value, vmax_in.value = f"{vol.vmin:.6g}", f"{vol.vmax:.6g}"
        tok = _stash(vol.data)
        hdr = vo.header(vol, flip=flip, lines=overlay_lines(vol, tname))
        try:
            r = await ui.run_javascript(f"return gfVolume.load('{cid}', '/gpufv_volume/{tok}', {json.dumps(hdr)})",
                                        timeout=60)
        except Exception as e:
            msg.text = f"3-D view failed in the browser: {e}"
            return
        state["loaded"] = True
        push_opts()
        msg.text = ""
        nx, ny, nz = vol.shape
        info.text = (f"{field} at t = {tname} s: {nx} × {ny} × {nz} = {g.n_cells:,} cells, {vol.visible:,} shown"
                     f"{' (gas hidden)' if gas_sw.value else ''}; data range of the shown cells "
                     f"{drange[0]:.5g} … {drange[1]:.5g} {state['unit']}; volume {fbytes(len(vol.data))}, built in "
                     f"{secs * 1e3:.0f} ms, download {r.get('fetch_ms', '?')} ms, GPU upload "
                     f"{r.get('upload_ms', '?')} ms." + note)

    def refresh_fields() -> None:
        fl = fields_for(t_sel.value)
        f_sel.set_options(fl, value=p.get("v3_field") if p.get("v3_field") in fl else (fl[0] if fl else None))

    def apply_range(_=None) -> None:
        lo, hi = num(vmin_in.value), num(vmax_in.value)
        p["v3_range"] = [lo, hi] if lo is not None and hi is not None and hi > lo else None
        ui.timer(0.01, load, once=True)

    def reset_range() -> None:
        p["v3_range"] = None
        ui.timer(0.01, load, once=True)

    def temp_buttons() -> None:
        """Ts / Tl only for temperature fields (in K)."""
        f = f_sel.value or ""
        on = UNITS.get(f) == "K" or f in TEMP_FIELDS
        ts_btn.set_visibility(on)
        tl_btn.set_visibility(on)

    def on_field(_=None) -> None:
        temp_buttons()
        p["v3_range"] = None
        ui.timer(0.01, load, once=True)

    def on_time(_=None) -> None:
        refresh_fields()
        refresh_vectors()

        async def again() -> None:
            await load()
            if s_state["on"]:                # streamlines follow the time
                await trace_streams()
        ui.timer(0.01, again, once=True)

    def build_frames(names: list[str], field: str, hide: bool, rng: list[float] | None, log: bool):
        """All the chosen times as one byte string (one colour range: the user's, else min/max over all frames)."""
        n, cancel = len(names), prog["cancel"]
        prog.update(done=0, total=n if rng else 2 * n)
        pmin = np.inf
        if rng:
            vmin, vmax = float(rng[0]), float(rng[1])
        else:
            vmin, vmax = np.inf, -np.inf
            for t in names:
                if cancel.is_set():
                    return None
                raw, hidden, _ = read_masked(t, field, hide)
                vis = raw if hidden is None else raw[~hidden]
                lo, hi = charts.data_range(vis)
                vmin, vmax = min(vmin, lo), max(vmax, hi)
                if log and np.any(vis > 0):          # the smallest positive value, for a log range
                    pmin = min(pmin, float(vis[vis > 0].min()))
                prog["done"] += 1
        if log:
            vmin, vmax = vo.log_range(vmin, vmax, [pmin] if np.isfinite(pmin) else None)
        parts = []
        for t in names:
            if cancel.is_set():
                return None
            raw, hidden, _ = read_masked(t, field, hide)
            parts.append(vo.quantise(raw, vmin, vmax, hidden, log))
            prog["done"] += 1
        geo = vo.build_volume(g, np.zeros(g.n_cells), vmin=vmin, vmax=vmax, scale=scale, flip=flip, log=log)
        return b"".join(parts), geo

    async def preload() -> None:
        field = f_sel.value
        if not field or prog["busy"]:
            return
        i0, i1 = tnames.index(pt0.value), tnames.index(pt1.value)
        chosen = tnames[min(i0, i1):max(i0, i1) + 1]
        # times without the field (e.g. 0/ has only the initial fields, no epsilon1) are skipped, not fatal
        have = {n for _, n in derived.times_with(case, field)}          # written or derived
        missing = [t for t in chosen if t not in have]
        chosen = [t for t in chosen if t not in missing]
        if not chosen:
            pstatus.text = f"{field} is not written at any of the chosen times."
            return
        names, every = vo.pick_frames(chosen, int(pevery.value or 1), 2 * g.n_cells)
        p.update(v3_from=pt0.value, v3_to=pt1.value, v3_every=int(pevery.value or 1))
        note = f" (every {every}: the frames must fit in {fbytes(vo.FRAMES_CAP)})" \
            if every > int(pevery.value or 1) else ""
        if missing:
            note += (f"; skipped {len(missing)} time{'s' if len(missing) > 1 else ''} without {field}: "
                     + ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else ""))
        try:
            ok = await ui.run_javascript(_LOADER % int(time.time() // 60), timeout=15)
        except Exception as e:
            pstatus.text = f"Could not load the 3-D viewer: {e}"
            return
        if not ok:
            return
        prog["cancel"] = threading.Event()
        prog["busy"] = True
        pgo.disable()
        pstop.enable()
        pbar.style("display:block")
        try:
            res = await run.io_bound(build_frames, names, field, bool(gas_sw.value), p.get("v3_range"),
                                     bool(log_sw.value))
        except (OSError, FieldFormatError, ValueError) as e:
            res = None
            pstatus.text = f"Not available: {e}"
        finally:
            prog["busy"] = False
            pgo.enable()
            pstop.disable()
            pbar.style("display:none")
        if res is None:
            if prog["cancel"].is_set():
                pstatus.text = "Cancelled."
            return
        data, geo = res
        tok = _stash(data)
        bx = beam_x()
        lines = [ln for ln in overlay_lines(geo, names[0]) if ln["key"] != "beam"]
        hdr = vo.header(geo, flip=flip, lines=lines, times=[float(t) for t in names],
                        beam_z=[beam_z(t) for t in names],
                        beam_x=bx if bx is not None and geo.lo[0] <= bx <= geo.hi[0] else 0.5 * (geo.lo[0] + geo.hi[0]),
                        fps=int(pfps.value), loop=bool(ploop.value))
        try:
            r = await ui.run_javascript(f"return gfVolume.frames('{cid}', '/gpufv_volume/{tok}', {json.dumps(hdr)})",
                                        timeout=180)
        except Exception as e:
            pstatus.text = f"Playback failed in the browser: {e}"
            return
        state.update(loaded=True, player=True, vrange=(geo.vmin, geo.vmax), log=geo.log,
                     unit=derived.unit(field, derived.load(case), UNITS))
        vmin_in.value, vmax_in.value = f"{geo.vmin:.6g}", f"{geo.vmax:.6g}"
        push_opts()
        pctl.set_visibility(True)
        pstatus.text = (f"{len(names)} frames ({fbytes(len(data))}, download {r.get('ms', '?')} ms) · colours "
                        f"{geo.vmin:.5g} … {geo.vmax:.5g} {state['unit']}" + note)

    def cancel() -> None:
        prog["cancel"].set()

    def poll() -> None:
        if prog["busy"] and prog["total"]:
            pfill.style(f"width:{100 * prog['done'] / prog['total']:.0f}%")
            pstatus.text = f"Building frames {prog['done']} / {prog['total']} ..."

    # -- streamlines ---------------------------------------------------------------------------
    def refresh_vectors() -> None:
        vl = vectors.vector_choices(case / t_sel.value)
        s_vec.set_options(vl, value=p.get("v3_s_vec") if p.get("v3_s_vec") in vl else ("U" if "U" in vl else
                                                                                        (vl[0] if vl else None)))

    def build_streams(tname: str, vec: str, mode: str, n: int, phase: str, colour_field: str | None,
                      crange: tuple[float, float] | None):
        t0 = time.perf_counter()
        U = np.array(vectors.read_vector(case / tname, vec, g.n_cells))
        alpha = None
        try:
            alpha = read_field(case / tname / "alpha.phase1").scalar(g.n_cells)
        except (OSError, FieldFormatError, ValueError):
            if phase != "all":
                raise ValueError("alpha.phase1 is not readable: choose Both phases")
        speed = np.linalg.norm(U, axis=1)
        box = None
        if mode == "beam":
            bz, bxv = beam_z(tname), beam_x()
            if bz is None:
                raise ValueError("no beam position (heat-source keys) in system/fvSolution")
            bxm = (bxv if bxv is not None else 0.5 * (vo_lo[0] + vo_hi[0])) / scale
            r = 0.5e-3
            box = ([bxm - r, -np.inf, bz / scale - r], [bxm + r, np.inf, bz / scale + r])
        elif mode == "selection":
            b = pv_box()
            if b is None:
                raise ValueError("no selection box in Field preview for this case")
            box = (b.lo, b.hi)
        pts = stl.seeds(g, n, speed=speed, alpha=alpha, phase=phase, box=box, weighted=mode != "uniform")
        if len(pts) == 0:
            raise ValueError("no seed cell (phase / box / speed)")
        col = None
        if colour_field:
            col = derived.read_field_any(case / tname / colour_field, n_cells=g.n_cells).scalar(g.n_cells)
        L = stl.trace(g, U, pts, alpha=alpha, phase=phase, colour=col, crange=crange, scale=scale)
        return L, time.perf_counter() - t0

    vo_lo = [float(g.edges(a)[0]) * scale for a in "xyz"]
    vo_hi = [float(g.edges(a)[-1]) * scale for a in "xyz"]
    s_state: dict[str, Any] = {"on": False, "busy": False}

    def stream_bar(lo: float, hi: float, unit: str) -> None:
        stops = COLORMAPS[s_cm.value]
        grad = ", ".join(f"{c} {100 * i / (len(stops) - 1):.0f}%" for i, c in enumerate(stops))
        s_cbar.content = (f"<div style='height:10px;border-radius:2px;background:linear-gradient(90deg, {grad})'></div>"
                          f"<div style='display:flex;justify-content:space-between;font-size:11px' class='gf-muted'>"
                          f"<span>{lo:.4g}</span><span>{unit}</span><span>{hi:.4g}</span></div>")

    async def trace_streams() -> None:
        if s_state["busy"] or not s_vec.value:
            if not s_vec.value:
                s_status.text = "No vector field in this time directory."
            return
        if not state["loaded"]:
            await load()
        s_state["busy"] = True
        s_go.disable()
        s_status.text = "Tracing ..."
        p.update(v3_s_vec=s_vec.value, v3_s_seed=s_seed.value, v3_s_n=int(s_n.value or 400), v3_s_phase=s_phase.value,
                 v3_s_col=s_col.value)
        by_field = s_col.value == "field" and f_sel.value
        try:
            L, secs = await run.io_bound(build_streams, t_sel.value, s_vec.value, s_seed.value, int(s_n.value or 400),
                                         s_phase.value, f_sel.value if by_field else None,
                                         state["vrange"] if by_field else None)
        except (OSError, FieldFormatError, ValueError) as e:
            s_status.text = f"Not available: {e}"
            return
        finally:
            s_state["busy"] = False
            s_go.enable()
        if L.n_lines == 0:
            s_status.text = "No streamline: the seeds are in still flow or leave the phase at once."
            js(f"gfVolume.clearStreams('{cid}')")
            return
        tok = _stash(L.verts.tobytes())
        try:
            r = await ui.run_javascript(f"return gfVolume.streams('{cid}', '/gpufv_volume/{tok}', "
                                        f"{json.dumps({'tref': L.tref})})", timeout=60)
        except Exception as e:
            s_status.text = f"Streamlines failed in the browser: {e}"
            return
        s_state["on"] = True
        push_opts()
        vu = vectors.unit(s_vec.value) or "unit"
        unit = state.get("unit", "") if by_field else vu
        stream_bar(L.cmin, L.cmax, unit)
        flow = s_vec.value == "U"
        s_status.text = (f"{L.n_lines} streamlines of {s_vec.value} at t = {t_sel.value} s ({L.n_points:,} points, "
                         f"{fbytes(L.verts.nbytes)}), traced in {secs:.1f} s, download {r.get('ms', '?')} ms; "
                         f"max {'speed' if flow else 'magnitude'} along them {L.vmax:.3g} {vu}. "
                         + ("Instantaneous flow at this written time (pathlines would need U every few µs)." if flow
                            else "gradT points towards hotter metal; the heat flows the other way."
                            if s_vec.value == "gradT" else "Field lines of this vector at this written time."))

    def clear_streams() -> None:
        s_state["on"] = False
        s_status.text = ""
        s_cbar.content = ""
        js(f"window.gfVolume && gfVolume.clearStreams('{cid}')")

    s_go.on_click(trace_streams)
    s_clear.on_click(clear_streams)
    for w in (s_anim, s_aspeed, s_alpha, s_vol, s_cm):
        w.on_value_change(push_opts)

    pgo.on_click(preload)
    pstop.on_click(cancel)
    pstop.disable()
    pfps.on_value_change(lambda e: (p.__setitem__("v3_fps", int(e.value)), js(f"gfVolume.fps('{cid}', {int(e.value)})")))
    ploop.on_value_change(lambda e: (p.__setitem__("v3_loop", bool(e.value)),
                                     js(f"gfVolume.loop('{cid}', {str(bool(e.value)).lower()})")))
    ui.timer(0.4, poll)

    refresh_fields()
    refresh_vectors()
    temp_buttons()
    t_sel.on_value_change(on_time)
    f_sel.on_value_change(on_field)
    gas_sw.on_value_change(lambda _: ui.timer(0.01, load, once=True))
    for w in (mode_tg, cm_sel, zero_sw, inv_sw, *shows.values(), min_op, max_op, gamma, dens, iso_sw, iso_a, if_sw, if_a,
              *(w for c in clips.values() for w in c[:3]), *(w for s in slices.values() for w in s[:2]), sl_a):
        w.on_value_change(push_opts)
    iso_in.on("keydown.enter", push_opts)
    iso_in.on("blur", push_opts)

    def material(key: str) -> float | None:
        from ..adapter.foamdict import FoamDict
        try:
            return FoamDict.from_file(case / "constant" / "physicalProperties.phase1").get_float(key)
        except (OSError, ValueError):
            return None

    def iso_preset(key: str) -> None:
        v = material(key)
        if v is None:
            ui.notify(f"{key} not found in constant/physicalProperties.phase1", type="warning")
            return
        iso_in.value = f"{v:g}"
        iso_sw.value = True
        push_opts()

    ts_btn.on_click(lambda: iso_preset("Tsolidus"))
    tl_btn.on_click(lambda: iso_preset("Tliquidus"))
    for w in (wlo_in, whi_in):
        w.on("keydown.enter", push_opts)
        w.on("blur", push_opts)
    for w in (vmin_in, vmax_in):
        w.on("keydown.enter", apply_range)
    apply_btn.on_click(apply_range)
    reset_btn.on_click(reset_range)

    def on_log(e) -> None:                      # the bytes change: rebuild (a log range keeps the user's top)
        p["v3_log"] = bool(e.value)
        ui.timer(0.01, load, once=True)
    log_sw.on_value_change(on_log)
    ui.timer(0.2, load, once=True)
