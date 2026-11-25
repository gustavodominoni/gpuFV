"""Results › 3-D view: volume rendering of one scalar field ("X-ray" style), plain WebGL2 (static/gf_volume.js).

The server builds the RG8 volume (adapter/volume.py) and serves the bytes on a GET route (not the websocket); the
browser ray-marches it. Opacity, mode, colours and the camera change in the browser only; field, time, colour range
and "hide gas" rebuild the volume. Outlines (domain, plate regions A/B, the Field preview's selection and slice, the
beam) are drawn as lines, so they show even at opacity 0.

Filters (ParaView-like): Threshold (a region and/or conditions on any field, per frame time: the cells outside are
hidden in the bytes), Clip by value (one side of an iso-value with a solid cut face; another field than the shown
one travels in the texture's B channel), Contours (several iso-surfaces, optionally coloured by a field in A), a
Ruler (points picked in the view by the shader or typed, in mm) and interpolated playback between writes."""

from __future__ import annotations

import functools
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

from ..adapter import active_window as aw
from ..adapter import derived
from ..adapter import probe3d as p3
from ..adapter import raypaths
from ..adapter import streamlines as stl
from ..adapter import vectors
from ..adapter import volume as vo
from ..adapter.fields import FieldFormatError, read_field, scalar_fields_in, structured_grid, time_dirs
from . import charts
from .common import banner, button, fbytes, group, measure_list, refresh_times_button, text_input
from .context import Ctx
from .shell import register
from .theme import COLORMAPS, SERIES, colormap_name
from .views_results import RULER_KINDS, UNITS

STATIC = Path(__file__).parent / "static"
app.add_static_files("/gpufv_vol", str(STATIC))
_VOL: OrderedDict[str, tuple[bytes, bool]] = OrderedDict()   # download token -> (bytes, gzipped), the last few
_LOADER = ("if (!window.gfVolume) { await new Promise((ok, err) => { const s = document.createElement('script'); "
           "s.src = '/gpufv_vol/gf_volume.js?v=%d'; s.onload = ok; s.onerror = err; document.head.append(s); }); } "
           "return window.gfVolume.ok();")
MODES = {0: "Blend", 1: "Maximum (X-ray)", 2: "Average (weighted)"}
TEMP_FIELDS = {"T", "Temperature", "Tmax", "TSolidus", "TLiquidus"}      # Ts / Tl iso buttons
GAS_3D = 0.5                                            # alpha.phase1 below this: gas, transparent with "Hide gas"
SEEDS = {"beam": "Near the beam (± 0.5 mm)", "fast": "Fastest cells (whole phase)",
         "selection": "Selection box (Field preview)", "uniform": "Uniform random"}


LINE_KEYS = {"domain": "Domain", "plates": "Plates", "selection": "Selection", "slice": "Slice", "beam": "Beam",
             "window": "Active window end"}
# the ribbon: (group caption, ((pane key, label, icon, tip), ...)); a button shows its pane beside the view, the
# same button again closes it; a dot marks a tool that is on while its pane is closed
RIBBON = (("Display", (("opacity", "Opacity", "opacity", "Opacity curve, window and density of the volume"),
                       ("range", "Range", "palette", "Colour range and log scale"))),
          ("Filters", (("surfaces", "Surfaces", "layers", "Contours (iso-surfaces) and the metal surface"),
                       ("slices", "Slices", "view_agenda", "Planes normal to x, y, z coloured by the field"),
                       ("clip", "Clip", "content_cut", "Cut by planes or by a value of a field"),
                       ("threshold", "Threshold", "filter_alt", "Show only the cells of a region or conditions"),
                       ("streams", "Streamlines", "air", "Stream Tracer of U or another vector"))),
          ("Tools", (("ruler", "Ruler", "straighten", "Distance, radius and arc measurements"),
                     ("probe", "Probe", "location_searching",
                      "The field at points or over a sphere / box, followed over the frames of a playback"),
                     ("play", "Animate", "play_circle", "Preload the frames of several times and play them"))))
VIEW_PRESETS = (("iso", "Iso", "Reset to the iso view"), ("front", "x-y", "Look along z (cross-section)"),
                ("side", "z-y", "Look along x (side)"), ("top", "Top", "Look down onto the surface"))


@app.get("/gpufv_volume/{token}")
def volume_download(token: str) -> Response:
    got = _VOL.get(token)
    if got is None:
        raise HTTPException(404, "unknown or expired volume")
    data, gz = got
    headers = {"Cache-Control": "no-store", **({"Content-Encoding": "gzip"} if gz else {})}
    return Response(data, media_type="application/octet-stream", headers=headers)


def _stash(data: bytes, gz: bool = False) -> str:
    """Keeps bytes for one download; gz: they are gzip (vo.Gzipper), the browser unpacks them."""
    tok = secrets.token_urlsafe(12)
    _VOL[tok] = (data, gz)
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
            p.update(v3_case=str(case), v3_time=tnames[-1], v3_field=None, v3_range=None, v3_thr=None)
        scale = 1e3 if g.source != "indices" else 1.0
        flip = ctx.cfg.get("preview.depth_axis", "y")
        with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
            ui.label("Time [s]")
            t_sel = ui.select(tnames, value=p.get("v3_time") if p.get("v3_time") in tnames else tnames[-1])\
                .props("dense outlined options-dense").classes("gf-input").style("width:120px")
            time_sels = [t_sel]                  # + the playback's from / to (below)
            refresh_times_button(case, tnames, time_sels)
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
        # the ribbon (tools by group, the view's actions) above the canvas; the chosen tool's controls are in the
        # pane on the right, one tool at a time
        tools: dict[str, ui.button] = {}
        panes: dict[str, ui.element] = {}

        def rb(label: str, icon: str | None, tip: str, small: bool = False) -> ui.button:
            b = ui.button(label, icon=icon).props("flat dense no-caps" + ("" if small else " stack"))\
                .classes("gf-rb" + (" mini" if small else ""))
            b.tooltip(tip)
            return b

        with ui.element("div").classes("gf-ribbon w-full"):
            for cap, items in RIBBON:
                with ui.element("div").classes("grp"):
                    with ui.element("div").classes("btns"):
                        for key, label, icon, tip in items:
                            tools[key] = rb(label, icon, tip + " (again: close)")
                            tools[key].on_click(lambda k=key: pick_pane(None if p.get("v3_tab") == k else k))
                    ui.label(cap).classes("cap")
            with ui.element("div").classes("grp"):
                with ui.element("div").classes("btns"):
                    with ui.element("div").classes("grid2"):
                        for name, label, tip in VIEW_PRESETS:
                            rb(label, None, tip, small=True)\
                                .on_click(lambda n=name: js(f"gfVolume.preset('{cid}', '{n}')"))
                    tools["show"] = rb("Show", "visibility", "Volume on/off and the outlines (again: close)")
                    tools["show"].on_click(lambda: pick_pane(None if p.get("v3_tab") == "show" else "show"))
                    rb("PNG", "image", "Picture of the view")\
                        .on_click(lambda: js(f"gfVolume.png('{cid}', '{case.name}_3d.png')"))
                ui.label("View").classes("cap")
            with ui.element("div").classes("grp end"):
                with ui.element("div").classes("btns"):
                    pane_btn = rb("Panel", "view_sidebar", "Show or hide the tool pane (the view takes the width)")
                    pane_btn.on_click(lambda: pick_pane(None if p.get("v3_tab") else
                                                        (p.get("v3_tab_last") or "opacity")))
                ui.label(" ").classes("cap")

        def pane(key: str) -> ui.element:
            """The container of one tool's controls (shown by its ribbon button)."""
            panes[key] = ui.element("div").classes("w-full")
            return panes[key]
        # the canvas fills the page height; the tool pane on the right scrolls on its own
        with ui.row().classes("w-full no-wrap items-stretch").style("gap:6px;flex:1;min-height:0"):
            with ui.element("div").style("flex:1;min-width:0;min-height:0;display:flex;flex-direction:column;gap:4px"):
                with ui.element("div").classes("gf-chart-box").style("flex:1;min-height:380px;position:relative"):
                    canvas = ui.element("canvas").classes("gf-v3").style("position:absolute;inset:0;width:100%;height:100%;"
                                                        "display:block;cursor:grab;touch-action:none")
                    msg = ui.label("").classes("gf-muted").style("position:absolute;left:10px;top:8px;"
                                                                 "font-size:11px;pointer-events:none")
                left_slot = ui.element("div").classes("w-full")          # the playback bar goes here
                info = ui.label("").classes("gf-muted").style("font-size:11px")
            cid = f"c{canvas.id}"
            with ui.element("div").style("width:320px;flex-shrink:0;display:flex;flex-direction:column;gap:6px;"
                                         "overflow-y:auto;min-height:0;padding-right:2px") as panel:
                with pane("opacity"), ui.element("div").classes("gf-group"):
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
                with pane("surfaces"), ui.element("div").classes("gf-group"):
                    with ui.element("div").classes("gf-group-title"):
                        ui.icon("layers").style("font-size:14px")
                        ui.label("Surfaces")
                    with ui.element("div").classes("gf-group-body").style("display:flex;flex-direction:column;gap:3px"):
                        ui.label("Contours: shaded surfaces where the field equals a value (e.g. T = Tsolidus: the "
                                 "melt-pool shell). Colour: empty = the colour map at the value.")\
                            .classes("gf-muted").style("font-size:10.5px")
                        cont_box = ui.element("div").style("display:flex;flex-direction:column;gap:2px")
                        with ui.row().classes("no-wrap items-center").style("gap:4px"):
                            c_add = button("Add contour", icon="add",
                                           tip=f"Another iso-value (up to {vo.MAX_CONTOURS} at once)")
                            ts_btn = button("Ts", tip="A contour at the solidus temperature of metal A "
                                                      "(physicalProperties.phase1)")
                            tl_btn = button("Tl", tip="A contour at the liquidus temperature of metal A")
                        with ui.row().classes("no-wrap items-center").style("gap:4px"):
                            ui.label("Colour by").classes("gf-muted").style("font-size:11px")
                            cby_sel = ui.select({"": "Own colours"}, value="")\
                                .props("dense outlined options-dense").classes("gf-input").style("width:120px")\
                                .tooltip("Colour every contour by another field at the surface (its own colour "
                                         "map and range; rebuilds the volume)")
                            ccm_sel = ui.select(list(COLORMAPS), value=colormap_name(p.get("v3_ccm") or "Viridis"))\
                                .props("dense outlined options-dense").classes("gf-input").style("width:100px")
                        cby_bar = ui.html("", sanitize=False)
                        if_sw = ui.switch("Metal surface (interface)", value=bool(p.get("v3_if_on"))).props("dense")\
                            .tooltip("The metal/gas interface (alpha.phase1 = 0.5), needs Hide gas")
                        if_a = ui.slider(min=0.05, max=1.0, step=0.05, value=float(p.get("v3_if_a", 0.3)))\
                            .props("dense label").tooltip("Opacity of the interface")
                with pane("clip"), ui.element("div").classes("gf-group"):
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
                        # clip by value (ParaView's Clip by Scalar): one side of an iso-value, a solid cut face
                        vcs = p.get("v3_vclip") if isinstance(p.get("v3_vclip"), dict) else {}
                        with ui.row().classes("no-wrap items-center").style("gap:6px;margin-top:4px"):
                            vc_on = ui.switch("By value", value=bool(vcs.get("on"))).props("dense")\
                                .tooltip("Keep one side of a value of a field; the cut surface is drawn solid, "
                                         "coloured by the shown field")
                            vc_keep = ui.toggle({"above": "keep ≥", "below": "keep ≤"},
                                                value=vcs.get("keep") if vcs.get("keep") in ("above", "below")
                                                else "above")\
                                .props("dense no-caps unelevated size=sm toggle-color=primary").style("font-size:11px")
                        with ui.row().classes("no-wrap items-center").style("gap:4px"):
                            vc_field = ui.select({"": "Shown field"}, value="")\
                                .props("dense outlined options-dense").classes("gf-input").style("width:130px")\
                                .tooltip("The field whose value cuts (another field rebuilds the volume)")
                            vc_in = text_input(str(vcs.get("value") or ""), placeholder="value", width="90px")
                            vc_unit = ui.label("").classes("gf-muted").style("font-size:11px")
                        vc_pos = ui.slider(min=0.0, max=1.0, step=0.002, value=0.5).props("dense")\
                            .tooltip("The value across the range of the field")
                        ui.label("Cut face opacity (× the volume's)").classes("gf-muted").style("font-size:11px")
                        vc_a = ui.slider(min=0.0, max=1.0, step=0.05, value=float(vcs.get("a", 1.0)))\
                            .props("dense label").tooltip("The cut face is as opaque as the volume at its value (the "
                                                          "opacity curve, window, invert and density above), times "
                                                          "this; 0: no cut face, the removed side only hidden")
                with pane("threshold"), ui.element("div").classes("gf-group"):
                    with ui.element("div").classes("gf-group-title"):
                        ui.icon("filter_alt").style("font-size:14px")
                        ui.label("Threshold")
                    with ui.element("div").classes("gf-group-body").style("display:flex;flex-direction:column;gap:3px"):
                        ths = p.get("v3_thr") if isinstance(p.get("v3_thr"), dict) else {}     # this case's
                        thr_sw = ui.switch("Show only the matching cells", value=bool(ths.get("on"))).props("dense")\
                            .tooltip("Cells outside the region or the conditions are transparent (with Hide gas: "
                                     "both apply). Every frame of a playback uses the fields of its own time.")
                        with ui.row().classes("no-wrap items-center").style("gap:4px"):
                            ui.label("Region").classes("gf-muted").style("font-size:11px")
                            regions = derived.load(case).region_names()
                            thr_reg = ui.select(regions, value=ths.get("region") if ths.get("region") in regions
                                                else regions[0])\
                                .props("dense outlined options-dense").classes("gf-input").style("width:170px")\
                                .tooltip("A built-in region or one of the case's pipeline (Results › Filters & "
                                         "pipeline)")
                        with ui.row().classes("no-wrap items-center").style("gap:4px"):
                            ui.label("and conditions, matching").classes("gf-muted").style("font-size:11px")
                            thr_comb = ui.toggle({"all": "all", "any": "any"},
                                                 value="any" if ths.get("combine") == "any" else "all")\
                                .props("dense no-caps unelevated size=sm toggle-color=primary").style("font-size:11px")
                        thr_box = ui.element("div").style("display:flex;flex-direction:column;gap:2px")
                        with ui.row().classes("no-wrap items-center").style("gap:4px"):
                            thr_add = button("Add condition", icon="add",
                                             tip="A condition on a field or a coordinate (x, y, z in mm)")
                            thr_apply = button("Apply", icon="check", primary=True,
                                               tip="Rebuild with these conditions (Enter in a value too)")
                        thr_info = ui.label("").classes("gf-muted").style("font-size:11px;overflow-wrap:anywhere")
                with pane("slices"), ui.element("div").classes("gf-group"):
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
                with pane("range"), ui.element("div").classes("gf-group"):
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
                with pane("show"), ui.element("div").classes("gf-group"):
                    with ui.element("div").classes("gf-group-title"):
                        ui.icon("visibility").style("font-size:14px")
                        ui.label("Show")
                    with ui.element("div").classes("gf-group-body").style("display:flex;flex-direction:column;gap:4px"):
                        shows = {}
                        s_vol = ui.switch("Show volume", value=bool(p.get("v3_s_vol", True))).props("dense")\
                            .tooltip("Off: only the slices, streamlines and outlines")
                        ui.label("Outlines").classes("gf-muted").style("font-size:11px")
                        for k, lbl in LINE_KEYS.items():
                            shows[k] = ui.switch(lbl, value=bool(p.get(f"v3_show_{k}", True))).props("dense")
                        ui.label("Drag: rotate · right-drag or Shift-drag: pan · wheel: zoom. "
                                 "The depth axis (y) points down, like Field preview.")\
                            .classes("gf-muted").style("font-size:10.5px")
                with pane("ruler"), ui.element("div").classes("gf-group"):
                    with ui.element("div").classes("gf-group-title"):
                        ui.icon("straighten").style("font-size:14px")
                        ui.label("Ruler")
                    with ui.element("div").classes("gf-group-body").style("display:flex;flex-direction:column;gap:3px"):
                        with ui.row().classes("no-wrap items-center").style("gap:6px"):
                            rl_kind = ui.toggle(RULER_KINDS, value="dist")\
                                .props("dense no-caps unelevated size=sm toggle-color=primary")\
                                .style("font-size:11px")\
                                .tooltip("Distance: two points. Radius: press on the centre and drag to the edge (a "
                                         "circle facing you; typed: A the centre, B on the circle, in the x-y "
                                         "plane). Arc: three points on an edge or arc, for the circle through them")
                            rl_pick = ui.button(icon="ads_click").props("flat dense round size=sm")\
                                .tooltip("Pick the points in the view (on: highlighted). Each is the first visible "
                                         "thing under the pointer (a slice, a surface, or the first cell above the "
                                         "minimum opacity). Dragging still rotates, except with Radius, where the "
                                         "drag sets the radius. Key M: on / off; right-click or Esc: stop picking")
                        pick_on = [False]
                        rl_in, rl_rows = [], []
                        for k in "ABC":
                            with ui.row().classes("no-wrap items-center").style("gap:4px") as row:
                                ui.label(k).classes("gf-muted").style("font-size:11px;width:10px")
                                rl_in.append(text_input("", placeholder="x, y, z [mm]"))
                            rl_rows.append(row)
                        rl_rows[2].set_visibility(False)
                        with ui.row().classes("no-wrap items-center").style("gap:4px"):
                            rl_add = button("Measure", icon="straighten", tip="Measure with the typed points")
                            rl_clear = button("Clear all", icon="clear", tip="Remove all measurements")
                        rl_list = ui.row().classes("items-center").style("gap:4px;flex-wrap:wrap")
                with pane("probe"), ui.element("div").classes("gf-group"):
                    with ui.element("div").classes("gf-group-title"):
                        ui.icon("location_searching").style("font-size:14px")
                        ui.label("Probe")
                    with ui.element("div").classes("gf-group-body").style("display:flex;flex-direction:column;gap:3px"):
                        with ui.row().classes("no-wrap items-center").style("gap:6px"):
                            pr_kind = ui.toggle(p3.KINDS, value="point")\
                                .props("dense no-caps unelevated size=sm toggle-color=primary")\
                                .style("font-size:11px")\
                                .tooltip("Point: the field there (interpolated; gas too). Sphere / Box: mean, min "
                                         "and max over the cells inside that the view shows (Hide gas and "
                                         "Threshold apply)")
                            pr_pick = ui.button(icon="ads_click").props("flat dense round size=sm")\
                                .tooltip("Place probes by clicking in the view (on: highlighted; a box takes two "
                                         "clicks, its corners). A click hits the first visible thing: a slice, a "
                                         "surface or the first cell above the minimum opacity; to reach inside "
                                         "the pool, turn on a slice or a clip and click on it. Key I: on / off; "
                                         "right-click or Esc: stop picking")
                        pr_in = []
                        pr_rows = []
                        for k in "AB":
                            with ui.row().classes("no-wrap items-center").style("gap:4px") as row:
                                ui.label(k).classes("gf-muted").style("font-size:11px;width:10px")
                                pr_in.append(text_input("", placeholder="x, y, z [mm]"))
                            pr_rows.append(row)
                        pr_rows[1].set_visibility(False)
                        with ui.row().classes("no-wrap items-center").style("gap:4px") as pr_rrow:
                            ui.label("Radius [mm]").classes("gf-muted").style("font-size:11px")
                            pr_r = text_input(str(p.get("v3_pr_r") or "0.25"), width="70px")
                        pr_rrow.set_visibility(False)
                        pr_follow = ui.switch("Move with the beam", value=bool(p.get("v3_pr_follow"))).props("dense")\
                            .tooltip("The probe travels along z with the beam (from where it is at the time "
                                     "shown when you place it; it stops when the laser goes off), e.g. a point "
                                     "0.5 mm behind the beam")
                        with ui.row().classes("no-wrap items-center").style("gap:4px"):
                            pr_add = button("Add probe", icon="add", tip="A probe at the typed point(s)")
                            pr_csv = button("CSV", icon="download", tip="The probes' values at every frame")
                            pr_clear = button("Clear all", icon="clear", tip="Remove all probes")
                        with ui.row().classes("no-wrap items-center").style("gap:6px"):
                            ui.label("Regions show").classes("gf-muted").style("font-size:11px")
                            pr_stat = ui.toggle(p3.STATS, value=p.get("v3_pr_stat") if p.get("v3_pr_stat") in p3.STATS
                                                else "mean")\
                                .props("dense no-caps unelevated size=sm toggle-color=primary").style("font-size:11px")\
                                .tooltip("The statistic of a sphere / box in its label and the plot (the plot's "
                                         "light band: min to max)")
                        pr_list = ui.row().classes("items-center").style("gap:4px;flex-wrap:wrap")
                        ui.html(f"<div id='gfv-pp-{cid}' class='gfv-pp'></div>", sanitize=False).classes("w-full")
                        pr_info = ui.label("").classes("gf-muted").style("font-size:11px;overflow-wrap:anywhere")
                        ui.label("Values of the shown field. Preload frames (Animate) to follow them over time; "
                                 "click the plot to go to that time.").classes("gf-muted").style("font-size:10.5px")
                with pane("streams"), group("Streamlines (Stream Tracer)", "air", classes="w-full"):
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
                    with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
                        ui.label("Laser ray paths").style("font-weight:600;font-size:12px")
                        r_go = button("Show rays", icon="flare",
                                      tip="The ray paths gpuFV wrote at this time (rayPaths.vtk: ray tracing, MELTING "
                                          "HS_rayPathSpacing > 0), coloured by the power each ray carries. They "
                                          "replace the streamlines and follow the time; with Surfaces › Metal surface "
                                          "they show over the keyhole.")
                        ui.label("Launched within").classes("gf-muted")
                        r_rad = ui.slider(min=0, max=1, step=0.005, value=0).props("dense label")\
                            .style("width:160px").tooltip(
                                "Only the rays launched within this distance of the beam axis [mm]. Default: the beam's "
                                "core, the rays launched with at least 1/e (37 %) of the strongest ray's power")
                        r_rlbl = ui.label("").classes("gf-mono").style("font-size:11px")
                        r_core = button("Core", icon="filter_center_focus",
                                        tip="Back to the default: the rays launched with >= 1/e of the strongest "
                                            "ray's power")
                        r_all = button("All", icon="blur_on", tip="Every ray in the file")
                        ui.label("Colour, opacity and animation as above; Clear removes them. More rays per mm: "
                                 "a smaller MELTING HS_rayPathSpacing in new runs.")\
                            .classes("gf-muted").style("font-size:11px")
                with pane("play"), group("Play over time", "play_circle", classes="w-full"):
                    with ui.row().classes("items-center no-wrap").style("gap:8px;flex-wrap:wrap"):
                        ui.label("From").classes("gf-muted")
                        pt0 = ui.select(tnames, value=p.get("v3_from") if p.get("v3_from") in tnames else tnames[0])\
                            .props("dense outlined options-dense").classes("gf-input").style("width:110px")
                        ui.label("to").classes("gf-muted")
                        pt1 = ui.select(tnames, value=p.get("v3_to") if p.get("v3_to") in tnames else tnames[-1])\
                            .props("dense outlined options-dense").classes("gf-input").style("width:110px")
                        time_sels += [pt0, pt1]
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
                            pint = ui.switch("Interpolate between writes", value=bool(p.get("v3_interp")))\
                                .props("dense")\
                                .tooltip("Time runs continuously (at this speed, a mean write interval per frame) "
                                         "and each picture mixes the two neighbouring writes linearly in time; a cell "
                                         "shown in one write only fades in or out")
                            pfollow = ui.switch("Follow the beam", value=bool(p.get("v3_follow", True)))\
                                .props("dense")\
                                .tooltip("While interpolating, the region around the beam moves with it between the "
                                         "writes, so the melt pool travels instead of fading out at one place and in "
                                         "at the next; parts far from the beam are not moved. Stops when the laser "
                                         "goes off")
                            pfollow.bind_visibility_from(pint, "value")
                    pctl.set_visibility(False)
        pctl.move(left_slot)

    def pick_pane(key: str | None) -> None:
        """Shows one tool's pane (None: none, the view takes the width); the choice is kept like the others."""
        key = key if key in panes else None
        p["v3_tab"] = key
        if key:
            p["v3_tab_last"] = key
        for k, el in panes.items():
            el.set_visibility(k == key)
        panel.set_visibility(key is not None)
        if key == "probe":                    # the plot takes the pane's width once it shows
            ui.timer(0.1, lambda: ui.run_javascript(f"window.gfVolume && gfVolume.redraw('{cid}')"), once=True)
        for k, b in [*tools.items(), ("", pane_btn)]:
            if k == key or (not k and key):
                b.classes(add="sel")
            else:
                b.classes(remove="sel")
    pick_pane(p.get("v3_tab", "opacity"))

    # thr / xnames / xr: the threshold, the extra fields (B: clip by value, A: contour colours) and their ranges
    # the shown bytes were built with
    state: dict[str, Any] = {"loaded": False, "vrange": None, "log": False, "gen": 0, "player": False,
                             "thr": None, "xnames": [None, None], "xr": [None, None], "sync": False,
                             "want": {"vc": str(vcs.get("field") or ""), "cby": str(p.get("v3_cby") or "")}}
    prog = {"done": 0, "total": 0, "busy": False, "cancel": threading.Event()}
    # contours: the first one is the older single iso-surface (its saved value, switch and opacity)
    saved_c = p.get("v3_contours")
    contours: list[dict[str, Any]] = [dict(c) for c in saved_c if isinstance(c, dict)][:vo.MAX_CONTOURS] \
        if isinstance(saved_c, list) else []
    if not contours:
        contours.append({"on": bool(p.get("v3_iso_on")), "value": str(p.get("v3_iso") or ""), "colour": "",
                         "alpha": float(p.get("v3_iso_a", 0.85))})
    conds: list[dict[str, Any]] = [dict(c) for c in ths.get("conds") or [] if isinstance(c, dict)]
    measures: list[dict[str, Any]] = []         # ruler: the last few measurements (vo.make_measure)
    ruler: dict[str, Any] = {"pts": []}         # the points picked so far of the next one
    # probes: their definitions, their values at the shown times (state["names"]: one time, or the frames), the
    # field / gas / threshold those were read with, the box corner picked so far, and whether clicks place probes
    probes: list[p3.Probe] = []
    pseries: list[p3.Series] = []
    pstate: dict[str, Any] = {"next": 1, "pts": [], "busy": False, "pick": False}

    def js(code: str) -> None:
        ui.run_javascript(code)

    def fields_for(tname: str) -> list[str]:
        fl = scalar_fields_in(case / tname)
        pref = [f for f in ctx.cfg.get("preview.fields", []) if f in fl]
        # plus the derived fields of the case's pipeline (Results › Filters & pipeline) available at this time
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
        o.update(contours=vo.contour_list(contours, unit), contourBy=bool(state["xnames"][1]),
                 cstops=COLORMAPS[ccm_sel.value], ifaceOn=bool(if_sw.value), ifaceA=float(if_a.value),
                 vclip=vclip_opts(unit), pick=pick_on[0] or pstate["pick"], rulerP=ruler["pts"] + pstate["pts"],
                 rulerDrag=pick_on[0] and rl_kind.value == "radius",
                 rulers=[{"lines": m["lines"], "marks": m["marks"], "at": m["at"],
                          "label": f"{k + 1}: {vo.measure_label(m)}"} for k, m in enumerate(measures)])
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
        p.update(v3_contours=contours, v3_if_on=bool(if_sw.value), v3_if_a=float(if_a.value), v3_ccm=ccm_sel.value,
                 v3_cby=cby_sel.value or "",
                 v3_vclip={"on": bool(vc_on.value), "keep": vc_keep.value, "field": vc_field.value or "",
                           "value": vc_in.value, "a": float(vc_a.value)})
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
        cby_colourbar()
        mark()

    # -- filters: clip by value, contours, threshold, ruler ----------------------------------------------------
    def funit(name: str) -> str:
        return derived.unit(name, derived.load(case), UNITS)

    def cby_colourbar() -> None:
        """The colour bar of the field the contours are coloured by (its range in the shown volume)."""
        name, r = state["xnames"][1], state["xr"][1]
        if not name or r is None:
            cby_bar.content = ""
            return
        stops = COLORMAPS[ccm_sel.value]
        grad = ", ".join(f"{c} {100 * i / (len(stops) - 1):.0f}%" for i, c in enumerate(stops))
        cby_bar.content = (f"<div style='height:8px;border-radius:2px;background:linear-gradient(90deg, {grad})'></div>"
                           f"<div style='display:flex;justify-content:space-between;font-size:10.5px' class='gf-muted'>"
                           f"<span>{r[0]:.4g}</span><span>{name} {funit(name)}</span><span>{r[1]:.4g}</span></div>")

    def xnames_now() -> list[str | None]:
        """The extra fields the filters need in the volume: [clip field (B), contour colour field (A)]."""
        f = f_sel.value
        b = vc_field.value if vc_on.value and vc_field.value and vc_field.value != f else None
        a = cby_sel.value if cby_sel.value and cby_sel.value != f else None
        return [b, a]

    def thr_now() -> dict[str, Any] | None:
        return vo.threshold_spec(bool(thr_sw.value), thr_reg.value, conds, thr_comb.value)

    def vc_range() -> tuple[float, float, bool] | None:
        """(low, high, log) of the field that clips, as in the shown volume, or None (not built yet)."""
        if vc_field.value and vc_field.value != f_sel.value:
            r = state["xr"][0] if state["xnames"][0] == vc_field.value else None
            return None if r is None else (r[0], r[1], False)
        vr = state["vrange"]
        return None if vr is None else (vr[0], vr[1], state["log"])

    def vclip_opts(unit) -> dict[str, Any] | None:
        v, r = num(vc_in.value), vc_range()
        if not vc_on.value or v is None or r is None:
            return None
        other = bool(vc_field.value and vc_field.value != f_sel.value)
        u = float(vo.to_unit(v, r[0], r[1])) if other else unit(v)
        return {"u": min(max(u, -1.0), 2.0), "ch": 2 if other else 0,
                "side": 1 if vc_keep.value == "above" else -1, "a": float(vc_a.value)}

    def vc_from_slider(e) -> None:
        r = vc_range()
        if state["sync"] or r is None:
            return
        vc_in.value = f"{vo.from_unit(float(e.value), *r):.5g}"
        push_opts()

    def vc_sync(_=None) -> None:
        """The slider (and unit) follow the typed value."""
        r, v = vc_range(), num(vc_in.value)
        name = vc_field.value if vc_field.value and vc_field.value != f_sel.value else f_sel.value
        vc_unit.text = funit(name or "")
        if r is not None and v is not None:
            state["sync"] = True
            try:
                vc_pos.value = float(min(max(vo.to_unit(v, *r), 0.0), 1.0))
            finally:
                state["sync"] = False
        push_opts()

    def refilter(_=None) -> None:
        """A filter that changes the bytes (threshold, the field that clips or colours the contours): rebuild
        what is shown, the frames too when they are loaded."""
        save_thr()
        mark()
        if thr_now() == state["thr"] and xnames_now() == state["xnames"]:
            vc_sync()
            return
        ui.timer(0.01, preload if state["player"] else load, once=True)

    def save_thr() -> None:
        p["v3_thr"] = {"on": bool(thr_sw.value), "region": thr_reg.value, "combine": thr_comb.value,
                       "conds": [dict(c) for c in conds]}

    def draw_conds() -> None:
        thr_box.clear()
        flist = fields_for(t_sel.value) + list(derived.COORDS)
        with thr_box:
            for c in conds:
                with ui.row().classes("no-wrap items-center").style("gap:3px"):
                    fo = flist if not c.get("field") or c["field"] in flist else flist + [c["field"]]
                    fs = ui.select(fo, value=c.get("field") or None).props("dense outlined options-dense")\
                        .classes("gf-input").style("width:96px").tooltip("Field, or x / y / z [mm]")
                    op = ui.select(list(derived.COND_OPS), value=c.get("op") if c.get("op") in derived.COND_OPS
                                   else ">").props("dense outlined options-dense").classes("gf-input")\
                        .style("width:58px")
                    v1 = text_input(str(c.get("value", "")), placeholder="value", width="50px")
                    v2 = text_input(str(c.get("value2", "")), placeholder="and", width="50px")
                    v2.set_visibility(op.value == "between")
                    rm = ui.button(icon="close").props("flat dense round size=xs").tooltip("Remove this condition")
                fs.on_value_change(lambda e, c=c: c.__setitem__("field", e.value))
                op.on_value_change(lambda e, c=c, w=v2: (c.__setitem__("op", e.value),
                                                         w.set_visibility(e.value == "between")))
                for key, w in (("value", v1), ("value2", v2)):
                    w.on_value_change(lambda e, c=c, key=key: c.__setitem__(key, e.value))
                    w.on("keydown.enter", refilter)
                rm.on_click(lambda c=c: (conds.remove(c), draw_conds(), refilter()))

    def add_cond() -> None:
        fl = fields_for(t_sel.value)
        f = "alpha.phase1" if "alpha.phase1" in fl else (fl[0] if fl else "x")
        conds.append({"field": f, "op": ">", "value": "0.5" if f == "alpha.phase1" else "", "value2": ""})
        draw_conds()

    def draw_contours() -> None:
        cont_box.clear()
        with cont_box:
            for c in contours:
                with ui.row().classes("no-wrap items-center").style("gap:3px"):
                    sw = ui.switch(value=bool(c.get("on"))).props("dense").tooltip("Show this contour")
                    vin = text_input(str(c.get("value") or ""), placeholder="value", width="64px")
                    col = ui.color_input(value=str(c.get("colour") or ""), placeholder="auto", preview=True)\
                        .props("dense outlined hide-bottom-space").classes("gf-input").style("width:112px")\
                        .tooltip("Colour of this contour; empty: the colour map at its value")
                    sa = ui.slider(min=0.05, max=1.0, step=0.05, value=float(c.get("alpha", 0.85)))\
                        .props("dense").style("width:52px").tooltip("Opacity of this contour")
                    rm = ui.button(icon="close").props("flat dense round size=xs").tooltip("Remove this contour")
                sw.on_value_change(lambda e, c=c: (c.__setitem__("on", bool(e.value)), push_opts()))
                vin.on_value_change(lambda e, c=c: c.__setitem__("value", e.value))

                def typed(_=None, c=c, sw=sw) -> None:          # a value typed: the contour shows
                    if num(c.get("value")) is not None and not sw.value:
                        sw.value = True                          # pushes
                    else:
                        push_opts()
                vin.on("keydown.enter", typed)
                vin.on("blur", typed)
                col.on_value_change(lambda e, c=c: (c.__setitem__("colour", str(e.value or "")), push_opts()))
                sa.on_value_change(lambda e, c=c: (c.__setitem__("alpha", float(e.value)), push_opts()))
                rm.on_click(lambda c=c: remove_contour(c))

    def remove_contour(c: dict[str, Any]) -> None:
        contours.remove(c)
        if not contours:
            contours.append({"on": False, "value": "", "colour": "", "alpha": 0.85})
        draw_contours()
        push_opts()

    def add_contour(value: str = "") -> bool:
        if len(contours) >= vo.MAX_CONTOURS:
            ui.notify(f"At most {vo.MAX_CONTOURS} contours at once.", type="warning")
            return False
        contours.append({"on": bool(value), "value": value, "colour": "",
                         "alpha": float(contours[-1].get("alpha", 0.85)) if contours else 0.85})
        draw_contours()
        push_opts()
        return True

    # ruler
    def show_measures() -> None:
        measure_list(rl_list, [(f"{k + 1}: {vo.measure_label(m)}", vo.measure_label(m, names="xyz"))
                               for k, m in enumerate(measures)], remove_measure)

    def add_measure(pts: list[list[float]], normal: list[float] | None = None) -> None:
        m = vo.make_measure(rl_kind.value, pts, normal)
        if m is None:
            ui.notify("The three points are on one line: no circle goes through them. Pick them along the arc."
                      if rl_kind.value == "arc" else "The two points are the same.", type="warning")
        else:
            measures.append(m)
            del measures[:-10]
        push_opts()
        show_measures()

    def remove_measure(k: int) -> None:
        # the view first: show_measures deletes the clicked x, and NiceGUI then refuses JavaScript from its handler
        if 0 <= k < len(measures):
            del measures[k]
        push_opts()
        show_measures()

    def pt_text(pt: list[float]) -> str:
        return ", ".join(f"{x:.5g}" for x in pt)

    async def on_pick(e) -> None:
        a = e.args if isinstance(e.args, dict) else {}
        if a.get("cid") != cid:
            return
        if a.get("stop"):                     # a right-click (no drag) while picking
            stop_picking()
            return
        pt = a.get("p")
        if not isinstance(pt, list) or len(pt) != 3:
            ui.notify("Nothing visible under the pointer.", type="info")
            return
        pt = [float(x) for x in pt]
        if pstate["pick"]:                    # clicks place probes (the ruler's picking is off then)
            await probe_pick(pt)
            return
        q, nv = a.get("q"), a.get("n")
        if rl_kind.value == "radius":         # a drag: the centre (p), the edge (q), the view direction (n)
            if not (isinstance(q, list) and len(q) == 3 and isinstance(nv, list) and len(nv) == 3):
                return
            q = [float(x) for x in q]
            rl_in[0].value, rl_in[1].value = pt_text(pt), pt_text(q)
            ruler["pts"] = []
            add_measure([pt, q], [float(x) for x in nv])
            return
        pts = ruler["pts"] + [pt]
        for k, inp in enumerate(rl_in):
            inp.value = pt_text(pts[k]) if k < len(pts) else ""
        if len(pts) < vo.RULER_POINTS[rl_kind.value]:
            ruler["pts"] = pts
            push_opts()
        else:
            ruler["pts"] = []
            add_measure(pts)

    def measure_typed() -> None:
        n = vo.RULER_POINTS[rl_kind.value]
        pts = [vo.parse_point(inp.value) for inp in rl_in[:n]]
        if any(q is None for q in pts):
            ui.notify(f"Type {'both' if n == 2 else 'all three'} points as x, y, z in mm.", type="warning")
            return
        ruler["pts"] = []
        add_measure(pts)

    def on_kind(e) -> None:
        rl_rows[2].set_visibility(e.value == "arc")
        ruler["pts"] = []
        push_opts()

    def clear_measures() -> None:
        measures.clear()
        ruler["pts"] = []
        for inp in rl_in:
            inp.value = ""
        push_opts()
        show_measures()

    # probes
    def t_off() -> float | None:
        if "t_off" not in pstate:
            pstate["t_off"] = beam_off()
        return pstate["t_off"]

    def cell_vols() -> np.ndarray:
        if pstate.get("vols") is None:
            pstate["vols"] = g.cell_volumes().reshape(-1)
        return pstate["vols"]

    def probe_dz(pr: p3.Probe, t: Any) -> float:
        d = p3.shifts(pr, [float(t)], beam_z, t_off())
        return d[0] if d else 0.0

    def probe_values(t: str, raw: np.ndarray, hidden: np.ndarray | None,
                     items: list[p3.Probe] | None = None) -> dict[int, dict[str, Any]]:
        """Each probe's value(s) at time t from the field as the view reads it there (raw, hidden), by probe id;
        called per frame where the frame is read anyway."""
        return {pr.id: p3.measure(g, pr, raw, hidden, probe_dz(pr, t), scale, cell_vols())
                for pr in (items if items is not None else list(probes))}

    def set_series(names: list[str], rows: list[dict[int, dict[str, Any]]]) -> None:
        """The probes' values at the shown times (one, or the frames); a probe added meanwhile is measured now."""
        state["names"] = list(names)
        times = [float(n) for n in names]
        pseries.clear()
        missing = []
        for pr in probes:
            if rows and all(pr.id in r for r in rows):
                pseries.append(p3.Series(pr, times, [r[pr.id] for r in rows], p3.shifts(pr, times, beam_z, t_off())))
            else:
                missing.append(pr)
        push_probes()
        for pr in missing:
            ui.timer(0.01, functools.partial(measure_new, pr), once=True)

    async def measure_new(pr: p3.Probe) -> None:
        """One probe at the shown times (reads the field again at each)."""
        names = list(state.get("names") or [])
        if not state["loaded"] or not names or "pread" not in state:
            push_probes()
            return
        field, hide, thr = state["pread"]
        pr_info.text = f"Measuring P{pr.id} at {len(names)} time{'s' if len(names) > 1 else ''} ..."

        def one(t: str) -> dict[str, Any]:
            raw, hidden, _ = read_masked(t, field, hide, thr)
            return p3.measure(g, pr, raw, hidden, probe_dz(pr, t), scale, cell_vols())

        def work() -> list[dict[str, Any]]:
            cell_vols(), t_off()                 # made once here, not in each thread
            return list(vo.map_frames(one, names))
        try:
            rows = await run.io_bound(work)
        except (OSError, FieldFormatError, ValueError) as e:
            pr_info.text = f"P{pr.id}: {e}"
            return
        pr_info.text = ""
        if pr not in probes or state.get("names") != names or any(s.probe is pr for s in pseries):
            return                                       # removed, or the view was rebuilt (and measured it)
        times = [float(n) for n in names]
        pseries.append(p3.Series(pr, times, rows, p3.shifts(pr, times, beam_z, t_off())))
        pseries.sort(key=lambda s: s.probe.id)
        push_probes()

    def push_probes() -> None:
        """The probes' markers, labels and plot in the view (JavaScript first: the chips are rebuilt after)."""
        pal, dark = SERIES["light"], SERIES["dark"]
        items = []
        for s in pseries:
            k = (s.probe.id - 1) % len(pal)
            items.append({**s.js(pal[k]), "colourDark": dark[k]})
        data = {"times": [float(n) for n in state.get("names") or []], "unit": state.get("unit", ""),
                "field": (state.get("pread") or ("",))[0], "stat": pr_stat.value, "items": items}
        p["v3_pr_stat"] = pr_stat.value
        if state["loaded"]:
            js(f"window.gfVolume && gfVolume.probes('{cid}', {json.dumps(data)})")
        measure_list(pr_list, [(f"P{pr.id} {p3.KINDS[pr.kind].lower()}", pr.label()) for pr in probes],
                     remove_probe)
        mark()

    def remove_probe(k: int) -> None:
        if 0 <= k < len(probes):
            gone = probes.pop(k)
            pseries[:] = [s for s in pseries if s.probe is not gone]
        push_probes()

    def clear_probes() -> None:
        probes.clear()
        pseries.clear()
        pstate["pts"] = []
        for inp in pr_in:
            inp.value = ""
        push_opts()
        push_probes()

    async def current_time() -> float:
        """The time shown: the playback's (between writes too), else the chosen time."""
        if state["player"]:
            try:
                st = await ui.run_javascript(f"return gfVolume.state('{cid}')", timeout=5)
                if isinstance(st, dict) and st.get("t") is not None:
                    return float(st["t"])
            except Exception:            # no answer: the chosen time
                pass
        return float(t_sel.value)

    async def add_probe(kind: str, a: list[float], b: list[float] | None = None) -> None:
        if len(probes) >= p3.MAX_PROBES:
            ui.notify(f"At most {p3.MAX_PROBES} probes at once: remove one first.", type="warning")
            return
        follow, ref = bool(pr_follow.value), None
        if follow:
            ref = beam_z(await current_time())
            if ref is None:
                ui.notify("No beam position (heat-source keys) in system/fvSolution: the probe stays put.",
                          type="info")
        try:
            pr = p3.Probe(kind, a, b=b, r=num(pr_r.value) if kind == "sphere" else None, follow=follow,
                          ref_z=ref, id=pstate["next"])
        except ValueError as e:
            ui.notify(f"Probe: {e}.", type="warning")
            return
        pstate["next"] += 1
        probes.append(pr)
        p.update(v3_pr_r=pr_r.value, v3_pr_follow=follow)
        push_probes()
        await measure_new(pr)

    async def probe_typed() -> None:
        kind = pr_kind.value
        a = vo.parse_point(pr_in[0].value)
        b = vo.parse_point(pr_in[1].value) if kind == "box" else None
        if a is None or (kind == "box" and b is None):
            ui.notify("Type " + ("both corners" if kind == "box" else "the point") + " as x, y, z in mm.",
                      type="warning")
            return
        pstate["pts"] = []
        await add_probe(kind, a, b)

    async def probe_pick(pt: list[float]) -> None:
        kind = pr_kind.value
        if kind != "box":
            pr_in[0].value = pt_text(pt)
            await add_probe(kind, pt)
            return
        pts = pstate["pts"] + [pt]
        for k, inp in enumerate(pr_in):
            inp.value = pt_text(pts[k]) if k < len(pts) else ""
        pstate["pts"] = pts if len(pts) < 2 else []
        push_opts()
        if len(pts) == 2:
            await add_probe("box", pts[0], pts[1])

    def on_probe_kind(e) -> None:
        pr_rows[1].set_visibility(e.value == "box")
        pr_rrow.set_visibility(e.value == "sphere")
        pstate["pts"] = []
        push_opts()

    def probe_csv() -> None:
        if not pseries:
            ui.notify("No probe values yet.", type="info")
            return
        field = (state.get("pread") or ("",))[0]
        text = p3.csv_text(pseries, field, state.get("unit", ""), comment=f"{case.name}, 3-D view probes;")
        ui.download(text.encode(), f"{case.name}_probes_{field}.csv")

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
        wz = window_z()
        if wz is not None and lo[2] < wz < hi[2]:        # an active-window segment computes the plate up to here
            lines.append({"lo": [lo[0], lo[1], wz], "hi": [hi[0], hi[1], wz], "key": "window", "colour": "--gf-accent",
                          "fallback": "#2a78d6", "alpha": 0.9})
        bz = beam_z(tname)
        if bz is not None and lo[2] <= bz <= hi[2]:
            bx_ = beam_x()
            x = bx_ if bx_ is not None and lo[0] <= bx_ <= hi[0] else 0.5 * (lo[0] + hi[0])
            lines.append({"lo": [x, lo[1], bz], "hi": [x, hi[1], bz], "key": "beam", "colour": "--gf-beam",
                          "fallback": "#eb6834", "alpha": 1.0})
        return lines

    def window_z() -> float | None:
        """The z end [mm] of the active-window segment running now (tools/active_window.py), else None."""
        p = ctx.proc
        if p is None or not p.window or not aw.is_active(case):
            return None
        cur = aw.parse(aw.read_log(case)).current()
        return None if cur is None or cur.full or cur.z_end_mm is None else cur.z_end_mm * scale / 1e3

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

    def beam_off() -> float | None:
        """When the laser goes off [s] (power ramped down or the beam out of the domain; None: on until endTime):
        interpolated playback stops following the beam there."""
        from ..adapter.cooling import laser_off_case
        try:
            return laser_off_case(case).t_off
        except Exception:            # unreadable dictionaries: follow the beam to the end
            return None

    def read_masked(tname: str, field: str, hide: bool, thr: dict[str, Any] | None = None):
        """(values, hidden cells or None, note) of one time; hidden: gas (Hide gas) and the cells outside the
        threshold (its conditions read at this time)."""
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
        if thr:
            try:
                keep = vo.threshold_keep(case, tname, thr, derived.load(case), g.n_cells)
            except (OSError, FieldFormatError, ValueError) as e:
                raise ValueError(f"threshold at t = {tname} s: {e}") from e
            hidden = ~keep if hidden is None else (hidden | ~keep)
        return raw, hidden, note

    def read_extras(tname: str, names: list[str | None]) -> list[np.ndarray | None]:
        out = []
        for n in names:
            if n is None:
                out.append(None)
                continue
            x = derived.read_field_any(case / tname / n, n_cells=g.n_cells).scalar(g.n_cells)
            if x.size != g.n_cells:
                raise ValueError(f"{n}: {x.size} values for {g.n_cells} cells")
            out.append(x)
        return out

    def shown_range(x: np.ndarray, hidden: np.ndarray | None) -> tuple[float, float] | None:
        v = x if hidden is None else x[~hidden]
        v = v[np.isfinite(v)]
        return charts.data_range(v) if v.size else None

    def build(tname: str, field: str, hide: bool, rng: list[float] | None, log: bool,
              thr: dict[str, Any] | None = None, xnames: list[str | None] | None = None):
        t0 = time.perf_counter()
        raw, hidden, note = read_masked(tname, field, hide, thr)
        vis = raw if hidden is None else raw[~hidden]
        dmin, dmax = charts.data_range(vis)
        vmin, vmax = (float(rng[0]), float(rng[1])) if rng else charts.shown_range(field, dmin, dmax)
        extra = []
        for x in read_extras(tname, xnames or [None, None]):
            r = None if x is None else (shown_range(x, hidden) or (0.0, 1.0))
            extra.append(None if x is None else (x, *r))
        vol = vo.build_volume(g, raw, vmin=vmin, vmax=vmax, hidden=hidden, scale=scale, flip=flip, log=log,
                              extra=extra)
        vol.gz = vo.gzip_bytes(vol.data)                 # sent packed (the browser unpacks it)
        return vol, (dmin, dmax), time.perf_counter() - t0, note, probe_values(tname, raw, hidden)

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
        thr, xnames = thr_now(), xnames_now()
        try:
            vol, drange, secs, note, prows = await run.io_bound(build, tname, field, bool(gas_sw.value),
                                                                p.get("v3_range"), bool(log_sw.value), thr, xnames)
        except (OSError, FieldFormatError, ValueError) as e:
            msg.text = f"Not available: {e}"
            return
        if mine != state["gen"]:
            return
        state.update(vrange=(vol.vmin, vol.vmax), log=vol.log, thr=thr, xnames=xnames,
                     xr=vol.extra if vol.nch == 4 else [None, None])
        state["unit"] = derived.unit(field, derived.load(case), UNITS)
        thr_info.text = (f"{vol.visible:,} of {g.n_cells:,} cells kept ({100 * vol.visible / g.n_cells:.1f} %"
                         f"{', gas hidden too' if gas_sw.value else ''})." if thr else "")
        vmin_in.value, vmax_in.value = f"{vol.vmin:.6g}", f"{vol.vmax:.6g}"
        tok = _stash(vol.gz, gz=True)
        hdr = vo.header(vol, flip=flip, lines=overlay_lines(vol, tname))
        try:
            r = await ui.run_javascript(f"return gfVolume.load('{cid}', '/gpufv_volume/{tok}', {json.dumps(hdr)})",
                                        timeout=60)
        except Exception as e:
            msg.text = f"3-D view failed in the browser: {e}"
            return
        state["loaded"] = True
        state.update(pread=(field, bool(gas_sw.value), thr))
        set_series([tname], [prows])
        vc_sync()
        msg.text = "No cell matches the threshold." if thr and vol.visible == 0 else ""
        nx, ny, nz = vol.shape
        info.text = (f"{field} at t = {tname} s: {nx} × {ny} × {nz} = {g.n_cells:,} cells, {vol.visible:,} shown"
                     f"{' (gas hidden)' if gas_sw.value else ''}; data range of the shown cells "
                     f"{drange[0]:.5g} … {drange[1]:.5g} {state['unit']}; volume {fbytes(len(vol.data))} "
                     f"({fbytes(len(vol.gz))} sent), built in "
                     f"{secs * 1e3:.0f} ms, download {r.get('fetch_ms', '?')} ms, GPU upload "
                     f"{r.get('upload_ms', '?')} ms." + note)

    def refresh_fields() -> None:
        fl = fields_for(t_sel.value)
        f_sel.set_options(fl, value=p.get("v3_field") if p.get("v3_field") in fl else (fl[0] if fl else None))
        # the fields that can clip or colour the contours (the saved choice the first time)
        for sel, key, none in ((vc_field, "vc", "Shown field"), (cby_sel, "cby", "Own colours")):
            want = sel.value or state["want"].pop(key, "")
            sel.set_options({"": none, **{f: f for f in fl}}, value=want if want in fl else "")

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
        draw_conds()

        async def again() -> None:
            await load()
            if s_state["on"]:                # streamlines / ray paths follow the time
                await (show_rays() if s_state.get("kind") == "rays" else trace_streams())
        ui.timer(0.01, again, once=True)

    def build_frames(names: list[str], field: str, hide: bool, rng: list[float] | None, log: bool,
                     thr: dict[str, Any] | None = None, xnames: list[str | None] | None = None):
        """All the chosen times as one byte string (one colour range: the user's, else min/max over all frames;
        the extra fields: min/max over all frames). Also the cells kept per frame."""
        n, cancel = len(names), prog["cancel"]
        xnames = xnames or [None, None]
        has_x = any(xnames)
        prog.update(done=0, total=n if rng and not has_x else 2 * n)
        pmin = np.inf
        vmin, vmax = (float(rng[0]), float(rng[1])) if rng else (np.inf, -np.inf)
        xr: list[Any] = [None, None]

        def scan(t: str):
            """One frame's shown range, smallest positive value and the extra fields' ranges (first pass)."""
            raw, hidden, _ = read_masked(t, field, hide, thr)
            lohi, pos = None, np.inf
            if not rng:
                vis = raw if hidden is None else raw[~hidden]
                if vis.size:
                    lohi = charts.data_range(vis)
                if log and np.any(vis > 0):          # the smallest positive value, for a log range
                    pos = float(vis[vis > 0].min())
            xs = [None if x is None else shown_range(x, hidden) for x in read_extras(t, xnames)]
            prog["done"] += 1
            return lohi, pos, xs

        if not rng or has_x:
            for res in vo.map_frames(scan, names, cancel):
                if res is None:
                    return None
                lohi, pos, xs = res
                if lohi is not None:
                    vmin, vmax = min(vmin, lohi[0]), max(vmax, lohi[1])
                pmin = min(pmin, pos)
                for k, r in enumerate(xs):
                    if r is not None:
                        xr[k] = r if xr[k] is None else (min(xr[k][0], r[0]), max(xr[k][1], r[1]))
        if not np.isfinite(vmin) or not np.isfinite(vmax):      # nothing shown in any frame
            vmin, vmax = 0.0, 1.0
        if log:
            vmin, vmax = vo.log_range(vmin, vmax, [pmin] if np.isfinite(pmin) else None)
        xr = [None if x is None else (xr[k] or (0.0, 1.0)) for k, x in enumerate(xnames)]

        def frame(t: str):
            """One frame's bytes, cells kept and probe values (second pass; the probes from what is read anyway)."""
            raw, hidden, _ = read_masked(t, field, hide, thr)
            extra = [None if x is None else (x, *xr[k]) for k, x in enumerate(read_extras(t, xnames))]
            data = vo.quantise(raw, vmin, vmax, hidden, log, extra)
            ok = np.isfinite(raw) if hidden is None else np.isfinite(raw) & ~hidden
            prog["done"] += 1
            return data, int(np.count_nonzero(ok)), probe_values(t, raw, hidden)

        gz, kept, prows = vo.Gzipper(), [], []      # packed as they are made: the download is the slow part
        for res in vo.map_frames(frame, names, cancel):
            if res is None:
                return None
            gz.add(res[0])
            kept.append(res[1])
            prows.append(res[2])
        z = np.zeros(g.n_cells)
        geo = vo.build_volume(g, z, vmin=vmin, vmax=vmax, scale=scale, flip=flip, log=log,
                              extra=[None if r is None else (z, *r) for r in xr])
        raw_size = gz.raw
        return gz.done(), raw_size, geo, kept, prows

    async def preload() -> None:
        field = f_sel.value
        if not field or prog["busy"]:
            return
        i0, i1 = tnames.index(pt0.value), tnames.index(pt1.value)
        chosen = tnames[min(i0, i1):max(i0, i1) + 1]
        thr, xnames = thr_now(), xnames_now()
        pipe = derived.load(case)
        try:
            need = list(dict.fromkeys([field, *vo.threshold_fields(thr, pipe), *(x for x in xnames if x)]))
        except ValueError as e:
            pstatus.text = f"Threshold: {e}"
            return
        # times without a field (e.g. 0/ has only the initial fields, no epsilon1) are skipped, not fatal
        have = None
        for f in need:
            s = {n for _, n in derived.times_with(case, f, pipe)}       # written or derived
            have = s if have is None else have & s
        missing = [t for t in chosen if t not in have]
        chosen = [t for t in chosen if t not in missing]
        what = field if len(need) == 1 else "one of " + ", ".join(need)
        if not chosen:
            pstatus.text = f"{what[0].upper() + what[1:]} is not written at any of the chosen times."
            return
        names, every = vo.pick_frames(chosen, int(pevery.value or 1), vo.n_channels(xnames) * g.n_cells)
        p.update(v3_from=pt0.value, v3_to=pt1.value, v3_every=int(pevery.value or 1))
        note = f" (every {every}: the frames must fit in {fbytes(vo.FRAMES_CAP)})" \
            if every > int(pevery.value or 1) else ""
        if missing:
            note += (f"; skipped {len(missing)} time{'s' if len(missing) > 1 else ''} without {what}: "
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
                                     bool(log_sw.value), thr, xnames)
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
        data, raw_size, geo, kept, prows = res
        tok = _stash(data, gz=True)
        bx = beam_x()
        lines = [ln for ln in overlay_lines(geo, names[0]) if ln["key"] != "beam"]
        hdr = vo.header(geo, flip=flip, lines=lines, times=[float(t) for t in names],
                        beam_z=[beam_z(t) for t in names],
                        beam_x=bx if bx is not None and geo.lo[0] <= bx <= geo.hi[0] else 0.5 * (geo.lo[0] + geo.hi[0]),
                        fps=int(pfps.value), loop=bool(ploop.value), interp=bool(pint.value),
                        follow=bool(pfollow.value), beam_off=beam_off(),
                        kept=kept if thr else None)
        try:
            r = await ui.run_javascript(f"return gfVolume.frames('{cid}', '/gpufv_volume/{tok}', {json.dumps(hdr)})",
                                        timeout=180)
        except Exception as e:
            pstatus.text = f"Playback failed in the browser: {e}"
            return
        state.update(loaded=True, player=True, vrange=(geo.vmin, geo.vmax), log=geo.log, thr=thr, xnames=xnames,
                     xr=geo.extra if geo.nch == 4 else [None, None],
                     unit=derived.unit(field, derived.load(case), UNITS))
        vmin_in.value, vmax_in.value = f"{geo.vmin:.6g}", f"{geo.vmax:.6g}"
        state.update(pread=(field, bool(gas_sw.value), thr))
        set_series(names, prows)
        vc_sync()
        pctl.set_visibility(True)
        mark()
        thr_info.text = (f"{min(kept):,} … {max(kept):,} of {g.n_cells:,} cells kept per frame"
                         f"{' (gas hidden too)' if gas_sw.value else ''}." if thr else "")
        pstatus.text = (f"{len(names)} frames ({fbytes(raw_size)}, {fbytes(len(data))} sent, download "
                        f"{r.get('ms', '?')} ms) · colours "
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
        s_state.update(on=True, kind="streams")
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

    # the rays of the shown write (read once per time) and the launch radius: the user's [mm], else the core's
    rays: dict[str, Any] = {"t": None, "rp": None, "user": None, "core": 0.0, "rmax": 0.0, "setting": False}

    async def show_rays() -> None:
        if s_state["busy"]:
            return
        if not state["loaded"]:
            await load()
        s_state["busy"] = True
        r_go.disable()
        try:
            rp = await run.io_bound(raypaths.read, case / t_sel.value)
        except (OSError, raypaths.RayPathsError) as e:
            s_status.text = f"Ray paths at t = {t_sel.value} s not readable: {e}"
            return
        finally:
            s_state["busy"] = False
            r_go.enable()
        if rp is None or not rp.rays:
            s_status.text = (f"No ray paths at t = {t_sel.value} s: gpuFV writes rayPaths.vtk at each write with ray "
                             f"tracing (HS_model rayTracing) and MELTING HS_rayPathSpacing > 0 (gpuFV laser-rays).")
            js(f"window.gfVolume && gfVolume.clearStreams('{cid}')")
            rays.update(t=None, rp=None)
            s_state.update(on=True, kind="rays")       # keep following the time: later writes may have them
            return
        rmax, core = float(raypaths.launch_radius(rp).max()) * 1e3, raypaths.core_radius(rp) * 1e3
        rays.update(t=t_sel.value, rp=rp, rmax=rmax, core=core)
        rays["setting"] = True
        r_rad.props(f"max={rmax * 1.001:.4g} step={max(rmax / 200, 1e-4):.2g}")
        r_rad.value = round(min(rays["user"] if rays["user"] is not None else core, rmax * 1.001), 4)
        rays["setting"] = False
        await draw_rays()

    async def draw_rays() -> None:
        rp = rays["rp"]
        if rp is None:
            return
        radius = float(r_rad.value or 0.0)
        sub = raypaths.within(rp, radius / 1e3)
        pmax = float(np.nanmax(rp.power)) if rp.power is not None else None
        r_rlbl.text = f"{radius:.3g} mm" + (" (core)" if rays["user"] is None else "")
        if not sub.rays:
            js(f"window.gfVolume && gfVolume.clearStreams('{cid}')")
            s_status.text = f"No ray launched within {radius:.3g} mm of the beam axis at t = {rays['t']} s."
            s_state.update(on=True, kind="rays")
            return
        L = raypaths.to_lines(sub, scale=scale, crange=(0.0, pmax) if pmax else None)   # colours as for all rays
        sm, sm_all = raypaths.summary(sub), raypaths.summary(rp)
        tok = _stash(L.verts.tobytes())
        try:
            await ui.run_javascript(f"return gfVolume.streams('{cid}', '/gpufv_volume/{tok}', "
                                    f"{json.dumps({'tref': L.tref})})", timeout=60)
        except Exception as e:
            s_status.text = f"Ray paths failed in the browser: {e}"
            return
        s_state.update(on=True, kind="rays")
        push_opts()
        stream_bar(L.cmin, L.cmax, "W" if rp.power is not None else "hit no.")
        of = f" (of {rp.traced:,} rays traced)" if rp.traced else ""
        share = (f", {sm.launched / sm_all.launched:.0%} of the file's launch power" if sm_all.launched > 0 else "")
        s_status.text = (f"{sm.rays} of {sm_all.rays} ray paths{of} at t = {rays['t']} s, launched within "
                         f"{radius:.3g} mm of the beam axis{share} ({L.n_points:,} points, {sm.hits:,} metal hits): "
                         f"{sm.left} left the domain, {sm.stopped} stopped by the reflection / power / step limits"
                         + (f"; they carry {sm.launched:.4g} W at launch, {sm.escaped:.4g} W leave the domain"
                            if rp.power is not None else "")
                         + ". A sample of the launch grid (HS_rayPathSpacing): the totals are the sample's, not the "
                           "beam's (Monitors › Beam absorption).")
        mark()

    async def set_radius(v: float | None) -> None:
        """v [mm]: the user's radius; None: back to the core."""
        rays["user"] = v
        if rays["rp"] is None:
            return
        rays["setting"] = True
        r_rad.value = round(min(v if v is not None else rays["core"], rays["rmax"] * 1.001), 4)
        rays["setting"] = False
        if not s_state["busy"]:
            await draw_rays()

    async def on_radius(e) -> None:
        if rays["setting"] or rays["rp"] is None:
            return
        v = e.args if isinstance(e.args, (int, float)) else r_rad.value
        await set_radius(float(v))

    def clear_streams() -> None:
        s_state.update(on=False, kind=None)
        s_status.text = ""
        s_cbar.content = ""
        js(f"window.gfVolume && gfVolume.clearStreams('{cid}')")
        mark()

    marked: dict[str, bool] = {}

    def mark() -> None:
        """A dot on the ribbon button of each tool that is on (its pane may be closed)."""
        on = {"surfaces": bool(if_sw.value) or any(c.get("on") and num(c.get("value")) is not None for c in contours),
              "slices": any(s[0].value for s in slices.values()),
              "clip": bool(vc_on.value) or any(c[0].value for c in clips.values()),
              "threshold": bool(thr_sw.value),
              "streams": bool(s_state["on"]),
              "ruler": bool(measures) or pick_on[0],
              "probe": bool(probes) or pstate["pick"],
              "play": bool(state["player"]),
              "range": bool(log_sw.value),
              "show": not s_vol.value or not all(w.value for w in shows.values())}
        for k, v in on.items():
            if marked.get(k) != v and k in tools:
                marked[k] = v
                tools[k].classes(add="act") if v else tools[k].classes(remove="act")

    s_go.on_click(trace_streams)
    r_go.on_click(show_rays)
    r_rad.on("change", on_radius)                     # on release, not while dragging
    r_core.on_click(lambda: set_radius(None))
    r_all.on_click(lambda: set_radius(rays["rmax"] * 1.001))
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
    for w in (mode_tg, cm_sel, zero_sw, inv_sw, *shows.values(), min_op, max_op, gamma, dens, if_sw, if_a,
              *(w for c in clips.values() for w in c[:3]), *(w for s in slices.values() for w in s[:2]), sl_a,
              ccm_sel, vc_keep, vc_a):
        w.on_value_change(push_opts)

    def pick_mode(ruler_on: bool, probe_on: bool) -> None:
        """Clicks in the view pick ruler points or place probes (one at a time)."""
        pick_on[0], pstate["pick"] = ruler_on, probe_on
        for b, on in ((rl_pick, ruler_on), (pr_pick, probe_on)):
            b.props("unelevated color=primary" if on else "flat", remove="flat unelevated color")
        if not probe_on:
            pstate["pts"] = []
        push_opts()

    def stop_picking() -> None:
        """Esc or a right-click: no picking, the half-picked ruler points or box corner dropped."""
        ruler["pts"] = []
        pick_mode(False, False)

    def on_key3d(e) -> None:
        """M: the ruler's picking on / off, I: the probe's (each opens its pane), Esc: stop picking."""
        a = e.args if isinstance(e.args, dict) else {}
        if a.get("cid") != cid:
            return
        k = a.get("key")
        if k == "m":
            if not pick_on[0] and p.get("v3_tab") != "ruler":
                pick_pane("ruler")
            pick_mode(not pick_on[0], False)
        elif k == "i":
            if not pstate["pick"] and p.get("v3_tab") != "probe":
                pick_pane("probe")
            pick_mode(False, not pstate["pick"])
        elif k == "esc":
            stop_picking()

    ui.on("gfv_key", on_key3d)
    rl_pick.on_click(lambda: pick_mode(not pick_on[0], False))
    pr_pick.on_click(lambda: pick_mode(False, not pstate["pick"]))
    pr_kind.on_value_change(on_probe_kind)
    pr_add.on_click(probe_typed)
    pr_clear.on_click(clear_probes)
    pr_csv.on_click(probe_csv)
    pr_stat.on_value_change(lambda _: push_probes())
    # filters
    draw_contours()
    draw_conds()
    c_add.on_click(lambda: add_contour())
    for w in (vc_on, vc_field, cby_sel, thr_sw, thr_reg, thr_comb):
        w.on_value_change(refilter)
    vc_pos.on_value_change(vc_from_slider)
    vc_in.on("keydown.enter", vc_sync)
    vc_in.on("blur", vc_sync)
    thr_add.on_click(add_cond)
    thr_apply.on_click(refilter)
    rl_kind.on_value_change(on_kind)
    rl_add.on_click(measure_typed)
    rl_clear.on_click(clear_measures)
    ui.on("gfv_pick", on_pick)
    pint.on_value_change(lambda e: (p.__setitem__("v3_interp", bool(e.value)),
                                    js(f"gfVolume.interp('{cid}', {str(bool(e.value)).lower()})")))
    pfollow.on_value_change(lambda e: (p.__setitem__("v3_follow", bool(e.value)),
                                       js(f"gfVolume.follow('{cid}', {str(bool(e.value)).lower()})")))

    def material(key: str) -> float | None:
        from ..adapter.foamdict import FoamDict
        try:
            return FoamDict.from_file(case / "constant" / "physicalProperties.phase1").get_float(key)
        except (OSError, ValueError):
            return None

    def iso_preset(key: str) -> None:
        """A contour at Ts / Tl: in the first row while it is empty, else one more (or the one at that value)."""
        v = material(key)
        if v is None:
            ui.notify(f"{key} not found in constant/physicalProperties.phase1", type="warning")
            return
        same = [c for c in contours if num(c.get("value")) == v]
        if same:
            same[0]["on"] = True
        elif not str(contours[0].get("value") or "").strip():
            contours[0].update(value=f"{v:g}", on=True)
        elif not add_contour(f"{v:g}"):
            return
        draw_contours()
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
    mark()
    ui.timer(0.2, load, once=True)
