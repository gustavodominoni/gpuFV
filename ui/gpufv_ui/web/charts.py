"""ECharts option builders: CFD-style monitor plots (thin lines, recessive
grid, log residual axis, crosshair tooltip, zoom) and field heatmaps."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .theme import CHART, FONT, MONO, SERIES

NUM_FMT = ("v => (v === null || v === undefined || isNaN(v)) ? '–' : "
           "((Math.abs(v) !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e5)) ? v.toExponential(3) : "
           "Number(v.toPrecision(5)).toString())")
LOG_TICK = "v => v.toExponential(0)"
# colour-bar label: up to 6 significant digits, no trailing zeros
LABEL_FMT = ("v => (v === null || v === undefined || isNaN(v)) ? '-' : "
             "((Math.abs(v) !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e7)) ? "
             "Number(v.toPrecision(6)).toExponential().replace('e+', 'e') : Number(v.toPrecision(6)).toString())")


def colors(dark: bool) -> list[str]:
    return SERIES["dark" if dark else "light"]


def chrome(dark: bool) -> dict[str, str]:
    return CHART["dark" if dark else "light"]


def decimate(points: Sequence[Any], n: int) -> list[Any]:
    if len(points) <= n:
        return list(points)
    stride = math.ceil(len(points) / n)
    out = list(points[::stride])
    if out[-1] is not points[-1]:
        out.append(points[-1])
    return out


def clean(v: float | None, log: bool = False) -> float | None:
    if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    if log and v <= 0:
        return None
    return v


def line_options(dark: bool, series: list[tuple[str, list[list[float | None]]]], *, x_name: str, y_name: str,
                 y_log: bool = False, slots: list[int] | None = None, zoom: bool = True, legend: bool = True,
                 step: bool = False, y_min: float | None = None, y_max: float | None = None,
                 area: bool = False) -> dict[str, Any]:
    c = chrome(dark)
    pal = colors(dark)
    axis_common = {
        "axisLine": {"lineStyle": {"color": c["axis"]}},
        "axisTick": {"lineStyle": {"color": c["axis"]}},
        "axisLabel": {"color": c["muted"], "fontSize": 10.5, "fontFamily": FONT},
        "nameTextStyle": {"color": c["ink2"], "fontSize": 11, "fontFamily": FONT},
        "splitLine": {"show": True, "lineStyle": {"color": c["grid"], "width": 1}},
    }
    y_axis: dict[str, Any] = {"type": "log" if y_log else "value", "name": y_name, "nameLocation": "middle",
                              "nameGap": 50, "scale": not y_log, **axis_common}
    y_axis["axisLabel"] = dict(axis_common["axisLabel"])
    y_axis["axisLabel"][":formatter"] = LOG_TICK if y_log else NUM_FMT
    if y_log:
        y_axis["minorSplitLine"] = {"show": False}
        y_axis["logBase"] = 10
    if y_min is not None:
        y_axis["min"] = y_min
    if y_max is not None:
        y_axis["max"] = y_max
    x_axis = {"type": "value", "name": x_name, "nameLocation": "middle", "nameGap": 24, "scale": True, **axis_common}
    x_axis["axisLabel"] = dict(axis_common["axisLabel"])
    x_axis["axisLabel"][":formatter"] = NUM_FMT
    ser = []
    for k, (name, data) in enumerate(series):
        slot = slots[k] if slots and k < len(slots) else k
        s: dict[str, Any] = {
            "type": "line", "name": name, "data": data, "showSymbol": len(data) <= 40, "symbolSize": 6,
            "lineStyle": {"width": 1.5}, "color": pal[slot % len(pal)], "sampling": "lttb",
            "emphasis": {"focus": "series", "lineStyle": {"width": 2}}, "connectNulls": False,
        }
        if step:
            s["step"] = "end"
        if area:
            s["areaStyle"] = {"opacity": 0.12}
        ser.append(s)
    opts: dict[str, Any] = {
        "animation": False,
        "backgroundColor": "transparent",
        "textStyle": {"fontFamily": FONT, "fontSize": 11, "color": c["ink2"]},
        "grid": {"left": 66, "right": 16, "top": 30 if legend else 12, "bottom": 52 if zoom else 34},
        "tooltip": {
            "trigger": "axis", "confine": True,
            "axisPointer": {"type": "cross", "lineStyle": {"color": c["muted"], "type": "dashed"},
                            "crossStyle": {"color": c["muted"]}, "label": {"backgroundColor": c["ink2"],
                                                                           ":formatter": "p => (" + NUM_FMT + ")(p.value)"}},
            "backgroundColor": c["tooltip_bg"], "borderColor": c["tooltip_border"], "borderWidth": 1,
            "textStyle": {"color": c["ink"], "fontSize": 11, "fontFamily": MONO},
            ":valueFormatter": NUM_FMT,
        },
        "xAxis": x_axis,
        "yAxis": y_axis,
        "series": ser,
    }
    if legend:
        opts["legend"] = {"type": "scroll", "top": 4, "left": 66, "right": 10, "icon": "roundRect", "itemWidth": 14,
                          "itemHeight": 3, "itemGap": 14, "pageIconSize": 9,
                          "pageTextStyle": {"color": c["muted"], "fontSize": 10},
                          "textStyle": {"color": c["ink2"], "fontSize": 11}, "inactiveColor": c["axis"]}
    if zoom:
        opts["dataZoom"] = [
            {"type": "inside", "xAxisIndex": 0, "filterMode": "none"},
            {"type": "slider", "xAxisIndex": 0, "height": 14, "bottom": 4, "filterMode": "none",
             "borderColor": c["axis"], "fillerColor": "rgba(57,135,229,0.15)", "textStyle": {"color": c["muted"],
                                                                                                "fontSize": 10},
             "dataBackground": {"lineStyle": {"color": c["axis"]}, "areaStyle": {"color": c["grid"]}},
             "handleSize": "80%", "showDetail": False},
        ]
    return opts


def multi_axis_options(dark: bool, series: list[tuple[str, list[list[float | None]], str, str]], *, x_name: str,
                       normalised: bool = False) -> dict[str, Any]:
    """Several quantities on one time axis. series = [(name, [[x, y], ...], unit, axis key)]. Series with the same
    axis key share a y axis; each axis is named and coloured like its (first) line and sits left, right, then
    alternately outwards. `normalised`: one shared 0..1 axis (the caller scales each series to its min..max)."""
    c = chrome(dark)
    pal = colors(dark)
    keys: list[str] = []
    for s in series:
        if s[3] not in keys:
            keys.append(s[3])
    n_axes = 1 if normalised else max(1, len(keys))
    left = [k for k in range(n_axes) if k % 2 == 0]
    right = [k for k in range(n_axes) if k % 2 == 1]
    opts = line_options(dark, [(n, d) for n, d, _, _ in series], x_name=x_name, y_name="", zoom=True)
    base = opts["yAxis"]
    y_axes = []
    for a in range(n_axes):
        slot = next((k for k, s in enumerate(series) if not normalised and s[3] == keys[a]), 0) % len(pal)
        ax = {**base, "scale": True, "position": "left" if a % 2 == 0 else "right", "splitLine": {
            "show": a == 0, "lineStyle": {"color": c["grid"], "width": 1}}}
        ax["offset"] = 58 * ((left.index(a) if a in left else right.index(a)))
        if normalised:
            ax.update(name="normalised (each series: min → 0, max → 1)", min=0, max=1)
        else:
            names = [s[0] for s in series if s[3] == keys[a]]
            unit = next(s[2] for s in series if s[3] == keys[a])
            label = names[0] if len(names) == 1 else keys[a]
            ax["name"] = f"{label} [{unit}]" if unit and unit != "-" else label
            ys = [p[1] for s in series if s[3] == keys[a] for p in s[1]
                  if len(p) > 1 and isinstance(p[1], (int, float)) and math.isfinite(p[1])]
            if ys and max(ys) - min(ys) <= 1e-9 * max(abs(max(ys)), abs(min(ys)), 1e-300):
                v0 = float(ys[0])            # a constant series: a tight range instead of ECharts' wide padding
                pad = max(abs(v0) * 0.05, 1e-6)
                ax["min"], ax["max"] = v0 - pad, v0 + pad
            ax["nameTextStyle"] = {**base["nameTextStyle"], "color": pal[slot]}
            ax["axisLine"] = {"show": True, "lineStyle": {"color": pal[slot]}}
        ax["nameGap"] = 46
        y_axes.append(ax)
    for k, s in enumerate(opts["series"]):
        s["yAxisIndex"] = 0 if normalised else keys.index(series[k][3])
        s["showSymbol"] = len(s["data"]) <= 60
    opts["yAxis"] = y_axes
    opts["grid"]["left"] = 66 + 58 * max(0, len(left) - 1)
    opts["grid"]["right"] = 16 + 66 * len(right)
    opts["legend"]["left"] = opts["grid"]["left"]
    return opts


def sections_options(dark: bool, series: list[tuple[str, list[list[float] | None], str | None, bool]], *,
                     box: tuple[int, int]) -> dict[str, Any]:
    """Cross-section outlines at equal scale: X [mm] across, depth [mm] down. series: (name, points with None
    between segments, colour (None: the palette's next), dashed). box: the chart's (width, height) in px."""
    pal = colors(dark)
    opts = line_options(dark, [(n, d) for n, d, _, _ in series], x_name="X (centred) [mm]", y_name="Depth [mm]",
                        zoom=False)
    pts = [p for _, d, _, _ in series for p in d if p]
    half = max((abs(p[0]) for p in pts), default=1.0) * 1.08
    depth = max((p[1] for p in pts), default=1.0) * 1.05
    g = opts["grid"]
    g["bottom"] = 40
    iw, ih = max(box[0] - g["left"] - g["right"], 50), max(box[1] - g["top"] - g["bottom"], 50)
    s = max(2 * half / iw, depth / ih)                     # mm per pixel, the same on both axes
    ends = {"showMinLabel": False, "showMaxLabel": False}  # the exact (unround) range ends
    opts["xAxis"].update(min=round(-s * iw / 2, 4), max=round(s * iw / 2, 4), scale=False, nameGap=26)
    opts["xAxis"]["axisLabel"].update(ends)
    opts["yAxis"].update(min=0, max=round(s * ih, 4), inverse=True, scale=False, nameGap=40)
    opts["yAxis"]["axisLabel"].update(showMaxLabel=False)
    k = 0
    for ser, (_, _, col, dashed) in zip(opts["series"], series):
        if col is None:
            col = pal[[1, 0, 3, 4, 5, 6, 7][k % 7] % len(pal)]
            k += 1
        ser.update(showSymbol=False, sampling=None, connectNulls=False, color=col)
        ser["lineStyle"] = {"width": 1.8, "type": "dashed"} if dashed else {"width": 1.6}
    opts["tooltip"] = {"show": False}
    return opts


def section_options(dark: bool, sim: list[list[float] | None], exp: list[list[float]], *, box: tuple[int, int],
                    sim_name: str = "simulation", exp_name: str = "experiment") -> dict[str, Any]:
    """One simulated outline and the experimental contour (dashed)."""
    pal = colors(dark)
    return sections_options(dark, [(sim_name, sim, pal[1 % len(pal)], False), (exp_name, exp, pal[2 % len(pal)], True)],
                            box=box)


@dataclass
class Clamped:
    """A value array clamped to a colour range [lo, hi] (ParaView-style
    "rescale to custom range": outside values take the end colours)."""
    values: np.ndarray
    lo: float
    hi: float
    below: int
    above: int


def clamp_range(values: Any, lo: float, hi: float) -> Clamped:
    a = np.asarray(values, dtype=float)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("colour range must be finite")
    if hi <= lo:
        hi = lo + (abs(lo) * 1e-6 or 1e-12)
    fin = np.isfinite(a)
    below = int(np.count_nonzero(fin & (a < lo)))
    above = int(np.count_nonzero(fin & (a > hi)))
    return Clamped(np.where(fin, np.clip(a, lo, hi), np.nan), lo, hi, below, above)


def data_range(values: Any) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    fin = a[np.isfinite(a)]
    if fin.size == 0:
        return 0.0, 1.0
    lo, hi = float(fin.min()), float(fin.max())
    return (lo, hi) if hi > lo else (lo, lo + (abs(lo) * 1e-6 or 1e-12))


# Signed fields whose sign matters (dsigmadT: > 0 inward Marangoni flow): the data range is centred on 0, so a
# diverging colour map puts its middle colour at 0
ZERO_CENTRED = frozenset({"dsigmadT"})


def shown_range(field: str | None, lo: float, hi: float) -> tuple[float, float]:
    """The colour range of the data range lo..hi: ±max(|lo|, |hi|) for a ZERO_CENTRED field with both signs."""
    if field in ZERO_CENTRED and lo < 0 < hi:
        m = max(-lo, hi)
        return -m, m
    return lo, hi


# hovered cell / selection outline: a white line on a black halo, visible on every colour map and theme
HILITE, HALO = "#ffffff", "rgba(0,0,0,0.85)"
RENDER_CELL = ("(params, api) => { if (!isFinite(api.value(5))) return; const a = api.coord([api.value(6), api.value(8)]); "
               "const b = api.coord([api.value(7), api.value(9)]); const col = api.visual('color'); "
               "return {type: 'rect', shape: {x: Math.min(a[0], b[0]), y: Math.min(a[1], b[1]), "
               "width: Math.abs(b[0] - a[0]) + 0.6, height: Math.abs(b[1] - a[1]) + 0.6}, style: {fill: col}, "
               "emphasis: {z2: 100, style: {fill: col, stroke: '" + HILITE + "', lineWidth: 1.5, shadowBlur: 4, "
               "shadowColor: '" + HALO + "'}}}; }")


def heatmap_options(dark: bool, xs: list[float], ys: list[float], z: list[list[float]], *, x_name: str, y_name: str,
                    vmin: float, vmax: float, cmap: list[str], invert_y: bool, unit: str, field: str,
                    grid_px: tuple[int, int], x_edges: list[float] | None = None,
                    y_edges: list[float] | None = None, zoom: dict[str, list[float]] | None = None,
                    pan_zoom: bool = True, select: bool = False,
                    outline: tuple[tuple[float, float], tuple[float, float]] | None = None,
                    outline_solid: bool = True, marker: tuple[float, float] | None = None,
                    marker_solid: bool = True, beam: bool = False) -> dict[str, Any]:
    """z[row][col] with rows along ys and columns along xs (cell centres, mm).

    With x_edges/y_edges (len(xs) + 1, len(ys) + 1 cell edges) each cell is
    a rectangle at its true position on value axes, so graded cells keep
    their sizes; without them, a category heatmap (all cells the same size).

    Values are clamped to [vmin, vmax] before drawing, so cells outside the
    range show the end colours and never disappear; the tooltip shows the
    true value. The colour-bar handles fire 'datarangeselected' on release
    (realtime off): the view then redraws with that range as [vmin, vmax].

    pan_zoom: wheel zoom and drag-to-pan on both axes (dataZoom 'inside', ids
    'dzx'/'dzy'); zoom = {"x": [start %, end %], "y": [...]} restores a window.
    select: a rect brush (the view takes the brush cursor; drag-to-pan off).
    outline = ((h0, h1), (v0, v1)) in axis units: a selection box drawn on
    top (dashed when outline_solid is False: the plane is outside its depth).
    marker = (h, v) in axis units: the picked cell (a ring; dashed when the slice is not the cell's layer).
    beam: an empty line series named 'beam' that the playback controller moves with the beam (see playback.js)."""
    c = chrome(dark)
    raw = np.asarray(z, dtype=float)
    cl = clamp_range(raw, vmin, vmax)
    vmin, vmax = cl.lo, cl.hi
    sized = x_edges is not None and y_edges is not None
    if sized and (len(x_edges) != raw.shape[1] + 1 or len(y_edges) != raw.shape[0] + 1):
        raise ValueError("heatmap: edges must have one more value than the cells")
    data = []
    for j in range(raw.shape[0]):
        for i in range(raw.shape[1]):
            v = raw[j, i]
            if math.isfinite(v):
                row = [i, j, float(f"{cl.values[j, i]:.6g}"), round(xs[i], 4), round(ys[j], 4), float(f"{v:.6g}")]
                if sized:      # 6..9: the cell's edges
                    row += [float(x_edges[i]), float(x_edges[i + 1]), float(y_edges[j]), float(y_edges[j + 1])]
                data.append(row)
    xa, ya = x_name.split(" ")[0], y_name.split(" ")[0]
    w, h = grid_px
    axis = {"axisLine": {"lineStyle": {"color": c["axis"]}}, "axisTick": {"lineStyle": {"color": c["axis"]}},
            "axisLabel": {"color": c["muted"], "fontSize": 10.5}, "nameTextStyle": {"color": c["ink2"], "fontSize": 11},
            "splitArea": {"show": False}}
    if sized:
        x_axis = {"type": "value", "min": float(min(x_edges[0], x_edges[-1])),
                  "max": float(max(x_edges[0], x_edges[-1])), "name": x_name, "nameLocation": "middle",
                  "nameGap": 26, **axis, "splitLine": {"show": False}}
        y_axis = {"type": "value", "min": float(min(y_edges[0], y_edges[-1])),
                  "max": float(max(y_edges[0], y_edges[-1])), "name": y_name, "nameLocation": "middle",
                  "nameGap": 48, "inverse": invert_y, **axis, "splitLine": {"show": False}}
        # one rectangle per cell between its edges (+0.6 px: no hairline gaps between neighbours); the hover
        # outline is the element's own emphasis state (series-level emphasis is ignored by custom series),
        # raised above its neighbours; clip: zoomed-out cells never cover the axes
        series = {"type": "custom", "data": data, "encode": {"x": [6, 7], "y": [8, 9]}, "progressive": 0,
                  "clip": True, ":renderItem": RENDER_CELL, "emphasis": {"focus": "none"}}
    else:
        xlab = [f"{x:.3f}" for x in xs]
        ylab = [f"{y:.3f}" for y in ys]
        x_axis = {"type": "category", "data": xlab, "name": x_name, "nameLocation": "middle", "nameGap": 26, **axis,
                  "axisLabel": {**axis["axisLabel"], "interval": max(0, len(xlab) // 8 - 1)}}
        y_axis = {"type": "category", "data": ylab, "name": y_name, "nameLocation": "middle", "nameGap": 48,
                  "inverse": invert_y, **axis,
                  "axisLabel": {**axis["axisLabel"], "interval": max(0, len(ylab) // 6 - 1)}}
        series = {"type": "heatmap", "data": data, "progressive": 0, "emphasis": {"itemStyle": {
            "borderColor": HILITE, "borderWidth": 1.5, "shadowBlur": 4, "shadowColor": HALO}}}
    up, down = ("▲ " if cl.above else ""), ("▼ " if cl.below else "")
    xu = x_name.split("[")[-1].rstrip("]") if "[" in x_name else "mm"
    yu = y_name.split("[")[-1].rstrip("]") if "[" in y_name else "mm"
    opts: dict[str, Any] = {
        "animation": False,
        "backgroundColor": "transparent",
        "textStyle": {"fontFamily": FONT, "fontSize": 11, "color": c["ink2"]},
        "grid": {"left": 64, "top": 18, "width": w, "height": h},
        "tooltip": {"confine": True, "backgroundColor": c["tooltip_bg"], "borderColor": c["tooltip_border"],
                    "textStyle": {"color": c["ink"], "fontSize": 11, "fontFamily": MONO},
                    ":formatter": (f"p => '{xa} = ' + p.value[3] + ' {xu}  (i ' + p.value[0] + ')<br>{ya} = ' + "
                                   f"p.value[4] + ' {yu}  (j ' + p.value[1] + ')<br><b>{field} = ' + (" + NUM_FMT
                                   + f")(p.value[5]) + ' {unit}</b>'"
                                   f" + (p.value[5] > {vmax!r} ? ' (▲ above max)' : "
                                   f"(p.value[5] < {vmin!r} ? ' (▼ below min)' : ''))")},
        "xAxis": x_axis,
        "yAxis": y_axis,
        "visualMap": {"type": "continuous", "dimension": 2, "seriesIndex": 0, "min": vmin, "max": vmax,
                      "calculable": True, "realtime": False,
                      "orient": "vertical", "left": 64 + w + 18, "top": 18, "itemHeight": max(80, h - 40),
                      "itemWidth": 12, "inRange": {"color": cmap}, "textStyle": {"color": c["ink2"], "fontSize": 10.5},
                      # one label per end: the handles' own labels (no separate end texts, which doubled them)
                      ":formatter": (f"v => (v >= {vmax!r} ? '{up}' : (v <= {vmin!r} ? '{down}' : '')) + ("
                                     + LABEL_FMT + f")(v) + ' {unit}'"),
                      "precision": 6},
        "series": [series],
    }
    if pan_zoom:
        zx, zy = (zoom or {}).get("x") or [0, 100], (zoom or {}).get("y") or [0, 100]
        opts["dataZoom"] = [{"type": "inside", "id": f"dz{a}", f"{a}AxisIndex": 0, "filterMode": "none",
                             "start": float(r[0]), "end": float(r[1]), "zoomOnMouseWheel": True,
                             "moveOnMouseMove": not select, "moveOnMouseWheel": False, "preventDefaultMouseMove": True}
                            for a, r in (("x", zx), ("y", zy))]
    if select:
        opts["brush"] = {"xAxisIndex": 0, "yAxisIndex": 0, "brushType": "rect", "brushMode": "single",
                         "transformable": False, "removeOnClick": True, "throttleType": "debounce",
                         "throttleDelay": 150, "outOfBrush": {"colorAlpha": 1},
                         "brushStyle": {"borderWidth": 1.5, "color": "rgba(255,255,255,0.18)", "borderColor": HILITE}}
    if outline is not None:
        (h0, h1), (v0, v1) = outline
        ring = [[h0, v0], [h1, v0], [h1, v1], [h0, v1], [h0, v0]]
        for width, color in ((3.5, HALO), (1.5, HILITE)):      # halo below, white line on top
            opts["series"].append({"type": "line", "data": ring, "silent": True, "symbol": "none", "z": 5,
                                   "animation": False, "tooltip": {"show": False}, "clip": True,
                                   "lineStyle": {"width": width, "color": color,
                                                 "type": "solid" if outline_solid else "dashed"}})
    if marker is not None:
        for size, color, width in ((15, HALO, 3.5), (15, HILITE, 1.5)):
            opts["series"].append({"type": "scatter", "name": "picked cell", "data": [[marker[0], marker[1]]],
                                   "silent": True, "symbol": "circle", "symbolSize": size, "z": 6, "animation": False,
                                   "tooltip": {"show": False}, "clip": True,
                                   "itemStyle": {"color": "transparent", "borderColor": color, "borderWidth": width,
                                                 "borderType": "solid" if marker_solid else "dashed"}})
    if beam:
        opts["series"].append({"type": "line", "name": "beam", "data": [], "silent": True, "symbol": "none", "z": 4,
                               "animation": False, "tooltip": {"show": False}, "clip": True,
                               "lineStyle": {"width": 1.5, "color": "#e8590c", "type": "dashed"}})
    return opts


# -- field preview helpers (pure: unit-tested) -------------------------------------------------------
PLANE_AXES = {"xy": ("x", "y", "z"), "zy": ("z", "y", "x"), "zx": ("z", "x", "y")}     # (h, v, normal)
GAS_ALPHA = 1e-6           # alpha.phase1 below this: a gas cell


def is_ratio_field(name: str) -> bool:
    """Fields that are a share of the metal (meaningless in gas): metalBFraction and metalB* (not alpha.metalB)."""
    return name == "metalBFraction" or (name.startswith("metalB") and name != "alpha.metalB")


def mask_gas(values: Any, alpha: Any, field: str, threshold: float = GAS_ALPHA) -> np.ndarray:
    """values with NaN (drawn empty) in the gas cells (alpha < threshold) for a ratio field; else unchanged."""
    v = np.asarray(values, dtype=float)
    if alpha is None or not is_ratio_field(field):
        return v
    a = np.asarray(alpha, dtype=float)
    if a.shape != v.shape:
        raise ValueError(f"alpha.phase1 has {a.size} values for {v.size} cells")
    return np.where(a < threshold, np.nan, v)


def gas_cells(alpha: Any, threshold: float = GAS_ALPHA) -> np.ndarray | None:
    return None if alpha is None else np.asarray(alpha, dtype=float) < threshold


def brush_rect(areas: Any) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """((h0, h1), (v0, v1)) in axis units from an ECharts brushEnd 'areas' list (the last rect), sorted."""
    for a in reversed(areas or []):
        if not isinstance(a, dict):
            continue
        r = a.get("coordRange") or (a.get("coordRanges") or [None])[0]
        try:
            (h0, h1), (v0, v1) = r
            h0, h1, v0, v1 = float(h0), float(h1), float(v0), float(v1)
        except (TypeError, ValueError):
            continue
        return (min(h0, h1), max(h0, h1)), (min(v0, v1), max(v0, v1))
    return None


def snap_to_cells(edges: Any, lo: float, hi: float) -> tuple[float, float] | None:
    """[lo, hi] widened/narrowed to the edges of the cells whose centres are inside (None: no centre inside)."""
    e = np.asarray(edges, dtype=float)
    a, b = np.minimum(e[:-1], e[1:]), np.maximum(e[:-1], e[1:])
    c = (a + b) / 2
    tol = 1e-9 * (float(np.max(b - a)) if e.size > 1 else 1.0)
    ins = (c >= min(lo, hi) - tol) & (c <= max(lo, hi) + tol)
    if not ins.any():
        return None
    return float(a[ins].min()), float(b[ins].max())


def layer_range(edges: Any, index: int) -> tuple[float, float]:
    """The edges of cell `index` along an axis (clamped to the mesh)."""
    e = np.asarray(edges, dtype=float)
    k = min(max(int(index), 0), e.size - 2)
    return float(min(e[k], e[k + 1])), float(max(e[k], e[k + 1]))


def sel_rect(sel: dict[str, Any], plane: str) -> tuple[tuple[float, float], tuple[float, float]]:
    """The in-plane rectangle ((h0, h1), (v0, v1)) of a selection {x, y, z: [lo, hi]} (its projection)."""
    h, v, _ = PLANE_AXES[plane]
    return (float(sel[h][0]), float(sel[h][1])), (float(sel[v][0]), float(sel[v][1]))


def sel_with_rect(sel: dict[str, Any] | None, plane: str, rect: tuple[tuple[float, float], tuple[float, float]],
                  layer: tuple[float, float]) -> dict[str, Any]:
    """A selection with its in-plane rectangle replaced. A new one takes the slice's cell layer as its depth
    (and follows the slice: layer mode); an existing one keeps its depth (and mode)."""
    h, v, n = PLANE_AXES[plane]
    out = dict(sel) if sel else {"layer": True, "plane": plane, n: list(layer)}
    out[h] = sorted(map(float, rect[0]))
    out[v] = sorted(map(float, rect[1]))
    if out.get("layer"):
        out.update(plane=plane)
        out[n] = list(layer)
    return out


def sel_for_plane(sel: dict[str, Any] | None, plane: str) -> dict[str, Any] | None:
    """On a plane change a layer selection becomes a fixed 3-D box (its last layer as the depth range)."""
    if sel and sel.get("layer") and sel.get("plane") != plane:
        return {**sel, "layer": False, "plane": plane}
    return sel


def depth_where(rng: tuple[float, float] | list[float], pos: float) -> str:
    """Where a slice position sits relative to a depth range: 'inside', 'before' or 'after'."""
    lo, hi = min(rng), max(rng)
    tol = 1e-9 * max(1.0, abs(hi - lo))
    return "before" if pos < lo - tol else ("after" if pos > hi + tol else "inside")


def zoom_from_event(args: Any, prev: dict[str, list[float]] | None) -> dict[str, list[float]]:
    """{"x": [start %, end %], "y": [...]} updated from an ECharts 'datazoom' event (batch or single)."""
    out = {k: list(v) for k, v in (prev or {}).items() if k in ("x", "y")}
    items = (args or {}).get("batch") or [args or {}]
    for it in items:
        if not isinstance(it, dict) or it.get("start") is None or it.get("end") is None:
            continue
        key = "y" if "dzy" in str(it.get("dataZoomId", "")) else "x"
        out[key] = [float(it["start"]), float(it["end"])]
    return out


# -- velocity arrows (ParaView "Glyph") on the 2-D slice: pure, unit-tested ----------------------------------
GLYPH_GAS = 0.5            # alpha.phase1 below this: gas (the arrows' phase filter)
GLYPH_PHASES = ("all", "gas", "metal")
GLYPH_TARGET = 22          # arrows along the longer axis by default
GLYPH_MIN_FRAC = 0.03      # no arrow below this share of the largest speed (else a sea of bare heads)
GLYPH_COMPONENTS = {"xy": (0, 1), "zy": (2, 1), "zx": (2, 0)}      # in-plane (horizontal, vertical) vector components


def glyph_components(plane: str) -> tuple[int, int]:
    """Indices of the vector components drawn on the horizontal / vertical axis of a plane."""
    return GLYPH_COMPONENTS[plane]


def glyph_stride(n_h: int, n_v: int, target: int = GLYPH_TARGET) -> int:
    """Every n-th cell so that about `target` arrows lie along the longer axis."""
    return max(1, int(np.ceil(max(int(n_h), int(n_v), 1) / max(1, target))))


@dataclass
class Glyphs:
    series: list[dict[str, Any]]
    n: int                  # arrows drawn
    stride: int
    vmax: float             # largest in-plane speed among the drawn arrows (field units)
    length: float           # arrow length per unit speed (axis units), i.e. the longest arrow = vmax * length


def glyph_series(xs: Any, ys: Any, uh: Any, uv: Any, *, alpha: Any = None, phase: str = "all",
                 stride: int | None = None, scale: float = 1.0, color: str = "#ffffff",
                 outline: str = "rgba(0,0,0,0.75)", cell: tuple[float, float] | None = None) -> Glyphs:
    """Arrows for an in-plane vector on a slice. xs / ys: cell centres (axis units, mm; true centres, so graded
    meshes work); uh / uv: the in-plane components, shape (len(ys), len(xs)) (rows along ys); alpha: alpha.phase1 on the
    same grid for the phase filter ('gas' alpha < 0.5, 'metal' alpha >= 0.5; ignored without alpha).

    The arrows are drawn in the axes' own data space (tail at the cell centre, head at centre + u * length): the
    sign of each component follows the axis, so with an inverted y axis (drawn downwards) a positive v-component
    points down on screen and a negative one points up. Length: an arrow at the 95th percentile of the drawn
    speeds spans 0.9 of the arrow spacing (stride x median cell, or `cell`), longer ones are capped at 1.6 spacings,
    all times `scale` (1 = auto); cells below 3 % of the largest speed get no arrow. stride: every n-th cell
    (default: ~22 along the longer axis). Two silent `lines` series (dark outline below, `color` above) with arrow heads."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    uh, uv = np.asarray(uh, float), np.asarray(uv, float)
    if uh.shape != (ys.size, xs.size) or uv.shape != uh.shape:
        raise ValueError(f"glyphs: components {uh.shape} / {uv.shape} do not fit {ys.size} x {xs.size} cells")
    if phase not in GLYPH_PHASES:
        raise ValueError(f"glyphs: phase must be one of {GLYPH_PHASES}")
    st = int(stride) if stride else glyph_stride(xs.size, ys.size)
    st = max(1, st)
    keep = np.isfinite(uh) & np.isfinite(uv)
    if alpha is not None and phase != "all":
        a = np.asarray(alpha, float)
        if a.shape != uh.shape:
            raise ValueError(f"glyphs: alpha {a.shape} does not fit {uh.shape}")
        keep &= (a < GLYPH_GAS) if phase == "gas" else (a >= GLYPH_GAS)
    jj = np.arange(st // 2, ys.size, st)
    ii = np.arange(st // 2, xs.size, st)
    sel = np.zeros_like(keep)
    sel[np.ix_(jj, ii)] = True
    sel &= keep
    speed = np.hypot(uh, uv)
    vmax = float(speed[keep].max()) if keep.any() else 0.0        # the scale uses every cell of the phase, not the stride
    if cell is None:
        dh = float(np.median(np.abs(np.diff(xs)))) if xs.size > 1 else 1.0
        dv = float(np.median(np.abs(np.diff(ys)))) if ys.size > 1 else 1.0
        cell = (dh, dv)
    unit_cell = 0.5 * (abs(cell[0]) + abs(cell[1])) or 1.0
    rows, cols = np.nonzero(sel & (speed > GLYPH_MIN_FRAC * vmax) & (speed > 0))     # still cells: no arrow
    # a typical arrow (95th percentile of the drawn speeds) spans 0.9 of the arrow spacing; a few fast cells
    # (e.g. one jet cell at 40 m/s) would otherwise shrink every other arrow to a bare head, so they are capped
    ref = float(np.percentile(speed[rows, cols], 95)) if rows.size else 0.0
    spacing = st * unit_cell
    length = (0.9 * spacing / ref) * float(scale) if ref > 0 else 0.0
    cap = 1.6 * spacing * float(scale)
    data = []
    for j, i in zip(rows, cols):
        dh, dv = uh[j, i] * length, uv[j, i] * length
        f = min(1.0, cap / (np.hypot(dh, dv) or 1.0))
        data.append({"coords": [[round(float(xs[i]), 4), round(float(ys[j]), 4)],
                                [round(float(xs[i] + dh * f), 4), round(float(ys[j] + dv * f), 4)]]})
    series = []
    for width, col, head in ((3.4, outline, 8), (1.4, color, 6)):
        series.append({"type": "lines", "name": "arrows", "coordinateSystem": "cartesian2d", "data": data,
                       "silent": True, "z": 3, "animation": False, "tooltip": {"show": False}, "clip": True,
                       "symbol": ["none", "arrow"], "symbolSize": head, "progressive": 0,
                       "lineStyle": {"width": width, "color": col, "opacity": 1}, "itemStyle": {"color": col}})
    return Glyphs(series=series, n=len(data), stride=st, vmax=vmax, length=length)


# -- ruler (Field preview measure mode): pure, unit-tested --------------------------------------------------------
def measure_series(m: dict[str, Any], label: str = "", dark: bool = False) -> list[dict[str, Any]]:
    """Series for one ruler measurement on a slice (adapter.volume.make_measure in the plane's two axes): its
    'lines' white on a dark halo, its 'marks' as dots and the label at 'at'. A measurement still being picked is
    only {'marks': [...]}."""
    out: list[dict[str, Any]] = []
    base = {"name": "ruler", "silent": True, "z": 8, "animation": False, "clip": False, "tooltip": {"show": False}}
    for line in m.get("lines") or []:
        for width, color in ((4.5, HALO), (2, HILITE)):
            out.append({**base, "type": "line", "data": [[float(x), float(y)] for x, y in line], "symbol": "none",
                        "lineStyle": {"width": width, "color": color}})
    marks = [[float(x), float(y)] for x, y in m.get("marks") or []]
    if marks:
        for size, color in ((11, HALO), (7, HILITE)):
            out.append({**base, "type": "scatter", "data": marks, "symbolSize": size, "itemStyle": {"color": color}})
    if label and m.get("at") is not None:
        out += measure_labels([(m["at"], label)], dark)
    return out


LABEL_CHAR_PX, LABEL_H_PX = 6.7, 19        # the ruler labels' size (11 px monospace, padding and border)


def label_offsets(items: Sequence[tuple[Sequence[float], str]], px_per_unit: float,
                  invert_y: bool = False) -> list[float]:
    """Upward pixel shifts that keep the ruler labels (where, text) apart, in order: a label whose box would cover
    one placed before moves up a line at a time. px_per_unit: the chart's scale (the same on both axes; zooming in
    only spreads the labels further)."""
    placed: list[tuple[float, float, float]] = []
    out = []
    for at, text in items:
        x, y = at[0] * px_per_unit, (at[1] if invert_y else -at[1]) * px_per_unit      # screen y points down
        w, dy = len(text) * LABEL_CHAR_PX + 14, 0.0
        while any(abs(x - px) < (w + pw) / 2 and abs(y - dy - py) < LABEL_H_PX for px, py, pw in placed):
            dy += LABEL_H_PX + 2
        placed.append((x, y - dy, w))
        out.append(dy)
    return out


def measure_labels(items: Sequence[tuple[Sequence[float], str]], dark: bool = False,
                   px_per_unit: float | None = None, invert_y: bool = False) -> list[dict[str, Any]]:
    """One series with the labels of all the ruler's measurements, (where, text) each; with the chart's scale,
    labels that would overlap are moved up (label_offsets: ECharts' own shifting did not separate them)."""
    if not items:
        return []
    c = chrome(dark)
    dys = label_offsets(items, px_per_unit, invert_y) if px_per_unit else [0.0] * len(items)
    return [{"name": "ruler", "type": "scatter", "silent": True, "z": 9, "animation": False, "clip": False,
             "tooltip": {"show": False}, "symbolSize": 1,
             "data": [{"value": [float(at[0]), float(at[1])], "label": {"formatter": text, "offset": [0, -dy]}}
                      for (at, text), dy in zip(items, dys)],
             "label": {"show": True, "position": "top", "distance": 8, "color": c["ink"], "fontSize": 11,
                       "fontFamily": MONO, "padding": [3, 6], "backgroundColor": c["tooltip_bg"],
                       "borderColor": c["tooltip_border"], "borderWidth": 1}}]