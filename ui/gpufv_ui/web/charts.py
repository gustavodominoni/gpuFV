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


def heatmap_options(dark: bool, xs: list[float], ys: list[float], z: list[list[float]], *, x_name: str, y_name: str,
                    vmin: float, vmax: float, cmap: list[str], invert_y: bool, unit: str, field: str,
                    grid_px: tuple[int, int], x_edges: list[float] | None = None,
                    y_edges: list[float] | None = None) -> dict[str, Any]:
    """z[row][col] with rows along ys and columns along xs (cell centres, mm).

    With x_edges/y_edges (len(xs) + 1, len(ys) + 1 cell edges) each cell is
    a rectangle at its true position on value axes, so graded cells keep
    their sizes; without them, a category heatmap (all cells the same size).

    Values are clamped to [vmin, vmax] before drawing, so cells outside the
    range show the end colours and never disappear; the tooltip shows the
    true value. The colour-bar handles fire 'datarangeselected' on release
    (realtime off): the view then redraws with that range as [vmin, vmax]."""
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
        # one rectangle per cell between its edges (+0.6 px: no hairline gaps between neighbours)
        series = {"type": "custom", "data": data, "encode": {"x": [6, 7], "y": [8, 9]}, "progressive": 0,
                  ":renderItem": ("(params, api) => { const a = api.coord([api.value(6), api.value(8)]); "
                                  "const b = api.coord([api.value(7), api.value(9)]); "
                                  "return {type: 'rect', shape: {x: Math.min(a[0], b[0]), y: Math.min(a[1], b[1]), "
                                  "width: Math.abs(b[0] - a[0]) + 0.6, height: Math.abs(b[1] - a[1]) + 0.6}, "
                                  "style: api.style()}; }"),
                  "emphasis": {"itemStyle": {"borderColor": c["ink"], "borderWidth": 1}}}
    else:
        xlab = [f"{x:.3f}" for x in xs]
        ylab = [f"{y:.3f}" for y in ys]
        x_axis = {"type": "category", "data": xlab, "name": x_name, "nameLocation": "middle", "nameGap": 26, **axis,
                  "axisLabel": {**axis["axisLabel"], "interval": max(0, len(xlab) // 8 - 1)}}
        y_axis = {"type": "category", "data": ylab, "name": y_name, "nameLocation": "middle", "nameGap": 48,
                  "inverse": invert_y, **axis,
                  "axisLabel": {**axis["axisLabel"], "interval": max(0, len(ylab) // 6 - 1)}}
        series = {"type": "heatmap", "data": data, "progressive": 0, "emphasis": {"itemStyle": {
            "borderColor": c["ink"], "borderWidth": 1}}}
    return {
        "animation": False,
        "backgroundColor": "transparent",
        "textStyle": {"fontFamily": FONT, "fontSize": 11, "color": c["ink2"]},
        "grid": {"left": 64, "top": 18, "width": w, "height": h},
        "tooltip": {"confine": True, "backgroundColor": c["tooltip_bg"], "borderColor": c["tooltip_border"],
                    "textStyle": {"color": c["ink"], "fontSize": 11, "fontFamily": MONO},
                    ":formatter": (f"p => '{xa} = ' + p.value[3] + ' mm<br>{ya} = ' + p.value[4] + ' mm<br>"
                                   f"{field} = ' + (" + NUM_FMT + f")(p.value[5]) + ' {unit}'"
                                   f" + (p.value[5] > {vmax!r} ? ' (▲ above max)' : "
                                   f"(p.value[5] < {vmin!r} ? ' (▼ below min)' : ''))")},
        "xAxis": x_axis,
        "yAxis": y_axis,
        "visualMap": {"type": "continuous", "dimension": 2, "min": vmin, "max": vmax, "calculable": True,
                      "realtime": False,
                      "orient": "vertical", "left": 64 + w + 18, "top": 18, "itemHeight": max(80, h - 40),
                      "itemWidth": 12, "inRange": {"color": cmap}, "textStyle": {"color": c["ink2"], "fontSize": 10.5},
                      "text": [("▲ " if cl.above else "") + f"{vmax:.4g} {unit}",
                               ("▼ " if cl.below else "") + f"{vmin:.4g} {unit}"],
                      "precision": 4},
        "series": [series],
    }
