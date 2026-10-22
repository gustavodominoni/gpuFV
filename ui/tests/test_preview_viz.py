"""Field preview helpers: colour maps, heatmap options (hover, zoom, brush, outline), selection geometry."""

import math

import numpy as np
import pytest

from gpufv_ui.web import charts
from gpufv_ui.web.theme import COLORMAPS, COLORMAP_ALIASES, colormap_name


def _opts(**kw):
    z = [[300.0, 2000.0], [2500.0, 3100.0]]
    base = dict(x_name="z [mm]", y_name="y [mm]", vmin=300, vmax=3100, cmap=COLORMAPS["Blue"], invert_y=True,
                unit="K", field="Temperature", grid_px=(200, 100), x_edges=[0.0, 1.0, 3.0], y_edges=[0.0, 2.0, 3.0])
    base.update(kw)
    return charts.heatmap_options(False, [0.5, 2.0], [1.0, 2.5], z, **base)


# -- colour maps ------------------------------------------------------------------------------

def test_colormaps_and_aliases():
    assert len(COLORMAPS) == 18
    assert COLORMAPS["Grey-heat"][-1] == "#ffffff"                                        # white at the top
    assert all(COLORMAPS[k][0] >= "#f0" for k in COLORMAPS if k.startswith("White-"))   # whiteish low end
    assert all("(" not in k for k in COLORMAPS)
    assert all(len(v) >= 5 and all(c.startswith("#") for c in v) for v in COLORMAPS.values())
    for old, new in COLORMAP_ALIASES.items():
        assert new in COLORMAPS and colormap_name(old) == new
    assert colormap_name("Blue (sequential)") == "Blue"
    assert colormap_name("Viridis") == "Viridis"
    assert colormap_name(None) == next(iter(COLORMAPS))
    assert colormap_name("nonsense") == next(iter(COLORMAPS))


# -- heatmap options --------------------------------------------------------------------------

def test_hover_emphasis_in_render_cell():
    s = _opts()["series"][0]
    assert s["type"] == "custom" and s["clip"] is True
    r = s[":renderItem"]
    assert "emphasis" in r and "z2: 100" in r and charts.HILITE in r
    assert "api.visual('color')" in r and "api.style" not in r      # the deprecated call is gone
    assert s["encode"] == {"x": [6, 7], "y": [8, 9]}


def test_category_heatmap_has_emphasis_border():
    o = charts.heatmap_options(False, [0.0, 1.0], [0.0, 1.0], [[1, 2], [3, 4]], x_name="x [mm]", y_name="y [mm]",
                               vmin=1, vmax=4, cmap=COLORMAPS["Blue"], invert_y=False, unit="K", field="T",
                               grid_px=(100, 100))
    assert o["series"][0]["type"] == "heatmap"
    assert o["series"][0]["emphasis"]["itemStyle"]["borderColor"] == charts.HILITE
    assert o["visualMap"]["seriesIndex"] == 0


def test_zoom_ids_and_restore():
    dz = _opts()["dataZoom"]
    assert [d["id"] for d in dz] == ["dzx", "dzy"]
    assert dz[0]["xAxisIndex"] == 0 and dz[1]["yAxisIndex"] == 0
    assert all(d["filterMode"] == "none" and d["moveOnMouseMove"] for d in dz)
    dz = _opts(zoom={"x": [10, 40], "y": [5, 20]})["dataZoom"]
    assert (dz[0]["start"], dz[0]["end"], dz[1]["start"], dz[1]["end"]) == (10, 40, 5, 20)
    assert "dataZoom" not in _opts(pan_zoom=False)


def test_select_mode_brush_and_no_drag_pan():
    o = _opts(select=True)
    assert o["brush"]["brushType"] == "rect" and o["brush"]["xAxisIndex"] == 0
    assert not any(d["moveOnMouseMove"] for d in o["dataZoom"])        # the drag belongs to the brush
    assert "brush" not in _opts()


def test_outline_series_solid_and_dashed():
    o = _opts(outline=((0.5, 2.0), (1.0, 2.5)))
    assert len(o["series"]) == 3
    ring = o["series"][1]["data"]
    assert ring[0] == ring[-1] and len(ring) == 5
    assert all(s["lineStyle"]["type"] == "solid" for s in o["series"][1:])
    o = _opts(outline=((0.5, 2.0), (1.0, 2.5)), outline_solid=False)
    assert all(s["lineStyle"]["type"] == "dashed" for s in o["series"][1:])
    assert len(_opts()["series"]) == 1


def test_true_cell_sizes_on_graded_axis():
    o = _opts()
    rows = o["series"][0]["data"]
    widths = sorted({round(r[7] - r[6], 6) for r in rows})
    assert widths == [1.0, 2.0]                                       # unequal cells keep their sizes
    assert o["xAxis"]["type"] == "value" and o["xAxis"]["min"] == 0.0 and o["xAxis"]["max"] == 3.0
    assert o["yAxis"]["inverse"] is True
    with pytest.raises(ValueError):
        _opts(x_edges=[0.0, 1.0])


def test_nan_cells_are_left_out():
    z = [[300.0, math.nan], [2500.0, 3100.0]]
    o = charts.heatmap_options(False, [0.5, 2.0], [1.0, 2.5], z, x_name="z [mm]", y_name="y [mm]", vmin=300,
                               vmax=3100, cmap=COLORMAPS["Blue"], invert_y=True, unit="K", field="T",
                               grid_px=(200, 100), x_edges=[0.0, 1.0, 3.0], y_edges=[0.0, 2.0, 3.0])
    assert len(o["series"][0]["data"]) == 3


# -- gas masking ------------------------------------------------------------------------------

def test_ratio_fields_and_mask():
    assert charts.is_ratio_field("metalBFraction") and charts.is_ratio_field("metalBPool")
    assert not charts.is_ratio_field("alpha.metalB") and not charts.is_ratio_field("Temperature")
    v = np.array([0.1, 0.5, 0.9])
    a = np.array([0.0, 1.0, 1e-7])
    m = charts.mask_gas(v, a, "metalBFraction")
    assert np.isnan(m[0]) and m[1] == 0.5 and np.isnan(m[2])
    assert charts.mask_gas(v, a, "Temperature").tolist() == v.tolist()      # other fields unchanged
    assert charts.mask_gas(v, None, "metalBFraction").tolist() == v.tolist()
    with pytest.raises(ValueError):
        charts.mask_gas(v, a[:2], "metalBFraction")
    assert charts.gas_cells(a).tolist() == [True, False, True]
    assert charts.gas_cells(None) is None


# -- selection geometry -----------------------------------------------------------------------

def test_brush_rect():
    areas = [{"coordRange": [[2.0, 1.0], [5.0, 4.0]]}]
    assert charts.brush_rect(areas) == ((1.0, 2.0), (4.0, 5.0))
    assert charts.brush_rect([{"coordRanges": [[[3, 1], [7, 6]]]}]) == ((1.0, 3.0), (6.0, 7.0))
    assert charts.brush_rect([]) is None and charts.brush_rect(None) is None
    assert charts.brush_rect([{"nothing": 1}, "x"]) is None


def test_snap_to_cells():
    e = [0.0, 1.0, 2.0, 4.0, 5.0]                       # centres 0.5, 1.5, 3.0, 4.5
    assert charts.snap_to_cells(e, 1.2, 3.2) == (1.0, 4.0)       # cells 1 and 2 have centres inside
    assert charts.snap_to_cells(e, 0.6, 1.4) is None             # no centre inside
    assert charts.snap_to_cells(e, 3.2, 1.2) == (1.0, 4.0)       # reversed bounds
    assert charts.snap_to_cells(e[::-1], 1.2, 3.2) == (1.0, 4.0)


def test_layer_range_and_depth_where():
    e = [0.0, 1.0, 2.0, 4.0]
    assert charts.layer_range(e, 2) == (2.0, 4.0)
    assert charts.layer_range(e, 99) == (2.0, 4.0) and charts.layer_range(e, -3) == (0.0, 1.0)
    assert charts.depth_where((1.0, 2.0), 1.5) == "inside"
    assert charts.depth_where((1.0, 2.0), 2.0) == "inside"
    assert charts.depth_where((2.0, 1.0), 0.5) == "before" and charts.depth_where((1.0, 2.0), 2.5) == "after"


def test_sel_rect_with_rect_for_plane():
    ze = [0.0, 1.0, 2.0]
    s = charts.sel_with_rect(None, "xy", ((1.0, 3.0), (0.0, 2.0)), charts.layer_range(ze, 1))
    assert s == {"layer": True, "plane": "xy", "z": [1.0, 2.0], "x": [1.0, 3.0], "y": [0.0, 2.0]}
    assert charts.sel_rect(s, "xy") == ((1.0, 3.0), (0.0, 2.0))
    assert charts.sel_rect(s, "zy") == ((1.0, 2.0), (0.0, 2.0))
    # redraw on another slice: a layer box follows the slider, a ranged box keeps its depth
    s2 = charts.sel_with_rect(s, "xy", ((1.0, 2.0), (0.0, 1.0)), (0.0, 1.0))
    assert s2["z"] == [0.0, 1.0] and s2["x"] == [1.0, 2.0]
    s3 = charts.sel_with_rect({**s, "layer": False}, "xy", ((1.0, 2.0), (0.0, 1.0)), (0.0, 1.0))
    assert s3["z"] == [1.0, 2.0]
    # plane change: layer box -> fixed box
    f = charts.sel_for_plane(s, "zy")
    assert f["layer"] is False and f["plane"] == "zy" and f["z"] == [1.0, 2.0]
    assert charts.sel_for_plane(s, "xy") is s and charts.sel_for_plane(None, "zy") is None


def test_zoom_from_event():
    ev = {"batch": [{"dataZoomId": "dzx", "start": 10, "end": 50}, {"dataZoomId": "dzy", "start": 0, "end": 30}]}
    z = charts.zoom_from_event(ev, None)
    assert z == {"x": [10.0, 50.0], "y": [0.0, 30.0]}
    z = charts.zoom_from_event({"dataZoomId": "\x00series\x00dzy\x00", "start": 5, "end": 6}, z)   # single event
    assert z == {"x": [10.0, 50.0], "y": [5.0, 6.0]}
    assert charts.zoom_from_event({}, {"x": [1.0, 2.0]}) == {"x": [1.0, 2.0]}
    assert charts.zoom_from_event({"batch": [{"start": None}]}, None) == {}


def test_colour_bar_has_one_label_per_end():
    vm = _opts()["visualMap"]
    assert "text" not in vm and vm["precision"] == 6                      # no separate end texts (they doubled the handle labels)
    f = vm[":formatter"]
    assert "toPrecision(6)" in f and "' K'" in f
