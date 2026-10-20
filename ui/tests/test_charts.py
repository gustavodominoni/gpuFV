import math

import numpy as np
import pytest

from gpufv_ui.web import charts


def test_clamp_range_counts_and_keeps_nan():
    c = charts.clamp_range([[300, 2000, 3500], [math.nan, 1500, 100]], 500, 2428)
    assert c.below == 2 and c.above == 1
    assert c.values[0].tolist() == [500, 2000, 2428]
    assert math.isnan(c.values[1, 0]) and c.values[1, 2] == 500
    with pytest.raises(ValueError):
        charts.clamp_range([1, 2], 0, math.inf)
    # an empty range is widened, never inverted
    c = charts.clamp_range([5.0], 5.0, 5.0)
    assert c.hi > c.lo and c.values[0] == 5.0


def test_data_range():
    assert charts.data_range([[1, 2], [math.nan, 7]]) == (1, 7)
    lo, hi = charts.data_range([3, 3])
    assert lo == 3 and hi > 3
    assert charts.data_range([math.nan]) == (0.0, 1.0)


def test_heatmap_values_outside_range_are_clamped_not_hidden():
    z = [[300.0, 2000.0], [2500.0, 3100.0]]
    o = charts.heatmap_options(False, [0.0, 1.0], [0.0, 1.0], z, x_name="z [mm]", y_name="y [mm]", vmin=300,
                               vmax=2428, cmap=["#000", "#fff"], invert_y=True, unit="K", field="Tmax",
                               grid_px=(200, 200))
    data = o["series"][0]["data"]
    assert len(data) == 4                                  # nothing dropped
    shown = {(d[0], d[1]): (d[2], d[5]) for d in data}
    assert shown[(0, 1)] == (2428.0, 2500.0) and shown[(1, 1)] == (2428.0, 3100.0)
    vm = o["visualMap"]
    assert vm["min"] == 300 and vm["max"] == 2428 and vm["realtime"] is False
    assert "'▲ '" in vm[":formatter"] and "'▼ '" not in vm[":formatter"]      # arrow on the top label only
    assert all(vm["min"] <= d[2] <= vm["max"] for d in data)
    assert np.isfinite([d[2] for d in data]).all()
