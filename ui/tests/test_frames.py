"""Slice frames over the written times: order, cache, cancel, masking, binary and ASCII, sizes."""

import threading

import numpy as np
import pytest

from gpufv_ui.adapter import frames as fr
from gpufv_ui.adapter.fields import StructuredGrid, slice_plane
from test_fields import write_ascii_field, write_binary_field


def _grid() -> StructuredGrid:                       # 4 x 3 x 5 cells of 1 mm
    xe, ye, ze = np.linspace(0, 4e-3, 5), np.linspace(0, 3e-3, 4), np.linspace(0, 5e-3, 6)
    c = lambda e: (e[:-1] + e[1:]) / 2               # noqa: E731
    return StructuredGrid(4, 3, 5, c(xe), c(ye), c(ze), "points", xe, ye, ze)


NAMES = ["0", "0.001", "0.002"]


@pytest.fixture
def case(tmp_path):
    g = _grid()
    d = tmp_path / "case"
    for k, n in enumerate(NAMES):
        (d / n).mkdir(parents=True)
        T = np.arange(g.n_cells, dtype=float) + 1000 * k
        alpha = np.ones(g.n_cells)
        alpha[:4] = 0.0                                                    # gas row (y 0, z 0)
        (write_binary_field if k % 2 == 0 else write_ascii_field)(d / n / "Temperature", T.tolist())
        write_ascii_field(d / n / "alpha.phase1", alpha.tolist())
        write_ascii_field(d / n / "metalBFraction", np.full(g.n_cells, 0.5).tolist())
    return d


def test_select_times():
    names = ["0", "0.1", "0.2", "0.3", "0.4"]
    assert fr.select_times(names) == names
    assert fr.select_times(names, "0.1", "0.3") == ["0.1", "0.2", "0.3"]
    assert fr.select_times(names, "0.3", "0.1") == ["0.1", "0.2", "0.3"]            # reversed range
    assert fr.select_times(names, None, None, 2) == ["0", "0.2", "0.4"]
    assert fr.select_times(names, "0", "0.3", 2) == ["0", "0.2", "0.3"]              # the last of the range stays
    assert fr.select_times(names, "5", "6") == []


def test_sizes_and_stride():
    assert fr.frame_bytes(10, 45, 180) == 10 * 45 * 180 * 4
    assert fr.plan_stride(100, 75, 240) == 1                                         # 7.2 MB: fits
    assert fr.plan_stride(10000, 75, 240) == 15                                      # 720 MB / 50 MB cap
    s = fr.plan_stride(10000, 75, 240)
    assert fr.frame_bytes(-(-10000 // s), 75, 240) <= fr.MAX_BYTES


def test_slice_frames_order_values_bytes(case):
    g = _grid()
    prog = [0]
    fs = fr.slice_frames(case, g, "Temperature", "xy", 2, NAMES, progress=prog, cache=fr.FrameCache())
    assert prog[0] == 3 and fs.names == NAMES and fs.times == [0.0, 0.001, 0.002]
    assert fs.data.shape == (3, 3, 4) and fs.data.dtype == np.float32 and not fs.errors and not fs.cancelled
    for k in range(3):
        want = slice_plane(g, np.arange(g.n_cells, dtype=float) + 1000 * k, "xy", 2)
        assert np.array_equal(fs.data[k], want.astype(np.float32))
    assert (fs.vmin, fs.vmax) == (float(2 * 12), float(2 * 12 + 11 + 2000))
    raw = fs.to_bytes()
    assert len(raw) == fs.nbytes == 3 * 3 * 4 * 4
    assert np.array_equal(np.frombuffer(raw, dtype="<f4").reshape(3, 3, 4), fs.data)
    zy = fr.slice_frames(case, g, "Temperature", "zy", 1, NAMES[:1], cache=fr.FrameCache())
    assert zy.data.shape == (1, 3, 5)                                                # rows y, columns z


def test_cache_hits_and_mtime(case):
    g = _grid()
    cache = fr.FrameCache()
    fr.slice_frames(case, g, "Temperature", "xy", 2, NAMES, cache=cache)
    assert len(cache) == 3
    real = fr.one_frame
    fr.one_frame = lambda *a, **k: (_ for _ in ()).throw(AssertionError("read again"))
    try:
        again = fr.slice_frames(case, g, "Temperature", "xy", 2, NAMES, cache=cache)
        assert again.data.shape[0] == 3
    finally:
        fr.one_frame = real
    # a rewritten time is read again
    import os
    f = case / NAMES[1] / "Temperature"
    os.utime(f, (f.stat().st_atime, f.stat().st_mtime + 5))
    calls = []
    fr.one_frame = lambda *a, **k: calls.append(a[5]) or real(*a, **k)
    try:
        fr.slice_frames(case, g, "Temperature", "xy", 2, NAMES, cache=cache)
    finally:
        fr.one_frame = real
    assert calls == ["0.001"]
    # a different slice index is a different key
    fr.slice_frames(case, g, "Temperature", "xy", 3, NAMES, cache=cache)
    assert len(cache) == 7


def test_cache_byte_cap():
    c = fr.FrameCache(max_bytes=100)
    for k in range(5):
        c.put(("k", k), np.zeros(10, dtype=np.float32))                # 40 bytes each
    assert len(c) == 2 and c.nbytes == 80 and c.get(("k", 0)) is None and c.get(("k", 4)) is not None


def test_cancel_and_errors(case):
    g = _grid()
    ev = threading.Event()
    ev.set()
    fs = fr.slice_frames(case, g, "Temperature", "xy", 0, NAMES, cancel=ev, cache=fr.FrameCache())
    assert fs.cancelled and fs.names == [] and fs.data.shape == (0, 3, 4) and fs.requested == 3
    (case / "0.001" / "Temperature").unlink()
    fs = fr.slice_frames(case, g, "Temperature", "xy", 0, NAMES, cache=fr.FrameCache())
    assert list(fs.errors) == ["0.001"] and np.isnan(fs.data[1]).all() and np.isfinite(fs.data[0]).all()
    assert fs.names == NAMES                                                       # the order is kept


def test_ratio_field_gas_is_masked(case):
    g = _grid()
    assert fr.is_ratio_field("metalBFraction") and not fr.is_ratio_field("alpha.metalB")
    fs = fr.slice_frames(case, g, "metalBFraction", "xy", 0, NAMES[:1], cache=fr.FrameCache())
    assert np.isnan(fs.data[0, 0, :]).all()                                          # y row 0: gas
    assert (fs.data[0, 1:, :] == 0.5).all()
    plain = fr.slice_frames(case, g, "Temperature", "xy", 0, NAMES[:1], cache=fr.FrameCache())
    assert np.isfinite(plain.data).all()


def test_region_filter_frames(case):
    g = _grid()
    cache = fr.FrameCache()
    fs = fr.slice_frames(case, g, "Temperature", "xy", 0, NAMES, cache=cache, region="Metal")
    assert np.isnan(fs.data[:, 0, :]).all() and np.isfinite(fs.data[:, 1:, :]).all()     # y row 0 is gas
    assert len(cache) == 0                                                          # region frames are not cached
    every = fr.slice_frames(case, g, "Temperature", "xy", 0, NAMES, cache=cache, region="All cells")
    assert np.isfinite(every.data).all() and len(cache) == 3
