"""adapter/volume.py: the 3-D view's byte volume and axis lookup tables."""

import numpy as np
import pytest

from gpufv_ui.adapter import volume as vo
from gpufv_ui.adapter.fields import StructuredGrid


def grid(nx=4, ny=3, nz=2, xe=None):
    xe = np.linspace(0, 4e-3, nx + 1) if xe is None else np.asarray(xe)
    ye, ze = np.linspace(0, 3e-3, ny + 1), np.linspace(0, 2e-3, nz + 1)
    c = lambda e: 0.5 * (e[1:] + e[:-1])
    return StructuredGrid(nx, ny, nz, c(xe), c(ye), c(ze), "points", xe, ye, ze)


def test_quantise_reserves_zero_and_clamps():
    b = np.frombuffer(vo.quantise([0.0, 0.5, 1.0, 2.0, -1.0, np.nan], 0.0, 1.0), np.uint8).reshape(-1, 2)
    assert b[:, 0].tolist() == [1, 128, 255, 255, 1, 0]
    assert b[:, 1].tolist() == [255, 255, 255, 255, 255, 0]


def test_quantise_hidden_cells_are_transparent():
    b = np.frombuffer(vo.quantise([1, 2, 3], 1, 3, hidden=[False, True, False]), np.uint8).reshape(-1, 2)
    assert b[1].tolist() == [0, 0] and b[0, 1] == 255 and b[2, 0] == 255
    with pytest.raises(ValueError):
        vo.quantise([1, 2, 3], 1, 3, hidden=[True])


def test_quantise_flat_range_does_not_divide_by_zero():
    b = np.frombuffer(vo.quantise([5.0, 5.0], 5.0, 5.0), np.uint8).reshape(-1, 2)
    assert b[:, 0].tolist() == [1, 1]


def test_quantise_log_spreads_decades_evenly():
    b = np.frombuffer(vo.quantise([1.0, 10.0, 100.0, 0.0, -5.0, 1e4], 1.0, 100.0, log=True), np.uint8).reshape(-1, 2)
    assert b[:, 0].tolist() == [1, 128, 255, 1, 1, 255]          # 10 is mid-range; <= 0 and above clamp
    assert b[:, 1].tolist() == [255] * 6


def test_to_unit_linear_and_log():
    assert vo.to_unit(2.5, 0.0, 10.0) == pytest.approx(0.25)
    assert vo.to_unit(100.0, 1.0, 1e4, log=True) == pytest.approx(0.5)
    assert vo.to_unit(0.0, 1.0, 1e4, log=True) == -np.inf


def test_log_range_raises_a_low_end_at_or_below_zero():
    assert vo.log_range(2.0, 50.0) == (2.0, 50.0)
    assert vo.log_range(0.0, 50.0, [0.0, -3.0, 0.4, 7.0]) == (0.4, 50.0)              # smallest positive value
    lo, hi = vo.log_range(0.0, 1.0, [1e-12, 0.5])                                     # at most LOG_DECADES below
    assert hi == 1.0 and lo == pytest.approx(10.0 ** -vo.LOG_DECADES)
    assert vo.log_range(-1.0, -0.5) == (1e-12, 1e-6)                                  # nothing positive


def test_build_volume_log_uses_the_raised_range():
    g = grid()
    vals = np.linspace(0.0, 1e3, g.n_cells)                     # the first cell is 0
    vol = vo.build_volume(g, vals, vmin=0.0, vmax=1e3, log=True)
    assert vol.log and vol.vmin == pytest.approx(vals[1]) and vol.vmax == 1e3
    assert vo.header(vol)["log"] is True


def test_axis_lookup_uniform_is_identity():
    lut = vo.axis_lookup(np.linspace(0, 1, 11), n_lut=101)
    assert np.allclose(lut, np.linspace(0, 1, 101), atol=1e-6)


def test_axis_lookup_graded_is_exact_at_edges_and_monotonic():
    e = np.array([0.0, 0.1, 0.15, 0.2, 1.0])            # a fine band, then one big cell
    lut = vo.axis_lookup(e, n_lut=1001)
    assert np.all(np.diff(lut) >= 0)
    for i, x in enumerate(e):
        assert lut[int(round(x * 1000))] == pytest.approx(i / 4, abs=1e-6)


def test_axis_lookup_flip_and_bad_edges():
    e = np.linspace(0, 1, 5)
    assert np.allclose(vo.axis_lookup(e, 11, flip=True), vo.axis_lookup(e, 11)[::-1])
    with pytest.raises(ValueError):
        vo.axis_lookup([0.0, 0.0, 1.0])


def test_build_volume_layout_header_and_counts():
    g = grid()
    vals = np.arange(g.n_cells, dtype=float)          # blockMesh order: x fastest, then y, then z
    hidden = vals < 3
    vol = vo.build_volume(g, vals, vmin=0, vmax=g.n_cells - 1, hidden=hidden)
    rg = np.frombuffer(vol.data, np.uint8).reshape(g.nz, g.ny, g.nx, 2)
    assert rg[0, 0, :3, 1].tolist() == [0, 0, 0] and rg[0, 0, 3, 1] == 255
    assert rg[-1, -1, -1, 0] == 255                    # the last cell holds the max
    assert vol.visible == g.n_cells - 3 and len(vol.data) == 2 * g.n_cells
    assert vol.lo == pytest.approx((0, 0, 0)) and vol.hi == pytest.approx((4, 3, 2))
    h = vo.header(vol, flip="y")
    assert h["shape"] == [4, 3, 2] and h["nlut"] == vo.N_LUT and len(h["lut"]) == 3 and h["flip"] == "y"
    assert h["lut"][1][0] == pytest.approx(1.0)        # y flipped: the box bottom is the far (deep) end
    with pytest.raises(ValueError):
        vo.build_volume(g, vals[:-1], vmin=0, vmax=1)


def test_pick_frames_keeps_last_and_respects_cap():
    names = [str(i) for i in range(10)]
    assert vo.pick_frames(names, 1, 10, cap=1000) == (names, 1)
    assert vo.pick_frames(names, 4, 10, cap=1000) == (["0", "4", "8", "9"], 4)
    out, n = vo.pick_frames(names, 1, 100, cap=450)
    assert len(out) * 100 <= 450 and out[-1] == "9" and n > 1


def test_clip_box():
    assert vo.clip_box([-85, 1, -1], [85, 3, 1], [0, 0, 0], [3, 3, 6]) == ([0, 1, 0], [3, 3, 1])
    assert vo.clip_box([4, 0, 0], [5, 1, 1], [0, 0, 0], [3, 3, 3]) is None


def test_gzipper_round_trip_frames():
    """The frames, packed part by part, unpack (as the browser does) to the same bytes; hidden gas packs small."""
    import gzip
    a = np.linspace(300, 3000, 4000)
    hidden = np.zeros(4000, bool)
    hidden[:3000] = True
    parts = [vo.quantise(a, 300, 3000, hidden), vo.quantise(a[::-1].copy(), 300, 3000, None)]
    z = vo.Gzipper()
    for b in parts:
        z.add(b)
    packed = z.done()
    assert z.raw == sum(map(len, parts))
    assert gzip.decompress(packed) == b"".join(parts)
    assert gzip.decompress(vo.gzip_bytes(parts[0])) == parts[0]
    assert len(vo.gzip_bytes(parts[0])) < len(parts[0]) / 3

def test_map_frames_in_order_and_cancel():
    import threading
    names = [str(i) for i in range(23)]
    assert list(vo.map_frames(lambda n: int(n) ** 2, names, workers=3)) == [i * i for i in range(23)]
    ev = threading.Event()
    out = []
    for r in vo.map_frames(lambda n: (ev.set() if n == "2" else None) or n, names, ev, workers=2):
        out.append(r)
    assert out[-1] is None and len(out) == 5           # the first chunk (4) finishes, then the stop