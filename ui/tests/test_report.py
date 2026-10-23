"""Run report building blocks (web/report.py): PNG encoder, colour table, ticks, slice resampling, SVG chart."""

import base64
import struct
import zlib

import numpy as np

from gpufv_ui.web import report


def test_png_roundtrip():
    rgb = np.zeros((3, 4, 3), dtype=np.uint8)
    rgb[1, 2] = (10, 20, 30)
    b = report.png(rgb)
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", b[16:24])
    assert (w, h) == (4, 3)
    n = struct.unpack(">I", b[33:37])[0]                       # the IDAT chunk follows IHDR
    raw = zlib.decompress(b[41:41 + n])
    assert len(raw) == 3 * (1 + 4 * 3) and raw[1 + 4 * 3 + 1 + 2 * 3:1 + 4 * 3 + 1 + 2 * 3 + 3] == bytes((10, 20, 30))


def test_lut_and_ticks():
    t = report.lut(["#000000", "#ffffff"], 3)
    assert t.tolist() == [[0, 0, 0], [128, 128, 128], [255, 255, 255]]
    assert report.ticks(0, 1) == [0, 0.2, 0.4, 0.6, 0.8, 1.0]
    assert report.ticks(0.13, 0.31)[0] >= 0.13 and report.ticks(5, 5) == [5]


def test_slice_image_square_pixels_and_blank():
    he = np.array([0.0, 1.0, 2.0])             # 2 columns, 1 mm
    ve = np.array([0.0, 0.5, 1.0])             # 2 rows, 0.5 mm: pixels of 0.5 mm, 4 x 2
    vals = np.array([[0.0, 1.0], [0.5, 0.5]])
    blank = np.array([[False, False], [True, False]])
    uri, w, h = report.slice_image(he, ve, vals, ["#000000", "#ffffff"], 0.0, 1.0, blank=blank)
    assert (w, h) == (4, 2) and uri.startswith("data:image/png;base64,")
    b = base64.b64decode(uri.split(",", 1)[1])
    raw = zlib.decompress(b[41:41 + struct.unpack(">I", b[33:37])[0]])
    row0 = raw[1:1 + 12]                       # the top row = the upper cells (y 0.5..1): blank, then grey
    assert row0[0:3] == bytes((236, 236, 236)) and row0[9:12] == bytes((128, 128, 128))


def test_svg_chart():
    s = report.svg_chart([("a", [[0, 1], [1, 2], None, [2, 0]], "#123456", False)], x_name="x", y_name="y")
    assert s.startswith("<svg") and s.count(" M") + s.count("'M") >= 2 and "#123456" in s
    assert "No data" in report.svg_chart([("a", [], "#000", False)], x_name="x", y_name="y")
