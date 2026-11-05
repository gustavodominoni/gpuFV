"""Laser ray paths (gpuFV laser-rays <time>/rayPaths.vtk): the legacy VTK reader (classic and 5.1 LINES, SCALARS and
FIELD arrays), the summary, the 3-D view's segments, and the time-directory scans that must skip the file."""

import gzip

import numpy as np
import pytest

from gpufv_ui.adapter import cooling, raypaths as rp
from gpufv_ui.adapter.fields import scalar_fields_in
from gpufv_ui.adapter.vectors import vector_files

# two rays: 0 -> 1 -> 2 -> 3 leaves the domain (2 metal hits); 4 -> 5 stopped by the limits (1 hit)
VTK = """# vtk DataFile Version 3.0
gpuFV ray paths t = 0.01
ASCII
DATASET POLYDATA
POINTS 6 double
0 0 0  0 -0.001 0  0.0001 -0.0015 0  0.0001 0.0005 0
0.001 0 0  0.001 -0.002 0
LINES 2 8
4 0 1 2 3
2 4 5
CELL_DATA 2
SCALARS end int 1
LOOKUP_TABLE default
0 1
POINT_DATA 6
SCALARS power double 1
LOOKUP_TABLE default
0.1 0.07 0.05 0.05
0.1 0.02
"""


def test_parse_and_summary():
    r = rp.parse(VTK)
    assert r.points.shape == (6, 3) and [list(x) for x in r.rays] == [[0, 1, 2, 3], [4, 5]]
    assert list(r.end) == [0, 1] and r.power[1] == pytest.approx(0.07)
    s = rp.summary(r)
    assert (s.rays, s.left, s.stopped, s.hits) == (2, 1, 1, 3)
    assert s.launched == pytest.approx(0.2) and s.escaped == pytest.approx(0.05)
    assert s.stopped_power == pytest.approx(0.02)


def test_gpufv_sample_layout():
    """As gpuFV fc14ed8 writes it (calib/rayPaths_sample_flat_t3e-5.vtk): the traced total in the title, a ray over
    the gap with 2 vertices (launch, exit) and one hit ray with 3, every vertex's power on one line each."""
    text = """# vtk DataFile Version 3.0
gpuFV beam ray paths at t = 3e-05 s: 2 of 31417 rays
ASCII
DATASET POLYDATA
POINTS 5 double
0.0025 0 0.001
0.0025 0.003 0.001
0.0026 0 0.001
0.0026 0.001 0.001
0.0027 0 0.0011
LINES 2 7
2 0 1
3 2 3 4
POINT_DATA 5
SCALARS power double 1
LOOKUP_TABLE default
0.1
0.1
0.12
0.06
0.06
CELL_DATA 2
SCALARS end int 1
LOOKUP_TABLE default
0
0
"""
    r = rp.parse(text)
    assert r.traced == 31417 and rp.parse(VTK).traced is None
    s = rp.summary(r)
    assert (s.rays, s.left, s.hits) == (2, 2, 1) and s.escaped == pytest.approx(0.16)
    assert rp.to_lines(r).verts.shape == ((1 + 2) * 2, 5)


def _beam(w=0.4e-3, spacing=0.1e-3, extent=2.0, centre=(0.5e-3, 2e-3)):
    """Straight rays launched on a grid within extent*w of the axis, Gaussian launch power 2/(pi w^2) exp(-2 r^2/w^2)
    (relative), each going 1 mm down."""
    pts, rays, pw = [], [], []
    n = int(extent * w / spacing)
    for i in range(-n, n + 1):
        for k in range(-n, n + 1):
            x, z = i * spacing, k * spacing
            if np.hypot(x, z) > extent * w:
                continue
            p = np.exp(-2 * (x * x + z * z) / w ** 2)
            rays.append(np.array([len(pts), len(pts) + 1]))
            pts += [(centre[0] + x, 0.0, centre[1] + z), (centre[0] + x, 1e-3, centre[1] + z)]
            pw += [p, p]
    return rp.RayPaths(np.array(pts), rays, {"power": np.array(pw)}, {"end": np.zeros(len(rays))}, "")


def test_launch_radius_core_and_selection():
    b = _beam()
    r = rp.launch_radius(b)
    assert r.min() == pytest.approx(0, abs=1e-12) and r.max() == pytest.approx(0.8e-3, rel=0.02)   # axis found
    # core: launch power >= 1/e of the peak -> r <= w/sqrt(2) = 0.283 mm; halfway to the next ring of rays
    core = rp.core_radius(b)
    assert 0.2828e-3 < core < 0.3e-3
    s = rp.within(b, core)
    p = s.power[[x[0] for x in s.rays]]
    assert p.min() >= np.exp(-1) * 0.999 and len(s.end) == len(s.rays) < len(b.rays)
    assert len(rp.within(b, 1.0).rays) == len(b.rays) and rp.within(b, -1).rays == []
    # no power: every ray, axis at the plain centre
    nop = rp.RayPaths(b.points, b.rays, {}, {}, "")
    assert rp.core_radius(nop) == pytest.approx(r.max())
    assert rp.core_radius(rp.RayPaths(np.zeros((0, 3)), [])) == 0.0


def test_vtk51_lines_and_field_arrays():
    text = VTK.replace("LINES 2 8\n4 0 1 2 3\n2 4 5\n",
                       "LINES 3 6\nOFFSETS vtktypeint64\n0 4 6\nCONNECTIVITY vtktypeint64\n0 1 2 3 4 5\n")
    text = text.replace("SCALARS power double 1\nLOOKUP_TABLE default\n", "FIELD FieldData 1\npower 1 6 double\n")
    r = rp.parse(text)
    assert [list(x) for x in r.rays] == [[0, 1, 2, 3], [4, 5]] and r.power[5] == pytest.approx(0.02)


@pytest.mark.parametrize("text, msg", [
    ("hello\n", "not a legacy VTK"),
    (VTK.replace("ASCII", "BINARY"), "only ASCII"),
    (VTK.replace("DATASET POLYDATA", "DATASET UNSTRUCTURED_GRID"), "POLYDATA expected"),
    (VTK.replace("2 4 5", "2 4 9"), "does not exist"),
    (VTK.replace("0.1 0.02\n", ""), "ends early"),
])
def test_bad_files(text, msg):
    with pytest.raises(rp.RayPathsError, match=msg):
        rp.parse(text)


def test_segments_coloured_by_the_power_along_them():
    L = rp.to_lines(rp.parse(VTK), scale=1e3)
    assert L.n_lines == 2 and L.n_points == 6 and L.verts.shape == (2 * 4, 5)    # 3 + 1 segments, 2 ends each
    v = L.verts
    assert v[0, :3].tolist() == [0, 0, 0] and v[1, :3] == pytest.approx([0, -1, 0])    # mm
    assert (L.cmin, L.cmax) == (0.0, pytest.approx(0.1))
    # a segment has one colour: the power at its first vertex (0.07 W after the first hit)
    assert v[2, 3] == v[3, 3] == pytest.approx(0.7) and v[0, 3] == pytest.approx(1.0)
    assert v[1, 4] == pytest.approx(0.001) and v[7, 4] == pytest.approx(0.002)     # tau: path length [m]
    assert rp.to_lines(rp.RayPaths(np.zeros((1, 3)), [])).n_lines == 0


def test_read_plain_gz_or_none(tmp_path):
    assert rp.read(tmp_path) is None
    (tmp_path / "rayPaths.vtk.gz").write_bytes(gzip.compress(VTK.encode()))
    assert len(rp.read(tmp_path).rays) == 2


def _field(path, cls):
    path.write_text("FoamFile\n{\n    format ascii;\n    class %s;\n}\ninternalField uniform 1;\n" % cls)


def test_time_dir_scans_skip_the_ray_file(tmp_path):
    _field(tmp_path / "Temperature", "volScalarField")
    _field(tmp_path / "U", "volVectorField")
    (tmp_path / "rayPaths.vtk").write_text(VTK)
    assert scalar_fields_in(tmp_path) == ["Temperature"] and vector_files(tmp_path) == ["U"]


def test_a_write_without_ray_paths_is_complete(tmp_path):
    for t in ("0.01", "0.02"):
        d = tmp_path / t
        (d / "uniform").mkdir(parents=True)
        (d / "uniform" / "time").write_text("value " + t + ";\n")
        for f in ("alpha.phase1", "Temperature", "p_rgh", "epsilon1"):
            _field(d / f, "volScalarField")
        _field(d / "U", "volVectorField")
    (tmp_path / "0.01" / "rayPaths.vtk").write_text(VTK)            # rays traced then, laser off at 0.02
    assert cooling.complete_write(tmp_path, "0.02", "0.01") == ""
    (tmp_path / "0.02" / "p_rgh").unlink()
    assert "p_rgh" in cooling.complete_write(tmp_path, "0.02", "0.01")
