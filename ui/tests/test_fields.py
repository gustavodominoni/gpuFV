import gzip
import struct

import numpy as np
import pytest

from gpufv_ui.adapter.fields import (FieldFormatError, read_boundary_types, read_field, scalar_fields_in,
                                     slice_plane, structured_grid, time_dirs)
from gpufv_ui.adapter.meltpool import MeltCache, compute

HDR = """/*--------------------------------*- C++ -*----------------------------------*\\
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    format      {fmt};
    class       {cls};
    object      {name};
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

"""

BOUNDARY = b"""
boundaryField
{
    lowerWall
    {
        type            fixedGradient;
        gradient        uniform -100;
    }
    atmosphere
    {
        type            zeroGradient;
    }
}
"""


def write_binary_field(path, values, cls="volScalarField", ncomp=1):
    n = len(values) // ncomp
    typ = "scalar" if ncomp == 1 else "vector"
    head = HDR.format(fmt="binary", cls=cls, name=path.name).encode()
    head += f"dimensions      [0 0 0 1 0 0 0];\n\ninternalField   nonuniform List<{typ}> \n{n}\n(".encode()
    body = struct.pack(f"<{len(values)}d", *values)
    path.write_bytes(head + body + b")\n;\n" + BOUNDARY)


def write_ascii_field(path, values):
    head = HDR.format(fmt="ascii", cls="volScalarField", name=path.name)
    body = f"internalField   nonuniform List<scalar> \n{len(values)}\n(\n" + "\n".join(map(repr, values)) + "\n)\n;\n"
    path.write_text(head + body + BOUNDARY.decode())


def test_binary_ascii_uniform_gzip_vector(tmp_path):
    vals = [300.0, 1500.5, 2000.25, 1e-300]
    write_binary_field(tmp_path / "Tb", vals)
    write_ascii_field(tmp_path / "Ta", vals)
    fb, fa = read_field(tmp_path / "Tb"), read_field(tmp_path / "Ta")
    assert fb.fmt == "binary" and fa.fmt == "ascii"
    assert np.array_equal(fb.values, np.array(vals)) and np.array_equal(fa.values, np.array(vals))
    (tmp_path / "U").write_text(HDR.format(fmt="ascii", cls="volScalarField", name="U")
                                + "internalField   uniform 301.3;\nboundaryField{}\n")
    u = read_field(tmp_path / "U")
    assert u.uniform and np.array_equal(u.scalar(3), np.full(3, 301.3))
    gz = tmp_path / "G.gz"
    write_binary_field(tmp_path / "G", vals)
    gz.write_bytes(gzip.compress((tmp_path / "G").read_bytes()))
    (tmp_path / "G").unlink()
    assert np.array_equal(read_field(tmp_path / "G").values, np.array(vals))
    write_binary_field(tmp_path / "V", [3.0, 4.0, 0.0, 0.0, 0.0, 1.0], "volVectorField", ncomp=3)
    v = read_field(tmp_path / "V")
    assert v.values.shape == (2, 3) and np.allclose(v.scalar(), [5.0, 1.0])
    assert read_boundary_types(tmp_path / "Tb")["lowerWall"]["type"] == "fixedGradient"


def test_boundary_lists_binary_and_ascii(tmp_path):
    # Binary boundary values whose bytes contain ';', '{', '}' and ')': they
    # must neither show up as text nor break the patches after them
    raw = b";}{)\x00;}(" + b")};{\x01\x02;}"
    vec = struct.pack("<6d", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    head = HDR.format(fmt="binary", cls="volScalarField", name="p_rgh").encode()
    head += b"dimensions [1 -1 -2 0 0 0 0];\n\ninternalField   uniform 0;\n"
    bnd = (b"boundaryField\n{\n    lowerWall\n    {\n        type fixedFluxPressure;\n"
           b"        gradient uniform 0;\n        value nonuniform List<scalar> 2(" + raw + b");\n    }\n"
           b"    atmosphere\n    {\n        type inletOutlet;\n        inletValue uniform 0;\n"
           b"        value nonuniform List<vector> 2(" + vec + b");\n    }\n"
           b"    rightWall\n    {\n        type zeroGradient;\n    }\n}\n")
    (tmp_path / "p_rgh").write_bytes(head + bnd)
    b = read_boundary_types(tmp_path / "p_rgh")
    assert b["lowerWall"]["type"] == "fixedFluxPressure"
    assert b["lowerWall"]["gradient"] == "uniform 0"
    assert b["lowerWall"]["value"] == "nonuniform List<scalar> (2 values)"
    assert b["atmosphere"]["type"] == "inletOutlet"
    assert b["atmosphere"]["value"] == "nonuniform List<vector> (2 values)"
    assert b["rightWall"]["type"] == "zeroGradient"

    # ASCII: the list body is summarised too
    txt = (HDR.format(fmt="ascii", cls="volVectorField", name="U") + "internalField uniform (0 0 0);\n"
           "boundaryField\n{\n    atmosphere\n    {\n        type pressureInletOutletVelocity;\n"
           "        value nonuniform List<vector> 2((1 2 3) (4 5 6));\n    }\n}\n")
    (tmp_path / "U").write_text(txt)
    a = read_boundary_types(tmp_path / "U")
    assert a["atmosphere"] == {"type": "pressureInletOutletVelocity",
                               "value": "nonuniform List<vector> (2 values)"}


def test_rejects_unknown_formats(tmp_path):
    (tmp_path / "x").write_text("FoamFile{format binary;}\ninternalField nonuniform List<label> 3 (1 2 3);\n")
    with pytest.raises(FieldFormatError):
        read_field(tmp_path / "x")
    (tmp_path / "y").write_text("garbage")
    with pytest.raises(FieldFormatError):
        read_field(tmp_path / "y")
    (tmp_path / "z").write_bytes(HDR.format(fmt="binary", cls="volScalarField", name="z").encode()
                                 + b"internalField nonuniform List<scalar> 100\n(" + b"\0" * 16)
    with pytest.raises(FieldFormatError):
        read_field(tmp_path / "z")


def small_case(tmp_path, nx=4, ny=3, nz=5):
    case = tmp_path / "case"
    (case / "system").mkdir(parents=True)
    (case / "system" / "blockMeshDict").write_text(f"""
convertToMeters 0.001;
vertices
(
    (-1 0 0) (1 0 0) (1 3 0) (-1 3 0)
    (-1 0 5) (1 0 5) (1 3 5) (-1 3 5)
);
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1) );
""")
    return case


def test_grid_from_blockmeshdict_and_slices(tmp_path):
    case = small_case(tmp_path)
    g = structured_grid(case)
    assert (g.nx, g.ny, g.nz, g.source) == (4, 3, 5, "blockMeshDict")
    assert np.allclose(g.xc, [-0.00075, -0.00025, 0.00025, 0.00075])
    assert np.allclose(g.zc, [0.0005, 0.0015, 0.0025, 0.0035, 0.0045])
    vals = np.arange(g.n_cells, dtype=float)     # i fastest
    xy = slice_plane(g, vals, "xy", 2)
    assert xy.shape == (3, 4) and xy[0, 0] == 2 * 12 and xy[1, 0] == 2 * 12 + 4
    zy = slice_plane(g, vals, "zy", 1)
    assert zy.shape == (3, 5) and zy[0, 1] == 12 + 1
    zx = slice_plane(g, vals, "zx", 0)
    assert zx.shape == (4, 5) and zx[3, 0] == 3


def test_grid_from_points_file(tmp_path):
    case = small_case(tmp_path, 2, 2, 2)
    pm = case / "constant" / "polyMesh"
    pm.mkdir(parents=True)
    xs, ys, zs = [-1e-3, 0, 1e-3], [0, 1e-3, 3e-3], [0, 2e-3, 5e-3]   # non-uniform y and z
    pts = [c for k in zs for j in ys for i in xs for c in (i, j, k)]
    head = HDR.format(fmt="binary", cls="vectorField", name="points").encode() + b"\n27\n("
    (pm / "points").write_bytes(head + struct.pack("<81d", *pts) + b")\n")
    g = structured_grid(case)
    assert g.source == "points"
    assert np.allclose(g.yc, [0.5e-3, 2e-3]) and np.allclose(g.zc, [1e-3, 3.5e-3])


def test_meltpool_metrics(tmp_path, cfg):
    case = small_case(tmp_path)
    g = structured_grid(case)
    n = g.n_cells
    t = case / "0.005"
    t.mkdir()
    alpha = np.ones(n)
    eps = np.zeros(n)
    T = np.full(n, 300.0)
    a3, e3, T3 = alpha.reshape(5, 3, 4), eps.reshape(5, 3, 4), T.reshape(5, 3, 4)
    a3[:, 0, :] = 0.0                   # gas layer at j = 0
    e3[:, 0, :] = 1.0                   # epsilon1 is 1 in the gas
    e3[1:3, 1, 1:3] = 1.0               # molten: k 1-2, j 1, i 1-2
    T3[1:3, 1, 1:3] = 2500.0
    T3[0, 0, 0] = 3000.0                # hottest cell is gas
    write_binary_field(t / "alpha.phase1", list(alpha))
    write_binary_field(t / "epsilon1", list(eps))
    write_binary_field(t / "Temperature", list(T))
    m = compute(case, "0.005", cfg)
    assert not m.error
    assert m.metal_cells == 5 * 2 * 4 and m.peak_T == 3000.0
    e = m.molten_eps
    assert e.cells == 4
    assert e.width_mm == pytest.approx(0.5) and e.length_mm == pytest.approx(1.0) and e.depth_mm == 0.0
    assert e.volume_mm3 == pytest.approx(4 * 0.5 * 1.0 * 1.0)
    assert m.molten_T.cells == 4
    cache = MeltCache(tmp_path / "cache.json")
    a = cache.get_or_compute(case, "0.005", cfg)
    b = MeltCache(tmp_path / "cache.json").get_or_compute(case, "0.005", cfg)
    assert a.molten_eps == b.molten_eps
    assert time_dirs(case) == [(0.005, "0.005")]
    assert scalar_fields_in(t) == ["Temperature", "alpha.phase1", "epsilon1"]


def test_meltpool_missing_fields_degrade(tmp_path, cfg):
    case = small_case(tmp_path)
    (case / "0.001").mkdir()
    m = compute(case, "0.001", cfg)
    assert m.error and m.molten_eps is None
