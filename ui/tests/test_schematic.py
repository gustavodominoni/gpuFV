"""Setup > Geometry & mesh schematics (pure SVG strings)."""

from gpufv_ui.adapter import geometry as geo
from gpufv_ui.web.schematic import domain_svg

LO, HI, N, G = [-1.5, 0.0, 0.0], [1.5, 3.0, 6.0], [12, 12, 24], [1.0, 1.0, 1.0]
# the tutorial's plate: y = 1..3 mm, unbounded in x and z (+-85 m, +-1 m in the file)
PLATE = [([-85000.0, 1.0, -1000.0], [85000.0, 3.0, 1000.0])]


def beam(**kw) -> geo.Beam:
    b = geo.Beam(Q=600.0, a=1.8e-4, bg=0.0, lg=1e-3, velocity=0.03, focY=1e-3, Y_R=1e-3)
    for k, v in kw.items():
        setattr(b, k, v)
    return b


def svg(view: str, **kw) -> str:
    args = dict(view=view, lo_mm=LO, hi_mm=HI, n=N, grading=G, plates_mm=PLATE, beam=beam(), end_time=0.1)
    args.update(kw)
    return domain_svg(**args)


def test_side_view():
    s = svg("side")
    assert s.startswith("<svg") and s.endswith("</svg>")
    # the plate clipped to the domain: z 0..6 mm, y 1..3 mm at 430/6 px per mm
    assert '<rect x="54.0" y="101.7" width="430.0" height="143.3" style="fill:var(--gf-metal)"/>' in s
    assert s.count("stroke:var(--gf-mesh)") == 23 + 11              # every inner line of z (24) and y (12)
    assert 'marker-end="url(#gfArrow)"' in s and "beam, t = 0" in s and "t = 100 ms" in s
    assert ">focus</text>" in s and "depth not to scale" not in s
    fine = svg("side", n=[90, 12, 180])
    assert fine.count("stroke:var(--gf-mesh)") == 35 + 11            # every 5th of 180 lines


def test_section_view():
    s = svg("section")
    assert "fill:var(--gf-metal)" in s and s.count("stroke:var(--gf-mesh)") == 11 + 11
    assert "beam, spot 0.36 mm" in s                                  # 2*HS_a at the focal plane = plate surface
    assert "beam, t = 0" not in s


def test_beam_absent_or_incomplete():
    for b in (None, beam(missing=["HS_Q"])):
        for view in ("side", "section"):
            s = svg(view, beam=b)
            assert "fill:var(--gf-metal)" in s
            assert "url(#gfArrow)\"" not in s and "beam," not in s and ">focus<" not in s


def test_degenerate_extents_are_harmless():
    empty = '<svg viewBox="0 0 10 10"></svg>'
    assert svg("side", hi_mm=[1.5, 3.0, 0.0]) == empty                  # z length 0
    assert svg("section", hi_mm=[-1.5, 3.0, 6.0]) == empty              # x length 0
    assert svg("side", lo_mm=[-1.5, 4.0, 0.0]) == empty                 # y max below y min
    # a thin domain is drawn with a stretched depth and says so
    thin = svg("side", hi_mm=[1.5, 0.01, 6.0], plates_mm=[])
    assert "depth not to scale" in thin and "fill:var(--gf-metal)" not in thin


def test_patch_labels_are_escaped():
    names = {"y min": "<b>top&co</b>", "y max": "low<er", "z min": 'a"b', "z max": "z>"}
    s = svg("side", side_names=names)
    assert "&lt;b&gt;top&amp;co&lt;/b&gt;" in s and "low&lt;er" in s and "a&quot;b" in s and "z&gt;" in s
    assert "<b>" not in s and "low<er" not in s
