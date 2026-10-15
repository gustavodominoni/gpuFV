"""Domain schematics for Setup > Geometry & Mesh, as inline SVG.

Two views of the single block, depth (y) drawn downwards because the beam
enters from the y-min side:

  side     z (travel) horizontal: gas and plate, mesh lines, the beam path
           from t = 0 to endTime, the focal plane
  section  x horizontal: the beam axis (and oscillation band) and its spot
           width at the plate surface

Colours come from the theme's CSS variables, so the drawings follow the
light/dark theme. Pure functions (strings in, string out): tested.
"""

from __future__ import annotations

import math
from html import escape

from ..adapter import geometry as geo

W = 430          # drawing width of the box [px]
H_MAX = 250
H_MIN = 36
M_L, M_R, M_T, M_B = 54, 40, 30, 34


def _f(v: float) -> str:
    return f"{v:.1f}"


def _mm(v: float) -> str:
    return f"{round(v, 6) + 0.0:g}"


def domain_svg(*, view: str, lo_mm: list[float], hi_mm: list[float], n: list[int], grading: list[float],
               plates_mm: list[tuple[list[float], list[float]]], beam: geo.Beam | None = None,
               end_time: float | None = None, side_names: dict[str, str] | None = None,
               width: float = W, max_height: float = H_MAX) -> str:
    """view: "side" (z horizontal) or "section" (x horizontal); y downwards.
    Lengths in mm; the beam in SI units (as in fvSolution)."""
    h_ax = 2 if view == "side" else 0
    v_ax = 1
    lh, lv = hi_mm[h_ax] - lo_mm[h_ax], hi_mm[v_ax] - lo_mm[v_ax]
    if not (lh > 0 and lv > 0):
        return '<svg viewBox="0 0 10 10"></svg>'
    sx = width / lh
    sy = sx
    to_scale = True
    if lv * sy > max_height:
        sy = sx = max_height / lv
    if lv * sy < H_MIN:
        sy = H_MIN / lv
        to_scale = False
    bw, bh = lh * sx, lv * sy
    width, height = M_L + bw + M_R, M_T + bh + M_B

    def X(v: float) -> float:
        return M_L + (v - lo_mm[h_ax]) * sx

    def Y(v: float) -> float:
        return M_T + (v - lo_mm[v_ax]) * sy

    def clip_h(v: float) -> float:
        return min(max(v, lo_mm[h_ax]), hi_mm[h_ax])

    def clip_v(v: float) -> float:
        return min(max(v, lo_mm[v_ax]), hi_mm[v_ax])

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_f(width)} {_f(height)}" '
        f'style="width:100%;max-width:{_f(width * 1.25)}px;height:auto;font-family:var(--gf-font);font-size:10px">',
        '<defs><marker id="gfArrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" style="fill:var(--gf-beam)"/></marker></defs>',
        # gas (whole domain), then the plate boxes clipped to the domain
        f'<rect x="{_f(X(lo_mm[h_ax]))}" y="{_f(Y(lo_mm[v_ax]))}" width="{_f(bw)}" height="{_f(bh)}" '
        f'style="fill:var(--gf-gas)"/>',
    ]
    top_metal: float | None = None
    for blo, bhi in plates_mm:
        if any(min(bhi[a], hi_mm[a]) <= max(blo[a], lo_mm[a]) for a in range(3)):
            continue
        x0, x1 = clip_h(blo[h_ax]), clip_h(bhi[h_ax])
        y0, y1 = clip_v(blo[v_ax]), clip_v(bhi[v_ax])
        top_metal = y0 if top_metal is None else min(top_metal, y0)
        out.append(f'<rect x="{_f(X(x0))}" y="{_f(Y(y0))}" width="{_f((x1 - x0) * sx)}" '
                   f'height="{_f((y1 - y0) * sy)}" style="fill:var(--gf-metal)"/>')
    # mesh lines (at most ~40 per axis; every k-th when finer)
    for ax, horizontal in ((h_ax, True), (v_ax, False)):
        e = geo.axis_edges(lo_mm[ax], hi_mm[ax], int(n[ax]), float(grading[ax]))
        k = max(1, math.ceil(int(n[ax]) / 40))
        for v in e[k:-1:k]:
            if horizontal:
                out.append(f'<line x1="{_f(X(v))}" y1="{_f(M_T)}" x2="{_f(X(v))}" y2="{_f(M_T + bh)}" '
                           f'style="stroke:var(--gf-mesh);stroke-width:.6"/>')
            else:
                out.append(f'<line x1="{_f(M_L)}" y1="{_f(Y(v))}" x2="{_f(M_L + bw)}" y2="{_f(Y(v))}" '
                           f'style="stroke:var(--gf-mesh);stroke-width:.6"/>')
    out.append(f'<rect x="{_f(M_L)}" y="{_f(M_T)}" width="{_f(bw)}" height="{_f(bh)}" '
               f'style="fill:none;stroke:var(--gf-text2);stroke-width:1.2"/>')

    surf = top_metal if top_metal is not None else lo_mm[v_ax]
    if beam is not None and not beam.missing:
        if view == "side" and (beam.velocity or beam.lg):
            z0 = beam.zc(0.0) / geo.MM
            z1 = beam.zc(end_time) / geo.MM if end_time else z0
            a, b = clip_h(z0), clip_h(z1)
            ys = Y(surf)
            if b != a:
                out.append(f'<line x1="{_f(X(a))}" y1="{_f(ys - 4)}" x2="{_f(X(b))}" y2="{_f(ys - 4)}" '
                           f'style="stroke:var(--gf-beam);stroke-width:2" marker-end="url(#gfArrow)"/>')
            if lo_mm[h_ax] <= z0 <= hi_mm[h_ax]:
                out.append(f'<line x1="{_f(X(z0))}" y1="{_f(M_T - 18)}" x2="{_f(X(z0))}" y2="{_f(ys)}" '
                           f'style="stroke:var(--gf-beam);stroke-width:1.4;stroke-dasharray:3 2"/>')
                out.append(f'<text x="{_f(X(z0) + 3)}" y="{_f(M_T - 10)}" style="fill:var(--gf-beam)">beam, t = 0'
                           f'</text>')
            if end_time and lo_mm[h_ax] <= z1 <= hi_mm[h_ax] and abs(z1 - z0) > 1e-9:
                out.append(f'<text x="{_f(X(z1))}" y="{_f(ys - 9)}" text-anchor="end" style="fill:var(--gf-beam)">'
                           f't = {end_time * 1e3:.4g} ms</text>')
        if view == "section":
            xa, xb = beam.x_range()
            xa, xb = xa / geo.MM, xb / geo.MM
            w = beam.radius(surf * geo.MM) / geo.MM if beam.a else 0.0
            ys = Y(surf)
            xc = (xa + xb) / 2
            if lo_mm[h_ax] <= xc <= hi_mm[h_ax]:
                left, right = clip_h(xa - w), clip_h(xb + w)
                out.append(f'<path d="M{_f(X(xc) - 3)},{_f(M_T - 20)} L{_f(X(xc) + 3)},{_f(M_T - 20)} '
                           f'L{_f(X(right))},{_f(ys)} L{_f(X(left))},{_f(ys)} z" '
                           f'style="fill:var(--gf-beam);fill-opacity:.28;stroke:var(--gf-beam);stroke-width:1"/>')
                out.append(f'<line x1="{_f(X(xc))}" y1="{_f(M_T - 20)}" x2="{_f(X(xc))}" y2="{_f(ys)}" '
                           f'style="stroke:var(--gf-beam);stroke-width:1.2;stroke-dasharray:3 2"/>')
                out.append(f'<text x="{_f(X(xc) + 6)}" y="{_f(M_T - 10)}" style="fill:var(--gf-beam)">'
                           f'beam, spot {2 * w:.3g} mm</text>')
        fy = beam.focY / geo.MM
        if lo_mm[v_ax] <= fy <= hi_mm[v_ax]:
            out.append(f'<line x1="{_f(M_L)}" y1="{_f(Y(fy))}" x2="{_f(M_L + bw)}" y2="{_f(Y(fy))}" '
                       f'style="stroke:var(--gf-beam);stroke-width:1;stroke-dasharray:6 3"/>')
            out.append(f'<text x="{_f(M_L + bw + 4)}" y="{_f(Y(fy) + 3)}" style="fill:var(--gf-beam)">focus</text>')

    # axes: extents in mm, axis names, patch names on the sides
    hn, vn = "xyz"[h_ax], "xyz"[v_ax]
    muted = 'style="fill:var(--gf-muted)"'
    text2 = 'style="fill:var(--gf-text2)"'
    out.append(f'<text x="{_f(M_L)}" y="{_f(M_T + bh + 13)}" {muted}>{_mm(lo_mm[h_ax])}</text>')
    out.append(f'<text x="{_f(M_L + bw)}" y="{_f(M_T + bh + 13)}" text-anchor="end" {muted}>{_mm(hi_mm[h_ax])}</text>')
    out.append(f'<text x="{_f(M_L + bw / 2)}" y="{_f(M_T + bh + 26)}" text-anchor="middle" {text2}>'
               f'{hn} [mm] →</text>')
    out.append(f'<text x="{_f(M_L - 5)}" y="{_f(M_T + 9)}" text-anchor="end" {muted}>{_mm(lo_mm[v_ax])}</text>')
    out.append(f'<text x="{_f(M_L - 5)}" y="{_f(M_T + bh)}" text-anchor="end" {muted}>{_mm(hi_mm[v_ax])}</text>')
    out.append(f'<text x="{_f(M_L - 5)}" y="{_f(M_T + bh / 2 + 3)}" text-anchor="end" {text2}>{vn} [mm] ↓</text>')
    # patch names just inside each side of the box
    names = side_names or {}
    if names.get(f"{vn} min"):
        out.append(f'<text x="{_f(M_L + 18)}" y="{_f(M_T + 11)}" {text2}>{escape(names[f"{vn} min"])}</text>')
    if names.get(f"{vn} max"):
        out.append(f'<text x="{_f(M_L + bw / 2)}" y="{_f(M_T + bh - 4)}" text-anchor="middle" {text2}>'
                   f'{escape(names[f"{vn} max"])}</text>')
    if bh >= 70:
        yc = M_T + bh / 2
        for key, x in ((f"{hn} min", M_L + 11), (f"{hn} max", M_L + bw - 4)):
            if names.get(key):
                out.append(f'<text x="{_f(x)}" y="{_f(yc)}" text-anchor="middle" '
                           f'transform="rotate(-90 {_f(x)} {_f(yc)})" {text2}>{escape(names[key])}</text>')
    if not to_scale:
        out.append(f'<text x="{_f(M_L + bw)}" y="{_f(M_T - 4)}" text-anchor="end" {muted}>depth not to scale</text>')
    out.append("</svg>")
    return "".join(out)
