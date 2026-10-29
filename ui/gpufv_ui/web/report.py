"""Run report (File › Run report): one self-contained HTML page per case (settings, run and timing, melt pool
over time, experiment match, cross-sections of the latest time), printable to PDF from the browser. Charts are
inline SVG, slices inline PNG (encoded here: numpy + zlib), so the file can be mailed or archived as it is.
Saved in <case>/.gpufv-ui/reports/ (ui/.runtime/reports/<case> for a read-only case)."""

from __future__ import annotations

import base64
import html
import math
import re
import struct
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..adapter import cooling as co
from ..adapter import expmatch as em
from ..adapter import power_curve as pc
from ..adapter.cases import readonly_reason
from ..adapter.fields import field_exists, read_field, slice_plane, structured_grid, time_dirs
from ..adapter.foamdict import FoamDict
from ..adapter.launcher import env_from_run_sh
from ..config import RUNTIME_DIR
from .context import Ctx
from .theme import COLORMAPS

NAME_RX = re.compile(r"^report-\d{8}-\d{6}\.html$")
SERIES = ["#2a78d6", "#e07b00", "#1a9e55", "#b23ab8", "#c23b3b", "#6b6b6b"]


def esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


# -- images ----------------------------------------------------------------------------

def lut(stops: list[str], n: int = 256) -> np.ndarray:
    c = np.array([[int(s[i:i + 2], 16) for i in (1, 3, 5)] for s in stops], dtype=float)
    x = np.linspace(0, 1, len(stops))
    t = np.linspace(0, 1, n)
    return np.stack([np.interp(t, x, c[:, k]) for k in range(3)], axis=1).round().astype(np.uint8)


def png(rgb: np.ndarray) -> bytes:
    """(h, w, 3) uint8 -> PNG bytes (truecolour, no filter)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[r].tobytes() for r in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def slice_image(he: np.ndarray, ve: np.ndarray, vals: np.ndarray, cmap: list[str], vmin: float, vmax: float,
                blank: np.ndarray | None = None, max_px: int = 900) -> tuple[str, int, int]:
    """A (rows: vertical, cols: horizontal) cell slice on edges he, ve [mm] resampled to square pixels, the
    vertical axis up; blank cells light grey. Returns (data URI, width px, height px)."""
    if he[0] > he[-1]:                                                  # descending edges: flip to ascending
        he, vals = he[::-1], vals[:, ::-1]
        blank = blank[:, ::-1] if blank is not None else None
    if ve[0] > ve[-1]:
        ve, vals = ve[::-1], vals[::-1, :]
        blank = blank[::-1, :] if blank is not None else None
    hl, hh, vl, vh = he[0], he[-1], ve[0], ve[-1]
    px = max(min(np.diff(he).min(), np.diff(ve).min()), max(hh - hl, vh - vl) / max_px)
    w = max(1, int(round((hh - hl) / px)))
    h = max(1, int(round((vh - vl) / px)))
    xs = hl + (np.arange(w) + 0.5) * (hh - hl) / w
    ys = vh - (np.arange(h) + 0.5) * (vh - vl) / h                     # top row first
    i = np.clip(np.searchsorted(he, xs, side="right") - 1, 0, vals.shape[1] - 1)
    j = np.clip(np.searchsorted(ve, ys, side="right") - 1, 0, vals.shape[0] - 1)
    v = vals[j][:, i]
    t = np.clip((v - vmin) / ((vmax - vmin) or 1.0), 0, 1)
    rgb = lut(cmap)[np.rint(np.nan_to_num(t * 255)).astype(int)]
    if blank is not None:
        rgb[blank[j][:, i]] = (236, 236, 236)
    return "data:image/png;base64," + base64.b64encode(png(rgb)).decode(), w, h


def colourbar(cmap: list[str], vmin: float, vmax: float, unit: str, width: int = 260) -> str:
    gid = f"g{abs(hash((tuple(cmap), vmin, vmax))) % 10 ** 8}"
    stops = "".join(f"<stop offset='{k / (len(cmap) - 1):.3f}' stop-color='{c}'/>" for k, c in enumerate(cmap))
    return (f"<svg width='{width}' height='30' class='cbar'><defs><linearGradient id='{gid}'>{stops}</linearGradient>"
            f"</defs><rect x='0' y='0' width='{width}' height='10' fill='url(#{gid})'/>"
            f"<text x='0' y='24'>{_fmt(vmin)}</text><text x='{width}' y='24' text-anchor='end'>{_fmt(vmax)} {esc(unit)}"
            f"</text></svg>")


# -- charts ----------------------------------------------------------------------------

def _fmt(v: float) -> str:
    if v == 0 or not math.isfinite(v):
        return "0" if v == 0 else "–"
    a = abs(v)
    return f"{v:.3g}" if 1e-3 <= a < 1e5 else f"{v:.2e}"


def ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return [lo]
    step = 10 ** math.floor(math.log10((hi - lo) / n))
    for m in (1, 2, 2.5, 5, 10):
        if (hi - lo) / (step * m) <= n:
            step *= m
            break
    t0 = math.ceil(lo / step) * step
    return [round(t0 + k * step, 12) for k in range(int((hi - t0) / step + 1e-9) + 1)]


def svg_chart(series: list[tuple[str, list, str, bool]], *, x_name: str, y_name: str, w: int = 640, h: int = 260,
              equal: bool = False, invert_y: bool = False, y_min: float | None = None,
              y_max: float | None = None) -> str:
    """series: (name, [[x, y] | None, ...], colour, dashed). None breaks a line. equal: the same scale on both axes."""
    pts = [p for _, d, _, _ in series for p in d if p is not None and p[1] is not None]
    if not pts:
        return "<p class='muted'>No data.</p>"
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1 = min(xs), max(xs)
    y0 = min(ys) if y_min is None else y_min
    y1 = max(ys) if y_max is None else y_max
    if x1 == x0:
        x0, x1 = x0 - 1, x1 + 1
    if y1 == y0:
        y0, y1 = y0 - 1, y1 + 1
    L, R, T, B = 58, 14, 26, 40
    iw, ih = w - L - R, h - T - B
    if equal:
        s = max((x1 - x0) / iw, (y1 - y0) / ih)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        x0, x1 = cx - s * iw / 2, cx + s * iw / 2
        y0, y1 = cy - s * ih / 2, cy + s * ih / 2

    def X(v: float) -> float:
        return L + (v - x0) / (x1 - x0) * iw

    def Y(v: float) -> float:
        f = (v - y0) / (y1 - y0)
        return T + (f if invert_y else 1 - f) * ih
    out = [f"<svg width='{w}' height='{h}' class='chart'>"]
    for t in ticks(x0, x1):
        out.append(f"<line x1='{X(t):.1f}' x2='{X(t):.1f}' y1='{T}' y2='{T + ih}' class='grid'/>"
                   f"<text x='{X(t):.1f}' y='{T + ih + 14}' text-anchor='middle'>{_fmt(t)}</text>")
    for t in ticks(y0, y1):
        out.append(f"<line x1='{L}' x2='{L + iw}' y1='{Y(t):.1f}' y2='{Y(t):.1f}' class='grid'/>"
                   f"<text x='{L - 5}' y='{Y(t) + 3.5:.1f}' text-anchor='end'>{_fmt(t)}</text>")
    out.append(f"<rect x='{L}' y='{T}' width='{iw}' height='{ih}' class='frame'/>")
    out.append(f"<text x='{L + iw / 2}' y='{h - 6}' text-anchor='middle' class='axis'>{esc(x_name)}</text>"
               f"<text transform='translate(13,{T + ih / 2}) rotate(-90)' text-anchor='middle' class='axis'>"
               f"{esc(y_name)}</text>")
    lx = L
    for name, data, col, dashed in series:
        d, pen = [], "M"
        for p in data:
            if p is None or p[1] is None:
                pen = "M"
                continue
            d.append(f"{pen}{X(p[0]):.1f},{Y(p[1]):.1f}")
            pen = "L"
        dash = " stroke-dasharray='5 3'" if dashed else ""
        out.append(f"<path d='{' '.join(d)}' fill='none' stroke='{col}' stroke-width='1.6'{dash}/>")
        out.append(f"<line x1='{lx}' x2='{lx + 16}' y1='12' y2='12' stroke='{col}' stroke-width='2'{dash}/>"
                   f"<text x='{lx + 20}' y='15'>{esc(name)}</text>")
        lx += 30 + 6.2 * len(name)
    out.append("</svg>")
    return "".join(out)


# -- the report ----------------------------------------------------------------------------

CSS = """
:root { color-scheme: light; }
body { font: 13px/1.45 'Segoe UI', system-ui, sans-serif; color: #1d1d1f; background: #f4f4f2; margin: 0; }
main { max-width: 1060px; margin: 0 auto; padding: 24px 28px 60px; background: #fff; }
h1 { font-size: 22px; margin: 0 0 2px; } h2 { font-size: 15px; margin: 26px 0 8px; padding-bottom: 4px;
  border-bottom: 1px solid #ddd; text-transform: uppercase; letter-spacing: .5px; color: #444; }
.muted { color: #777; } .sub { color: #666; margin-bottom: 14px; }
.kpis { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); border: 1px solid #e2e2e2; }
.kpi { padding: 7px 10px; border-right: 1px solid #eee; border-bottom: 1px solid #eee; }
.kpi .k { font-size: 10.5px; color: #777; text-transform: uppercase; letter-spacing: .4px; }
.kpi .v { font-size: 16px; font-variant-numeric: tabular-nums; } .kpi .s { font-size: 11px; color: #666; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 3px 8px; border-bottom: 1px solid #eee; vertical-align: top; }
th { font-weight: 600; color: #555; background: #fafafa; } td.num, th.num { text-align: right; }
.mono { font-family: Consolas, monospace; font-size: 12px; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; } .fig { margin: 6px 0 12px; }
.fig img { image-rendering: pixelated; max-width: 100%; border: 1px solid #ddd; display: block; }
.cap { font-size: 12px; color: #555; margin: 4px 0; }
svg text { font: 10.5px 'Segoe UI', sans-serif; fill: #555; } svg .axis { fill: #333; font-size: 11px; }
svg .grid { stroke: #ececec; } svg .frame { fill: none; stroke: #bbb; }
.good { color: #0a8a3a; } .fair { color: #b87a00; } .poor { color: #c23b3b; }
.bar { position: sticky; top: 0; background: #fff; padding: 8px 0; text-align: right; border-bottom: 1px solid #eee; }
.bar button { font: inherit; padding: 4px 12px; cursor: pointer; }
@media print { body { background: #fff; } main { padding: 0; max-width: none; } .bar { display: none; }
  h2 { break-after: avoid; } .fig, svg, table { break-inside: avoid; } }
"""


def _kpi(k: str, v: str, s: str = "", cls: str = "") -> str:
    return (f"<div class='kpi'><div class='k'>{esc(k)}</div><div class='v {cls}'>{v}</div>"
            f"<div class='s'>{esc(s) or '&nbsp;'}</div></div>")


def report_dir(case: Path, cfg) -> Path:
    if readonly_reason(case, cfg) == "":
        return case / ".gpufv-ui" / "reports"
    return RUNTIME_DIR / "reports" / case.name


def build(ctx: Ctx, case: Path, *, all_times: bool = False, with_exp: bool = True,
          with_images: bool = True) -> Path:
    """Writes the report and returns its path (runs in a worker thread)."""
    from .views_results import cached_only, metrics_for
    from .views_workspace import _timing
    cfg = ctx.cfg
    mp = cfg.get("meltpool", {}) or {}
    info = ctx.state.case_info(case)
    names = [n for _, n in time_dirs(case)]
    latest = names[-1] if names else None
    grid = structured_grid(case)
    parts: list[str] = []
    stamp = time.strftime("%Y%m%d-%H%M%S")

    # -- melt pool over time
    later = [n for n in names if float(n) > 0]
    if all_times:
        ms = metrics_for(case, later, cfg)
    else:
        got = cached_only(case, later, cfg)
        if latest and latest in later and latest not in got:
            got[latest] = metrics_for(case, [latest], cfg)[0]
        ms = list(got.values())
    ms = sorted([m for m in ms if not m.error], key=lambda m: m.time)
    last = ms[-1] if ms else None

    # -- experiment match
    r: em.Result | None = None
    r_err = ""
    s = em.load_settings(case) if with_exp else None
    if s is not None and len(s.points) >= 3:
        try:
            r = em.compute(case, s, mp)
        except (em.MatchError, OSError, ValueError) as e:
            r_err = str(e)

    timing = _timing(case, ctx)

    # -- header and key numbers
    title = f"Run report: {case.name}"
    kp = [_kpi("Status", esc(info.status.label if info else "–"), info.status.detail if info else ""),
          _kpi("Simulated time", f"{float(latest) * 1e3:.3f} ms" if latest else "–",
               f"of {info.end_time * 1e3:.3f} ms" if info and info.end_time else ""),
          _kpi("Written times", str(len(names)), f"latest {latest}" if latest else "")]
    for k, label in (("Wall time (events)", "Wall time"), ("Average s/step", "Average s/step"),
                     ("Wall s per simulated ms", "Wall s / simulated ms")):
        if k in timing:
            kp.append(_kpi(label, esc(timing[k])))
    if last:
        fz = last.fusion_zone or last.molten_eps
        kp.append(_kpi("Peak T (latest)", f"{last.peak_T:.0f} K" if last.peak_T else "–",
                       f"Tmax {last.peak_Tmax:.0f} K" if last.peak_Tmax else ""))
        if fz:
            kp.append(_kpi("Fusion zone W / D / L", f"{fz.width_mm:.2f} / {fz.depth_mm:.2f} / {fz.length_mm:.2f} mm",
                           "fusionZone field" if last.fusion_zone else "molten now (epsilon1)"))
    if r is not None:
        kp.append(_kpi("Experiment IoU", f"{r.iou:.3f}", f"{Path(s.name).name or 'pasted'}, z = {r.z_mm:.2f} mm",
                       em.grade(r.iou)))
    parts.append(f"<div class='kpis'>{''.join(kp)}</div>")

    # -- settings
    rows = []
    docs: dict[str, FoamDict | None] = {}
    for st in cfg.settings:
        if st.file not in docs:
            try:
                docs[st.file] = FoamDict.from_file(case / st.file)
            except OSError:
                docs[st.file] = None
        d = docs[st.file]
        v = (d.get(st.path) if d else None) or "not set"
        rows.append(f"<tr><td>{esc(st.group)}</td><td>{esc(st.label)}</td><td class='num mono'>{esc(v)}</td>"
                    f"<td class='muted'>{esc(st.unit)}</td></tr>")
    fv = docs.get(pc.FILE)
    prof_text = co.profile_text(fv) if fv else None
    if prof_text is not None:                # gpuFV's beam power curve (not read by beamWeldFoam on the CPU)
        prof = pc.parse(prof_text)
        pts = prof[1] if prof else []
        end = pc.power_end(pts) if pts else None
        summary = (f"{len(pts)} points, peak {pc.peak(pts):.6g} W, power ends at "
                   f"{'%.6g ms' % (end * 1e3) if end is not None else 'never'}" if pts else "")
        rows.append(f"<tr><td>heat_source</td><td>Beam power curve (HS_Q_profile, gpuFV only)</td>"
                    f"<td class='num mono'>{esc(' '.join(prof_text.split()))}</td>"
                    f"<td class='muted'>{esc(summary or 'W')}</td></tr>")
    env = env_from_run_sh(case, cfg)
    for k in sorted(env):
        rows.append(f"<tr><td>run.sh</td><td class='mono'>{esc(k)}</td><td class='num mono'>{esc(env[k])}</td>"
                    f"<td class='muted'>env</td></tr>")
    parts.append("<h2>Settings</h2><table><tr><th>Group</th><th>Setting</th><th class='num'>Value</th>"
                 f"<th>Unit</th></tr>{''.join(rows)}</table>")
    if grid is not None:
        mesh = [("Block", f"{grid.nx} × {grid.ny} × {grid.nz} cells ({grid.n_cells:,})")]
        if grid.source != "indices":
            for a in "xyz":
                e = grid.edges(a) * 1e3
                dd = np.abs(np.diff(e)) * 1e3
                size = f"{dd.min():.1f}" if np.ptp(dd) <= 1e-6 * dd.max() else f"{dd.min():.1f} … {dd.max():.1f}"
                mesh.append((f"{a} range", f"{e[0]:.3f} … {e[-1]:.3f} mm, cells {size} µm"))
        parts.append("<h2>Mesh</h2><table>" + "".join(f"<tr><td>{esc(k)}</td><td>{esc(v)}</td></tr>" for k, v in mesh)
                     + "</table>")

    # -- run and timing
    parts.append("<h2>Run and timing</h2><table>" + "".join(
        f"<tr><td>{esc(k)}</td><td class='mono'>{esc(v)}</td></tr>" for k, v in timing.items()) + "</table>")
    cool = co.load(case)
    if cool is not None and (cool.enabled or cool.actions):
        rows = []
        for a in cool.actions:
            ch = ", ".join(f"{c.get('path')} {c.get('old')} → {c.get('new')}" for c in a.changes) or "–"
            rows.append(f"<tr><td class='num'>{a.sim_time:.6g}</td><td>{esc(' + '.join(a.kinds))}</td>"
                        f"<td>{esc(a.step)}</td><td class='mono'>{esc(ch)}</td><td>{esc(a.reason)}</td></tr>")
        parts.append(f"<h2>Cooling mode</h2><p>{'Enabled' if cool.enabled else 'Disabled'}; phase "
                     f"{esc(co.PHASES.get(cool.phase, cool.phase) or '–')}; laser off at "
                     f"{esc(co.fmt(cool.t_off) if cool.t_off is not None else '–')} s"
                     + (f"; time step switched at {cool.solid_since:.6g} s" if cool.solid_since is not None else "") + ".</p>"
                     + ("<table><tr><th class='num'>t [s]</th><th>Action</th><th>Step</th><th>controlDict</th>"
                        f"<th>Reason</th></tr>{''.join(rows)}</table>" if rows else ""))

    # -- melt pool
    if ms:
        dims = [("width (x)", [[m.time * 1e3, m.molten_eps.width_mm if m.molten_eps else 0] for m in ms], SERIES[0],
                 False),
                ("depth (y)", [[m.time * 1e3, m.molten_eps.depth_mm if m.molten_eps else 0] for m in ms], SERIES[1],
                 False),
                ("length (z)", [[m.time * 1e3, m.molten_eps.length_mm if m.molten_eps else 0] for m in ms], SERIES[2],
                 False)]
        peak = [("peak T", [[m.time * 1e3, m.peak_T] for m in ms], SERIES[4], False)]
        parts.append("<h2>Melt pool</h2><div class='two'><div>"
                     + svg_chart(dims, x_name="Simulated time [ms]", y_name="Molten pool (epsilon1 > 0.5) [mm]", w=500)
                     + "</div><div>" + svg_chart(peak, x_name="Simulated time [ms]", y_name="Peak T [K]", w=500)
                     + "</div></div>"
                     + f"<p class='muted'>{len(ms)} of {len(later)} written times"
                     + ("" if len(ms) == len(later) else " (the ones computed so far; tick 'every written time' "
                        "when creating the report for all)") + ". Width, depth and length are the extents between "
                        "the centres of the molten cells.</p>")
        if last:
            rows = []
            for label, e in (("Molten now (epsilon1 > 0.5)", last.molten_eps), ("T > Tsolidus", last.molten_T),
                             ("Fusion zone (fusionZone)", last.fusion_zone)):
                if e:
                    rows.append(f"<tr><td>{esc(label)}</td><td class='num'>{e.cells:,}</td><td class='num'>"
                                f"{e.width_mm:.3f}</td><td class='num'>{e.depth_mm:.3f}</td><td class='num'>"
                                f"{e.length_mm:.3f}</td><td class='num'>{e.volume_mm3:.3f}</td></tr>")
            parts.append(f"<p class='cap'>At the latest time (t = {last.time_name} s):</p><table><tr><th>Zone</th>"
                         "<th class='num'>Cells</th><th class='num'>Width [mm]</th><th class='num'>Depth [mm]</th>"
                         f"<th class='num'>Length [mm]</th><th class='num'>Volume [mm³]</th></tr>{''.join(rows)}"
                         "</table>")

    # -- experiment
    if r is not None:
        pct = r.area_diff_pct
        sec = svg_chart([("simulation", r.sim_outline, SERIES[1], False),
                         ("experiment", r.exp_outline, SERIES[2], True)],
                        x_name="X (centred) [mm]", y_name="Depth [mm]", w=420, h=400, equal=True, invert_y=True,
                        y_min=0)
        prof = svg_chart([("IoU", [[p[0], p[1]] for p in r.profile], SERIES[0], False)],
                         x_name="z [mm]", y_name="IoU", w=520, h=220, y_min=0, y_max=1)
        dep = svg_chart([("depth", [[p[0], p[2]] for p in r.profile], SERIES[1], False),
                         ("width", [[p[0], p[3]] for p in r.profile], SERIES[2], False),
                         (f"experiment depth", [[r.profile[0][0], r.exp_depth], [r.profile[-1][0], r.exp_depth]],
                          SERIES[3], True)], x_name="z [mm]", y_name="[mm]", w=520, h=200)
        table = ("<table><tr><th></th><th class='num'>Simulation</th><th class='num'>Experiment</th>"
                 "<th class='num'>Δ</th></tr>" + "".join(
                     f"<tr><td>{k}</td><td class='num'>{a:.3f}</td><td class='num'>{b:.3f}</td><td class='num'>"
                     f"{(a - b) / b * 100:+.1f} %</td></tr>" for k, a, b in (
                         ("Depth [mm]", r.sim_depth, r.exp_depth), ("Width [mm]", r.sim_width, r.exp_width),
                         ("Area [mm²]", r.sim_area, r.exp_area)) if b) + "</table>")
        parts.append(
            f"<h2>Experiment match</h2><p>Contour <b>{esc(Path(s.name).name or 'pasted')}</b> against "
            f"{esc(em.SOURCES.get(r.source, r.source))} at t = {esc(r.time_name)} s, cross-section z = {r.z_mm:.3f} mm "
            f"({esc(em.Z_MODES.get(r.z_mode, r.z_mode))}), centred on {esc(em.ALIGNS.get(r.align, r.align))}: "
            f"<b class='{em.grade(r.iou)}'>IoU {r.iou:.3f}</b>"
            + (f" (bottom {r.scores.get('bottom', 0):.3f}, centroid {r.scores.get('centroid', 0):.3f}, bbox "
               f"{r.scores.get('bbox', 0):.3f})" if len(r.scores) > 1 else "")
            + (f"; area difference {pct:+.1f} %" if pct is not None else "")
            + f"; simulation only {r.sim_only:.3f} mm², experiment only {r.exp_only:.3f} mm².</p>")
        parts.append(f"<div class='two'><div>{sec}</div><div>{table}<div class='fig'>{prof}</div>{dep}</div></div>")
    elif r_err:
        parts.append(f"<h2>Experiment match</h2><p class='poor'>{esc(r_err)}</p>")

    # -- cross-sections of the latest time
    if with_images and grid is not None and latest is not None and grid.source != "indices":
        imgs = _images(case, grid, latest, mp, r, last)
        if imgs:
            parts.append(f"<h2>Fields at t = {esc(latest)} s</h2>" + "".join(imgs))

    body = "".join(parts)
    page = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width, initial-scale=1'><title>{esc(title)}</title><style>{CSS}</style></head>"
            f"<body><main><div class='bar'><button onclick='window.print()'>Print / Save as PDF</button></div>"
            f"<h1>{esc(case.name)}</h1><div class='sub'>{esc(case)} · report of {time.strftime('%Y-%m-%d %H:%M')} · "
            f"gpuFV {esc(ctx.state.git_commit or '–')} · UI {esc(__version__)}</div>{body}</main></body></html>")
    d = report_dir(case, cfg)
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"report-{stamp}.html"
    out.write_text(page, encoding="utf-8")
    return out


def _images(case: Path, grid, latest: str, mp: dict, r: em.Result | None, last) -> list[str]:
    d = case / latest
    n = grid.n_cells
    try:
        T = read_field(d / str(mp.get("temperature_field", "Temperature"))).scalar(n)
        a = read_field(d / str(mp.get("metal_field", "alpha.phase1"))).scalar(n)
    except (OSError, ValueError):
        return []
    fz = None
    p = d / str(mp.get("fusion_zone_field", "fusionZone"))
    if field_exists(p):
        try:
            fz = read_field(p).scalar(n)
        except (OSError, ValueError):
            fz = None
    xe, ye, ze = (grid.edges(k) * 1e3 for k in "xyz")
    try:
        sign = em.original_surface(case, grid)[1]
    except (em.MatchError, OSError, ValueError):
        sign = 1
    ve = ye if sign > 0 else -ye                    # gas below the plate: flipped, so the beam side is on top
    zc, xc = np.asarray(grid.zc) * 1e3, np.asarray(grid.xc) * 1e3
    if r is not None:
        k = int(np.argmin(np.abs(zc - r.z_mm)))
    elif last is not None and (last.fusion_zone or last.molten_eps):
        e = last.fusion_zone or last.molten_eps
        k = int(np.argmin(np.abs(zc - sum(e.z_mm) / 2)))
    else:
        k = grid.nz // 2
    e = (last.fusion_zone or last.molten_eps) if last is not None else None
    i = int(np.argmin(np.abs(xc - sum(e.x_mm) / 2))) if e else grid.nx // 2
    out = []
    gas = a < 0.5
    tmin, tmax = float(np.nanmin(T[~gas])) if (~gas).any() else float(T.min()), float(T.max())
    inferno, blue = COLORMAPS["Inferno"], COLORMAPS.get("Blue", COLORMAPS["Inferno"])
    for plane, idx, he, where, hname in (("xy", k, xe, f"z = {zc[k]:.3f} mm", "x"),
                                         ("zy", i, ze, f"x = {xc[i]:.3f} mm", "z")):
        figs = []
        sl_t = slice_plane(grid, T, plane, idx)
        sl_g = slice_plane(grid, gas.astype(float), plane, idx) > 0.5
        uri, w, h = slice_image(he, ve, sl_t, inferno, tmin, tmax, blank=sl_g)
        figs.append(f"<div class='fig'><div class='cap'>Temperature, {plane} plane at {esc(where)} (gas blank)</div>"
                    f"<img src='{uri}' style='width:{min(w * 2, 480)}px'/>{colourbar(inferno, tmin, tmax, 'K')}</div>")
        if fz is not None:
            sl_f = slice_plane(grid, fz, plane, idx)
            uri, w, h = slice_image(he, ve, sl_f, blue, 0.0, 1.0, blank=sl_g & (sl_f < 0.5))
            figs.append(f"<div class='fig'><div class='cap'>Fusion zone (fusionZone), {plane} plane at {esc(where)}"
                        f"</div><img src='{uri}' style='width:{min(w * 2, 480)}px'/>{colourbar(blue, 0, 1, '')}</div>")
        out.append(f"<div class='two'>{''.join(figs)}</div><p class='muted'>Horizontal: {hname} "
                   f"({he.min():.2f} … {he.max():.2f} mm), vertical: y ({ye.min():.2f} … {ye.max():.2f} mm"
                   + (", upside down: the gas and the beam are on the -y side" if sign < 0 else "")
                   + "), equal scale.</p>")
    return out
