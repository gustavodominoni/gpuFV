// gpuFV UI: drag-and-drop editor of the beam power curve (Setup › Heat source, MELTING HS_Q_profile). Plain SVG.
// Points are (time [ms], power [W]). Drag a point (Shift: power only, Ctrl: time only; times stay between the
// neighbours, power >= 0); double-click: add a point there; right-click a point: remove it (2 stay); wheel: zoom
// the time axis at the pointer (Shift+wheel: the power axis); drag the background: pan; "Fit": the whole curve.
// Values snap to a round step of the current zoom. On release the new points go to the server as the NiceGUI event
// gf_curve {id, pts}. The line follows gpuFV: linear between the points, the end values held outside (dashed).
(function () {
  "use strict";
  if (window.gfCurve) return;
  const NS = "http://www.w3.org/2000/svg";
  const M = { l: 52, r: 12, t: 10, b: 30 };
  const css = n => getComputedStyle(document.body).getPropertyValue(n).trim();

  function nice(span, n) {               // a round tick step for ~n ticks over span
    const raw = span / Math.max(n, 1), p = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / p;
    return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p;
  }
  function snap(x, per) {                // round to a power of ten at most one pixel's worth
    const s = Math.pow(10, Math.floor(Math.log10(Math.max(per, 1e-12))));
    return Math.round(x / s) * s;
  }
  function fmt(x) { return (+x.toPrecision(10)).toString(); }
  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  class Editor {
    constructor(box) {
      this.box = box; this.pts = []; this.view = null; this.endMs = 0;
      box.style.position = "relative"; box.style.userSelect = "none";
      this.svg = el("svg", { width: "100%", height: "100%" }, box);
      this.svg.style.display = "block"; this.svg.style.touchAction = "none";
      this.tip = document.createElement("div");
      this.tip.style.cssText = "position:absolute;pointer-events:none;font-size:11px;padding:1px 5px;border-radius:2px;" +
        "background:var(--gf-panel);border:1px solid var(--gf-accent);color:var(--gf-text);display:none;white-space:nowrap";
      box.appendChild(this.tip);
      this.fitBtn = document.createElement("button");
      this.fitBtn.textContent = "Fit"; this.fitBtn.title = "Show the whole curve";
      this.fitBtn.style.cssText = "position:absolute;right:14px;top:8px;font-size:11px;padding:0 6px;cursor:pointer;" +
        "border:1px solid var(--gf-border, #999);border-radius:3px;background:var(--gf-panel);color:var(--gf-text)";
      this.fitBtn.onclick = () => { this.fit(); this.draw(); };
      box.appendChild(this.fitBtn);
      this.events();
      new ResizeObserver(() => this.draw()).observe(box);
    }
    set(pts, endMs) {
      this.pts = pts.map(p => [+p[0], +p[1]]); this.endMs = +endMs || 0;
      const v = this.view, b = this.bounds();
      // keep the user's zoom unless the curve left it
      if (!v || b.x1 > v.x1 * 1.0001 || b.y1 > v.y1 || b.x0 < v.x0) this.fit();
      this.draw();
    }
    bounds() {
      const xs = this.pts.map(p => p[0]), ys = this.pts.map(p => p[1]);
      const x1 = Math.max(this.endMs, ...xs, 1e-3), y1 = Math.max(...ys, 1) * 1.15;
      return { x0: 0, x1, y0: 0, y1 };
    }
    fit() { this.view = this.bounds(); }
    size() { return [Math.max(this.box.clientWidth, 100), Math.max(this.box.clientHeight, 80)]; }
    sx(x) { const [w] = this.size(), v = this.view; return M.l + (x - v.x0) / (v.x1 - v.x0) * (w - M.l - M.r); }
    sy(y) { const [, h] = this.size(), v = this.view; return h - M.b - (y - v.y0) / (v.y1 - v.y0) * (h - M.t - M.b); }
    ix(px) { const [w] = this.size(), v = this.view; return v.x0 + (px - M.l) / (w - M.l - M.r) * (v.x1 - v.x0); }
    iy(py) { const [, h] = this.size(), v = this.view; return v.y0 + (h - M.b - py) / (h - M.t - M.b) * (v.y1 - v.y0); }
    perPx() {
      const [w, h] = this.size(), v = this.view;
      return [(v.x1 - v.x0) / (w - M.l - M.r), (v.y1 - v.y0) / (h - M.t - M.b)];
    }
    draw() {
      if (!this.view) return;
      const s = this.svg, [w, h] = this.size(), v = this.view;
      while (s.firstChild) s.removeChild(s.firstChild);
      const muted = css("--gf-muted") || "#7b7f86", grid = css("--gf-border") || "#ddd";
      const acc = css("--gf-accent") || "#2a78d6", text = css("--gf-text") || "#222";
      const clip = el("clipPath", { id: "gfc-clip-" + this.box.id }, el("defs", {}, s));
      el("rect", { x: M.l, y: M.t, width: w - M.l - M.r, height: h - M.t - M.b }, clip);
      // grid and ticks
      const dx = nice(v.x1 - v.x0, (w - M.l - M.r) / 80), dy = nice(v.y1 - v.y0, (h - M.t - M.b) / 40);
      for (let x = Math.ceil(v.x0 / dx) * dx; x <= v.x1 + 1e-12; x += dx) {
        el("line", { x1: this.sx(x), x2: this.sx(x), y1: M.t, y2: h - M.b, stroke: grid, "stroke-width": 1 }, s);
        el("text", { x: this.sx(x), y: h - M.b + 13, "font-size": 10, "text-anchor": "middle", fill: muted }, s)
          .textContent = fmt(x);
      }
      for (let y = Math.ceil(v.y0 / dy) * dy; y <= v.y1 + 1e-12; y += dy) {
        el("line", { x1: M.l, x2: w - M.r, y1: this.sy(y), y2: this.sy(y), stroke: grid, "stroke-width": 1 }, s);
        el("text", { x: M.l - 4, y: this.sy(y) + 3, "font-size": 10, "text-anchor": "end", fill: muted }, s)
          .textContent = fmt(y);
      }
      el("text", { x: (M.l + w - M.r) / 2, y: h - 3, "font-size": 10, "text-anchor": "middle", fill: muted }, s)
        .textContent = "time [ms]   (drag points · double-click: add · right-click: remove · wheel: zoom)";
      const yl = el("text", { x: 10, y: (M.t + h - M.b) / 2, "font-size": 10, "text-anchor": "middle", fill: muted,
                              transform: `rotate(-90 10 ${(M.t + h - M.b) / 2})` }, s);
      yl.textContent = "power [W]";
      const g = el("g", { "clip-path": `url(#gfc-clip-${this.box.id})` }, s);
      if (this.endMs > 0)                 // endTime
        el("line", { x1: this.sx(this.endMs), x2: this.sx(this.endMs), y1: M.t, y2: h - M.b, stroke: muted,
                     "stroke-dasharray": "2 3" }, g);
      const P = this.pts;
      if (P.length) {
        const ends = [[[Math.min(v.x0, P[0][0]), P[0][1]], P[0]], [P[P.length - 1], [Math.max(v.x1, P[P.length - 1][0]), P[P.length - 1][1]]]];
        for (const [a, b] of ends)        // held outside the table (gpuFV clamps)
          el("line", { x1: this.sx(a[0]), y1: this.sy(Math.max(a[1], 0)), x2: this.sx(b[0]), y2: this.sy(Math.max(b[1], 0)),
                       stroke: acc, "stroke-width": 1.5, "stroke-dasharray": "4 3", opacity: 0.7 }, g);
        el("polyline", { points: P.map(p => `${this.sx(p[0])},${this.sy(p[1])}`).join(" "), fill: "none",
                         stroke: acc, "stroke-width": 2 }, g);
        P.forEach((p, k) => {
          const c = el("circle", { cx: this.sx(p[0]), cy: this.sy(p[1]), r: this.drag && this.drag.k === k ? 7 : 5.5,
                                   fill: css("--gf-panel") || "#fff", stroke: acc, "stroke-width": 2 }, s);
          c.style.cursor = "grab"; c.dataset.k = k;
          el("title", {}, c).textContent = `P${k + 1}: ${fmt(p[0])} ms, ${fmt(p[1])} W`;
        });
      }
      el("rect", { x: M.l, y: M.t, width: w - M.l - M.r, height: h - M.t - M.b, fill: "none", stroke: text,
                   "stroke-opacity": 0.25 }, s);
    }
    local(e) { const r = this.svg.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
    showTip(px, py, txt) {
      Object.assign(this.tip.style, { display: "block", left: (px + 12) + "px", top: (py - 22) + "px" });
      this.tip.textContent = txt;
    }
    emit() {
      if (typeof emitEvent === "function") emitEvent("gf_curve", { id: this.box.id, pts: this.pts });
    }
    events() {
      const s = this.svg;
      s.addEventListener("contextmenu", e => {
        e.preventDefault();
        const k = e.target.dataset ? e.target.dataset.k : undefined;
        if (k === undefined || this.pts.length <= 2) return;
        this.pts.splice(+k, 1); this.draw(); this.emit();
      });
      s.addEventListener("pointerdown", e => {
        if (e.button !== 0) return;
        const k = e.target.dataset ? e.target.dataset.k : undefined;
        const [px, py] = this.local(e);
        s.setPointerCapture(e.pointerId);
        if (k !== undefined) this.drag = { k: +k, moved: false };
        else this.pan = { px, py, v: { ...this.view } };
      });
      s.addEventListener("pointermove", e => {
        const [px, py] = this.local(e);
        if (this.drag) {
          const d = this.drag, P = this.pts, [ppx, ppy] = this.perPx();
          let t = snap(this.ix(px), ppx), q = snap(this.iy(py), ppy);
          const lo = d.k > 0 ? P[d.k - 1][0] : 0, hi = d.k < P.length - 1 ? P[d.k + 1][0] : Infinity;
          const eps = Math.max(ppx * 0.01, 1e-6);
          t = Math.min(Math.max(t, lo + (d.k > 0 ? eps : 0)), hi - eps);
          q = Math.max(q, 0);
          if (e.shiftKey) t = P[d.k][0];
          if (e.ctrlKey || e.metaKey) q = P[d.k][1];
          P[d.k] = [+t.toPrecision(10), +q.toPrecision(10)]; d.moved = true;
          this.draw(); this.showTip(px, py, `P${d.k + 1}: ${fmt(P[d.k][0])} ms, ${fmt(P[d.k][1])} W`);
        } else if (this.pan) {
          const p = this.pan, [ppx, ppy] = this.perPx(), ddx = (px - p.px) * ppx, ddy = (py - p.py) * ppy;
          this.view = { x0: p.v.x0 - ddx, x1: p.v.x1 - ddx, y0: p.v.y0 + ddy, y1: p.v.y1 + ddy };
          if (this.view.y0 < 0) { this.view.y1 -= this.view.y0; this.view.y0 = 0; }
          this.draw();
        }
      });
      const up = () => {
        this.tip.style.display = "none";
        if (this.drag) { const m = this.drag.moved; this.drag = null; this.draw(); if (m) this.emit(); }
        this.pan = null;
      };
      s.addEventListener("pointerup", up); s.addEventListener("pointercancel", up);
      s.addEventListener("dblclick", e => {
        if (e.target.dataset && e.target.dataset.k !== undefined) return;
        const [px, py] = this.local(e), [ppx, ppy] = this.perPx();
        const t = snap(this.ix(px), ppx), q = Math.max(snap(this.iy(py), ppy), 0);
        if (this.pts.some(p => Math.abs(p[0] - t) < ppx)) return;          // on top of a point's time
        this.pts.push([+t.toPrecision(10), +q.toPrecision(10)]); this.pts.sort((a, b) => a[0] - b[0]);
        this.draw(); this.emit();
      });
      s.addEventListener("wheel", e => {
        e.preventDefault();
        const [px, py] = this.local(e), f = Math.exp(e.deltaY * 0.0015), v = this.view;
        if (e.shiftKey) {
          const y = this.iy(py);
          this.view = { ...v, y0: Math.max(0, y - (y - v.y0) * f), y1: y + (v.y1 - y) * f };
        } else {
          const x = this.ix(px);
          this.view = { ...v, x0: x - (x - v.x0) * f, x1: x + (v.x1 - x) * f };
        }
        this.draw();
      }, { passive: false });
    }
  }

  const eds = {};
  window.gfCurve = {
    set(id, pts, endMs) {
      const box = document.getElementById(id);
      if (!box) return false;
      if (!eds[id] || eds[id].box !== box) eds[id] = new Editor(box);
      eds[id].set(pts, endMs);
      return true;
    },
    points(id) { return eds[id] ? eds[id].pts : null; },
  };
})();
