// gpuFV UI: 3-D volume view ("X-ray" style), plain WebGL2, no library.
// The server sends one scalar field as an RG8 3-D texture (R = value 1..255 times the mask, G = mask; see
// adapter/volume.py) plus per-axis lookup tables (graded meshes keep their true geometry). The fragment shader
// ray-marches the box: Blend (front-to-back, opacity from the value), Maximum (MIP, X-ray like), Average.
// Opacity, colours and the camera change here only: no server round trip.
(function () {
  "use strict";
  if (window.gfVolume) return;

  const VS = `#version 300 es
in vec2 pos; out vec2 ndc;
void main() { ndc = pos; gl_Position = vec4(pos, 0.0, 1.0); }`;

  const FS = `#version 300 es
precision highp float; precision highp sampler3D; precision highp sampler2D;
in vec2 ndc; out vec4 o;
uniform sampler3D vol; uniform sampler2D cmap; uniform sampler2D opac; uniform sampler2D lut;
uniform mat4 invVP; uniform vec3 bmax; uniform int mode; uniform int steps;
uniform float nlut; uniform float density; uniform vec3 bg;
uniform float isoU; uniform float isoA; uniform float ifaceA; uniform vec3 ifaceCol; uniform vec3 cells;
uniform vec3 clipOn; uniform vec3 clipPos; uniform vec3 clipSide; uniform int invOp;
uniform vec3 sliceOn; uniform vec3 slicePos; uniform float sliceA; uniform int volOn;
float lk(int row, float f) {
  float x = clamp(f, 0.0, 1.0) * (nlut - 1.0); int i = int(floor(x)); int j = min(i + 1, int(nlut) - 1);
  return mix(texelFetch(lut, ivec2(i, row), 0).r, texelFetch(lut, ivec2(j, row), 0).r, x - float(i));
}
vec2 at(vec3 p) { return texture(vol, vec3(lk(0, p.x), lk(1, p.y), lk(2, p.z))).rg; }
// surface normal from central differences of channel c (0: value x mask, 1: mask), in box space
vec3 normal(vec3 p, int c, vec3 rd) {
  vec3 h = 0.75 / cells; vec3 g;
  g.x = at(p + vec3(h.x, 0, 0))[c] - at(p - vec3(h.x, 0, 0))[c];
  g.y = at(p + vec3(0, h.y, 0))[c] - at(p - vec3(0, h.y, 0))[c];
  g.z = at(p + vec3(0, 0, h.z))[c] - at(p - vec3(0, 0, h.z))[c];
  g /= (2.0 * h * bmax);
  float l = length(g);
  return l > 0.0 ? -g / l : -rd;
}
float shade(vec3 n, vec3 rd) { return 0.35 + 0.65 * abs(dot(n, -rd)); }
// a box-space point removed by one of the clip planes (one per axis, any number on)
bool clipped(vec3 p) {
  for (int a = 0; a < 3; a++) if (clipOn[a] > 0.5 && (p[a] - clipPos[a]) * clipSide[a] < 0.0) return true;
  return false;
}
// the ray's state, front to back: composited colour / coverage of the layers (and of Blend's medium), the
// maximum / minimum shown so far (Maximum), the open opacity-weighted sum of Average
vec3 C; float A; float mx; float mn; float sum; float wsum; float exa;
// Average: close the stretch of the ray before a layer (its mean colour, its coverage) and start a new one
void flush() {
  if (wsum > 0.0) {
    float cov = 1.0 - exp(-3.0 * wsum * exa);
    C += (1.0 - A) * cov * texture(cmap, vec2(sum / wsum, 0.5)).rgb; A += (1.0 - A) * cov;
  }
  sum = 0.0; wsum = 0.0;
}
// a layer the ray meets (a slice, the iso-surface, the metal surface): colour c, opacity a, field value uL
// (-1: the metal surface, which has none). Blend: composited in place. Average: drawn over what lies behind
// it, under the mean of the stretch in front. Maximum: "the highest value wins": it shows only if nothing
// shown in front of it is hotter (with Invert: colder); the metal surface only if nothing is shown in front.
// A tie within 1 % of the colour range goes to the layer: the maximum of many cold samples in front is a hair
// above the cold value on a slice, which would otherwise let what lies behind the slice show through it
void layer(vec3 c, float a, float uL) {
  if (mode == 1) {
    bool none = mx < 0.0;
    if (!(uL < 0.0 ? none : (invOp == 1 ? uL <= mn + 0.01 : uL >= mx - 0.01))) return;
  } else if (mode == 2) flush();
  C += (1.0 - A) * a * c; A += (1.0 - A) * a;
}
// slices (ParaView's Slice): every slice plane the ray has reached by t, nearest first, at full colour; the
// clips do not cut them, hidden cells (gas) stay transparent. ts: the ray parameter of each plane, 1e30 = done
void slices(float t, inout vec3 ts, vec3 ro, vec3 rd) {
  for (int k = 0; k < 3; k++) {
    int b = -1; float tb = t;
    for (int a = 0; a < 3; a++) if (ts[a] <= tb) { tb = ts[a]; b = a; }
    if (b < 0) return;
    ts[b] = 1e30;
    vec2 s = at((ro + rd * tb) / bmax);
    if (s.g < 0.5) continue;
    float u = clamp((s.r / s.g * 255.0 - 1.0) / 254.0, 0.0, 1.0);
    layer(texture(cmap, vec2(u, 0.5)).rgb, sliceA, u);
  }
}
void main() {
  vec4 a = invVP * vec4(ndc, -1.0, 1.0); vec4 b = invVP * vec4(ndc, 1.0, 1.0);
  vec3 ro = a.xyz / a.w; vec3 rd = normalize(b.xyz / b.w - ro);
  vec3 inv = 1.0 / rd; vec3 t0 = -ro * inv; vec3 t1 = (bmax - ro) * inv;
  vec3 tmn = min(t0, t1); vec3 tmx = max(t0, t1);
  float tn = max(max(tmn.x, tmn.y), max(tmn.z, 0.0)); float tf = min(min(tmx.x, tmx.y), tmx.z);
  if (tf <= tn) { o = vec4(bg, 1.0); return; }
  float diag = length(bmax); float dt = diag / float(steps);
  float jit = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  // Blend: an opacity is "per layer 2 mean cells thick" (cube root of the volume per cell; ParaView's unit
  // distance is one cell), so a melt pool a few dozen cells across shows solid colour at density 1 whatever the
  // size of the plate around it (it was 10 % of the box diagonal, which washed small pools out)
  float hc = pow(bmax.x * bmax.y * bmax.z / (cells.x * cells.y * cells.z), 1.0 / 3.0);
  float ex = dt * density / (2.0 * hc);
  exa = dt * density * 10.0 / diag;            // Average: coverage per slab 10 % of the box diagonal
  C = vec3(0.0); A = 0.0; mx = -1.0; mn = 2.0; sum = 0.0; wsum = 0.0;
  float pu = -1.0; float pg = -1.0;
  vec3 ts = vec3(1e30);
  for (int a = 0; a < 3; a++) {
    if (sliceOn[a] < 0.5 || abs(rd[a]) < 1e-9) continue;
    float t = (slicePos[a] * bmax[a] - ro[a]) / rd[a];
    if (t >= tn && t <= tf) ts[a] = t;
  }
  for (int k = 0; k < 4096; k++) {
    float t = tn + (float(k) + jit) * dt;
    slices(min(t, tf), ts, ro, rd);
    if (t > tf || A > 0.985) break;
    if (volOn == 0) continue;
    vec3 p = (ro + rd * t) / bmax;
    if (clipped(p)) { pu = -1.0; pg = -1.0; continue; }
    vec2 s = at(p);
    if (ifaceA > 0.0) {                          // metal/gas interface: the mask crosses 0.5
      if (pg >= 0.0 && (s.g - 0.5) * (pg - 0.5) < 0.0) layer(ifaceCol * shade(normal(p, 1, rd), rd), ifaceA, -1.0);
      pg = s.g;
    }
    if (s.g < 0.004) { pu = -1.0; continue; }
    float u = clamp((s.r / s.g * 255.0 - 1.0) / 254.0, 0.0, 1.0);
    if (isoA > 0.0) {                            // iso-surface of the field: the value crosses isoU
      if (pu >= 0.0 && s.g > 0.5 && (u - isoU) * (pu - isoU) < 0.0)
        layer(texture(cmap, vec2(isoU, 0.5)).rgb * shade(normal(p, 0, rd), rd), isoA, isoU);
      pu = s.g > 0.5 ? u : -1.0;
    }
    if (A > 0.985) break;
    if (mode == 0) {
      float al = min(texture(opac, vec2(u, 0.5)).r * s.g, 0.999);
      float as1 = 1.0 - pow(1.0 - al, ex);
      C += (1.0 - A) * as1 * texture(cmap, vec2(u, 0.5)).rgb; A += (1.0 - A) * as1;
      if (A > 0.985) break;
    } else if (mode == 1) {                      // maximum (minimum when the opacity is inverted)
      if (s.g > 0.5 && texture(opac, vec2(u, 0.5)).r > 0.0) { mx = max(mx, u); mn = min(mn, u); }
    } else {                                     // average weighted by the opacity curve
      float w = texture(opac, vec2(u, 0.5)).r * s.g; sum += u * w; wsum += w;
    }
  }
  vec3 res = bg;
  if (mode == 1 && volOn == 1) {
    // the colour map at full strength (an X-ray / MIP image) of the whole ray, under the layers that won; the
    // opacity curve only decides which values count (window, min opacity 0)
    float u = invOp == 1 ? (mn > 1.0 ? -1.0 : mn) : mx;
    if (u >= 0.0) res = texture(cmap, vec2(u, 0.5)).rgb;
  }
  // average: each stretch between layers is the mean of the samples the opacity curve shows (a high-opacity
  // region dominates, the window and "invert" apply); its coverage grows with how much of the ray they fill
  if (mode == 2) flush();
  o = vec4(C + (1.0 - A) * res, 1.0);
}`;

  const LVS = `#version 300 es
in vec3 p; uniform mat4 VP; void main() { gl_Position = VP * vec4(p, 1.0); }`;
  const LFS = `#version 300 es
precision mediump float; uniform vec4 col; out vec4 o; void main() { o = col; }`;

  // streamlines: segments coloured by c (0..1 through the colour map); with "animate", dashes move along tau
  // (integration time), so they travel at the true relative speed of the flow
  const SVS = `#version 300 es
in vec3 p; in float c; in float tau; uniform mat4 VP; out float vc; out float vt;
void main() { vc = c; vt = tau; gl_Position = VP * vec4(p, 1.0); }`;
  const SFS = `#version 300 es
precision highp float; uniform sampler2D cmap; uniform float flow; uniform float anim; uniform float alpha;
uniform float tscale; in float vc; in float vt; out vec4 o;
void main() {
  float a = alpha;
  if (anim > 0.5) { float ph = fract(vt * tscale - flow); a *= 0.12 + 0.88 * smoothstep(0.7, 1.0, ph); }
  o = vec4(texture(cmap, vec2(vc, 0.5)).rgb, a);
}`;

  // ---- small matrix helpers (column-major, like WebGL) -------------------------------------------------------
  function mul(a, b) {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
      let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s;
    }
    return o;
  }
  function persp(fovy, asp, n, f) {
    const t = 1 / Math.tan(fovy / 2), o = new Float32Array(16);
    o[0] = t / asp; o[5] = t; o[10] = (f + n) / (n - f); o[11] = -1; o[14] = 2 * f * n / (n - f); return o;
  }
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function norm(a) { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function lookAt(e, t, up) {
    const z = norm(sub(e, t)), x = norm(cross(up, z)), y = cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
      -dot(x, e), -dot(y, e), -dot(z, e), 1]);
  }
  function invert(m) {
    const a = m, o = new Float32Array(16);
    const b00 = a[0] * a[5] - a[1] * a[4], b01 = a[0] * a[6] - a[2] * a[4], b02 = a[0] * a[7] - a[3] * a[4];
    const b03 = a[1] * a[6] - a[2] * a[5], b04 = a[1] * a[7] - a[3] * a[5], b05 = a[2] * a[7] - a[3] * a[6];
    const b06 = a[8] * a[13] - a[9] * a[12], b07 = a[8] * a[14] - a[10] * a[12], b08 = a[8] * a[15] - a[11] * a[12];
    const b09 = a[9] * a[14] - a[10] * a[13], b10 = a[9] * a[15] - a[11] * a[13], b11 = a[10] * a[15] - a[11] * a[14];
    let d = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (!d) return o; d = 1 / d;
    o[0] = (a[5] * b11 - a[6] * b10 + a[7] * b09) * d; o[1] = (a[2] * b10 - a[1] * b11 - a[3] * b09) * d;
    o[2] = (a[13] * b05 - a[14] * b04 + a[15] * b03) * d; o[3] = (a[10] * b04 - a[9] * b05 - a[11] * b03) * d;
    o[4] = (a[6] * b08 - a[4] * b11 - a[7] * b07) * d; o[5] = (a[0] * b11 - a[2] * b08 + a[3] * b07) * d;
    o[6] = (a[14] * b02 - a[12] * b05 - a[15] * b01) * d; o[7] = (a[8] * b05 - a[10] * b02 + a[11] * b01) * d;
    o[8] = (a[4] * b10 - a[5] * b08 + a[7] * b06) * d; o[9] = (a[1] * b08 - a[0] * b10 - a[3] * b06) * d;
    o[10] = (a[12] * b04 - a[13] * b02 + a[15] * b00) * d; o[11] = (a[9] * b02 - a[8] * b04 - a[11] * b00) * d;
    o[12] = (a[5] * b07 - a[4] * b09 - a[6] * b06) * d; o[13] = (a[0] * b09 - a[1] * b07 + a[2] * b06) * d;
    o[14] = (a[13] * b01 - a[12] * b03 - a[14] * b00) * d; o[15] = (a[8] * b03 - a[9] * b01 + a[10] * b00) * d;
    return o;
  }
  function hex(h) {
    h = (h || "#888888").trim().replace("#", "");
    if (h.length === 3) h = h.split("").map(c => c + c).join("");
    return [parseInt(h.slice(0, 2), 16) / 255, parseInt(h.slice(2, 4), 16) / 255, parseInt(h.slice(4, 6), 16) / 255];
  }
  function cssColour(name, fallback) {
    const v = getComputedStyle(document.body).getPropertyValue(name).trim();      // dark tokens live on <body>
    return v && v.startsWith("#") ? hex(v) : hex(fallback);
  }

  // ---- one viewer per canvas ---------------------------------------------------------------------------------
  class Viewer {
    constructor(canvas) {
      this.cv = canvas;
      const gl = canvas.getContext("webgl2", { preserveDrawingBuffer: true, antialias: true });
      if (!gl) throw new Error("WebGL2 is not available in this browser");
      this.gl = gl;
      this.prog = this.program(VS, FS); this.lprog = this.program(LVS, LFS); this.sprog = this.program(SVS, SFS);
      this.sbuf = gl.createBuffer(); this.scount = 0; this.shdr = null;
      this.quad = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      this.lbuf = gl.createBuffer(); this.lines = [];
      this.tex = { vol: null, cmap: gl.createTexture(), opac: gl.createTexture(), lut: null };
      this.opt = { mode: 0, minOp: 0.01, maxOp: 0.9, gamma: 1.0, density: 1, wlo: 0, whi: 1,
                   stops: ["#000004", "#fcffa4"], show: {} };
      this.cam = { theta: 0.75, phi: 0.5, dist: 1, target: [0, 0, 0] };
      this.L = [1, 1, 1]; this.hdr = null; this.moving = false; this.dirty = false;
      this.setCmap(this.opt.stops); this.setOpacity();
      this.mouse();
      new ResizeObserver(() => this.draw()).observe(canvas);
      new MutationObserver(() => this.draw()).observe(document.body, { attributes: true, attributeFilter: ["class"] });
    }
    program(vs, fs) {
      const gl = this.gl, p = gl.createProgram();
      for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
        const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
        gl.attachShader(p, sh);
      }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      return p;
    }
    tex2d(t, w, h, ifmt, fmt, type, data, filter) {
      const gl = this.gl;
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, ifmt, w, h, 0, fmt, type, data);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    }
    setCmap(stops, key = "cmap") {
      if (key === "cmap") this.opt.stops = stops;
      if (!this.tex[key]) this.tex[key] = this.gl.createTexture();
      const c = stops.map(hex), px = new Uint8Array(256 * 4);
      for (let i = 0; i < 256; i++) {
        const x = i / 255 * (c.length - 1), k = Math.min(Math.floor(x), c.length - 2), f = x - k;
        for (let j = 0; j < 3; j++) px[i * 4 + j] = Math.round(255 * (c[k][j] * (1 - f) + c[k + 1][j] * f));
        px[i * 4 + 3] = 255;
      }
      this.tex2d(this.tex[key], 256, 1, this.gl.RGBA8, this.gl.RGBA, this.gl.UNSIGNED_BYTE, px, this.gl.LINEAR);
    }
    setOpacity() {
      const o = this.opt, px = new Uint8Array(256), span = Math.max(o.whi - o.wlo, 1e-6);
      for (let i = 0; i < 256; i++) {
        const u = i / 255;
        const r = (u - o.wlo) / span, rr = o.invert ? 1 - r : r;           // invert: low values opaque
        const a = (u < o.wlo || u > o.whi) ? 0 : o.minOp + (o.maxOp - o.minOp) * Math.pow(rr, o.gamma);
        px[i] = Math.round(255 * Math.min(Math.max(a, 0), 1));
      }
      this.tex2d(this.tex.opac, 256, 1, this.gl.R8, this.gl.RED, this.gl.UNSIGNED_BYTE, px, this.gl.LINEAR);
    }
    set(o) {
      if (o.stops) this.setCmap(o.stops);
      if (o.sstops) this.setCmap(o.sstops, "scmap");
      Object.assign(this.opt, o);
      this.setOpacity();
      if (o.lines) this.setLines(o.lines);
      this.animLoop();
      this.draw();
    }
    toWorld(p) {           // display coordinates (mm) -> box space [0, L]; the depth axis is drawn upside down
      const h = this.hdr, f = h.flip || "";
      return [0, 1, 2].map(a => "xyz"[a] === f ? h.hi[a] - p[a] : p[a] - h.lo[a]);
    }
    setLines(boxes) {      // [{lo, hi, colour (css var or hex), alpha, key}]
      const v = [], segs = [];
      for (const b of boxes) {
        const lo = b.lo, hi = b.hi, start = v.length / 3;
        const c = [[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
                   [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]];
        for (const [i, j] of [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]])
          v.push(...this.toWorld(c[i]), ...this.toWorld(c[j]));
        const col = b.colour.startsWith("--") ? cssColour(b.colour, b.fallback || "#888888") : hex(b.colour);
        segs.push({ start, count: v.length / 3 - start, col: [...col, b.alpha ?? 0.9], key: b.key });
      }
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.lbuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW);
      this.lines = segs;
    }
    setStreams(buf, shdr) {            // Float32 (x, y, z [mm], c, tau) per vertex, pairs = segments
      const v = new Float32Array(buf);
      for (let i = 0; i < v.length; i += 5) {
        const w = this.toWorld([v[i], v[i + 1], v[i + 2]]); v[i] = w[0]; v[i + 1] = w[1]; v[i + 2] = w[2];
      }
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.sbuf);
      gl.bufferData(gl.ARRAY_BUFFER, v, gl.STATIC_DRAW);
      this.scount = v.length / 5; this.shdr = shdr;
      this.animLoop();
      this.draw();
    }
    animLoop() {
      if (this.anim || !(this.opt.animate && this.scount)) return;
      const tick = () => {
        if (!(this.opt.animate && this.scount) || !document.body.contains(this.cv)) { this.anim = null; this.render(); return; }
        this.render(true);
        this.anim = requestAnimationFrame(tick);
      };
      this.anim = requestAnimationFrame(tick);
    }
    load(buf, hdr) {
      const gl = this.gl, [nx, ny, nz] = hdr.shape, first = !this.hdr;
      const same = this.hdr && this.hdr.lo.join() === hdr.lo.join() && this.hdr.hi.join() === hdr.hi.join();
      this.hdr = hdr;
      this.L = [0, 1, 2].map(a => hdr.hi[a] - hdr.lo[a]);
      if (this.tex.vol) gl.deleteTexture(this.tex.vol);
      this.tex.vol = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_3D, this.tex.vol);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage3D(gl.TEXTURE_3D, 0, gl.RG8, nx, ny, nz, 0, gl.RG, gl.UNSIGNED_BYTE, new Uint8Array(buf));
      for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
                            [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
                            [gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_3D, k, v);
      const lut = new Float32Array(hdr.nlut * 3);
      for (let r = 0; r < 3; r++) lut.set(hdr.lut[r], r * hdr.nlut);
      if (!this.tex.lut) this.tex.lut = gl.createTexture();
      this.tex2d(this.tex.lut, hdr.nlut, 3, gl.R32F, gl.RED, gl.FLOAT, lut, gl.NEAREST);
      if (first || !same) this.preset("iso");
      if (hdr.lines) this.setLines(hdr.lines);
      this.draw();
    }
    preset(name) {
      const c = this.cam, d = Math.hypot(...this.L);
      c.target = this.L.map(x => x / 2); c.dist = 1.9 * d;
      const p = { iso: [0.75, 0.5], x: [Math.PI / 2, 0], z: [0, 0], top: [0, Math.PI / 2 - 1e-3],
                  side: [Math.PI / 2, 0], front: [0, 0] }[name] || [0.75, 0.5];
      [c.theta, c.phi] = p;
      this.draw();
    }
    matrices() {
      const c = this.cam, cv = this.cv;
      const e = [c.target[0] + c.dist * Math.cos(c.phi) * Math.sin(c.theta), c.target[1] + c.dist * Math.sin(c.phi),
                 c.target[2] + c.dist * Math.cos(c.phi) * Math.cos(c.theta)];
      const V = lookAt(e, c.target, [0, 1, 0]);
      const P = persp(30 * Math.PI / 180, cv.width / Math.max(cv.height, 1), c.dist / 100, c.dist * 10);
      return { VP: mul(P, V), V };
    }
    mouse() {
      const cv = this.cv; let last = null, btn = 0;
      cv.addEventListener("contextmenu", e => e.preventDefault());
      // middle button: pan, not the browser's autoscroll
      cv.addEventListener("mousedown", e => { if (e.button === 1) e.preventDefault(); });
      cv.addEventListener("auxclick", e => { if (e.button === 1) e.preventDefault(); });
      cv.addEventListener("pointerdown", e => { if (e.button === 1) e.preventDefault();
        last = [e.clientX, e.clientY]; btn = e.button === 0 && !e.shiftKey ? 0 : 1;
        cv.setPointerCapture(e.pointerId); this.moving = true; });
      cv.addEventListener("pointermove", e => {
        if (!last) return;
        const dx = e.clientX - last[0], dy = e.clientY - last[1]; last = [e.clientX, e.clientY];
        const c = this.cam;
        if (btn === 0) { c.theta -= dx * 0.008; c.phi = Math.max(-1.55, Math.min(1.55, c.phi + dy * 0.008)); }
        else {
          const { V } = this.matrices(), k = c.dist * 0.0012;
          const r = [V[0], V[4], V[8]], u = [V[1], V[5], V[9]];
          c.target = c.target.map((t, i) => t - (dx * r[i] - dy * u[i]) * k);
        }
        this.draw();
      });
      const up = () => { last = null; this.moving = false; this.draw(); };
      cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up);
      cv.addEventListener("wheel", e => { e.preventDefault(); this.cam.dist *= Math.exp(e.deltaY * 0.001);
        this.moving = true; clearTimeout(this.wt); this.wt = setTimeout(() => { this.moving = false; this.draw(); }, 180);
        this.draw(); }, { passive: false });
    }
    draw() {
      if (this.dirty) return;
      this.dirty = true;
      requestAnimationFrame(() => { this.dirty = false; this.render(); });
    }
    render(animating) {
      const gl = this.gl, cv = this.cv, dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      const w = Math.max(1, Math.round(cv.clientWidth * dpr)), h = Math.max(1, Math.round(cv.clientHeight * dpr));
      if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
      gl.viewport(0, 0, w, h);
      const bg = cssColour("--gf-panel", "#ffffff");
      gl.clearColor(bg[0], bg[1], bg[2], 1); gl.clear(gl.COLOR_BUFFER_BIT);
      if (!this.hdr) return;
      const { VP } = this.matrices(), p = this.prog;
      gl.useProgram(p);
      const U = n => gl.getUniformLocation(p, n);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, this.tex.vol); gl.uniform1i(U("vol"), 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.tex.cmap); gl.uniform1i(U("cmap"), 1);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.tex.opac); gl.uniform1i(U("opac"), 2);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, this.tex.lut); gl.uniform1i(U("lut"), 3);
      gl.uniformMatrix4fv(U("invVP"), false, invert(VP));
      gl.uniform3fv(U("bmax"), this.L);
      gl.uniform1i(U("mode"), this.opt.mode);
      gl.uniform1i(U("steps"), this.moving || animating ? 160 : 520);
      gl.uniform1f(U("nlut"), this.hdr.nlut);
      gl.uniform1f(U("density"), this.opt.density);
      gl.uniform3fv(U("bg"), bg);
      const o = this.opt;
      gl.uniform1f(U("isoU"), o.isoU ?? -1); gl.uniform1f(U("isoA"), o.isoOn ? (o.isoA ?? 0.85) : 0);
      gl.uniform1f(U("ifaceA"), o.ifaceOn ? (o.ifaceA ?? 0.3) : 0);
      gl.uniform3fv(U("ifaceCol"), cssColour("--gf-metal", "#b4bfcc"));
      gl.uniform3fv(U("cells"), this.hdr.shape);
      // clips: [{axis: 'x'|'y'|'z', value (display units), keep: 'above'|'below'}], slices: [{axis, value}]
      // -> box space (the flipped depth axis runs the other way)
      const hd = this.hdr;
      const boxPos = (i, v) => { const L = hd.hi[i] - hd.lo[i]; return hd.flip === "xyz"[i] ? (hd.hi[i] - v) / L : (v - hd.lo[i]) / L; };
      const cOn = [0, 0, 0], cPos = [0, 0, 0], cSide = [1, 1, 1], sOn = [0, 0, 0], sPos = [0, 0, 0];
      for (const c of o.clips || (o.clip ? [o.clip] : [])) {
        const i = "xyz".indexOf(c.axis);
        if (i < 0) continue;
        cOn[i] = 1; cPos[i] = boxPos(i, c.value);
        cSide[i] = (c.keep === "below" ? -1 : 1) * (hd.flip === c.axis ? -1 : 1);
      }
      for (const s of o.slices || []) {
        const i = "xyz".indexOf(s.axis);
        if (i >= 0) { sOn[i] = 1; sPos[i] = boxPos(i, s.value); }
      }
      gl.uniform1i(U("invOp"), o.invert ? 1 : 0);
      gl.uniform3fv(U("clipOn"), cOn); gl.uniform3fv(U("clipPos"), cPos); gl.uniform3fv(U("clipSide"), cSide);
      gl.uniform3fv(U("sliceOn"), sOn); gl.uniform3fv(U("slicePos"), sPos); gl.uniform1f(U("sliceA"), o.sliceA ?? 1);
      gl.uniform1i(U("volOn"), o.volume !== false ? 1 : 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.quad);
      const ap = gl.getAttribLocation(p, "pos");
      gl.enableVertexAttribArray(ap); gl.vertexAttribPointer(ap, 2, gl.FLOAT, false, 0, 0);
      if (o.volume !== false || sOn.some(x => x)) gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.disableVertexAttribArray(ap);
      if (this.scount && o.streams !== false) {
        const sp = this.sprog, S = n => gl.getUniformLocation(sp, n);
        gl.useProgram(sp);
        gl.uniformMatrix4fv(S("VP"), false, VP);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.tex.scmap || this.tex.cmap);
        gl.uniform1i(S("cmap"), 1);
        gl.uniform1f(S("alpha"), o.salpha ?? 0.85);
        gl.uniform1f(S("anim"), o.animate ? 1 : 0);
        const tref = (this.shdr && this.shdr.tref) || 1, ndash = o.ndash || 6;
        gl.uniform1f(S("tscale"), ndash / tref);
        gl.uniform1f(S("flow"), performance.now() / 1000 * (o.aspeed || 1));
        gl.bindBuffer(gl.ARRAY_BUFFER, this.sbuf);
        const names = ["p", "c", "tau"], sizes = [3, 1, 1], offs = [0, 12, 16], locs = [];
        for (let k = 0; k < 3; k++) {
          const l = gl.getAttribLocation(sp, names[k]); locs.push(l);
          gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, sizes[k], gl.FLOAT, false, 20, offs[k]);
        }
        gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.drawArrays(gl.LINES, 0, this.scount);
        gl.disable(gl.BLEND);
        for (const l of locs) gl.disableVertexAttribArray(l);
      }
      const sl = (o.slices || []).filter(s => "xyz".includes(s.axis));
      if (!this.lines.length && !sl.length) return;
      const lp = this.lprog; gl.useProgram(lp);
      gl.uniformMatrix4fv(gl.getUniformLocation(lp, "VP"), false, VP);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.lbuf);
      const al = gl.getAttribLocation(lp, "p");
      gl.enableVertexAttribArray(al); gl.vertexAttribPointer(al, 3, gl.FLOAT, false, 0, 0);
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      const show = this.opt.show || {};
      for (const s of this.lines) {
        if (show[s.key] === false) continue;
        gl.uniform4fv(gl.getUniformLocation(lp, "col"), s.col);
        gl.drawArrays(gl.LINES, s.start, s.count);
      }
      if (sl.length) {                 // the outline of each slice plane (a cold slice in X-ray is black on black)
        const v = [];
        for (const s of sl) {
          const i = "xyz".indexOf(s.axis), j = (i + 1) % 3, k = (i + 2) % 3, c = [];
          for (const [a, b] of [[0, 0], [1, 0], [1, 1], [0, 1]]) {
            const q = this.hdr.lo.slice();
            q[i] = s.value; q[j] = a ? this.hdr.hi[j] : this.hdr.lo[j]; q[k] = b ? this.hdr.hi[k] : this.hdr.lo[k];
            c.push(this.toWorld(q));
          }
          for (let m = 0; m < 4; m++) v.push(...c[m], ...c[(m + 1) % 4]);
        }
        if (!this.slbuf) this.slbuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.slbuf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.DYNAMIC_DRAW);
        gl.vertexAttribPointer(al, 3, gl.FLOAT, false, 0, 0);
        gl.uniform4fv(gl.getUniformLocation(lp, "col"), [...cssColour("--gf-muted", "#7b7f86"), 1]);
        gl.drawArrays(gl.LINES, 0, v.length / 3);
      }
      gl.disable(gl.BLEND); gl.disableVertexAttribArray(al);
    }
    png(name) {
      this.render();
      const a = document.createElement("a"); a.href = this.cv.toDataURL("image/png"); a.download = name; a.click();
    }
  }

  // ---- time playback: all frames downloaded once, swapped into the 3-D texture on a timer -------------------------
  class Player {
    constructor(v, buf, hdr) {
      this.v = v; this.buf = buf; this.hdr = hdr; this.i = 0; this.timer = null; this.fps = hdr.fps || 5;
      this.loop = hdr.loop !== false;
      const [nx, ny, nz] = hdr.shape; this.size = nx * ny * nz * 2; this.n = hdr.times.length;
    }
    el(k) { return document.getElementById("gfv-" + k + "-" + this.v.cv.id); }
    show(i) {
      const v = this.v, gl = v.gl, [nx, ny, nz] = this.hdr.shape;
      this.i = Math.max(0, Math.min(this.n - 1, i | 0));
      gl.bindTexture(gl.TEXTURE_3D, v.tex.vol);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, nx, ny, nz, gl.RG, gl.UNSIGNED_BYTE,
                       new Uint8Array(this.buf, this.i * this.size, this.size));
      const bz = (this.hdr.beam_z || [])[this.i];
      const lines = (this.hdr.lines || []).slice();
      if (bz !== null && bz !== undefined) lines.push({ lo: [this.hdr.beam_x, this.hdr.lo[1], bz],
        hi: [this.hdr.beam_x, this.hdr.hi[1], bz], key: "beam", colour: "--gf-beam", fallback: "#eb6834", alpha: 1 });
      v.setLines(lines);
      const t = this.el("t"), s = this.el("s");
      if (t) t.textContent = "t = " + (1e3 * this.hdr.times[this.i]).toFixed(3) + " ms (" + (this.i + 1) + " / " + this.n + ")";
      if (s) { s.max = this.n - 1; s.value = this.i; }
      v.draw();
    }
    play() {
      if (this.timer) return;
      const ic = this.el("p"); if (ic) ic.textContent = "pause";
      this.timer = setInterval(() => {
        if (this.i >= this.n - 1 && !this.loop) { this.pause(); return; }
        this.show(this.i >= this.n - 1 ? 0 : this.i + 1);
      }, 1000 / this.fps);
    }
    pause() {
      clearInterval(this.timer); this.timer = null;
      const ic = this.el("p"); if (ic) ic.textContent = "play_arrow";
    }
    setFps(f) { this.fps = Math.max(0.5, f); if (this.timer) { this.pause(); this.play(); } }
  }

  const viewers = {};
  function get(id) {
    const cv = document.getElementById(id);
    if (!cv) throw new Error("no canvas " + id);
    if (!viewers[id] || viewers[id].cv !== cv) viewers[id] = new Viewer(cv);
    return viewers[id];
  }
  window.gfVolume = {
    async load(id, url, hdr) {
      const t0 = performance.now();
      const r = await fetch(url, { cache: "no-store" });
      if (!r.ok) throw new Error("volume download: HTTP " + r.status);
      const buf = await r.arrayBuffer(), t1 = performance.now();
      const v = get(id); v.load(buf, hdr); v.render();
      return { bytes: buf.byteLength, fetch_ms: Math.round(t1 - t0), upload_ms: Math.round(performance.now() - t1) };
    },
    async frames(id, url, hdr) {
      const t0 = performance.now();
      const r = await fetch(url, { cache: "no-store" });
      if (!r.ok) throw new Error("frames download: HTTP " + r.status);
      const buf = await r.arrayBuffer(), v = get(id);
      if (v.player) v.player.pause();
      const [nx, ny, nz] = hdr.shape, size = nx * ny * nz * 2;
      v.load(buf.slice(0, size), hdr);
      v.player = new Player(v, buf, hdr); v.player.show(hdr.start || 0);
      return { bytes: buf.byteLength, ms: Math.round(performance.now() - t0) };
    },
    async streams(id, url, shdr) {
      const t0 = performance.now();
      const r = await fetch(url, { cache: "no-store" });
      if (!r.ok) throw new Error("streamlines download: HTTP " + r.status);
      const buf = await r.arrayBuffer(), v = get(id);
      v.setStreams(buf, shdr);
      return { bytes: buf.byteLength, ms: Math.round(performance.now() - t0) };
    },
    clearStreams(id) { const v = get(id); v.scount = 0; v.draw(); return true; },
    toggle(id) { const p = get(id).player; if (p) { p.timer ? p.pause() : p.play(); } return true; },
    step(id, d) { const p = get(id).player; if (p) { p.pause(); p.show(p.i + d); } return true; },
    seek(id, i) { const p = get(id).player; if (p) { p.pause(); p.show(+i); } return true; },
    fps(id, f) { const p = get(id).player; if (p) p.setFps(+f); return true; },
    loop(id, on) { const p = get(id).player; if (p) p.loop = !!on; return true; },
    stop(id) { const v = get(id); if (v.player) { v.player.pause(); v.player = null; } return true; },
    current(id) { const p = get(id).player; return p ? p.i : -1; },
    set(id, o) { get(id).set(o); return true; },
    preset(id, name) { get(id).preset(name); return true; },
    png(id, name) { get(id).png(name); return true; },
    ok() {
      try { return !!document.createElement("canvas").getContext("webgl2"); } catch (e) { return false; }
    },
  };
})();
