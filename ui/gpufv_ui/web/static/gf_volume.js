// gpuFV UI: 3-D volume view ("X-ray" style), plain WebGL2, no library.
// The server sends one scalar field as an RG8 3-D texture (R = value 1..255 times the mask, G = mask; see
// adapter/volume.py; RGBA8 with up to two more fields in B and A) plus per-axis lookup tables (graded meshes keep
// their true geometry). The fragment shader ray-marches the box: Blend (front-to-back, opacity from the value),
// Maximum (MIP, X-ray like), Average. Opacity, colours, clips, contours and the camera change here only: no server
// round trip. The same shader, aimed at one pixel, finds the first visible point under the pointer (the ruler).
(function () {
  "use strict";
  if (window.gfVolume) return;
  const NISO = 6;                      // contours at once (adapter/volume.py MAX_CONTOURS)

  const VS = `#version 300 es
in vec2 pos; out vec2 ndc;
void main() { ndc = pos; gl_Position = vec4(pos, 0.0, 1.0); }`;

  const FS = `#version 300 es
precision highp float; precision highp sampler3D; precision highp sampler2D;
in vec2 ndc; out vec4 o;
uniform sampler3D vol; uniform sampler3D vol2; uniform float tmix; uniform vec4 warp; uniform vec2 warpS;
uniform sampler2D cmap; uniform sampler2D opac; uniform sampler2D lut; uniform sampler2D cmap2;
uniform mat4 invVP; uniform vec3 bmax; uniform int mode; uniform int steps;
uniform float nlut; uniform float density; uniform vec3 bg;
uniform float ifaceA; uniform vec3 ifaceCol; uniform vec3 cells;
uniform vec3 clipOn; uniform vec3 clipPos; uniform vec3 clipSide; uniform int invOp;
uniform vec3 sliceOn; uniform vec3 slicePos; uniform float sliceA; uniform int volOn;
uniform int nIso; uniform float isoU[${NISO}]; uniform vec4 isoCol[${NISO}]; uniform int isoBy;
uniform int vcOn; uniform int vcCh; uniform float vcU; uniform float vcSide; uniform float vcA;
uniform int pick; uniform vec2 pickNdc; uniform float pickOp;
float lk(int row, float f) {
  float x = clamp(f, 0.0, 1.0) * (nlut - 1.0); int i = int(floor(x)); int j = min(i + 1, int(nlut) - 1);
  return mix(texelFetch(lut, ivec2(i, row), 0).r, texelFetch(lut, ivec2(j, row), 0).r, x - float(i));
}
// the texture at box point p. While playback interpolates (tmix > 0) the two neighbouring frames are mixed in
// value (each channel over its mask) and the mask itself is mixed, so a cell shown in one frame only fades in or
// out over the interval (a cell hidden in one frame takes the other's value) instead of all of them switching at
// the midpoint. Following the beam (warpS.x > 0): near the beam the earlier frame is read warp.x behind and the
// later one warp.y ahead along z (box 0..1; the beam's travel since / until the writes), so the melt pool moves
// with the beam instead of fading out at one place and in at the next; the shift falls off as a Gaussian around
// the beam at warp.z (width warpS.x ahead of it in its direction warp.w, warpS.y behind, where the pool trails),
// so far parts stay put
vec4 at(vec3 p) {
  vec3 q = vec3(lk(0, p.x), lk(1, p.y), lk(2, p.z));
  if (tmix <= 0.0) return texture(vol, q);
  vec2 z = vec2(q.z);
  if (warpS.x > 0.0) {
    float d = p.z - warp.z; float sg = d * warp.w >= 0.0 ? warpS.x : warpS.y;
    float w = exp(-0.5 * d * d / (sg * sg));
    z = vec2(lk(2, p.z - warp.x * w), lk(2, p.z + warp.y * w));
  }
  vec4 s = texture(vol, vec3(q.xy, z.x)); vec4 s2 = texture(vol2, vec3(q.xy, z.y));
  bool h = s.g < 0.004; bool h2 = s2.g < 0.004;
  if (h && h2) return s;
  vec3 v = h ? s2.rba / s2.g : s.rba / s.g; vec3 v2 = h2 ? v : s2.rba / s2.g;
  float g = mix(s.g, s2.g, tmix);
  vec3 m = mix(v, v2, tmix) * g;
  return vec4(m.x, g, m.y, m.z);
}
// a channel (value 1..255 times the mask) -> its place 0..1 in its range
float un(float r, float g) { return clamp((r / g * 255.0 - 1.0) / 254.0, 0.0, 1.0); }
// surface normal from central differences of channel c (0: value x mask, 1: mask, 2: the clip field), box space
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
// maximum / minimum shown so far (Maximum), the open opacity-weighted sum of Average; picking: the ray parameter
// of the first layer or visible sample (-1: none yet), curT the parameter of the layer being drawn
vec3 C; float A; float mx; float mn; float sum; float wsum; float exa; float hitT; float curT;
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
  if (hitT < 0.0) hitT = curT;
  if (mode == 1) {
    bool none = mx < 0.0;
    if (!(uL < 0.0 ? none : (invOp == 1 ? uL <= mn + 0.01 : uL >= mx - 0.01))) return;
  } else if (mode == 2) flush();
  C += (1.0 - A) * a * c; A += (1.0 - A) * a;
}
// the clip by value keeps a sample (of the field, or of the field in B); hidden samples count as kept
bool vkept(vec4 s) {
  if (vcOn == 0 || s.g < 0.004) return true;
  return ((vcCh == 0 ? un(s.r, s.g) : un(s.b, s.g)) - vcU) * vcSide >= 0.0;
}
// slices (ParaView's Slice): every slice plane the ray has reached by t, nearest first, at full colour; the
// clip planes do not cut them (a slice stays whole in a box cut open), the clip by value does; hidden cells
// (gas) stay transparent. ts: the ray parameter of each plane, 1e30 = done
void slices(float t, inout vec3 ts, vec3 ro, vec3 rd) {
  for (int k = 0; k < 3; k++) {
    int b = -1; float tb = t;
    for (int a = 0; a < 3; a++) if (ts[a] <= tb) { tb = ts[a]; b = a; }
    if (b < 0) return;
    ts[b] = 1e30;
    vec4 s = at((ro + rd * tb) / bmax);
    if (s.g < 0.5 || !vkept(s)) continue;
    float u = un(s.r, s.g);
    curT = tb;
    layer(texture(cmap, vec2(u, 0.5)).rgb, sliceA, u);
  }
}
void main() {
  vec2 nd = pick == 1 ? pickNdc : ndc;
  vec4 a = invVP * vec4(nd, -1.0, 1.0); vec4 b = invVP * vec4(nd, 1.0, 1.0);
  vec3 ro = a.xyz / a.w; vec3 rd = normalize(b.xyz / b.w - ro);
  vec3 inv = 1.0 / rd; vec3 t0 = -ro * inv; vec3 t1 = (bmax - ro) * inv;
  vec3 tmn = min(t0, t1); vec3 tmx = max(t0, t1);
  float tn = max(max(tmn.x, tmn.y), max(tmn.z, 0.0)); float tf = min(min(tmx.x, tmx.y), tmx.z);
  if (tf <= tn) { o = pick == 1 ? vec4(0.0) : vec4(bg, 1.0); return; }
  float diag = length(bmax); float dt = diag / float(steps);
  float jit = pick == 1 ? 0.5 : fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  // Blend: an opacity is "per layer 2 mean cells thick" (cube root of the volume per cell; ParaView's unit
  // distance is one cell), so a melt pool a few dozen cells across shows solid colour at density 1 whatever the
  // size of the plate around it (it was 10 % of the box diagonal, which washed small pools out)
  float hc = pow(bmax.x * bmax.y * bmax.z / (cells.x * cells.y * cells.z), 1.0 / 3.0);
  float ex = dt * density / (2.0 * hc);
  exa = dt * density * 10.0 / diag;            // Average: coverage per slab 10 % of the box diagonal
  C = vec3(0.0); A = 0.0; mx = -1.0; mn = 2.0; sum = 0.0; wsum = 0.0; hitT = -1.0; curT = tn;
  float pu = -1.0; float pg = -1.0; float pc = -1.0; bool pk = true;
  vec3 ts = vec3(1e30);
  for (int a = 0; a < 3; a++) {
    if (sliceOn[a] < 0.5 || abs(rd[a]) < 1e-9) continue;
    float t = (slicePos[a] * bmax[a] - ro[a]) / rd[a];
    if (t >= tn && t <= tf) ts[a] = t;
  }
  for (int k = 0; k < 4096; k++) {
    float t = tn + (float(k) + jit) * dt;
    slices(min(t, tf), ts, ro, rd);
    if (pick == 1 && hitT >= 0.0) break;
    if (t > tf || A > 0.985) break;
    if (volOn == 0) continue;
    curT = t;
    vec3 p = (ro + rd * t) / bmax;
    if (clipped(p)) { pu = -1.0; pg = -1.0; pc = -1.0; continue; }
    vec4 s = at(p);
    if (ifaceA > 0.0) {                          // metal/gas interface: the mask crosses 0.5 (where the metal
      bool k = vkept(s);                         // side is kept by the clip by value)
      if (pg >= 0.0 && (s.g - 0.5) * (pg - 0.5) < 0.0 && (s.g > 0.5 ? k : pk))
        layer(ifaceCol * shade(normal(p, 1, rd), rd), ifaceA, -1.0);
      pg = s.g; pk = k;
    }
    if (s.g < 0.004) { pu = -1.0; pc = -1.0; continue; }
    float u = un(s.r, s.g);
    // clip by value (ParaView's Clip by Scalar): the samples on the other side of vcU (of the field, or of the
    // field in B) are left out; where the ray crosses vcU the cut face is drawn, coloured by the field there and
    // as opaque as the volume is at that value (its opacity curve, window, invert and density: a layer 2 mean
    // cells thick, as in Blend), times vcA
    if (vcOn == 1) {
      float c = vcCh == 0 ? u : un(s.b, s.g);
      if (vcA > 0.0 && pc >= 0.0 && s.g > 0.5 && (c - vcU) * (pc - vcU) < 0.0) {
        float uf = vcCh == 0 ? vcU : u;
        float af = vcA * (1.0 - pow(1.0 - min(texture(opac, vec2(uf, 0.5)).r, 0.999), density));
        if (af > 0.0) layer(texture(cmap, vec2(uf, 0.5)).rgb * shade(normal(p, vcCh, rd), rd), af, uf);
      }
      pc = s.g > 0.5 ? c : -1.0;
      if ((c - vcU) * vcSide < 0.0) { pu = -1.0; continue; }
    }
    // contours (iso-surfaces): the value crosses one of the iso-values between two samples, nearest first;
    // coloured by the colour map at the value, a colour of their own, or the field in A (isoBy, colour map 2)
    if (nIso > 0) {
      if (pu >= 0.0 && s.g > 0.5) {
        vec3 n = vec3(0.0); bool hasN = false;
        for (int j = 0; j < ${NISO}; j++) {
          if (j >= nIso) break;
          int kk = u > pu ? j : nIso - 1 - j;
          float v = isoU[kk];
          if ((u - v) * (pu - v) >= 0.0) continue;
          if (!hasN) { n = normal(p, 0, rd); hasN = true; }
          vec3 c = isoBy == 1 ? texture(cmap2, vec2(un(s.a, s.g), 0.5)).rgb
                 : (isoCol[kk].r < 0.0 ? texture(cmap, vec2(v, 0.5)).rgb : isoCol[kk].rgb);
          layer(c * shade(n, rd), isoCol[kk].a, v);
        }
      }
      pu = s.g > 0.5 ? u : -1.0;
    }
    if (pick == 1) {                             // the first sample above the pick opacity (or a layer above)
      if (hitT < 0.0 && texture(opac, vec2(u, 0.5)).r * s.g > pickOp) hitT = t;
      if (hitT >= 0.0) break;
      continue;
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
  if (pick == 1) {                               // where along the ray, 16 bits of [tn, tf] in R and G
    if (hitT < 0.0) { o = vec4(0.0); return; }
    float f = floor(clamp((hitT - tn) / max(tf - tn, 1e-9), 0.0, 1.0) * 65535.0 + 0.5);
    float hb = floor(f / 256.0);
    o = vec4(hb / 255.0, (f - hb * 256.0) / 255.0, 0.0, 1.0);
    return;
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
  function xf(m, v) {              // m (column-major 4x4) times the vec4 v
    return [0, 1, 2, 3].map(r => m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r] * v[3]);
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
  // probes: a per-time array at the shown time (linear between the two writes around it; where one has no
  // value, the nearer one's)
  function lerpAt(a, now) {
    if (!a) return null;
    const x = a[now.i], y = a[now.j], ok = v => v !== null && v !== undefined && isFinite(v);
    if (!ok(x) || !ok(y)) { const z = now.f < 0.5 ? x : y; return ok(z) ? z : null; }
    return x + now.f * (y - x);
  }
  function fmtv(v) {
    const a = Math.abs(v);
    return a !== 0 && (a < 1e-3 || a >= 1e5) ? v.toExponential(3) : String(+v.toPrecision(5));
  }
  function esc(s) { return String(s).replace(/[&<>]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]); }
  // 'P1 1834.2 K', 'P2 mean 1520 K'; '≈' between writes
  function probeText(it, d, now) {
    const reg = it.kind !== "point", key = reg ? (d.stat || "mean") : "v", v = lerpAt(it[key], now);
    return "P" + it.id + " " + (reg ? key + " " : "") + (v === null ? "–" : (now.f > 0 ? "≈" : "") + fmtv(v)) +
      (v !== null && d.unit ? " " + d.unit : "");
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
      this.rbuf = gl.createBuffer(); this.labels = [];
      this.pbuf = gl.createBuffer(); this.plabels = []; this.probes = null; this.ppGen = 0;
      this.tex = { vol: null, vol2: null, cmap: gl.createTexture(), opac: gl.createTexture(), lut: null };
      this.opt = { mode: 0, minOp: 0.01, maxOp: 0.9, gamma: 1.0, density: 1, wlo: 0, whi: 1,
                   stops: ["#000004", "#fcffa4"], show: {} };
      this.cam = { theta: 0.75, phi: 0.5, dist: 1, target: [0, 0, 0] };
      this.L = [1, 1, 1]; this.hdr = null; this.moving = false; this.dirty = false; this.tmix = 0;
      this.setCmap(this.opt.stops); this.setCmap(this.opt.stops, "cmap2"); this.setOpacity();
      // ruler labels: plain DOM over the canvas (its parent is position:relative)
      this.ov = document.createElement("div");
      this.ov.style.cssText = "position:absolute;inset:0;pointer-events:none;overflow:hidden";
      if (canvas.parentElement) canvas.parentElement.appendChild(this.ov);
      this.mouse();
      this.ro = new ResizeObserver(() => this.draw());
      this.ro.observe(canvas);
      // (the observer on <body> keeps this viewer reachable: dispose() disconnects it, else every visit to the view
      // leaked a WebGL context with its volume textures until the page was reloaded)
      this.mo = new MutationObserver(() => this.draw());
      this.mo.observe(document.body, { attributes: true, attributeFilter: ["class"] });
      canvas.addEventListener("webglcontextlost", e => {
        e.preventDefault();
        this.lost = true;
        if (this.player) this.player.pause();
        const m = document.createElement("div");
        m.style.cssText = "position:absolute;left:12px;top:12px;right:12px;padding:8px 10px;border-radius:6px;" +
          "background:rgba(180,40,40,.9);color:#fff;font:12px sans-serif;pointer-events:none";
        m.textContent = "The browser dropped this 3-D view's GPU context (GPU memory or a GPU reset). " +
          "Open the 3-D view again to reload the volume.";
        this.ov.appendChild(m);
      });
    }
    dispose() {
      // free the GPU side and every reference that keeps this viewer alive (its canvas has left the page)
      if (this.dead) return;
      this.dead = true;
      if (this.player) { this.player.pause(); this.player.buf = null; this.player = null; }
      if (this.anim) cancelAnimationFrame(this.anim);
      this.anim = null;
      if (this.ro) this.ro.disconnect();
      if (this.mo) this.mo.disconnect();
      const gl = this.gl;
      if (gl && !gl.isContextLost()) {
        for (const t of [...Object.values(this.tex), this.ptex]) if (t) gl.deleteTexture(t);
        for (const b of [this.sbuf, this.quad, this.lbuf, this.rbuf, this.pbuf, this.slbuf]) if (b) gl.deleteBuffer(b);
        for (const p of [this.prog, this.lprog, this.sprog]) if (p) gl.deleteProgram(p);
        const ext = gl.getExtension("WEBGL_lose_context");
        if (ext) ext.loseContext();
      }
      this.tex = {}; this.ptex = null;
      if (this.ov) this.ov.remove();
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
      if (o.cstops) this.setCmap(o.cstops, "cmap2");
      Object.assign(this.opt, o);
      this.setOpacity();
      this.cv.style.cursor = this.opt.pick ? "crosshair" : "grab";
      if (o.lines) this.setLines(o.lines);
      this.animLoop();
      this.draw();
    }
    toWorld(p) {           // display coordinates (mm) -> box space [0, L]; the depth axis is drawn upside down
      const h = this.hdr, f = h.flip || "";
      return [0, 1, 2].map(a => "xyz"[a] === f ? h.hi[a] - p[a] : p[a] - h.lo[a]);
    }
    fromWorld(w) {         // box space -> display coordinates (mm)
      const h = this.hdr, f = h.flip || "";
      return [0, 1, 2].map(a => "xyz"[a] === f ? h.hi[a] - w[a] : h.lo[a] + w[a]);
    }
    fmt() {                // texture format of the volume: RG8, or RGBA8 with the extra fields
      const gl = this.gl;
      return (this.hdr && this.hdr.nch === 4) ? { i: gl.RGBA8, f: gl.RGBA, n: 4 } : { i: gl.RG8, f: gl.RG, n: 2 };
    }
    vol2() {               // the second frame of an interpolated playback, made on first use
      const gl = this.gl;
      if (!this.tex.vol2) {
        const [nx, ny, nz] = this.hdr.shape, f = this.fmt();
        this.tex.vol2 = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_3D, this.tex.vol2);
        gl.texImage3D(gl.TEXTURE_3D, 0, f.i, nx, ny, nz, 0, f.f, gl.UNSIGNED_BYTE, null);
        this.texParams();
      }
      return this.tex.vol2;
    }
    texParams() {
      const gl = this.gl;
      for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
                            [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
                            [gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_3D, k, v);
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
      for (const k of ["vol", "vol2"]) if (this.tex[k]) { gl.deleteTexture(this.tex[k]); this.tex[k] = null; }
      this.tmix = 0;
      const f = this.fmt();
      this.tex.vol = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_3D, this.tex.vol);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage3D(gl.TEXTURE_3D, 0, f.i, nx, ny, nz, 0, f.f, gl.UNSIGNED_BYTE, new Uint8Array(buf));
      this.texParams();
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
      // the far plane reaches past the whole box from wherever the camera is: zoomed in (small dist), a far plane of
      // 10 dist clipped the lines (streamlines, rays, outline) while the ray-marched volume ignores it
      const L = this.L || [1, 1, 1], d = Math.hypot(...L);
      const off = Math.hypot(...c.target.map((t, i) => t - L[i] / 2));
      const P = persp(30 * Math.PI / 180, cv.width / Math.max(cv.height, 1), c.dist / 100,
                      c.dist * 10 + 2 * d + off);
      return { VP: mul(P, V), V };
    }
    mouse() {
      const cv = this.cv; let last = null, btn = 0, down = null, rdown = null;
      cv.addEventListener("contextmenu", e => e.preventDefault());
      // a right-click (no drag: right-drag pans) while picking stops it (ruler and probes, like Esc)
      cv.addEventListener("pointerdown", e => { rdown = e.button === 2 ? [e.clientX, e.clientY] : null; });
      cv.addEventListener("pointerup", e => {
        if (e.button !== 2 || !rdown || Math.hypot(e.clientX - rdown[0], e.clientY - rdown[1]) > 4) return;
        rdown = null;
        if (this.opt.pick && typeof emitEvent === "function") emitEvent("gfv_pick", { cid: cv.id, stop: true });
      });
      // middle button: pan, not the browser's autoscroll
      cv.addEventListener("mousedown", e => { if (e.button === 1) e.preventDefault(); });
      cv.addEventListener("auxclick", e => { if (e.button === 1) e.preventDefault(); });
      cv.addEventListener("pointerdown", e => { if (e.button === 1) e.preventDefault();
        last = [e.clientX, e.clientY]; btn = e.button === 0 && !e.shiftKey ? 0 : 1;
        down = btn === 0 ? [e.clientX, e.clientY] : null;
        cv.setPointerCapture(e.pointerId);
        // Radius ruler: the press picks the centre, the drag (not a rotation) draws the circle facing the camera
        if (this.opt.pick && this.opt.rulerDrag && btn === 0) {
          const p0 = this.pickAt(e.clientX, e.clientY);
          if (p0) { this.rdrag = { p0, w0: this.toWorld(p0), x0: e.clientX, y0: e.clientY }; last = null; return; }
        }
        this.moving = true; });
      // Radius ruler: the edge is the point under the pointer in the plane through the centre facing the camera
      const radiusEnd = e => {
        const d = this.rdrag, dx = e.clientX - d.x0, dy = e.clientY - d.y0;
        const { V } = this.matrices(), r = [V[0], V[4], V[8]], u = [V[1], V[5], V[9]], b = [V[2], V[6], V[10]];
        const depth = -(V[2] * d.w0[0] + V[6] * d.w0[1] + V[10] * d.w0[2] + V[14]);
        const s = 2 * depth * Math.tan(15 * Math.PI / 180) / Math.max(this.cv.clientHeight, 1);   // world per px
        const w1 = d.w0.map((w, i) => w + (dx * r[i] - dy * u[i]) * s), f = this.hdr.flip || "";
        return { q: this.fromWorld(w1), n: b.map((x, i) => "xyz"[i] === f ? -x : x), px: Math.hypot(dx, dy) };
      };
      const ring = () => {
        if (!this.ring) {
          this.ring = document.createElement("div");
          this.ring.style.cssText = "position:absolute;pointer-events:none;border:2px solid var(--gf-accent);" +
            "border-radius:50%;box-sizing:border-box";
          this.ov.appendChild(this.ring);
        }
        return this.ring;
      };
      cv.addEventListener("pointermove", e => {
        if (!this.rdrag) return;
        const d = this.rdrag, rr = cv.getBoundingClientRect(), px = Math.hypot(e.clientX - d.x0, e.clientY - d.y0);
        Object.assign(ring().style, { display: "block", left: (d.x0 - rr.left - px) + "px",
          top: (d.y0 - rr.top - px) + "px", width: 2 * px + "px", height: 2 * px + "px" });
      });
      cv.addEventListener("pointerup", e => {
        if (!this.rdrag) return;
        const end = radiusEnd(e), p0 = this.rdrag.p0;
        this.rdrag = null; if (this.ring) this.ring.style.display = "none";
        if (end.px > 3 && typeof emitEvent === "function") emitEvent("gfv_pick", { cid: cv.id, p: p0, q: end.q, n: end.n });
      });
      // ruler: a click (no drag) while picking sends the first visible point under the pointer to the server
      cv.addEventListener("pointerup", e => {
        if (!this.opt.pick || this.opt.rulerDrag || !down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
        this.moving = false;
        const p = this.pickAt(e.clientX, e.clientY);
        if (typeof emitEvent === "function") emitEvent("gfv_pick", { cid: cv.id, p: p });
      });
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
      if (this.dirty || this.dead || this.lost) return;
      this.dirty = true;
      requestAnimationFrame(() => { this.dirty = false; this.render(); });
    }
    render(animating) {
      if (this.dead || this.lost) return;
      const gl = this.gl, cv = this.cv, dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      const w = Math.max(1, Math.round(cv.clientWidth * dpr)), h = Math.max(1, Math.round(cv.clientHeight * dpr));
      if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
      gl.viewport(0, 0, w, h);
      const bg = cssColour("--gf-panel", "#ffffff");
      gl.clearColor(bg[0], bg[1], bg[2], 1); gl.clear(gl.COLOR_BUFFER_BIT);
      if (!this.hdr) return;
      const { VP } = this.matrices(), o = this.opt;
      this.drawVolume(VP, null, this.moving || animating ? 160 : 520, bg);
      this.drawStreams(VP);
      this.drawLines(VP);
      this.drawRulers(VP);
      this.drawProbes(VP);
    }
    // the ray-marched volume, slices and surfaces; pick: the NDC of one pixel to find the first visible point
    // (drawn into a 1 x 1 target), else null. Returns which slice planes are on.
    drawVolume(VP, pick, steps, bg) {
      const gl = this.gl, p = this.prog, o = this.opt;
      gl.useProgram(p);
      const U = n => gl.getUniformLocation(p, n);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_3D, this.tex.vol); gl.uniform1i(U("vol"), 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.tex.cmap); gl.uniform1i(U("cmap"), 1);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.tex.opac); gl.uniform1i(U("opac"), 2);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, this.tex.lut); gl.uniform1i(U("lut"), 3);
      gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, this.tex.cmap2); gl.uniform1i(U("cmap2"), 4);
      const mix = this.tmix > 0 && this.tex.vol2 ? this.tmix : 0;
      gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_3D, mix ? this.tex.vol2 : this.tex.vol);
      gl.uniform1i(U("vol2"), 5); gl.uniform1f(U("tmix"), mix);
      const wp = mix && this.warp ? this.warp : [0, 0, 0, 0, 0, 0];
      gl.uniform4fv(U("warp"), wp.slice(0, 4)); gl.uniform2fv(U("warpS"), wp.slice(4, 6));
      gl.uniformMatrix4fv(U("invVP"), false, invert(VP));
      gl.uniform3fv(U("bmax"), this.L);
      gl.uniform1i(U("mode"), o.mode);
      gl.uniform1i(U("steps"), steps);
      gl.uniform1f(U("nlut"), this.hdr.nlut);
      gl.uniform1f(U("density"), o.density);
      gl.uniform3fv(U("bg"), bg);
      gl.uniform1i(U("pick"), pick ? 1 : 0);
      gl.uniform2fv(U("pickNdc"), pick || [0, 0]);
      // picking: the first sample whose opacity is visibly above the floor of the opacity curve
      const floor = o.minOp ?? 0.01;
      gl.uniform1f(U("pickOp"), floor + Math.max(0.03 * ((o.maxOp ?? 0.9) - floor), 2 / 255));
      // contours: [{u (place in the colour range), col ('#rrggbb' or null: the colour map at u), a}]; the older
      // single iso-surface (isoOn, isoU, isoA) is the first contour
      const cs = (o.contours || (o.isoOn ? [{ u: o.isoU, col: null, a: o.isoA }] : [])).slice(0, NISO);
      const isoU = new Float32Array(NISO), isoCol = new Float32Array(4 * NISO);
      cs.forEach((c, k) => { isoU[k] = c.u; isoCol.set([...(c.col ? hex(c.col) : [-1, -1, -1]), c.a ?? 0.85], 4 * k); });
      gl.uniform1i(U("nIso"), cs.length); gl.uniform1fv(U("isoU"), isoU); gl.uniform4fv(U("isoCol"), isoCol);
      gl.uniform1i(U("isoBy"), o.contourBy && this.hdr.nch === 4 ? 1 : 0);
      // clip by value: {u (place in the range of the field, or of the field in B), ch: 0 | 2, side: 1 keeps
      // the values above, -1 below, a: opacity of the cut face}
      const vc = o.vclip && (o.vclip.ch !== 2 || this.hdr.nch === 4) ? o.vclip : null;
      gl.uniform1i(U("vcOn"), vc ? 1 : 0); gl.uniform1i(U("vcCh"), vc ? vc.ch : 0);
      gl.uniform1f(U("vcU"), vc ? vc.u : 0); gl.uniform1f(U("vcSide"), vc && vc.side < 0 ? -1 : 1);
      gl.uniform1f(U("vcA"), vc ? (vc.a ?? 1) : 0);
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
      return sOn;
    }
    // ruler: the first visible point (a slice, a surface, the first sample above the opacity floor) under the
    // pointer, in display coordinates (mm), or null. The shader returns where along the ray it is; the ray itself
    // is rebuilt here with the same matrices
    pickAt(cx, cy) {
      if (!this.hdr || !this.tex.vol) return null;
      const gl = this.gl, r = this.cv.getBoundingClientRect();
      const nd = [((cx - r.left) / r.width) * 2 - 1, 1 - ((cy - r.top) / r.height) * 2];
      if (!this.pfb) {
        this.ptex = gl.createTexture();
        this.tex2d(this.ptex, 1, 1, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, null, gl.NEAREST);
        this.pfb = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.pfb);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.ptex, 0);
      }
      const { VP } = this.matrices(), px = new Uint8Array(4);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.pfb);
      gl.viewport(0, 0, 1, 1); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
      this.drawVolume(VP, nd, 1024, [0, 0, 0]);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      this.draw();
      if (px[3] < 128) return null;
      const iv = invert(VP), a = xf(iv, [nd[0], nd[1], -1, 1]), b = xf(iv, [nd[0], nd[1], 1, 1]);
      const ro = [a[0] / a[3], a[1] / a[3], a[2] / a[3]];
      const rd = norm(sub([b[0] / b[3], b[1] / b[3], b[2] / b[3]], ro));
      let tn = 0, tf = Infinity;
      for (let k = 0; k < 3; k++) {
        const inv = 1 / (Math.abs(rd[k]) < 1e-12 ? 1e-12 : rd[k]), t0 = -ro[k] * inv, t1 = (this.L[k] - ro[k]) * inv;
        tn = Math.max(tn, Math.min(t0, t1)); tf = Math.min(tf, Math.max(t0, t1));
      }
      if (!(tf > tn)) return null;
      const t = tn + (px[0] * 256 + px[1]) / 65535 * (tf - tn);
      return this.fromWorld(ro.map((x, k) => Math.min(Math.max(x + rd[k] * t, 0), this.L[k])));
    }
    drawStreams(VP) {
      const gl = this.gl, o = this.opt;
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
    }
    drawLines(VP) {
      const gl = this.gl, o = this.opt;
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
    // ruler: each measurement {lines (polylines), marks (points), at, label; all in mm}: its lines, a cross at each
    // mark and the label at 'at' (a distance: the segment; a radius: the circle and centre to the first point); the
    // points picked so far of the next one (rulerP) crosses alone
    drawRulers(VP) {
      const gl = this.gl, o = this.opt, rs = o.rulers || [], cv = this.cv;
      const v = [], s = 0.012 * Math.hypot(...this.L);
      const cross = c => {
        for (let k = 0; k < 3; k++) {
          const d = [0, 0, 0]; d[k] = s;
          v.push(c[0] - d[0], c[1] - d[1], c[2] - d[2], c[0] + d[0], c[1] + d[1], c[2] + d[2]);
        }
      };
      for (const r of rs) {
        for (const line of r.lines || []) {
          const w = line.map(q => this.toWorld(q));
          for (let k = 1; k < w.length; k++) v.push(...w[k - 1], ...w[k]);
        }
        for (const q of r.marks || []) cross(this.toWorld(q));
      }
      for (const q of o.rulerP || []) cross(this.toWorld(q));
      if (v.length) {
        const lp = this.lprog; gl.useProgram(lp);
        gl.uniformMatrix4fv(gl.getUniformLocation(lp, "VP"), false, VP);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.rbuf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.DYNAMIC_DRAW);
        const al = gl.getAttribLocation(lp, "p");
        gl.enableVertexAttribArray(al); gl.vertexAttribPointer(al, 3, gl.FLOAT, false, 0, 0);
        gl.uniform4fv(gl.getUniformLocation(lp, "col"), [...cssColour("--gf-accent", "#2a78d6"), 1]);
        gl.drawArrays(gl.LINES, 0, v.length / 3);
        gl.disableVertexAttribArray(al);
      }
      while (this.labels.length > rs.length) this.labels.pop().remove();
      const placed = [];                   // label boxes so far: a label that would overlap one moves down
      rs.forEach((r, k) => {
        let el = this.labels[k];
        if (!el) {
          el = document.createElement("div");
          el.style.cssText = "position:absolute;transform:translate(-50%,-130%);font-size:11px;padding:0 4px;" +
            "border-radius:2px;white-space:nowrap;background:var(--gf-panel);color:var(--gf-text);" +
            "border:1px solid var(--gf-accent)";
          this.ov.appendChild(el); this.labels.push(el);
        }
        const c = xf(VP, [...this.toWorld(r.at), 1]);
        el.textContent = r.label;
        el.style.display = c[3] > 0 ? "block" : "none";
        if (c[3] <= 0) return;
        const x = ((c[0] / c[3]) * 0.5 + 0.5) * cv.clientWidth, w = el.offsetWidth, h = el.offsetHeight;
        let y = (0.5 - (c[1] / c[3]) * 0.5) * cv.clientHeight;
        const hit = y0 => placed.some(b => Math.abs(b.x - x) < (b.w + w) / 2 && Math.abs(b.y - y0) < (b.h + h) / 2 + 1);
        for (let n = 0; n < rs.length && hit(y); n++) y += h + 2;
        placed.push({ x, y, w, h });
        el.style.left = x + "px";
        el.style.top = y + "px";
      });
    }
    // probes: {times, unit, field, stat, items: [{id, kind (point | sphere | box), a, b, r (mm), colour,
    // colourDark, dz (z shift per time, moving with the beam) or null, v (a point) or mean / min / max per time}]}
    setProbes(d) { this.probes = d; this.ppGen++; this.draw(); }
    // the probes' time: the playback's (between writes too), else their only time; i, j: the times around it,
    // f: the weight of j (0 on a write)
    probeNow() {
      const d = this.probes, T = (d && d.times) || [], p = this.player;
      if (!T.length) return null;
      const t = p && p.hdr.times.length === T.length ? p.t : T[0], n = T.length - 1;
      if (t <= T[0]) return { t: T[0], i: 0, j: 0, f: 0 };
      if (t >= T[n]) return { t: T[n], i: n, j: n, f: 0 };
      let lo = 0, hi = n;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (T[m] <= t) lo = m; else hi = m; }
      const f = T[hi] > T[lo] ? (t - T[lo]) / (T[hi] - T[lo]) : 0;
      if (f < 1e-9) return { t, i: lo, j: lo, f: 0 };
      if (f > 1 - 1e-9) return { t, i: hi, j: hi, f: 0 };
      return { t, i: lo, j: hi, f };
    }
    drawProbes(VP) {
      const d = this.probes, items = (d && d.items) || [], now = this.probeNow(), cv = this.cv;
      while (this.plabels.length > items.length) this.plabels.pop().remove();
      if (!items.length || !now) { this.probePlot(null); return; }
      const dark = document.body.classList.contains("body--dark"), gl = this.gl, lp = this.lprog;
      const s = 0.015 * Math.hypot(...this.L);
      gl.useProgram(lp);
      gl.uniformMatrix4fv(gl.getUniformLocation(lp, "VP"), false, VP);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.pbuf);
      const al = gl.getAttribLocation(lp, "p");
      gl.enableVertexAttribArray(al);
      const placed = [];
      items.forEach((it, k) => {
        const dz = it.dz ? (lerpAt(it.dz, now) || 0) : 0, A = [it.a[0], it.a[1], it.a[2] + dz];
        const v = [], seg = (p, q) => v.push(...this.toWorld(p), ...this.toWorld(q));
        let at = A;
        if (it.kind === "point") {
          const w = this.toWorld(A);
          for (let c = 0; c < 3; c++) {
            const e = [0, 0, 0]; e[c] = s; v.push(w[0] - e[0], w[1] - e[1], w[2] - e[2], w[0] + e[0], w[1] + e[1], w[2] + e[2]);
          }
        } else if (it.kind === "sphere") {           // three great circles
          for (const [p, q] of [[0, 1], [1, 2], [0, 2]]) {
            let last = null;
            for (let m = 0; m <= 48; m++) {
              const ang = m / 48 * 2 * Math.PI, c = A.slice();
              c[p] += it.r * Math.cos(ang); c[q] += it.r * Math.sin(ang);
              if (last) seg(last, c);
              last = c;
            }
          }
        } else {                                       // the box's 12 edges
          const B = [it.b[0], it.b[1], it.b[2] + dz], lo = A.map((x, i) => Math.min(x, B[i])), hi = A.map((x, i) => Math.max(x, B[i]));
          const c = [[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
                     [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]];
          for (const [i, j] of [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]])
            seg(c[i], c[j]);
          at = lo.map((x, i) => (x + hi[i]) / 2);
        }
        const col = dark ? (it.colourDark || it.colour) : it.colour;
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.DYNAMIC_DRAW);
        gl.vertexAttribPointer(al, 3, gl.FLOAT, false, 0, 0);
        gl.uniform4fv(gl.getUniformLocation(lp, "col"), [...hex(col), 1]);
        gl.drawArrays(gl.LINES, 0, v.length / 3);
        let el = this.plabels[k];
        if (!el) {
          el = document.createElement("div");
          el.style.cssText = "position:absolute;transform:translate(10px,-50%);font-size:11px;padding:0 4px;" +
            "border-radius:2px;white-space:nowrap;background:var(--gf-panel);color:var(--gf-text);border:1px solid";
          this.ov.appendChild(el); this.plabels.push(el);
        }
        el.style.borderColor = col;
        el.textContent = probeText(it, d, now);
        const c = xf(VP, [...this.toWorld(at), 1]);
        el.style.display = c[3] > 0 ? "block" : "none";
        if (c[3] > 0) {                                // a label that would overlap an earlier one moves down
          const x = ((c[0] / c[3]) * 0.5 + 0.5) * cv.clientWidth, w = el.offsetWidth, h = el.offsetHeight;
          let y = (0.5 - (c[1] / c[3]) * 0.5) * cv.clientHeight;
          const hit = y0 => placed.some(b => Math.abs(b.x - x) < (b.w + w) / 2 + 10 && Math.abs(b.y - y0) < (b.h + h) / 2 + 1);
          for (let n = 0; n < items.length && hit(y); n++) y += h + 2;
          placed.push({ x, y, w, h });
          el.style.left = x + "px";
          el.style.top = y + "px";
        }
      });
      gl.disableVertexAttribArray(al);
      this.probePlot(now);
    }
    // the probes over time in the pane (gfv-pp-<canvas id>): one line per probe (a region: its statistic and a
    // light min-max band), the cursor at the shown time; a click goes to that time. Rebuilt only when the probes,
    // the width or the theme change; per frame only the cursor and the values move
    probePlot(now) {
      const box = document.getElementById("gfv-pp-" + this.cv.id);
      if (!box) return;
      const d = this.probes, items = (d && d.items) || [], T = (d && d.times) || [];
      if (!items.length || !now) { if (box.innerHTML) box.innerHTML = ""; this.pp = null; return; }
      const dark = document.body.classList.contains("body--dark"), W = box.clientWidth || 296, H = 132;
      const key = this.ppGen + "|" + W + "|" + dark, col = it => dark ? (it.colourDark || it.colour) : it.colour;
      const stat = d.stat || "mean", line = it => it.kind === "point" ? it.v : it[stat];
      if (!this.pp || this.pp.key !== key) {
        let svg = "";
        const m = { l: 48, r: 6, t: 6, b: 18 }, pw = W - m.l - m.r, ph = H - m.t - m.b, n = T.length;
        let X = null;
        if (n >= 2) {
          const ys = [];
          for (const it of items) for (const a of it.kind === "point" ? [it.v] : [it.min, it.max, it[stat]])
            for (const y of a || []) if (y !== null && y !== undefined && isFinite(y)) ys.push(y);
          let lo = ys.length ? Math.min(...ys) : 0, hi = ys.length ? Math.max(...ys) : 1;
          if (!(hi > lo)) { lo -= 1; hi += 1; }
          const pad = 0.05 * (hi - lo); lo -= pad; hi += pad;
          X = t => m.l + (t - T[0]) / (T[n - 1] - T[0]) * pw;
          const Y = y => m.t + (1 - (y - lo) / (hi - lo)) * ph, ok = y => y !== null && y !== undefined && isFinite(y);
          const pts = a => T.map((t, i) => ok(a[i]) ? X(t).toFixed(1) + "," + Y(a[i]).toFixed(1) : null).filter(Boolean);
          for (const it of items) {
            if (it.kind !== "point") {
              const up = T.map((t, i) => ok(it.min[i]) && ok(it.max[i]) ? [X(t), Y(it.max[i])] : null).filter(Boolean);
              const dn = T.map((t, i) => ok(it.min[i]) && ok(it.max[i]) ? [X(t), Y(it.min[i])] : null).filter(Boolean).reverse();
              if (up.length > 1) svg += `<polygon points='${[...up, ...dn].map(q => q[0].toFixed(1) + "," + q[1].toFixed(1)).join(" ")}' fill='${col(it)}' fill-opacity='0.15' stroke='none'/>`;
            }
            svg += `<polyline points='${pts(line(it) || []).join(" ")}' fill='none' stroke='${col(it)}' stroke-width='1.6'/>`;
          }
          const tx = (x, y, s, a) => `<text x='${x}' y='${y}' font-size='10' fill='currentColor' fill-opacity='0.7' text-anchor='${a}'>${s}</text>`;
          svg = `<rect x='${m.l}' y='${m.t}' width='${pw}' height='${ph}' fill='none' stroke='currentColor' stroke-opacity='0.25'/>` + svg +
            tx(m.l - 3, m.t + 9, fmtv(hi), "end") + tx(m.l - 3, m.t + ph, fmtv(lo), "end") +
            tx(m.l - 3, m.t + ph / 2 + 4, d.unit || "", "end") +
            tx(m.l, H - 4, (1e3 * T[0]).toFixed(3) + " ms", "start") + tx(W - m.r, H - 4, (1e3 * T[n - 1]).toFixed(3) + " ms", "end") +
            `<line class='cur' x1='0' x2='0' y1='${m.t}' y2='${m.t + ph}' stroke='currentColor' stroke-dasharray='3 2'/>`;
          svg = `<svg width='${W}' height='${H}' style='display:block;cursor:pointer;color:var(--gf-text)'>${svg}</svg>`;
        }
        box.innerHTML = svg + "<div class='gfpp-v' style='font-size:11px;line-height:1.5'></div>";
        const el = box.querySelector("svg");
        if (el) el.onclick = e => {                   // go to the clicked time
          const r = el.getBoundingClientRect(), p = this.player;
          if (!p || p.hdr.times.length !== n) return;
          const t = Math.max(T[0], Math.min(T[n - 1], T[0] + (e.clientX - r.left - m.l) / pw * (T[n - 1] - T[0])));
          p.pause();
          if (p.interp) p.showTime(t);
          else { let b = 0; T.forEach((x, i) => { if (Math.abs(x - t) < Math.abs(T[b] - t)) b = i; }); p.show(b); }
        };
        this.pp = { key, X, cur: box.querySelector(".cur"), vals: box.querySelector(".gfpp-v"), txt: "" };
      }
      const pp = this.pp;
      if (pp.X && pp.cur) { const x = pp.X(now.t).toFixed(1); pp.cur.setAttribute("x1", x); pp.cur.setAttribute("x2", x); }
      const txt = items.map(it => `<span style='color:${col(it)}'>■</span> ${esc(probeText(it, d, now))}`).join("<br>") +
        `<br><span style='opacity:0.7'>t = ${(1e3 * now.t).toFixed(3)} ms${d.field ? " · " + esc(d.field) : ""}</span>`;
      if (txt !== pp.txt) { pp.vals.innerHTML = txt; pp.txt = txt; }
    }
    png(name) {
      this.render();
      const a = document.createElement("a"); a.href = this.cv.toDataURL("image/png"); a.download = name; a.click();
    }
  }

  // ---- time playback: all frames downloaded once, swapped into the 3-D texture on a timer -------------------------
  // With "interpolate" the time runs continuously (the mean write interval per frame at the frame rate) and the
  // shader mixes the two written frames around it (v.tmix: the weight of the later one, from the times, which may
  // be uneven); the frames sit in v.tex.vol / v.tex.vol2, the textures swap places as the time moves on, so each
  // write is uploaded once.
  class Player {
    constructor(v, buf, hdr) {
      this.v = v; this.buf = buf; this.hdr = hdr; this.i = 0; this.timer = null; this.raf = null;
      this.fps = hdr.fps || 5; this.loop = hdr.loop !== false; this.interp = !!hdr.interp;
      this.follow = hdr.follow !== false;
      const [nx, ny, nz] = hdr.shape; this.size = nx * ny * nz * (hdr.nch || 2); this.n = hdr.times.length;
      this.t = hdr.times[0]; this.slot = [-1, -1];          // the frame in v.tex.vol, in v.tex.vol2
    }
    el(k) { return document.getElementById("gfv-" + k + "-" + this.v.cv.id); }
    playing() { return !!(this.timer || this.raf); }
    upload(k, i) {                     // frame i into vol (k = 0) or vol2 (k = 1)
      if (this.slot[k] === i) return;
      const v = this.v, gl = v.gl, [nx, ny, nz] = this.hdr.shape;
      gl.bindTexture(gl.TEXTURE_3D, k ? v.vol2() : v.tex.vol);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, 0, nx, ny, nz, v.fmt().f, gl.UNSIGNED_BYTE,
                       new Uint8Array(this.buf, i * this.size, this.size));
      this.slot[k] = i;
    }
    show(i) {                          // a written frame
      this.i = Math.max(0, Math.min(this.n - 1, i | 0));
      this.t = this.hdr.times[this.i];
      if (this.slot[1] === this.i && this.slot[0] !== this.i) this.swap();
      this.upload(0, this.i); this.v.tmix = 0;
      this.after(this.i, this.i, 0);
    }
    swap() { const x = this.v.tex; [x.vol, x.vol2] = [x.vol2, x.vol]; this.slot = [this.slot[1], this.slot[0]]; }
    showTime(t) {                      // any time between the first and the last frame
      const T = this.hdr.times, n = this.n;
      t = Math.max(T[0], Math.min(T[n - 1], +t)); this.t = t;
      let lo = 0, hi = n - 1;          // the last write at or before t
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (T[m] <= t) lo = m; else hi = m; }
      const i = T[hi] <= t ? hi : lo, j = Math.min(i + 1, n - 1);
      const f = j > i && T[j] > T[i] ? Math.min(Math.max((t - T[i]) / (T[j] - T[i]), 0), 1) : 0;
      if (f <= 0) { this.show(i); this.t = t; return; }
      if (this.slot[0] === j && this.slot[1] === i) this.swap();
      this.upload(0, i); this.upload(1, j);
      this.v.tmix = f; this.i = f < 0.5 ? i : j;
      this.after(i, j, f);
    }
    after(i, j, f) {                   // beam marker, read-out, slider of frame i, j mixed by f
      const h = this.hdr, B = h.beam_z || [], bi = B[i], bj = B[j];
      const near = f < 0.5 ? bi : bj, ok = x => x !== null && x !== undefined;
      const bz = ok(bi) && ok(bj) ? bi + f * (bj - bi) : near;
      // following the beam: the shifts of the two frames and the width of the region that moves (box 0..1 along
      // z): at least 3 mm (1 mm ahead) or twice (once) the travel between the writes, so the shift stays monotone.
      // The beam moves linearly in time and stops at h.beam_off (laser off), after which nothing moves
      const v = this.v; v.warp = null;
      if (this.follow && f > 0 && ok(bi) && ok(bj) && bi !== bj) {
        const T = h.times, off = ok(h.beam_off) ? h.beam_off : Infinity, t = T[i] + f * (T[j] - T[i]);
        const L = v.L[2], at = s => v.toWorld([h.beam_x, h.lo[1],
          bi + (bj - bi) * (Math.min(s, off) - T[i]) / (T[j] - T[i])])[2] / L;
        const zi = at(T[i]), zt = at(t), zj = at(T[j]), a = Math.abs(zj - zi);
        if (a > 0) v.warp = [zt - zi, zj - zt, zt, Math.sign(zj - zi), Math.max(a, 1 / L), Math.max(2 * a, 3 / L)];
      }
      const lines = (h.lines || []).slice();
      if (ok(bz)) lines.push({ lo: [h.beam_x, h.lo[1], bz], hi: [h.beam_x, h.hi[1], bz], key: "beam",
        colour: "--gf-beam", fallback: "#eb6834", alpha: 1 });
      this.v.setLines(lines);
      const kept = (h.kept || [])[this.i], tl = this.el("t"), s = this.el("s");
      const tail = (ok(kept) ? " · " + kept.toLocaleString("en-US") + " cells kept" : "");
      if (tl) tl.textContent = "t = " + (1e3 * this.t).toFixed(3) + " ms (" + (f > 0
        ? "between writes " + (i + 1) + " and " + (j + 1) + " of " + this.n : (i + 1) + " / " + this.n) + ")" + tail;
      if (s) {
        if (this.interp) { s.min = h.times[0]; s.max = h.times[this.n - 1]; s.step = "any"; s.value = this.t; }
        else { s.min = 0; s.max = this.n - 1; s.step = 1; s.value = this.i; }
      }
      this.v.draw();
    }
    seek(x) { if (this.interp) this.showTime(x >= 1e9 ? Infinity : x); else this.show(x); }
    step(d) {                          // to the next / previous write
      if (!this.interp) { this.show(this.i + d); return; }
      const T = this.hdr.times;
      let k = d > 0 ? T.findIndex(x => x > this.t + 1e-15) : T.length - 1 - [...T].reverse().findIndex(x => x < this.t - 1e-15);
      if (k < 0 || k >= this.n) k = d > 0 ? this.n - 1 : 0;
      this.show(k);
    }
    play() {
      if (this.playing()) return;
      const ic = this.el("p"); if (ic) ic.textContent = "pause";
      const T = this.hdr.times, n = this.n;
      if (!this.interp) {
        this.timer = setInterval(() => {
          if (this.i >= n - 1 && !this.loop) { this.pause(); return; }
          this.show(this.i >= n - 1 ? 0 : this.i + 1);
        }, 1000 / this.fps);
        return;
      }
      if (this.t >= T[n - 1]) this.showTime(T[0]);
      const rate = (T[n - 1] - T[0]) / Math.max(n - 1, 1) * this.fps;    // simulated seconds per second
      let last = performance.now();
      const tick = now => {
        if (!document.body.contains(this.v.cv)) { this.raf = null; return; }
        let t = this.t + Math.min(now - last, 250) / 1000 * rate; last = now;
        if (t >= T[n - 1]) {
          if (!this.loop) { this.showTime(T[n - 1]); this.pause(); return; }
          t = T[0];
        }
        this.showTime(t);
        this.raf = requestAnimationFrame(tick);
      };
      this.raf = requestAnimationFrame(tick);
    }
    pause() {
      clearInterval(this.timer); this.timer = null;
      if (this.raf) cancelAnimationFrame(this.raf); this.raf = null;
      const ic = this.el("p"); if (ic) ic.textContent = "play_arrow";
    }
    setFps(f) { this.fps = Math.max(0.5, f); if (this.playing()) { this.pause(); this.play(); } }
    setFollow(on) { this.follow = !!on; if (this.interp && !this.playing()) this.showTime(this.t); }
    setInterp(on) {
      const was = this.playing(); this.pause();
      this.interp = !!on;
      if (this.interp) this.showTime(this.t);
      else this.show(this.i);
      if (was) this.play();
    }
  }

  const viewers = {};
  function sweep() {
    // viewers whose canvas has left the page (the view was closed or drawn again: each drawing has a new canvas id)
    for (const [id, v] of Object.entries(viewers)) {
      if (!document.body.contains(v.cv)) { v.dispose(); delete viewers[id]; }
    }
  }
  setInterval(sweep, 5000);           // also when the 3-D view is left for another view (no get() then)
  function get(id) {
    const cv = document.getElementById(id);
    if (!cv) throw new Error("no canvas " + id);
    if (!viewers[id] || viewers[id].cv !== cv) {
      sweep();
      if (viewers[id]) viewers[id].dispose();
      viewers[id] = new Viewer(cv);
    }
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
      const [nx, ny, nz] = hdr.shape, size = nx * ny * nz * (hdr.nch || 2);
      v.load(buf.slice(0, size), hdr);
      v.player = new Player(v, buf, hdr); v.player.slot[0] = 0; v.player.show(hdr.start || 0);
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
    toggle(id) { const p = get(id).player; if (p) { p.playing() ? p.pause() : p.play(); } return true; },
    step(id, d) { const p = get(id).player; if (p) { p.pause(); p.step(+d); } return true; },
    seek(id, i) { const p = get(id).player; if (p) { p.pause(); p.seek(+i); } return true; },
    fps(id, f) { const p = get(id).player; if (p) p.setFps(+f); return true; },
    loop(id, on) { const p = get(id).player; if (p) p.loop = !!on; return true; },
    interp(id, on) { const p = get(id).player; if (p) p.setInterp(on); return true; },
    follow(id, on) { const p = get(id).player; if (p) p.setFollow(on); return true; },
    stop(id) { const v = get(id); if (v.player) { v.player.pause(); v.player = null; v.tmix = 0; v.draw(); } return true; },
    current(id) { const p = get(id).player; return p ? p.i : -1; },
    state(id) {                        // for checks: the player's time, frame and mix weight
      const v = get(id), p = v.player;
      return p ? { t: p.t, i: p.i, tmix: v.tmix, slot: p.slot, playing: p.playing(), interp: p.interp } : null;
    },
    pick(id, x, y) { return get(id).pickAt(x, y); },
    probes(id, d) { get(id).setProbes(d); return true; },
    redraw(id) { const v = viewers[id]; if (v) v.draw(); return true; },
    probeText(id) { return get(id).plabels.map(e => e.textContent); },     // for checks
    set(id, o) { get(id).set(o); return true; },
    preset(id, name) { get(id).preset(name); return true; },
    png(id, name) { get(id).png(name); return true; },
    ok() {
      // a throw-away context: released at once (it would count against the browser's limit of live contexts)
      try {
        const gl = document.createElement("canvas").getContext("webgl2");
        const ext = gl && gl.getExtension("WEBGL_lose_context");
        if (ext) ext.loseContext();
        return !!gl;
      } catch (e) { return false; }
    },
    count() { sweep(); return Object.keys(viewers).length; },     // for checks: the live viewers
  };
})();
