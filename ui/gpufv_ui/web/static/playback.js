// Client-side playback of preloaded 2-D slice frames on the Field preview's ECharts custom heatmap.
// Frames arrive once as one Float32Array (frame after frame, row-major slices; NaN = empty); playing swaps the
// series data with setOption on a timer: no server round trip per frame. The controller is generic: a later 3-D
// view supplies its own render(i) through the same state (frames, index, fps, loop, range, events).
window.gpufvPlay = (function () {
  const S = {};

  function $(id) { return document.getElementById(id); }

  function chartOf(s) {
    const e = s.elId != null ? getElement(s.elId) : null;
    return e && e.chart ? e.chart : null;
  }

  function label(s) {
    const t = $('gfp-t-' + s.key), sl = $('gfp-s-' + s.key);
    if (t) t.textContent = 't = ' + s.times[s.i].toFixed(4) + ' ms  (' + (s.i + 1) + ' / ' + s.n + ')';
    if (sl) { sl.max = s.n - 1; sl.value = s.i; }
    const b = $('gfp-pi-' + s.key);
    if (b) b.textContent = s.timer ? 'pause' : 'play_arrow';
  }

  function render(s) {
    const c = chartOf(s);
    if (!c) return;
    const off = s.i * s.cells, F = s.F, rows = s.rows;
    let lo = s.vmin, hi = s.vmax;
    if (s.auto) {
      lo = Infinity; hi = -Infinity;
      for (let k = 0; k < s.cells; k++) { const v = F[off + k]; if (v < lo) lo = v; if (v > hi) hi = v; }
      if (!(hi > lo)) { hi = lo + (Math.abs(lo) * 1e-6 || 1e-12); }
    }
    for (let k = 0; k < s.cells; k++) {
      const v = F[off + k], r = rows[k];
      r[5] = v; r[2] = v < lo ? lo : (v > hi ? hi : v);
    }
    const opt = { series: [{ data: rows }] };
    if (s.auto) opt.visualMap = { min: lo, max: hi };
    const ser = c.getOption().series || [];
    const bi = ser.findIndex(x => x.name === 'beam');
    if (bi > 0 && s.beam && s.beam[s.i] != null && s.vlim) {
      const arr = []; for (let k = 0; k <= bi; k++) arr.push({});
      arr[0] = { data: rows };
      arr[bi] = { data: [[s.beam[s.i], s.vlim[0]], [s.beam[s.i], s.vlim[1]]] };
      opt.series = arr;
    }
    c.setOption(opt);
    label(s);
  }

  function tick(s) {
    if (!s.timer) return;
    const t0 = performance.now();
    let nx = s.i + 1;
    if (nx > s.hi) {
      if (s.loop) nx = s.lo;
      else { pause(s.key); if (s.once) { const f = s.once; s.once = null; f(); } return; }
    }
    s.i = nx; render(s);
    s.timer = setTimeout(() => tick(s), Math.max(0, 1000 / s.fps - (performance.now() - t0)));
  }

  function play(key) {
    const s = S[key]; if (!s || s.timer) return;
    if (s.i >= s.hi || s.i < s.lo) s.i = s.lo;
    s.timer = setTimeout(() => tick(s), 0); label(s);
  }

  function pause(key, quiet) {
    const s = S[key]; if (!s) return;
    if (s.timer) { clearTimeout(s.timer); s.timer = null; }
    label(s);
    if (!quiet && typeof emitEvent === 'function') emitEvent('gfp_paused', { key: key, frame: s.i });
  }

  function seek(key, i) {
    const s = S[key]; if (!s) return;
    s.i = Math.max(0, Math.min(s.n - 1, parseInt(i))); render(s);
    if (!s.timer && typeof emitEvent === 'function') emitEvent('gfp_paused', { key: key, frame: s.i });
  }

  function download(url, name) {
    const a = document.createElement('a'); a.href = url; a.download = name; document.body.appendChild(a); a.click();
    setTimeout(() => a.remove(), 100);
  }

  return {
    // cfg: url, n, rows, cols, times (ms), xs, ys, xe, ye, vmin, vmax, auto, fps, loop, beam, vlim
    load: async function (key, cfg) {
      const buf = await (await fetch(cfg.url)).arrayBuffer();
      const F = new Float32Array(buf);
      const cells = cfg.rows * cfg.cols;
      if (F.length !== cells * cfg.n) throw new Error('frames: got ' + F.length + ' values, expected ' + cells * cfg.n);
      const rows = new Array(cells);
      for (let j = 0; j < cfg.rows; j++) for (let i = 0; i < cfg.cols; i++)
        rows[j * cfg.cols + i] = [i, j, 0, cfg.xs[i], cfg.ys[j], 0, cfg.xe[i], cfg.xe[i + 1], cfg.ye[j], cfg.ye[j + 1]];
      if (S[key]) pause(key, true);
      S[key] = { key: key, F: F, rows: rows, cells: cells, n: cfg.n, times: cfg.times, vmin: cfg.vmin, vmax: cfg.vmax,
                 auto: !!cfg.auto, fps: cfg.fps || 10, loop: cfg.loop !== false, beam: cfg.beam || null,
                 vlim: cfg.vlim || null, i: 0, lo: 0, hi: cfg.n - 1, timer: null, elId: null, once: null };
      return F.length;
    },
    bind: function (key, elId, frame) {
      const s = S[key]; if (!s) return false;
      s.elId = elId;
      if (frame != null && frame >= 0 && frame < s.n) s.i = frame;
      render(s); return true;
    },
    unload: function (key) { pause(key, true); delete S[key]; },
    loaded: function (key) { return !!S[key]; },
    play: play, pause: function (k) { pause(k); },
    toggle: function (k) { const s = S[k]; if (s) (s.timer ? pause(k) : play(k)); },
    seek: seek,
    step: function (k, d) { const s = S[k]; if (s) { pause(k, true); seek(k, s.i + d); } },
    first: function (k) { const s = S[k]; if (s) { pause(k, true); seek(k, 0); } },
    last: function (k) { const s = S[k]; if (s) { pause(k, true); seek(k, s.n - 1); } },
    setFps: function (k, v) { const s = S[k]; if (s) s.fps = Math.max(1, Math.min(60, +v)); },
    setLoop: function (k, v) { const s = S[k]; if (s) s.loop = !!v; },
    setAuto: function (k, v) { const s = S[k]; if (s) { s.auto = !!v; render(s); } },
    state: function (k) { const s = S[k]; return s ? { i: s.i, n: s.n, playing: !!s.timer, fps: s.fps } : null; },
    png: function (k, name) {
      const s = S[k], c = s && chartOf(s); if (!c) return false;
      download(c.getDataURL({ pixelRatio: 2, backgroundColor: getComputedStyle(document.body).backgroundColor }), name);
      return true;
    },
    // WebM: records the chart canvas while the frames play once from the first to the last
    record: async function (k, name) {
      const s = S[k], c = s && chartOf(s); if (!c) return 'no chart';
      if (typeof MediaRecorder === 'undefined') return 'MediaRecorder is not available in this browser';
      const cv = c.getDom().querySelector('canvas'); if (!cv || !cv.captureStream) return 'no canvas to record';
      const rec = new MediaRecorder(cv.captureStream(s.fps), { mimeType: 'video/webm' });
      const chunks = []; rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
      const done = new Promise(r => { rec.onstop = r; });
      const keepLoop = s.loop; s.loop = false; pause(k, true); s.i = s.lo; render(s);
      rec.start();
      await new Promise(r => { s.once = r; play(k); });
      await new Promise(r => setTimeout(r, 300));
      rec.stop(); await done; s.loop = keepLoop;
      download(URL.createObjectURL(new Blob(chunks, { type: 'video/webm' })), name);
      return 'ok';
    },
  };
})();
