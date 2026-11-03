"""Workspace views: runs & cases browser, history & compare, logs, health."""

from __future__ import annotations

import difflib
import os
import re
import urllib.parse
from pathlib import Path

from nicegui import run, ui

from ..adapter import events as ev
from ..adapter import expmatch as em
from ..adapter import heat_model as hm
from ..adapter.cases import disk_usage
from ..adapter.fields import time_dirs
from ..adapter.foamdict import FoamDict
from ..adapter.launcher import env_from_run_sh
from ..adapter.logparse import LogParser, read_head, read_tail_lines
from . import charts
from .common import (DASH, banner, button, diff_html, esc, fage, fbytes, fdur, fnum, fpct, group, kv, status_html)
from .context import Ctx
from .shell import register


# ---------------------------------------------------------------------- runs browser
@register("runs", "Workspace", "Runs & cases", "folder_copy")
def runs(ctx: Ctx) -> None:
    cols = [
        {"name": "status", "label": "Status", "field": "status", "align": "left", "sortable": True},
        {"name": "name", "label": "Case", "field": "name", "align": "left", "sortable": True},
        {"name": "hs", "label": "Heat source", "field": "hs", "align": "left", "sortable": True},
        {"name": "root", "label": "Root", "field": "root", "align": "left", "sortable": True},
        {"name": "progress", "label": "Progress", "field": "progress", "align": "right", "sortable": True},
        {"name": "latest", "label": "Latest time [s]", "field": "latest", "align": "right", "sortable": True},
        {"name": "end", "label": "End time [s]", "field": "end", "align": "right"},
        {"name": "ntimes", "label": "Times", "field": "ntimes", "align": "right", "sortable": True},
        {"name": "size", "label": "Size", "field": "size", "align": "right"},
        {"name": "iou", "label": "Exp. IoU", "field": "iou", "align": "right", "sortable": True},
        {"name": "activity", "label": "Last activity", "field": "activity", "align": "right", "sortable": True},
    ]

    mp = ctx.cfg.get("meltpool", {}) or {}
    lock = '<i class="q-icon notranslate material-icons st-muted" style="font-size:13px" title="read-only">lock</i>'
    # root filter: the new-runs root by default (the build and test roots hold many small check cases)
    new_dir = ctx.cfg.path_of("roots.new_runs_dir")
    root_opts = {"": "All roots"} | {r.label: r.label for r in ctx.cfg.roots}
    default_root = next((r.label for r in ctx.cfg.roots if new_dir and r.path == new_dir), "")
    if ctx.prefs.get("runs_root") not in root_opts:
        ctx.prefs["runs_root"] = default_root

    def rows() -> list[dict]:
        from ..adapter.cases import _SIZE_CACHE
        want = ctx.prefs.get("runs_root", "")
        out = []
        for c in ctx.state.cases:
            root = c.root.label if c.root else "other"
            if want and root != want and c.status.state != "running":
                continue
            hit = _SIZE_CACHE.get(str(c.path))
            iou = em.cached_iou(c.path, mp)
            out.append({
                "path": str(c.path), "status": status_html(c.status), "state": c.status.state,
                "name": c.display_name, "hs": hm.case_summary(c.path),
                "root": esc(root) + (f" {lock}" if c.readonly_reason else ""),
                "progress": fpct(c.progress, 1), "latest": fnum(c.latest_time) if c.times else DASH,
                "end": fnum(c.end_time), "wi": fnum(c.write_interval), "ntimes": len(c.times),
                "size": fbytes(hit[1]) if hit else "", "iou": f"{iou:.3f}" if iou is not None else "",
                "activity": fage(c.last_activity),
                "act_ts": c.last_activity or 0,
            })
        out.sort(key=lambda r: (r["state"] != "running", -r["act_ts"]))
        return out

    with ui.element("div").classes("gf-ws-fill"):
        with ui.row().classes("items-center no-wrap").style("gap:8px"):
            flt = ui.input(placeholder="Filter cases...").props("dense outlined clearable hide-bottom-space")\
                .classes("gf-input").style("width:260px")
            ui.select(root_opts, value=ctx.prefs["runs_root"], on_change=lambda e: set_root(e.value))\
                .props("dense outlined options-dense").classes("gf-input").style("width:240px")\
                .tooltip("Show the cases of one root folder (running cases are always shown)")
            button("Rescan", lambda: rescan(), icon="refresh", tip="Scan the case roots again")
            button("Compute disk sizes", lambda: sizes(), icon="storage")
            count = ui.label("").classes("gf-muted")
        table = ui.table(columns=cols, rows=rows(), row_key="path", pagination={"rowsPerPage": 0})\
            .props("dense flat bordered virtual-scroll hide-bottom").classes("gf-table w-full")\
            .style("flex:1;min-height:0")
        table.add_slot("body-cell-status", '<q-td :props="props"><span v-html="props.value"></span></q-td>')
        table.add_slot("body-cell-root", '<q-td :props="props"><span v-html="props.value"></span></q-td>')
        table.on("rowClick", lambda e: open_case(e.args[1]["path"]))
        table.bind_filter_from(flt, "value")
        ui.label("Click a row to open the case. Lock: read-only (reference, protected or running). Exp. IoU: the "
                 "latest score against the experimental contour (Results › Experiment match).").classes("gf-muted")

    def show_count() -> None:
        count.text = f"{len(table.rows)} of {len(ctx.state.cases)} cases"
    show_count()

    def set_root(v: str) -> None:
        ctx.prefs["runs_root"] = v or ""
        table.rows = rows()
        table.update()
        show_count()

    def open_case(path: str) -> None:
        ctx.set_case(Path(path))
        info = ctx.info
        ctx.go("dashboard" if info and info.status.state in ("running", "replay") else "overview")

    async def rescan() -> None:
        await run.io_bound(ctx.state.refresh_cases)
        table.rows = rows()
        table.update()
        show_count()

    async def sizes() -> None:
        ui.notify("Computing disk sizes...")
        for c in list(ctx.state.cases):
            await run.io_bound(disk_usage, c.path)
        table.rows = rows()
        table.update()

    def tick() -> None:
        table.rows = rows()
        table.update()
    ctx.on_tick(lambda: tick() if ctx.shell and ctx.shell.tick_count % 5 == 0 else None)


# ---------------------------------------------------------------------- history & compare
def _timing(case: Path, ctx: Ctx) -> dict[str, str]:
    out: dict[str, str] = {}
    sess = ev.latest_session(case, ctx.cfg)
    sm = ev.summarize(sess, ctx.cfg) if sess else None
    man = ev.read_manifest(sess, ctx.cfg) if sess else None
    if man:
        eng = man.get("engine") or {}
        out["gpuFV engine"] = f"{eng.get('version', DASH)} ({eng.get('build', DASH)}, git {eng.get('git', DASH)})"
        dev = man.get("device") or {}
        out["Device"] = str(dev.get("name", DASH))
        out["run.json status"] = str(man.get("status", DASH))
        # effective options, binaries and process (gpuFV from 2026-10-16)
        out.update(ev.effective_options(man))
    snap = case / str(ctx.cfg.get("gpufv.snapshot_dir")) / "commit.txt"
    try:
        out["Binaries snapshot"] = snap.read_text().strip()[:70]
    except OSError:
        pass
    if sm and sm.first_step and sm.last_step:
        a, b = sm.first_step, sm.last_step
        out["Steps (gpuFV counter)"] = str(b.time_index or b.steps_done or DASH)
        out["Simulated time"] = f"{b.time * 1e3:.4f} ms"
        if sm.avg_seconds_per_step:
            out["Average s/step"] = f"{sm.avg_seconds_per_step:.4f} s"
        if a.wall_time and b.wall_time and b.time > a.time:
            out["Wall s per simulated ms"] = f"{(b.wall_time - a.wall_time) / ((b.time - a.time) * 1e3):.1f} s"
            out["Wall time (events)"] = fdur(b.wall_time - a.wall_time)
    else:
        mon = ctx.state.monitors.get(case) if (case / str(ctx.cfg.get("files.log"))).exists() else None
        if mon is not None:
            mon.poll()
            st = mon.stats()
            if st.avg_s_per_step:
                out["Average s/step"] = f"{st.avg_s_per_step:.4f} s ({st.avg_source})"
            if st.recent_s_per_step:
                out["Recent s/step"] = f"{st.recent_s_per_step:.4f} s"
            if st.sim_rate:
                out["Wall s per simulated ms"] = f"{1e-3 / st.sim_rate:.1f} s (recent)"
            if st.time is not None:
                out["Simulated time"] = f"{st.time * 1e3:.4f} ms"
    s = em.load_settings(case)
    if s is not None and len(s.points) >= 3:
        r = em.cached(case, s, ctx.cfg.get("meltpool", {}) or {})
        out["Experiment IoU"] = (f"{r.iou:.3f} ({Path(s.name).name or 'pasted'}, t = {r.time_name} s, z = "
                                 f"{r.z_mm:.2f} mm)" if r else "not computed (Results › Experiment match)")
    head = LogParser(ctx.state.patterns)
    head.feed(read_head(case / str(ctx.cfg.get("files.log")), 1 << 16))
    for k in ("arithmetic", "mesh", "gpu"):
        if k in head.header:
            out[f"log: {k}"] = head.header[k]
    return out


@register("history", "Workspace", "Compare cases", "difference")
def history(ctx: Ctx) -> None:
    opts = {str(c.path): f"{c.display_name} ({c.root.label if c.root else 'other'})" for c in ctx.state.cases}
    ref = ctx.cfg.get("reference.case")
    a0 = ctx.prefs.get("cmp_a") or (str(ctx.case) if ctx.case else None)
    b0 = ctx.prefs.get("cmp_b") or next((k for k in opts if ref and Path(k) == Path(os.path.expanduser(ref))), None)
    with ui.element("div").classes("gf-ws"):
        with ui.row().classes("items-center no-wrap").style("gap:8px"):
            ui.label("A")
            sa = ui.select(opts, value=a0 if a0 in opts else None, with_input=True)\
                .props("dense outlined options-dense").classes("gf-input").style("width:340px")
            ui.label("B")
            sb = ui.select(opts, value=b0 if b0 in opts else None, with_input=True)\
                .props("dense outlined options-dense").classes("gf-input").style("width:340px")
            go = button("Compare", icon="difference", primary=True)
        out = ui.element("div").classes("w-full column").style("gap:10px")

    async def compare() -> None:
        if not sa.value or not sb.value:
            ui.notify("Choose two cases", type="warning")
            return
        ctx.prefs.update(cmp_a=sa.value, cmp_b=sb.value)
        A, B = Path(sa.value), Path(sb.value)
        out.clear()
        ta, tb = await run.io_bound(_timing, A, ctx), await run.io_bound(_timing, B, ctx)
        with out:
            # settings
            docs: dict[tuple[str, str], FoamDict | None] = {}

            def get(case: Path, file: str, path: str) -> str:
                k = (str(case), file)
                if k not in docs:
                    try:
                        docs[k] = FoamDict.from_file(case / file)
                    except OSError:
                        docs[k] = None
                d = docs[k]
                return (d.get(path) or "not set") if d else "no file"
            rows = []
            for s in ctx.cfg.settings:
                va, vb = get(A, s.file, s.path), get(B, s.file, s.path)
                cls = " class='diff'" if va != vb else ""
                rows.append(f"<tr{cls}><td>{esc(s.label)}</td><td class='gf-muted'>{esc(s.unit)}</td>"
                            f"<td class='num gf-mono'>{esc(va)}</td><td class='num gf-mono'>{esc(vb)}</td></tr>")
            # gpuFV's beam power curve (MELTING HS_Q_profile; beamWeldFoam on the CPU does not read it)
            va, vb = (" ".join(get(c, "system/fvSolution", "MELTING/HS_Q_profile").split()) for c in (A, B))
            if va != "not set" or vb != "not set":
                cls = " class='diff'" if va != vb else ""
                rows.append(f"<tr{cls}><td>Beam power curve (HS_Q_profile, gpuFV only)</td><td class='gf-muted'>W"
                            f"</td><td class='num gf-mono'>{esc(va)}</td><td class='num gf-mono'>{esc(vb)}</td></tr>")
            # the heat-source model (gpuFV laser-rays; older builds run the column model whatever is written)
            va, vb = hm.case_summary(A) or "no file", hm.case_summary(B) or "no file"
            cls = " class='diff'" if va != vb else ""
            rows.append(f"<tr{cls}><td>Heat-source model (HS_model, gpuFV from a01a838)</td><td class='gf-muted'>-"
                        f"</td><td class='num gf-mono'>{esc(va)}</td><td class='num gf-mono'>{esc(vb)}</td></tr>")
            for p in [hm.MODEL] + hm.RAY_KEYS + [hm.PVAP]:
                va, vb = get(A, hm.FILE, p), get(B, hm.FILE, p)
                if va == vb == "not set":
                    continue
                cls = " class='diff'" if va != vb else ""
                rows.append(f"<tr{cls}><td class='gf-mono'>{esc(p.split('/')[-1])}</td><td class='gf-muted'>MELTING"
                            f"</td><td class='num gf-mono'>{esc(va)}</td><td class='num gf-mono'>{esc(vb)}</td></tr>")
            ea, eb = env_from_run_sh(A, ctx.cfg), env_from_run_sh(B, ctx.cfg)
            for k in sorted(set(ea) | set(eb)):
                va, vb = ea.get(k, "default"), eb.get(k, "default")
                cls = " class='diff'" if va != vb else ""
                rows.append(f"<tr{cls}><td class='gf-mono'>{esc(k)}</td><td class='gf-muted'>env</td>"
                            f"<td class='num gf-mono'>{esc(va)}</td><td class='num gf-mono'>{esc(vb)}</td></tr>")
            with group("Settings (differences highlighted)", "tune"):
                ui.html(f"<table class='gf-plain'><tr><th>Setting</th><th>Unit</th><th class='num'>A: "
                        f"{esc(A.name)}</th><th class='num'>B: {esc(B.name)}</th></tr>{''.join(rows)}</table>",
                        sanitize=False)
            keys = list(dict.fromkeys(list(ta) + list(tb)))
            trow = "".join(f"<tr{' class=diff' if ta.get(k) != tb.get(k) else ''}><td>{esc(k)}</td>"
                           f"<td class='num'>{esc(ta.get(k, DASH))}</td><td class='num'>{esc(tb.get(k, DASH))}</td></tr>"
                           for k in keys)
            with group("Engine and timing", "timer"):
                ui.html(f"<table class='gf-plain'><tr><th>Item</th><th class='num'>A</th><th class='num'>B</th></tr>"
                        f"{trow}</table>", sanitize=False)
                ui.label("Timing comes from gpuFV's step events when present, otherwise from the log's "
                         "ExecutionTime. The env, resolved, session and binary rows are the options gpuFV recorded in "
                         "the latest run.json.").classes("gf-muted")
            for f in ("system/controlDict", "system/fvSolution"):
                try:
                    la_ = (A / f).read_text(errors="replace").splitlines(keepends=True)
                    lb_ = (B / f).read_text(errors="replace").splitlines(keepends=True)
                except OSError:
                    continue
                d = "".join(difflib.unified_diff(la_, lb_, f"A/{f}", f"B/{f}", n=2))
                with ui.expansion(f"{f}: {'identical' if not d else 'differs'}", icon="description")\
                        .classes("gf-group w-full"):
                    ui.html(diff_html(d) if d else "<div class='gf-muted'>No difference.</div>", sanitize=False)
            common = sorted({n for t, n in time_dirs(A) if t > 0} & {n for t, n in time_dirs(B) if t > 0},
                            key=float)
            ui.label(f"{len(common)} common written times" + (f" (latest {common[-1]} s): compare the melt pool in "
                                                              f"Results › Compare to reference." if common else "."))\
                .classes("gf-note")
    go.on_click(compare)
    if a0 and b0:
        ui.timer(0.05, compare, once=True)


# ---------------------------------------------------------------------- logs
def _log_files(case: Path, ctx: Ctx) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        for p in sorted(case.iterdir()):
            if p.is_file() and (p.name.startswith("log.") or p.name == "run.sh"):
                out[p.name] = f"{p.name} ({fbytes(p.stat().st_size)})"
    except OSError:
        pass
    sess = ev.latest_session(case, ctx.cfg)
    if sess:
        for n in (ctx.cfg.get("files.events"), ctx.cfg.get("files.manifest")):
            p = sess / str(n)
            if p.exists():
                rel = str(p.relative_to(case))
                out[rel] = f"{rel} ({fbytes(p.stat().st_size)})"
    return out


def grep_tail(path: Path, pattern: str, regex: bool, max_bytes: int = 50 << 20, max_hits: int = 400) -> tuple[list[str], int]:
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            start = max(0, size - max_bytes)
            f.seek(start)
            data = f.read()
    except OSError:
        return [], 0
    text = data.decode("utf-8", "replace")
    try:
        rx = re.compile(pattern if regex else re.escape(pattern), re.I)
    except re.error:
        return ["(invalid regular expression)"], 0
    hits = [ln for ln in text.split("\n") if rx.search(ln)]
    return hits[-max_hits:], len(hits)


@register("logs", "Workspace", "Logs", "article")
def logs(ctx: Ctx) -> None:
    if ctx.case is None:
        with ui.element("div").classes("gf-ws"):
            banner("No case selected.")
        return
    case = ctx.case
    files = _log_files(case, ctx)
    if not files:
        with ui.element("div").classes("gf-ws"):
            banner("No log files in this case.", "info")
        return
    p = ctx.prefs
    cur = p.get("log_file") if p.get("log_file") in files else (str(ctx.cfg.get("files.log")) if
                                                               str(ctx.cfg.get("files.log")) in files else
                                                               next(iter(files)))
    with ui.element("div").classes("gf-ws-fill"):
        with ui.row().classes("items-center no-wrap").style("gap:8px"):
            f_sel = ui.select(files, value=cur).props("dense outlined options-dense").classes("gf-input")\
                .style("width:330px")
            n_sel = ui.select({200: "last 200 lines", 1000: "last 1000 lines", 5000: "last 5000 lines"},
                              value=p.get("log_n", 1000)).props("dense outlined options-dense").classes("gf-input")\
                .style("width:150px")
            q = ui.input(placeholder="Search (Enter: search the last 50 MB)", value=p.get("log_q", ""))\
                .props("dense outlined clearable hide-bottom-space").classes("gf-input").style("width:300px")
            rx_cb = ui.checkbox("Regex", value=False).props("dense")
            lvl = ui.select({"all": "All lines", "issues": "Errors and warnings"}, value="all")\
                .props("dense outlined options-dense").classes("gf-input").style("width:170px")
            live = ui.switch("Live", value=True).props("dense")
            dl = ui.link("Download", "#", new_tab=True).classes("gf-btn flat").style(
                "padding:3px 10px;border:1px solid var(--gf-border);text-decoration:none;color:var(--gf-text)")
        info = ui.label("").classes("gf-muted")
        view = ui.html("", sanitize=False).classes("gf-console").style("flex:1;min-height:0;border:1px solid "
                                                                          "var(--gf-border-soft)")
    state = {"sig": None, "mode": "tail"}

    def set_dl() -> None:
        dl.props(f'href="/api/file?case={urllib.parse.quote(str(case))}&name={urllib.parse.quote(f_sel.value)}"')

    def render(lines: list[str], header: str) -> None:
        pats = ctx.state.patterns
        out = []
        needle = (q.value or "").strip()
        for line in lines:
            is_err = pats.m("error", line) is not None
            is_warn = not is_err and pats.m("warning", line) is not None
            if lvl.value == "issues" and not (is_err or is_warn):
                continue
            t = esc(line)
            if needle and state["mode"] == "tail":
                try:
                    rx = re.compile(needle if rx_cb.value else re.escape(esc(needle)), re.I)
                    if not rx.search(t):
                        continue
                    t = rx.sub(lambda m: f'<span class="hit">{m.group(0)}</span>', t)
                except re.error:
                    pass
            if is_err:
                t = f'<span class="err">{t}</span>'
            elif is_warn:
                t = f'<span class="warn">{t}</span>'
            out.append(t)
        view.content = "\n".join(out) or '<span class="gf-muted">No matching lines.</span>'
        info.text = header
        ui.run_javascript(f"setTimeout(() => {{ const e=document.getElementById('c{view.id}'); "
                          f"if (e) e.scrollTop = e.scrollHeight; }}, 60);")

    async def load(force: bool = False) -> None:
        p.update(log_file=f_sel.value, log_n=n_sel.value, log_q=q.value or "")
        set_dl()
        path = case / f_sel.value
        try:
            st = path.stat()
        except OSError:
            view.content = '<span class="gf-muted">File not found.</span>'
            return
        sig = (f_sel.value, n_sel.value, st.st_size, q.value, rx_cb.value, lvl.value)
        if sig == state["sig"] and not force:
            return
        state["sig"] = sig
        state["mode"] = "tail"
        n = int(n_sel.value)
        lines = await run.io_bound(read_tail_lines, path, n, max(256 << 10, n * 400))
        render(lines, f"{f_sel.value}: last {len(lines)} lines of {fbytes(st.st_size)}, updated {fage(st.st_mtime)}")

    async def search() -> None:
        needle = (q.value or "").strip()
        if not needle:
            await load(True)
            return
        state["mode"] = "search"
        path = case / f_sel.value
        hits, total = await run.io_bound(grep_tail, path, needle, rx_cb.value)
        render(hits, f"'{needle}': {total} matching lines in the last 50 MB (showing the last {len(hits)})")
        state["sig"] = ("search", needle)

    for el in (f_sel, n_sel, lvl, rx_cb):
        el.on_value_change(lambda _: ui.timer(0.01, lambda: load(True), once=True))
    q.on("keydown.enter", lambda _: ui.timer(0.01, search, once=True))
    q.on("clear", lambda _: ui.timer(0.01, lambda: load(True), once=True))
    ui.timer(0.05, lambda: load(True), once=True)
    ctx.on_tick(lambda: load() if live.value and state["mode"] == "tail" else None)


# ---------------------------------------------------------------------- health
@register("health", "Workspace", "System check", "health_and_safety")
def health(ctx: Ctx) -> None:
    with ui.element("div").classes("gf-ws"):
        box = ui.element("div").classes("w-full")
        button("Run checks again", lambda: draw(), icon="refresh")

    async def draw() -> None:
        checks = await run.io_bound(ctx.state.health)
        box.clear()
        icon = {"ok": ("check_circle", "st-good"), "warn": ("warning", "st-warn"), "fail": ("error", "st-crit")}
        rows = "".join(
            f"<tr><td><span class='gf-status {icon[s][1]}'><i class='q-icon material-icons'>{icon[s][0]}</i>"
            f"<span>{ {'ok': 'OK', 'warn': 'Warning', 'fail': 'Failed'}[s]}</span></span></td><td>{esc(name)}</td>"
            f"<td class='gf-mono'>{esc(detail)}</td></tr>"
            for name, s, detail in checks)
        with box:
            with group("System checks", "health_and_safety"):
                ui.html(f"<table class='gf-plain'><tr><th style='width:90px'>State</th><th style='width:180px'>Check"
                        f"</th><th>Detail</th></tr>{rows}</table>", sanitize=False)
            with group("Configuration", "settings"):
                kv([("Config file", str(ctx.cfg.path)), ("gpuFV root", str(ctx.cfg.gpufv_root)),
                    ("Env script", str(ctx.cfg.path_of("gpufv.env_script"))),
                    ("New runs go to", str(ctx.cfg.path_of("roots.new_runs_dir"))),
                    ("Protected paths", ", ".join(str(p) for p in ctx.cfg.readonly_paths)),
                    ("Reference case", str(ctx.cfg.get("reference.case") or DASH)),
                    ("WSL distro", ctx.cfg.distro),
                    ("Log patterns", f"{len(ctx.state.patterns.rx)} configured"
                     + (f", {len(ctx.state.patterns.bad)} invalid" if ctx.state.patterns.bad else ""))])
    ui.timer(0.05, draw, once=True)
