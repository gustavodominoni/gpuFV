"""Server entry point: python -m gpufv_ui [--port N] [--replay] [--live]."""

from __future__ import annotations

import argparse
import asyncio
import os
import secrets
import socket
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse
from nicegui import app, run, ui

from ..config import RUNTIME_DIR, get_config, load_config, set_config
from ..services.replay import FIXTURES, Replayer
from ..services.state import AppState, get_state, init_state
from . import (views_3d, views_boundary, views_contours, views_expmatch, views_geometry,  # noqa: F401  (register views)
               views_materials,
               views_monitor, views_pipeline, views_probes, views_results, views_run, views_setup, views_workspace)
from .context import Ctx
from .shell import Shell
from .theme import CSS


def _secret() -> str:
    p = RUNTIME_DIR / "storage_secret"
    try:
        return p.read_text().strip()
    except OSError:
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        s = secrets.token_hex(16)
        p.write_text(s)
        os.chmod(p, 0o600)
        return s


def free_port(host: str, start: int) -> int:
    for port in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            # As uvicorn binds: connections of a previous server in
            # TIME_WAIT don't make the port look taken (a listener still does)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise SystemExit(f"no free port in {start}..{start + 49}")


@ui.page("/")
async def index(view: str | None = None, case: str | None = None, theme: str | None = None) -> None:
    """Deep links: /?view=residuals&case=/home/.../runs/X&theme=dark"""
    state = get_state()
    cfg = state.cfg
    ui.page_title("gpuFV")
    dark_pref = False
    try:
        dark_pref = bool(app.storage.user.get("dark", False))
    except Exception:
        pass
    if theme in ("dark", "light"):
        dark_pref = theme == "dark"
    dark = ui.dark_mode(dark_pref)
    ui.colors(primary="#2a78d6", secondary="#52514e", accent="#2a78d6", positive="#0ca30c", negative="#d03b3b",
              warning="#b87a00", info="#2a78d6", dark="#1b1c1f", dark_page="#101113")
    ctx = Ctx(state=state, cfg=cfg, dark=dark_pref)
    ctx.last_notice = state.notices[-1].seq if state.notices else 0
    ctx.case = Path(case) if case and Path(case).is_dir() else state.default_case()
    ctx.view = "dashboard" if ctx.case and (ctx.info and ctx.info.has_log) else "runs"
    from .shell import VIEWS
    if view in VIEWS:
        ctx.view = view
    # First data before the first paint (tail parse only: about 1-2 s on a 1 GB log)
    info = ctx.info
    if info is not None and info.has_log:
        mon = ctx.monitor()
        if mon is not None and mon.last_poll == 0:
            await run.io_bound(mon.poll)
    if not state.gpu and state.gpu_period() > 0:
        from ..adapter.gpu import busy, query_gpu
        if not busy():                       # never a second nvidia-smi call beside one in flight
            state.gpu.append(await run.io_bound(query_gpu, 3.0))
    shell = Shell(ctx, dark)
    shell.set_case(ctx.case)


@app.get("/api/file")
def download(case: str, name: str) -> FileResponse:
    """Serves a log/record file of a known case (downloads from the Logs view)."""
    state = get_state()
    known = {str(c.path) for c in state.cases} | ({str(state.replay_case)} if state.replay_case else set())
    if case not in known:
        raise HTTPException(404, "unknown case")
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts:
        raise HTTPException(400, "bad name")
    base = rel.name
    allowed = base.startswith("log.") or base in ("run.sh", "run.json") or base.endswith(".jsonl")
    if not allowed:
        raise HTTPException(403, "only logs and run records can be downloaded")
    p = Path(case) / rel
    if not p.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(p, filename=f"{Path(case).name}_{base}", media_type="text/plain")


@app.get("/api/report")
def report_page(case: str, name: str) -> FileResponse:
    """A run report of a known case (File › Run report)."""
    from .report import NAME_RX, report_dir
    state = get_state()
    if case not in {str(c.path) for c in state.cases}:
        raise HTTPException(404, "unknown case")
    if not NAME_RX.match(name):
        raise HTTPException(400, "bad name")
    p = report_dir(Path(case), state.cfg) / name
    if not p.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(p, media_type="text/html")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="gpufv_ui", description="gpuFV UI server (binds to 127.0.0.1 only)")
    ap.add_argument("--port", type=int, default=None, help="port (default: config server.port or the next free one)")
    ap.add_argument("--config", type=Path, default=None, help="config.toml path")
    ap.add_argument("--replay", nargs="?", const=str(FIXTURES / "log_excerpt.log"), default=None,
                    help="also play a recorded log excerpt into ui/.runtime/replay (default: the test fixture)")
    ap.add_argument("--replay-rate", type=float, default=4.0, help="replayed steps per second")
    ap.add_argument("--live", action="store_true", help="start with dry-run off (actions are executed)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config) if args.config else get_config()
    set_config(cfg)
    if args.live:
        cfg.dry_run = False
    host = str(cfg.get("server.host", "127.0.0.1"))
    if host not in ("127.0.0.1", "localhost", "::1"):
        print(f"refusing to bind to {host}: the UI has no authentication; using 127.0.0.1")
        host = "127.0.0.1"
    port = args.port or free_port(host, int(cfg.get("server.port", 8765)))
    state = init_state(cfg)
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    (RUNTIME_DIR / "ui.port").write_text(str(port))

    replayer: Replayer | None = None
    if args.replay:
        replayer = Replayer(Path(args.replay), steps_per_second=args.replay_rate)
        state.replay_case = replayer.start()
        state.message("info", f"replay: playing {args.replay} into {state.replay_case}")

    def on_connect() -> None:
        state.clients += 1

    def on_disconnect() -> None:
        state.clients = max(0, state.clients - 1)

    async def startup() -> None:
        asyncio.create_task(state.run_loops())

    def shutdown() -> None:
        if replayer:
            replayer.stop()

    app.on_connect(on_connect)
    app.on_disconnect(on_disconnect)
    app.on_startup(startup)
    app.on_shutdown(shutdown)
    ui.add_css(CSS, shared=True)
    print(f"gpuFV UI: http://localhost:{port}  (bound to {host}; dry-run {'on' if cfg.dry_run else 'off'})",
          flush=True)
    ui.run(host=host, port=port, title="gpuFV", reload=False, show=False, dark=None,
           favicon=Path(__file__).parent / "favicon.svg",
           storage_secret=_secret(), show_welcome_message=False, uvicorn_logging_level="warning",
           reconnect_timeout=10.0)
