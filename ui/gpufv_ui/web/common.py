"""Small UI building blocks and unit-aware formatting shared by the views."""

from __future__ import annotations

import html
import math
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from nicegui import ui
from nicegui.elements.mixins.validation_element import ValidationElement

from ..adapter.cases import CaseStatus
from ..adapter.fields import time_dirs
from .theme import STATUS

DASH = "–"


# -- formatting (every number with its unit) ------------------------------------

def ok(v: float | None) -> bool:
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def fnum(v: float | None, digits: int = 4) -> str:
    if not ok(v):
        return DASH
    if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e6):
        return f"{v:.{max(1, digits - 1)}e}"
    return f"{v:.{digits}g}"


def fsci(v: float | None, digits: int = 3) -> str:
    return f"{v:.{digits - 1}e}" if ok(v) else DASH


def fsim(t: float | None) -> str:
    """Simulated time in ms."""
    return f"{t * 1e3:.4f} ms" if ok(t) else DASH


def fdur(s: float | None) -> str:
    """Durations in h/min/s only (never days, weeks or months)."""
    if not ok(s):
        return DASH
    s = max(0.0, float(s))
    if s < 60:
        return f"{s:.1f} s"
    if s < 3600:
        return f"{int(s // 60)} min {int(s % 60):02d} s"
    return f"{int(s // 3600)} h {int((s % 3600) // 60):02d} min"


def fclock(ts: float | None) -> str:
    if not ok(ts):
        return DASH
    lt = time.localtime(ts)
    today = time.localtime()
    hm = time.strftime("%H:%M", lt)
    if lt.tm_yday == today.tm_yday and lt.tm_year == today.tm_year:
        return f"{hm} today"
    if (lt.tm_yday - today.tm_yday) % 366 == 1:
        return f"{hm} tomorrow"
    return time.strftime("%a %d %b %H:%M", lt)


def fage(ts: float | None) -> str:
    if not ok(ts):
        return DASH
    d = time.time() - ts
    if d < 0:
        return "now"
    if d < 90:
        return f"{d:.0f} s ago"
    if d < 5400:
        return f"{d / 60:.0f} min ago"
    if d < 48 * 3600:
        return f"{d / 3600:.1f} h ago"
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def fbytes(n: float | None) -> str:
    if not ok(n):
        return DASH
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} TB"


def fpct(v: float | None, digits: int = 2) -> str:
    return f"{v * 100:.{digits}f} %" if ok(v) else DASH


def plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def win_path(p: Path | str, distro: str) -> str:
    return "\\\\wsl.localhost\\" + distro + str(p).replace("/", "\\")


def esc(s: str) -> str:
    return html.escape(s, quote=False)


# -- elements ---------------------------------------------------------------------

def status_html(st: CaseStatus | None) -> str:
    if st is None:
        return f'<span class="gf-status st-muted">{DASH}</span>'
    icon, cls = STATUS.get(st.state, STATUS["unknown"])
    return (f'<span class="gf-status {cls}"><i class="q-icon notranslate material-icons" aria-hidden="true">{icon}</i>'
            f'<span>{esc(st.label)}</span></span>')


def split_title(title: str) -> tuple[str, str]:
    """'Time control (system/controlDict)' -> ('Time control', 'system/controlDict'): the trailing
    parenthesis of a section title (its source file or a qualifier) is shown apart, muted."""
    t = title.rstrip()
    if t.endswith(")") and " (" in t:
        head, _, tail = t.rpartition(" (")
        if head and tail.count("(") == tail.count(")") - 1:
            return head, tail[:-1]
    return t, ""


@contextmanager
def group(title: str, icon: str | None = None, *, classes: str = "") -> Iterator[ui.element]:
    head, src = split_title(title)
    with ui.element("div").classes(f"gf-group {classes}"):
        with ui.element("div").classes("gf-group-title"):
            if icon:
                ui.icon(icon).style("font-size:15px")
            ui.label(head)
            if src:
                ui.label(src).classes("src")
        with ui.element("div").classes("gf-group-body") as body:
            yield body


def kv(rows: list[tuple[str, str] | tuple[str, str, str]]) -> ui.element:
    """Property grid; values are text (escaped). A long value also gets its full text as a tooltip
    (the Properties pane shows each value on one line)."""
    parts = []
    for r in rows:
        k, v = r[0], r[1]
        tip = f' title="{html.escape(r[2])}"' if len(r) > 2 and r[2] else ""
        vtip = f' title="{html.escape(v)}"' if len(v) > 24 else ""
        parts.append(f'<div class="k"{tip}>{esc(k)}</div><div class="v"{vtip}>{esc(v)}</div>')
    return ui.html('<div class="gf-kv">' + "".join(parts) + "</div>", sanitize=False)


def banner(text: str, icon: str = "info", kind: str = "") -> ui.element:
    with ui.element("div").classes(f"gf-banner {kind}") as b:
        ui.icon(icon).classes({"warn": "st-warn", "crit": "st-crit"}.get(kind, "st-run"))
        ui.label(text)
    return b


def button(text: str, on_click=None, *, icon: str | None = None, tip: str = "", primary: bool = False,
           danger: bool = False) -> ui.button:
    b = ui.button(text, on_click=on_click, icon=icon).props("dense no-caps unelevated" + ("" if primary else " flat"))
    b.classes("gf-btn" + ("" if primary else " flat"))
    if danger:
        b.props("color=negative")
    elif primary:
        b.props("color=primary")
    if tip:
        b.tooltip(tip)
    return b


def refresh_times_button(case: Path, tnames: list[str], selects: list[ui.select]) -> ui.button:
    """A small button that re-reads the case's written times into tnames (in place, for whoever holds the list)
    and the time selects; each select keeps its time when it is still written."""
    def refresh() -> None:
        new = [n for _, n in time_dirs(case)]
        if not new:
            ui.notify("No written time directory.", type="warning")
            return
        added = len([n for n in new if n not in tnames])
        tnames[:] = new
        for s in selects:
            s.set_options(new, value=s.value if s.value in new else new[-1])
        ui.notify(f"{plural(len(new), 'written time')}" + (f", {added} new" if added else ", none new"))
    return button("", refresh, icon="refresh", tip="Re-read the written times (a running case adds new ones)")


def measure_list(box: ui.element, rows: list[tuple[str, str]], on_remove: Callable[[int], None]) -> None:
    """Refills box with the ruler's measurements: one chip per (short text, full text on hover), each with a ✕
    that calls on_remove(its index)."""
    box.clear()
    with box:
        for k, (text, full) in enumerate(rows):
            with ui.element("span").classes("gf-measure"):
                ui.label(text).tooltip(full)
                ui.button(icon="close", on_click=lambda k=k: on_remove(k)).props("flat dense round size=xs")\
                    .tooltip("Remove this measurement")


def text_input(value: str = "", *, placeholder: str = "", width: str = "100%", validation=None) -> ui.input:
    i = ui.input(value=value, placeholder=placeholder, validation=validation).props("dense outlined hide-bottom-space")
    i.classes("gf-input").style(f"width:{width}")
    return i


def set_error(inp: ui.element, message: str = "") -> None:
    """Shows (message) or clears ('') a validation message under an input.

    NiceGUI validates an input right after its change handlers and, without
    a validation function, clears the error props again: auto-validation is
    turned off for this input, so the message set here stays."""
    if isinstance(inp, ValidationElement):
        inp.without_auto_validation()
        inp.error = message or None
    elif message:
        inp.props["error-message"] = message
        inp.props["error"] = True
    else:
        inp.props.pop("error", None)
        inp.props.pop("error-message", None)


def code_block(lines: list[str] | str, *, copy: bool = True) -> ui.element:
    text = lines if isinstance(lines, str) else "\n".join(lines)
    with ui.element("div").classes("gf-code") as box:
        ui.label(text).style("white-space:pre-wrap")
        if copy:
            ui.button(icon="content_copy", on_click=lambda: (ui.clipboard.write(text), ui.notify("Copied")))\
                .props("flat dense size=sm").classes("absolute-top-right").tooltip("Copy to clipboard")
    return box


def diff_html(diff: str) -> str:
    out = []
    for line in diff.splitlines():
        cls = ""
        if line.startswith("@@"):
            cls = "hunk"
        elif line.startswith("+") and not line.startswith("+++"):
            cls = "add"
        elif line.startswith("-") and not line.startswith("---"):
            cls = "del"
        # coloured lines are blocks (they end their own line): a newline only after plain lines
        out.append(f'<span class="{cls}">{esc(line) or " "}</span>' if cls else esc(line) + "\n")
    return '<div class="gf-code gf-diff">' + "".join(out).rstrip("\n") + "</div>"


async def confirm(title: str, message: str, *, ok_label: str = "OK", danger: bool = False,
                  details: list[str] | None = None, html_body: str | None = None,
                  extra: Callable[[], None] | None = None) -> bool:
    """extra: builds more widgets in the body (the caller reads their values after OK)."""
    with ui.dialog() as dlg, ui.card().classes("gf-dialog"):
        with ui.element("div").classes("gf-dialog-head"):
            ui.icon("warning" if danger else "help_outline").classes("st-crit" if danger else "st-run")
            ui.label(title)
        with ui.element("div").classes("gf-dialog-body"):
            ui.label(message).classes("gf-note").style("white-space:pre-wrap")
            if html_body:
                ui.html(html_body, sanitize=False)
            if extra is not None:
                extra()
            if details:
                ui.label("Equivalent terminal command:").classes("gf-muted")
                code_block(details)
        with ui.element("div").classes("gf-dialog-foot"):
            button("Cancel", lambda: dlg.submit(False))
            button(ok_label, lambda: dlg.submit(True), primary=not danger, danger=danger)
    result = await dlg
    dlg.clear()
    return bool(result)


@contextmanager
def dialog_frame(title: str, icon: str = "tune", width: str = "640px") -> Iterator[tuple[ui.dialog, ui.element, ui.element]]:
    with ui.dialog() as dlg, ui.card().classes("gf-dialog").style(f"width:{width}"):
        with ui.element("div").classes("gf-dialog-head"):
            ui.icon(icon).classes("st-run")
            ui.label(title)
        body = ui.element("div").classes("gf-dialog-body")
        foot = ui.element("div").classes("gf-dialog-foot")
    yield dlg, body, foot
