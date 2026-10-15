"""Per-browser-tab state shared by the shell and the views."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..adapter.cases import CaseInfo
from ..adapter.processes import SolverProcess
from ..config import Config
from ..services.monitor import RunMonitor
from ..services.state import AppState

if TYPE_CHECKING:
    from .shell import Shell


@dataclass
class Ctx:
    state: AppState
    cfg: Config
    case: Path | None = None
    view: str = "dashboard"
    dark: bool = False
    # pending settings edits for the current case: (file, dict path) -> value
    # text, or None to remove the entry (boundary-condition entries)
    pending: dict[tuple[str, str], str | None] = field(default_factory=dict)
    # gpuFV environment overrides for new runs: name -> value
    env_overrides: dict[str, str] = field(default_factory=dict)
    tick_hooks: list[Callable[[], Any]] = field(default_factory=list)
    prefs: dict[str, Any] = field(default_factory=dict)
    shell: "Shell | None" = None
    last_notice: int = 0

    # -- case shortcuts ------------------------------------------------------------
    @property
    def info(self) -> CaseInfo | None:
        return self.state.case_info(self.case) if self.case else None

    @property
    def proc(self) -> SolverProcess | None:
        return self.state.proc_for(self.case) if self.case else None

    def monitor(self) -> RunMonitor | None:
        return self.state.monitors.get(self.case) if self.case else None

    def readonly_reason(self) -> str:
        from ..adapter.cases import readonly_reason
        if self.case is None:
            return "no case selected"
        return readonly_reason(self.case, self.cfg, running=self.proc is not None)

    @property
    def distro(self) -> str:
        return self.cfg.distro

    # -- hooks -----------------------------------------------------------------------
    def on_tick(self, fn: Callable[[], Any]) -> None:
        """Called on every refresh while the current view is shown."""
        self.tick_hooks.append(fn)

    def go(self, view: str) -> None:
        if self.shell:
            self.shell.show(view)

    def set_case(self, path: Path | None) -> None:
        if self.shell:
            self.shell.set_case(path)

    def log(self, level: str, text: str) -> None:
        self.state.message(level, text)
